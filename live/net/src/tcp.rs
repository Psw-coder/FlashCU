//! Loopback transport. SSH provides encryption and stream integrity.
use crate::{Link, Message, Stats};
use ring::{
    hmac,
    rand::{SecureRandom, SystemRandom},
};
use std::{
    io::{self, Read, Write},
    net::{Shutdown, SocketAddr, TcpStream},
    sync::{atomic::Ordering::Relaxed, mpsc, Arc, Mutex},
    thread,
    time::{Duration, Instant},
};
const TIMEOUT: Duration = Duration::from_secs(5);
const MAX: usize = 8 * 1024 * 1024;
fn auth(
    mut s: &TcpStream,
    secret: &str,
    client_probe: Option<bool>,
) -> io::Result<(bool, Duration)> {
    if secret.trim().is_empty() {
        return Err(io::Error::other("TCP requires LIVE_KEY"));
    }
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(TIMEOUT))?;
    s.set_write_timeout(Some(TIMEOUT))?;
    let key = hmac::Key::new(hmac::HMAC_SHA256, secret.as_bytes());
    let mut hello = [0u8; 65]; // server nonce, client nonce, probe flag
    let rng = SystemRandom::new();
    let random = |buf: &mut [u8]| {
        rng.fill(buf)
            .map_err(|_| io::Error::other("randomness unavailable"))
    };
    let mut tag = [0; 32];
    let check = |data: &[u8], tag: &[u8]| {
        hmac::verify(&key, data, tag).map_err(|_| io::Error::other("TCP authentication failed"))
    };
    let start;
    if let Some(probe) = client_probe {
        s.read_exact(&mut hello[..32])?;
        random(&mut hello[32..64])?;
        hello[64] = probe as u8;
        start = Instant::now();
        s.write_all(&hello[32..])?;
        s.write_all(hmac::sign(&key, &[&b"live-client-v1"[..], &hello].concat()).as_ref())?;
        s.read_exact(&mut tag)?;
        check(&[&b"live-server-v1"[..], &hello].concat(), &tag)?;
    } else {
        random(&mut hello[..32])?;
        start = Instant::now();
        s.write_all(&hello[..32])?;
        s.read_exact(&mut hello[32..])?;
        s.read_exact(&mut tag)?;
        check(&[&b"live-client-v1"[..], &hello].concat(), &tag)?;
        s.write_all(hmac::sign(&key, &[&b"live-server-v1"[..], &hello].concat()).as_ref())?;
    }
    s.set_read_timeout(None)?;
    Ok((hello[64] != 0, start.elapsed()))
}
pub fn dial(addr: &str, key: &str, probe: bool) -> io::Result<(TcpStream, Duration)> {
    let a = addr
        .parse::<SocketAddr>()
        .ok()
        .filter(|a| a.ip().is_loopback())
        .ok_or_else(|| io::Error::other("use a loopback SSH forward"))?;
    let s = TcpStream::connect_timeout(&a, TIMEOUT)?;
    let (_, d) = auth(&s, key, Some(probe))?;
    Ok((s, d))
}
pub fn serve(s: TcpStream, key: &str) -> io::Result<Option<Link>> {
    let (probe, d) = auth(&s, key, None)?;
    if probe {
        Ok(None)
    } else {
        link(s, d).map(Some)
    }
}
pub struct TcpLink {
    socket: TcpStream,
    ids: Mutex<[u32; 256]>,
    tx: mpsc::SyncSender<Vec<u8>>,
    rx: Mutex<mpsc::Receiver<Message>>,
    pub stats: Arc<Stats>,
    pub rtt: Duration,
}
fn read_message(s: &mut TcpStream) -> io::Result<Message> {
    let mut header = [0; 9];
    s.read_exact(&mut header)?;
    let first = Instant::now();
    let id = u32::from_be_bytes(header[1..5].try_into().unwrap());
    let len = u32::from_be_bytes(header[5..].try_into().unwrap()) as usize;
    if len > MAX {
        return Err(io::Error::other("oversized live frame"));
    }
    let mut data = vec![0; len];
    s.read_exact(&mut data)?;
    Ok(Message {
        kind: header[0],
        id,
        data,
        first,
        last: Instant::now(),
    })
}
pub fn link(socket: TcpStream, rtt: Duration) -> io::Result<Link> {
    let mut reader = socket.try_clone()?;
    let mut writer = socket.try_clone()?;
    let (incoming, rx) = mpsc::sync_channel(4);
    let (tx, outgoing) = mpsc::sync_channel::<Vec<u8>>(128);
    let stats = Arc::new(Stats::default());
    stats.rate.store(125_000_000, Relaxed);
    let st = stats.clone();
    thread::spawn(move || {
        while let Ok(msg) = read_message(&mut reader) {
            if incoming.send(msg).is_err() {
                break;
            }
        }
        let _ = reader.shutdown(Shutdown::Both);
    });
    thread::spawn(move || {
        for msg in outgoing {
            if writer.write_all(&msg).is_err() {
                break;
            }
            st.waiting.fetch_sub(msg.len() as u64, Relaxed);
            st.sent.fetch_add(1, Relaxed);
        }
        let _ = writer.shutdown(Shutdown::Both);
    });
    Ok(Link::Tcp(TcpLink {
        socket,
        ids: Mutex::new([0; 256]),
        tx,
        rx: Mutex::new(rx),
        stats,
        rtt,
    }))
}
impl TcpLink {
    pub fn send(&self, kind: u8, data: &[u8]) -> u32 {
        let mut ids = self.ids.lock().unwrap();
        let id = ids[kind as usize];
        ids[kind as usize] = id.wrapping_add(1);
        let n = (9 + data.len()) as u64;
        // A dropped delta would corrupt later screenshots. Disconnect on overload.
        if data.len() <= MAX && self.stats.waiting.load(Relaxed) + n <= 16 * 1024 * 1024 {
            let mut buf = Vec::with_capacity(n as usize);
            buf.push(kind);
            buf.extend(id.to_be_bytes());
            buf.extend((data.len() as u32).to_be_bytes());
            buf.extend(data);
            self.stats.waiting.fetch_add(n, Relaxed);
            if self.tx.try_send(buf).is_ok() {
                return id;
            }
            self.stats.waiting.fetch_sub(n, Relaxed);
        }
        let _ = self.socket.shutdown(Shutdown::Both);
        id
    }
    pub fn recv(&self, wait: Duration) -> Result<Option<Message>, ()> {
        match self.rx.lock().unwrap().recv_timeout(wait) {
            Ok(m) => Ok(Some(m)),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(_) => Err(()),
        }
    }
}
impl Drop for TcpLink {
    fn drop(&mut self) {
        let _ = self.socket.shutdown(Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn server() -> (String, thread::JoinHandle<io::Result<Option<Link>>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        (
            l.local_addr().unwrap().to_string(),
            thread::spawn(move || serve(l.accept().unwrap().0, "secret")),
        )
    }
    #[test]
    fn auth_and_probe() {
        assert!(dial("192.0.2.1:9000", "secret", false).is_err());
        let (a, h) = server();
        assert!(dial(&a, "wrong", false).is_err());
        assert!(h.join().unwrap().is_err());
        let (a, h) = server();
        dial(&a, "secret", true).unwrap();
        assert!(h.join().unwrap().unwrap().is_none());
    }
    #[test]
    fn duplex() {
        let (a, h) = server();
        let (s, d) = dial(&a, "secret", false).unwrap();
        let c = link(s, d).unwrap();
        let peer = h.join().unwrap().unwrap().unwrap();
        assert!(peer.recv(Duration::from_millis(10)).unwrap().is_none());
        for (k, id, data) in [(1, 0, vec![7; 3 << 20]), (132, 0, vec![0]), (1, 1, vec![5])] {
            assert_eq!(c.send(k, &data), id);
            let m = peer.recv(TIMEOUT).unwrap().unwrap();
            assert_eq!((m.kind, m.id, m.data), (k, id, data));
            peer.send(193, b"action");
            assert_eq!(c.recv(TIMEOUT).unwrap().unwrap().data, b"action");
        }
        drop(c);
        assert!(peer.recv(TIMEOUT).is_err());
    }
}
