#!/usr/bin/env bash
# UU maps the Mac's loopback port 2222 to the server's SSH daemon.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
mode=${1:-probe}
if [[ $mode != probe && $mode != dry && $mode != app ]]; then
    echo 'Usage: tcp.sh [probe|dry|app]' >&2
    exit 2
fi
export PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null || { echo 'Install Rust and Cargo on this Mac first.' >&2; exit 1; }
export MACOSX_DEPLOYMENT_TARGET=26.0
export CARGO_TARGET_DIR="$PWD/../net/target"
cargo build --manifest-path ../net/Cargo.toml --release --locked
if [[ $mode != probe ]]; then
    # Link the static library so the bundle is independent of Cargo's output directory.
    rm -f ../net/target/release/liblivenet.dylib
    swift build -c release
    bash bundle.sh
fi
host=${LIVE_SSH_HOST:-cecilia@127.0.0.1}
port=${LIVE_SSH_PORT:-2222}
if [[ -n ${LIVE_FORWARD_PORT:-} ]]; then
    ports=("$LIVE_FORWARD_PORT")
else
    ports=({19000..19019})
fi
tmp=$(mktemp -d /tmp/live-tcp.XXXXXXXX)
ssh_args=(-S "$tmp/mux" -p "$port")
cleanup() {
    ssh "${ssh_args[@]}" -O exit "$host" >/dev/null 2>&1 || true
    rm -rf "$tmp"
}
trap cleanup EXIT
# Authenticate once. Ask this private SSH master to bind each candidate
# directly so a busy port cannot redirect Live into another process.
ssh "${ssh_args[@]}" -MNf -o ServerAliveInterval=15 -o ServerAliveCountMax=3 "$host"
relay=''
for local_port in "${ports[@]}"; do
    if ssh "${ssh_args[@]}" -O forward -L "127.0.0.1:${local_port}:127.0.0.1:9000" "$host" 2>"$tmp/forward.log"; then
        relay="tcp://127.0.0.1:$local_port"
        break
    fi
done
if [[ -z $relay ]]; then
    cat "$tmp/forward.log" >&2
    echo 'SSH forwarding failed. Check local port availability and SSH forwarding permissions.' >&2
    exit 1
fi
LIVE_KEY=$(ssh "${ssh_args[@]}" "$host" 'cd /data/disk1/projects/psw/FlashCUA/live/.local-run && test -f ready && grep -qx tcp transport && cat key') || { echo 'TCP server not ready' >&2; exit 1; }
[[ -n $LIVE_KEY ]] || exit 1
export LIVE_KEY
result=$(../net/target/release/livenet probe "$relay")
echo "$result"
[[ $result == "$relay "* && $result != *closed* ]] || exit 1
echo 'TCP authenticated (round trip in ms)'
if [[ $mode == dry ]]; then
    Live.app/Contents/MacOS/Live run --relay "$relay" --size 1280x736 --dry --seconds 20 \
        --say 'Describe the visible screen briefly. Do not click or type. Finish with done.'
elif [[ $mode == app ]]; then
    Live.app/Contents/MacOS/Live app --relay "$relay" --size 1280x736
fi
