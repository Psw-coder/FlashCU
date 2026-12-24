#!/usr/bin/env bash
# Run FlashCUA locally without Modal.
#
#   live/local_serve.sh serve
#   live/local_serve.sh run "Click the center of the screen, then finish."
#   live/local_serve.sh stop
#   live/local_serve.sh log
#
# The local path uses the existing live/server.py and live/cli.py. It starts
# ordinary vLLM inference and deliberately leaves the B200/B300-only Q4
# speculative kernel disabled.
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LIVE_DIR="$ROOT/live"
RUN_DIR="${LIVE_RUN:-$LIVE_DIR/.local-run}"
WEIGHTS_MODEL="$ROOT/models/hf/RadixArk__Qwen4-35B-A3B-NVFP4"
COMPAT_MODEL="$ROOT/.local/v1-serving-model/Qwen4-35B-A3B"
# Prefer the local serving directory that combines Qwen4 weights with the
# compatible tokenizer/processor files. LOCAL_MODEL can override it for A/B
# tests or for a future exact RIL processor directory.
if [[ -n "${LOCAL_MODEL:-}" ]]; then
    MODEL="$LOCAL_MODEL"
elif [[ -d "$COMPAT_MODEL" ]]; then
    MODEL="$COMPAT_MODEL"
else
    MODEL="$WEIGHTS_MODEL"
fi
PYTHON="${PYTHON:-$ROOT/.venv-local/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="python3"; fi
PORT="${LIVE_PORT:-9000}"
export LIVE_TRANSPORT="${LIVE_TRANSPORT:-quic}"
TP="${LOCAL_TP:-4}"
MAX_MODEL_LEN="${LOCAL_MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${LOCAL_GPU_MEMORY_UTILIZATION:-0.80}"
SIZE="${LOCAL_SIZE:-1280,736}"
PID_FILE="$RUN_DIR/server.pid"
LOG_FILE="$RUN_DIR/server.log"
NET_LIB="${LIVENET_LIB:-$ROOT/.target/release/liblivenet.so}"

fail() { echo "local FlashCUA: $*" >&2; exit 1; }

is_running() {
    [[ -s "$PID_FILE" ]] || return 1
    local pid
    pid="$(cat "$PID_FILE")"
    kill -0 "$pid" 2>/dev/null
}

build_net() {
    if [[ ! -f "$NET_LIB" || "$LIVE_TRANSPORT" == tcp ]]; then
        if [[ -x "$ROOT/.rust-env/bin/cargo" ]]; then
            PATH="$ROOT/.rust-env/bin:$PATH" "$LIVE_DIR/net/build.sh" -q
        else
            command -v cargo >/dev/null 2>&1 || fail "cargo is required to build the local transport"
            "$LIVE_DIR/net/build.sh" -q
        fi
    fi
    [[ -f "$NET_LIB" ]] || fail "could not find the Rust transport at $NET_LIB"
}

check_environment() {
    [[ -d "$MODEL" ]] || fail "model directory not found: $MODEL"
    [[ -f "$MODEL/config.json" ]] || fail "model is incomplete: $MODEL/config.json is missing"
    [[ -f "$MODEL/model.safetensors.index.json" ]] || fail "model index is missing, the download is not complete: $MODEL/model.safetensors.index.json"
    "$PYTHON" - "$MODEL" <<'PY' || fail "model shards are incomplete under $MODEL"
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
index = json.loads((root / "model.safetensors.index.json").read_text())
missing = sorted({name for name in index["weight_map"].values() if not (root / name).is_file()})
if missing:
    print("missing shards:", ", ".join(missing), file=sys.stderr)
    raise SystemExit(1)
PY
    command -v "$PYTHON" >/dev/null 2>&1 || fail "Python not found: $PYTHON"
    "$PYTHON" - <<'PY' || fail "vLLM is not importable from the selected Python"
import vllm
print("vLLM", getattr(vllm, "__version__", "unknown"))
PY
}

vllm_args() {
    local args=(
        --model "$MODEL"
        --trust-remote-code
        --tokenizer-mode hf
        --max-model-len "$MAX_MODEL_LEN"
        --max-num-seqs 1
        --max-num-batched-tokens 4096
        --limit-mm-per-prompt '{"image":64}'
        --no-mm-device-do-normalize
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
        --tensor-parallel-size "$TP"
    )
    printf '%s\n' "${args[@]}"
}

start_server() {
    [[ "$LIVE_TRANSPORT" == tcp || "$LIVE_TRANSPORT" == quic ]] || fail "choose tcp or quic"
    mkdir -p "$RUN_DIR"
    build_net
    check_environment
    if is_running; then
        [[ "$(cat "$RUN_DIR/transport" 2>/dev/null || echo quic)" == "$LIVE_TRANSPORT" ]] || fail "stop the existing server before switching transport"
        echo "local FlashCUA server is already running, pid $(cat "$PID_FILE")"
        return 0
    fi
    rm -f "$RUN_DIR/go" "$RUN_DIR/ready" "$RUN_DIR/active"
    printf '%s\n' "$SIZE" | awk -F, '{ if ($1 !~ /^[0-9]+$/ || $2 !~ /^[0-9]+$/ || $1 % 32 != 0 || $2 % 32 != 0) exit 1 }' \
        || fail "LOCAL_SIZE must be WIDTH,HEIGHT with both values divisible by 32"
    local width="${SIZE%,*}" height="${SIZE#*,}"
    cat > "$RUN_DIR/options.json" <<JSON
{"sizes":[[$width,$height]],"dump":false,"prime":false,"ahead":false,"shrink_ahead":false}
JSON
    touch "$RUN_DIR/go"

    export LIVENET="$NET_LIB"
    if [[ "$LIVE_TRANSPORT" == tcp && ! -s "$RUN_DIR/key" ]]; then
        "$PYTHON" -c 'import secrets;print(secrets.token_hex(32))' > "$RUN_DIR/key"
    fi
    echo "$LIVE_TRANSPORT" > "$RUN_DIR/transport"
    if [[ -f "$RUN_DIR/key" ]]; then export LIVE_KEY="$(cat "$RUN_DIR/key")"; fi
    export LIVE_PORT="$PORT"
    export PYTHONUNBUFFERED=1
    export VLLM_RT_TENSOR_DELTA=0
    export VLLM_RT_EARLY_ENCODE=0
    export VLLM_RT_PREENCODE=0
    export VLLM_RT_FUSED_VIT=0
    export VLLM_Q4_MONO=0
    export VLLM_GREEDY_VERIFY=0
    export ASR_DIR=""

    echo "starting local FlashCUA server"
    echo "  model  $MODEL"
    if [[ "$MODEL" == "$COMPAT_MODEL" ]]; then
        echo "  tokenizer  local compatibility serving directory"
    elif [[ "$MODEL" == "$WEIGHTS_MODEL" ]]; then
        echo "  tokenizer  native Qwen4 model directory"
    else
        echo "  tokenizer  selected by LOCAL_MODEL"
    fi
    echo "  GPUs   tensor parallel size $TP"
    echo "  size   ${width}x${height}"
    echo "  log    $LOG_FILE"
    mapfile -t VLLM_ARGS < <(vllm_args)
    nohup "$PYTHON" "$LIVE_DIR/server.py" "$RUN_DIR" "${VLLM_ARGS[@]}" \
        >"$LOG_FILE" 2>&1 < /dev/null &
    echo $! > "$PID_FILE"

    for _ in $(seq 1 "${LOCAL_START_TIMEOUT:-600}"); do
        if [[ -f "$RUN_DIR/ready" ]]; then
            echo "local FlashCUA server is ready on 127.0.0.1:$PORT"
            return 0
        fi
        if ! is_running; then
            echo "server exited during startup" >&2
            tail -80 "$LOG_FILE" >&2 || true
            return 1
        fi
        sleep 1
    done
    echo "server did not become ready within ${LOCAL_START_TIMEOUT:-600}s" >&2
    tail -80 "$LOG_FILE" >&2 || true
    return 1
}

stop_server() {
    if ! is_running; then
        rm -f "$PID_FILE"
        echo "local FlashCUA server is not running"
        return 0
    fi
    local pid
    pid="$(cat "$PID_FILE")"
    # The engine inherits the listening socket. Wait for it to release the port too.
    local engine
    engine="$(ps --ppid "$pid" -o pid=,comm= | awk '$2 ~ /^VLLM::EngineCor/ {print $1; exit}' || true)"
    if [[ -n "$engine" ]]; then kill -TERM "$engine" 2>/dev/null || true; fi
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
        if ! kill -0 "$pid" 2>/dev/null && ! kill -0 "${engine:-missing}" 2>/dev/null; then break; fi
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then kill -KILL "$pid" 2>/dev/null || true; fi
    rm -f "$PID_FILE" "$RUN_DIR/go" "$RUN_DIR/ready" "$RUN_DIR/active"
    echo "local FlashCUA server stopped"
}

run_client() {
    [[ $# -ge 1 ]] || fail 'usage: live/local_serve.sh run "instruction" [cli options]'
    start_server
    export LIVE_RUN="$RUN_DIR"
    export LIVENET_LIB="$NET_LIB"
    if [[ "$LIVE_TRANSPORT" == tcp ]]; then
        export LIVE_KEY="$(cat "$RUN_DIR/key")"
        set -- --relay "tcp://127.0.0.1:$PORT" "$@"
    fi
    exec "$PYTHON" "$LIVE_DIR/cli.py" run "$@"
}

case "${1:-serve}" in
    serve) start_server ;;
    run) shift; run_client "$@" ;;
    stop) stop_server ;;
    log) [[ -f "$LOG_FILE" ]] && tail -f "$LOG_FILE" || fail "no local server log: $LOG_FILE" ;;
    *) echo "usage: $0 {serve|run|stop|log}" >&2; exit 2 ;;
esac
