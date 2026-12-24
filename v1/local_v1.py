"""Run the v1 HTTP server locally without Modal.

The Modal implementation in ``modal_v1.py`` depends on a Modal image, a Modal
volume, and the pinned B200/B300 vLLM overlay.  This module keeps the useful
local HTTP serving path and uses the regular vLLM installed in ``.venv-local``.

Examples::

    python v1/local_v1.py serve
    python v1/local_v1.py stop

Environment variables::

    V1_MODEL              local model directory
    V1_TOK                optional RIL tokenizer/processor directory. Defaults to MODEL
    V1_CHAT_TEMPLATE      chat template. Defaults to MODEL/tokenizer-compat/chat_template.jinja
    V1_RUN                local run directory
    V1_HOST               bind address, default 127.0.0.1
    V1_PORT               HTTP port, default 8000
    V1_TP                 tensor parallel size, default 4
    V1_MAX_MODEL_LEN      max model length, default 32768
    V1_GPU_MEMORY_UTILIZATION  default 0.80
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get(
    "V1_MODEL", str(ROOT / "models/hf/RadixArk__Qwen4-35B-A3B-NVFP4")
)
TOK = os.environ.get("V1_TOK", MODEL)
CHAT_TEMPLATE = os.environ.get(
    "V1_CHAT_TEMPLATE",
    str(ROOT / "ril/passthrough.jinja")
    if (ROOT / "ril/passthrough.jinja").is_file()
    else str(Path(MODEL) / "tokenizer-compat/chat_template.jinja"),
)
RUN = Path(os.environ.get("V1_RUN", str(ROOT / "v1/.local-run")))
HOST = os.environ.get("V1_HOST", "127.0.0.1")
PORT = int(os.environ.get("V1_PORT", "8000"))
TP = int(os.environ.get("V1_TP", "4"))
MAX_MODEL_LEN = int(os.environ.get("V1_MAX_MODEL_LEN", "32768"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("V1_GPU_MEMORY_UTILIZATION", "0.80"))
PYTHON = os.environ.get("V1_PYTHON", sys.executable)
PID_FILE = RUN / "server.pid"
LOG_FILE = RUN / "server.log"


def fail(message: str) -> None:
    raise SystemExit(f"local v1: {message}")


def check_paths() -> None:
    model = Path(MODEL)
    tok = Path(TOK)
    if not model.is_dir():
        fail(f"model directory does not exist: {model}")
    for name in ("config.json", "model.safetensors.index.json"):
        if not (model / name).is_file():
            fail(f"model is incomplete, missing {model / name}")
    if not tok.is_dir():
        fail(f"tokenizer directory does not exist: {tok}")
    # The Qwen4 checkpoint has its native tokenizer files at its root. A
    # separately prepared RIL tokenizer may instead provide tokenizer.json.
    if not (tok / "tokenizer_config.json").is_file():
        fail(f"tokenizer is incomplete, missing {tok / 'tokenizer_config.json'}")
    if tok == Path(MODEL):
        if not (tok / "tiktoken.model").is_file():
            fail(f"native Qwen4 tokenizer is incomplete, missing {tok / 'tiktoken.model'}")
    elif not (tok / "tokenizer.json").is_file():
        fail(f"RIL tokenizer is incomplete, missing {tok / 'tokenizer.json'}")
    if not Path(CHAT_TEMPLATE).is_file():
        fail(f"chat template does not exist: {CHAT_TEMPLATE}")

    index = json.loads((model / "model.safetensors.index.json").read_text())
    missing = sorted(
        {name for name in index["weight_map"].values() if not (model / name).is_file()}
    )
    if missing:
        fail("model shards are missing: " + ", ".join(missing))


def is_running() -> bool:
    if not PID_FILE.is_file():
        return False
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)
        return True
    except (ValueError, ProcessLookupError, PermissionError):
        return False


def vllm_command() -> list[str]:
    template = Path(CHAT_TEMPLATE)
    command = [
        PYTHON,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        MODEL,
        "--tokenizer",
        TOK,
        "--trust-remote-code",
        "--host",
        HOST,
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        str(TP),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "4096",
        "--limit-mm-per-prompt",
        '{"image":64}',
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--tokenizer-mode",
        "hf",
    ]
    if template.is_file():
        command.extend(["--chat-template", str(template), "--chat-template-content-format", "openai"])
    return command


def start() -> None:
    check_paths()
    RUN.mkdir(parents=True, exist_ok=True)
    if is_running():
        print(f"local v1 is already running, pid {PID_FILE.read_text().strip()}")
        print(f"endpoint: http://{HOST}:{PORT}/v1")
        return
    PID_FILE.unlink(missing_ok=True)
    LOG_FILE.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"})
    with LOG_FILE.open("w") as log:
        process = subprocess.Popen(
            vllm_command(),
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    PID_FILE.write_text(str(process.pid))
    print(f"starting local v1, pid {process.pid}")
    print(f"  model  {MODEL}")
    print(f"  tok    {TOK}")
    print(f"  template {CHAT_TEMPLATE}")
    print(f"  GPUs   tensor parallel size {TP}")
    print(f"  log    {LOG_FILE}")
    print(f"  API    http://{HOST}:{PORT}/v1")


def stop() -> None:
    if not is_running():
        PID_FILE.unlink(missing_ok=True)
        print("local v1 is not running")
        return
    pid = int(PID_FILE.read_text().strip())
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for _ in range(30):
        if not is_running():
            break
        time.sleep(1)
    if is_running():
        os.kill(pid, signal.SIGKILL)
    PID_FILE.unlink(missing_ok=True)
    print("local v1 stopped")


def wait_ready(timeout: int = 900) -> None:
    deadline = time.time() + timeout
    url = f"http://{HOST}:{PORT}/health"
    last_error = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return
        except (OSError, urllib.error.URLError) as exc:
            last_error = str(exc)
        time.sleep(2)
    tail = LOG_FILE.read_text(errors="replace")[-4000:] if LOG_FILE.is_file() else ""
    fail(f"vLLM did not become ready within {timeout}s: {last_error}\n{tail}")


def benchmark() -> None:
    check_paths()
    if not is_running():
        start()
    print("waiting for local v1 server health", flush=True)
    wait_ready(int(os.environ.get("V1_STARTUP_TIMEOUT", "900")))

    run_root = ROOT / "q4/out/runs"
    run = run_root / time.strftime("v1_local_%m%d_%H%M%S")
    run.mkdir(parents=True, exist_ok=True)
    replay = ROOT / "ril/ril_replay.py"
    workload = ROOT / "ril/workload"
    episodes = os.environ.get("V1_BENCH_EPISODES", "3")
    turns = os.environ.get("V1_BENCH_TURNS", "40")
    max_tokens = os.environ.get("V1_BENCH_MAX_TOKENS", "160")
    command = [
        PYTHON, str(replay),
        "--host", HOST, "--port", str(PORT),
        "--out", str(run), "--workload", str(workload),
        "--episodes", episodes, "--turns", turns,
        "--image-ref", "inline", "--frame-format", "png",
        "--prewarm", "off", "--warmup", "2",
        "--rolling-images",
        "--max-tokens", max_tokens, "--label", "v1-local",
    ]
    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(ROOT / "ril")})
    print("running local v1 benchmark", flush=True)
    print("  episodes", episodes, "turns", turns, "frame format png", flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode:
        fail(f"replay failed with exit code {result.returncode}. Partial files are in {run}")

    report = ROOT / "v1/report.py"
    baseline = ROOT / "v1/baseline.json"
    report_result = subprocess.run(
        [PYTHON, str(report), str(run)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    print(f"\nbenchmark files: {run}")
    if report_result.returncode == 0:
        print("\nlocal metrics")
        print(report_result.stdout.strip())
        print("\ncomparison with v1 baseline")
        compare_result = subprocess.run(
            [PYTHON, "-c",
             "import sys; sys.path.insert(0, 'v1'); import report; print(report.compare(sys.argv[1], sys.argv[2]))",
             str(run), str(baseline)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        print(compare_result.stdout.strip())
    else:
        print("report failed:", report_result.stderr.strip())


def status() -> None:
    if is_running():
        print(f"running, pid {PID_FILE.read_text().strip()}, http://{HOST}:{PORT}/v1")
    else:
        print("stopped")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "bench", "stop", "status"), nargs="?", default="serve")
    args = parser.parse_args()
    if args.command == "serve":
        start()
    elif args.command == "bench":
        benchmark()
    elif args.command == "stop":
        stop()
    elif args.command == "status":
        status()


if __name__ == "__main__":
    main()
