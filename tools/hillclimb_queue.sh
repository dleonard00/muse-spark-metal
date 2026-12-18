#!/usr/bin/env bash
# Serialized dual-Mac GPU hill-climb queue using native Python fcntl.flock (no GNU flock needed on macOS).
# Runs tools/hillclimb_bench.py strictly one job at a time across all callers for Control -> Candidate -> Control.
#
# Usage:
#   bash tools/hillclimb_queue.sh ctl-prev p6-l1 ctl-next
#   BENCH_FLAGS="--long 55000 --spec-panel" bash tools/hillclimb_queue.sh p6-baseline
#   QUEUE_DRY_RUN=1 bash tools/hillclimb_queue.sh ctl-prev p6-l1 ctl-next
#
# Detach long queues so they survive agent/terminal restarts:
#   nohup bash tools/hillclimb_queue.sh ctl-prev cand ctl-next > logs/queue.log 2>&1 < /dev/null & disown
#
# Environment:
#   QUEUE_LOCK     Lock file path (default: /tmp/muse-hillclimb.lock)
#   QUEUE_LOG_DIR  Per-run log directory (default: logs)
#   BENCH          Benchmark script path (default: <repo>/tools/hillclimb_bench.py)
#   BENCH_FLAGS    Extra flags passed to hillclimb_bench.py run
#   QUEUE_DRY_RUN  If set to 1, acquires the lock and prints planned commands without executing them
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash tools/hillclimb_queue.sh <config-name-or-path> [...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCK_PATH="${QUEUE_LOCK:-/tmp/muse-hillclimb.lock}"
LOG_DIR="${QUEUE_LOG_DIR:-$REPO_ROOT/logs}"
BENCH_PY="${BENCH:-$SCRIPT_DIR/hillclimb_bench.py}"
DRY_RUN="${QUEUE_DRY_RUN:-0}"

mkdir -p "$LOG_DIR"

exec python3 - "$LOCK_PATH" "$REPO_ROOT" "$LOG_DIR" "$BENCH_PY" "$DRY_RUN" "$@" <<'PY'
import fcntl
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

lock_path, repo_root, log_dir, bench_py, dry_run = sys.argv[1:6]
items = sys.argv[6:]
extra_flags = shlex.split(os.environ.get("BENCH_FLAGS", ""))

lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
try:
    print(f"[{time.strftime('%H:%M:%S')}] waiting for lock {lock_path} ...", flush=True)
    fcntl.flock(lock_fd, fcntl.LOCK_EX)
    os.ftruncate(lock_fd, 0)
    os.write(lock_fd, f"{os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n".encode())
    print(f"[{time.strftime('%H:%M:%S')}] acquired lock {lock_path} (pid={os.getpid()})", flush=True)

    failures = []
    for item in items:
        cand_path = Path(item)
        if not cand_path.is_file():
            alt = Path(repo_root) / "configs" / f"{item}.json"
            if alt.is_file():
                cand_path = alt
            else:
                alt2 = Path(repo_root) / item
                if alt2.is_file():
                    cand_path = alt2
        if not cand_path.is_file():
            print(f"ERROR: config not found for '{item}' (checked '{item}' and 'configs/{item}.json')", file=sys.stderr, flush=True)
            failures.append(item)
            continue

        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", cand_path.stem)
        run_log = Path(log_dir) / f"runs-{safe_name}.log"
        cmd = [sys.executable, bench_py, "run", str(cand_path), *extra_flags]

        if dry_run == "1":
            print(f"[dry-run] {' '.join(shlex.quote(c) for c in cmd)} > {run_log}", flush=True)
            continue

        print(f"[{time.strftime('%H:%M:%S')}] running {item} ({cand_path}) -> {run_log}", flush=True)
        with run_log.open("wb") as lf:
            rc = subprocess.call(cmd, cwd=repo_root, stdout=lf, stderr=subprocess.STDOUT)

        tail_text = ""
        try:
            raw = run_log.read_bytes()
            tail_text = raw[-300:].decode("utf-8", "replace").replace("\n", " ")[:200]
        except OSError:
            pass
        print(f"done {item} (rc={rc}): {tail_text}", flush=True)
        if rc != 0:
            failures.append(item)

    if failures:
        print(f"QUEUE_FAILED {' '.join(failures)}", flush=True)
        sys.exit(1)
    print(f"QUEUE_DONE {' '.join(items)}", flush=True)
finally:
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
    finally:
        os.close(lock_fd)
PY
