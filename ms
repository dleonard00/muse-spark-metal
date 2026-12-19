#!/usr/bin/env bash
# Unified control script for muse-spark-metal across Rank 0 (local) + Rank 1 (PEER_HOST).
set -euo pipefail
cd "$(dirname "$0")"

REMOTE="${PEER_HOST:-${MUSE_PEER_HOST:-mac-rank1}}"
REMOTE_DIR="${PEER_ROOT:-${MUSE_PEER_ROOT:-\$HOME/muse-spark-metal}}"
BIN=zig-out/bin/muse-spark-metal
MLIB=zig-out/bin/muse_spark.metallib
LOG_DIR=logs
PID_FILE="$LOG_DIR/rank0.pid"
REMOTE_SSH_PID_FILE="$LOG_DIR/rank1_ssh.pid"

TB_PEER_IP="${RANK0_IP:-${MUSE_TB_PEER_IP:-192.168.0.1}}"
RDMA_PORT="${RDMA_PORT:-${MUSE_RDMA_PORT:-52666}}"
SERVE_PORT="${PORT:-${MUSE_METAL_PORT:-8085}}"
MODEL_DIR="${MODEL_DIR:-${MUSE_MODEL_DIR:-$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4}}"
PEER_MODEL_DIR="${PEER_MODEL_DIR:-$MODEL_DIR}"
DFLASH2_DIR="${DRAFT_DIR:-${MUSE_DFLASH2_DIR:-$HOME/models/Muse-Spark-Open-DFlash2}}"
PEER_DFLASH2_DIR="${PEER_DRAFT_DIR:-$DFLASH2_DIR}"
DEV0="${RDMA_DEV0:-${MUSE_RDMA_DEV0:-rdma_en13}}"
DEV1="${RDMA_DEV1:-${MUSE_RDMA_DEV1:-rdma_en4}}"
DEV2="${RDMA_DEV2:-${MUSE_RDMA_DEV2:-rdma_en3}}"
DEV3="${RDMA_DEV3:-${MUSE_RDMA_DEV3:-rdma_en2}}"
API_KEY_ENV_FILE="${API_KEY_ENV_FILE:-.env}"

mkdir -p "$LOG_DIR"

if [[ -n "${API_KEY:-}" && -z "${MUSE_API_KEY:-}" ]]; then
  export MUSE_API_KEY="$API_KEY"
fi
if [[ -z "${MUSE_API_KEY:-}" && -f "$API_KEY_ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$API_KEY_ENV_FILE"
  set +a
fi

resolve_remote_dir() {
  if [[ "$REMOTE_DIR" == '$HOME/'* ]]; then
    local rhome
    rhome="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE" 'printf %s "$HOME"' 2>/dev/null || true)"
    if [[ -n "$rhome" ]]; then
      REMOTE_DIR="${rhome}${REMOTE_DIR#\$HOME}"
    fi
  fi
}

check_mutual_exclusion() {
  if [[ "${SKIP_CONFLICT_CHECK:-0}" == "1" ]]; then
    return 0
  fi
  local conflict=""
  conflict=$(pgrep -fal "[m]lx_vlm\.server|[m]lx-serve|[l]lama-server|[v]llm|[e]xo" 2>/dev/null || true)
  if [[ -n "$conflict" ]]; then
    echo "ERROR: Conflicting GPU inference process running locally on Rank 0:" >&2
    echo "$conflict" >&2
    echo "Stop the active GPU engine first (or set SKIP_CONFLICT_CHECK=1)." >&2
    exit 1
  fi
  local rconflict=""
  rconflict=$(ssh -o ConnectTimeout=5 "$REMOTE" 'pgrep -fal "[m]lx_vlm\.server|[m]lx-serve|[l]lama-server|[v]llm|[e]xo|[m]use-spark-metal" 2>/dev/null || true')
  if [[ -n "$rconflict" ]]; then
    echo "ERROR: Conflicting GPU inference process running on $REMOTE:" >&2
    echo "$rconflict" >&2
    exit 1
  fi
}

sync_cluster() {
  [[ -x "$BIN" && -f "$MLIB" ]] || zig build
  resolve_remote_dir
  ssh -o ConnectTimeout=5 "$REMOTE" "mkdir -p '$REMOTE_DIR/bin' '$REMOTE_DIR/logs' '$REMOTE_DIR/metal'"
  scp -q "$BIN" "$MLIB" "$REMOTE:$REMOTE_DIR/bin/"
  scp -q metal/*.metal "$REMOTE:$REMOTE_DIR/metal/"
}

stop_cluster() {
  resolve_remote_dir
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid=$(cat "$PID_FILE" 2>/dev/null || true)
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
  fi
  pkill -TERM -f "zig-out/bin/muse-spark-metal" 2>/dev/null || true
  for _ in $(seq 1 40); do
    pgrep -f "zig-out/bin/muse-spark-metal" >/dev/null 2>&1 || break
    sleep 0.25
  done
  pkill -KILL -f "zig-out/bin/muse-spark-metal" 2>/dev/null || true
  for _ in $(seq 1 20); do
    pgrep -f "zig-out/bin/muse-spark-metal" >/dev/null 2>&1 || break
    sleep 0.1
  done
  if [[ -f "$REMOTE_SSH_PID_FILE" ]]; then
    local spid
    spid=$(cat "$REMOTE_SSH_PID_FILE" 2>/dev/null || true)
    [[ -n "$spid" ]] && kill -TERM "$spid" 2>/dev/null || true
    rm -f "$REMOTE_SSH_PID_FILE"
  fi
  ssh -o ConnectTimeout=5 "$REMOTE" "pkill -TERM -f '$REMOTE_DIR/bin/muse-spark-metal' 2>/dev/null || true; for _ in \$(seq 1 40); do pgrep -f '$REMOTE_DIR/bin/muse-spark-metal' >/dev/null 2>&1 || break; sleep 0.25; done; pkill -KILL -f '$REMOTE_DIR/bin/muse-spark-metal' 2>/dev/null || true; for _ in \$(seq 1 20); do pgrep -f '$REMOTE_DIR/bin/muse-spark-metal' >/dev/null 2>&1 || break; sleep 0.1; done" || true
  sleep 0.3
}

run_dual_cmd() {
  local subcmd="$1"
  shift
  check_mutual_exclusion
  sync_cluster
  local r0_args=(--model "$MODEL_DIR" --peer "$TB_PEER_IP" --rdma-port "$RDMA_PORT" --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" "$@")
  local r1_args=(--model "$PEER_MODEL_DIR" --peer "$TB_PEER_IP" --rdma-port "$RDMA_PORT" --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" "$@")
  echo "[ms] Launching $subcmd across rank 0 (local) + $REMOTE (rank 1)..."
  "./$BIN" "$subcmd" --rank 0 "${r0_args[@]}" &
  local pid0=$!
  sleep 0.6
  local remote_cmd="caffeinate -is '$REMOTE_DIR/bin/muse-spark-metal' $subcmd --rank 1"
  for arg in "${r1_args[@]}"; do
    remote_cmd+=" $(printf '%q' "$arg")"
  done
  ssh -o ConnectTimeout=5 -tt "$REMOTE" "$remote_cmd" >"$LOG_DIR/rank1_${subcmd}.log" 2>&1 &
  local pid1=$!
  local rc0=0
  wait "$pid0" || rc0=$?
  wait "$pid1" || true
  if [[ "$rc0" -ne 0 ]]; then
    echo "--- rank 1 tail ($LOG_DIR/rank1_${subcmd}.log) ---" >&2
    tail -n 30 "$LOG_DIR/rank1_${subcmd}.log" >&2 || true
  fi
  return "$rc0"
}

usage() {
  cat <<'EOF'
Usage: ./ms <command> [options]

Commands:
  build                      Build ReleaseFast binary + Metal 4.1 metallib
  sync                       Sync binary + metallib to PEER_HOST
  test                       Run Zig unit + GPU parity tests
  start [serve flags...]     Start dual-Mac HTTP/SSE server (supports --mode exact|fp8|nvfp4, --ctx, etc.)
  stop                       Stop Rank 0 and Rank 1 cleanly
  restart [serve flags...]   Stop then start
  status                     Show local/remote processes and /health
  logs [-f]                  Show or follow Rank 0 + Rank 1 logs
  bench|logits|kld|longctx   Run dual-Mac CLI evaluation subcommands
  hw-bench [--solo]          Run M5 Ultra / TB5 RDMA roofline benchmarks

Environment Variables:
  PEER_HOST / MUSE_PEER_HOST       Rank 1 SSH alias (default: mac-rank1)
  PEER_ROOT / MUSE_PEER_ROOT       Rank 1 install dir (default: $HOME/muse-spark-metal)
  MODEL_DIR / MUSE_MODEL_DIR       Target model dir on Rank 0 (default: $HOME/models/Muse-Spark-Open-816B-A42B-NVFP4)
  PEER_MODEL_DIR                   Target model dir on Rank 1 (default: MODEL_DIR)
  DRAFT_DIR / MUSE_DFLASH2_DIR     DFlash2 draft dir on Rank 0 (default: $HOME/models/Muse-Spark-Open-DFlash2)
  PEER_DRAFT_DIR                   DFlash2 draft dir on Rank 1 (default: DRAFT_DIR)
  PORT / MUSE_METAL_PORT           HTTP port (default: 8085)
  RDMA_PORT / MUSE_RDMA_PORT       RDMA handshake TCP port (default: 52666)
  RANK0_IP / MUSE_TB_PEER_IP       Rank 0 TB5 Bridge IPv4 (default: 192.168.0.1)
  RDMA_DEV0..3 / MUSE_RDMA_DEV0..3 RDMA device names (default: rdma_en13, rdma_en4, rdma_en3, rdma_en2)
  API_KEY / MUSE_API_KEY           Optional Bearer API key (or loaded from API_KEY_ENV_FILE=.env)
  SKIP_CONFLICT_CHECK              Set to 1 to skip external GPU conflict checks
EOF
}

cmd="${1:-help}"
shift || true

case "$cmd" in
  build)
    zig build "$@"
    ;;
  sync)
    sync_cluster
    echo "Synced binary + metallib to $REMOTE:$REMOTE_DIR/bin/"
    ;;
  test)
    zig build test "$@"
    ;;
  start)
    stop_cluster
    check_mutual_exclusion
    sync_cluster
    default_serve_args=(--mode exact --kv bf16 --moe-decode-v2 --nax-v2 --flash-prefill-v2 --flash-prefill-v4 --moe-prefill-seg128 --prefix-cache --paged-kv --max-batch 4 --moe-verify-v3 --fused-weights --ep-moe --batched-spec --prefill-v3 --prefill-v4 --prefill-v5 --chunk 8192 --radix-draft-cache --flash-decode-v2 --mm-fast --batched-draft --batched-draft-k 7 --batched-adaptive-k --lm-head-nax --flash-decode-shared --moe-prefill-min 112 --bf16-sk2 --warmup-on-start)
    r0_draft=()
    r1_draft=()
    if [[ -d "$DFLASH2_DIR" ]]; then
      r0_draft=(--spec dflash2 --draft-model "$DFLASH2_DIR" --draft-mode nvfp4 --spec-pld --spec-tree auto --spec-tree-16 --spec-tree-adaptive)
      r1_draft=(--spec dflash2 --draft-model "$PEER_DFLASH2_DIR" --draft-mode nvfp4 --spec-pld --spec-tree auto --spec-tree-16 --spec-tree-adaptive)
    fi
    r0_serve_args=(--model "$MODEL_DIR" --port "$SERVE_PORT" --peer "$TB_PEER_IP" --rdma-port "$RDMA_PORT" --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" "${default_serve_args[@]}" ${r0_draft[@]+"${r0_draft[@]}"} "$@")
    r1_serve_args=(--model "$PEER_MODEL_DIR" --port "$SERVE_PORT" --peer "$TB_PEER_IP" --rdma-port "$RDMA_PORT" --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" "${default_serve_args[@]}" ${r1_draft[@]+"${r1_draft[@]}"} "$@")
    echo "[ms] Starting muse-spark-metal serve on port $SERVE_PORT..."
    nohup caffeinate -is "./$BIN" serve --rank 0 "${r0_serve_args[@]}" >"$LOG_DIR/rank0.log" 2>&1 &
    echo $! >"$PID_FILE"
    sleep 0.6
    remote_cmd="caffeinate -is '$REMOTE_DIR/bin/muse-spark-metal' serve --rank 1"
    for arg in "${r1_serve_args[@]}"; do
      remote_cmd+=" $(printf '%q' "$arg")"
    done
    nohup ssh -o ConnectTimeout=5 -o ServerAliveInterval=15 -tt "$REMOTE" "$remote_cmd" >"$LOG_DIR/rank1.log" 2>&1 &
    echo $! >"$REMOTE_SSH_PID_FILE"

    echo "[ms] Waiting for /health on http://127.0.0.1:$SERVE_PORT/health ..."
    for i in $(seq 1 300); do
      if curl -sf "http://127.0.0.1:$SERVE_PORT/health" >/dev/null 2>&1; then
        echo "[ms] muse-spark-metal READY on port $SERVE_PORT:"
        curl -s "http://127.0.0.1:$SERVE_PORT/health"
        echo ""
        exit 0
      fi
      if ! kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "[ms] ERROR: rank 0 exited during startup. Last logs:" >&2
        tail -n 40 "$LOG_DIR/rank0.log" >&2 || true
        tail -n 20 "$LOG_DIR/rank1.log" >&2 || true
        stop_cluster
        exit 1
      fi
      sleep 1
    done
    echo "[ms] ERROR: Timed out waiting for /health." >&2
    tail -n 40 "$LOG_DIR/rank0.log" >&2 || true
    exit 1
    ;;
  stop)
    stop_cluster
    echo "[ms] Stopped muse-spark-metal on rank 0 and $REMOTE."
    ;;
  restart)
    "$0" stop
    exec "$0" start "$@"
    ;;
  status)
    echo "=== rank 0 (local) ==="
    pgrep -fal "muse-spark-metal" || echo "(not running)"
    echo "=== $REMOTE (rank 1) ==="
    ssh -o ConnectTimeout=5 "$REMOTE" 'pgrep -fal "muse-spark-metal" || echo "(not running)"'
    echo "=== /health ==="
    curl -s "http://127.0.0.1:$SERVE_PORT/health" 2>/dev/null || echo "(unreachable)"
    echo ""
    ;;
  logs)
    if [[ "${1:-}" == "-f" ]]; then
      exec tail -f "$LOG_DIR/rank0.log" "$LOG_DIR/rank1.log"
    fi
    echo "=== $LOG_DIR/rank0.log ==="
    tail -n 50 "$LOG_DIR/rank0.log" 2>/dev/null || true
    echo "=== $LOG_DIR/rank1.log ==="
    tail -n 30 "$LOG_DIR/rank1.log" 2>/dev/null || true
    ;;
  bench|logits|kld|longctx)
    run_dual_cmd "$cmd" "$@"
    ;;
  hw-bench)
    if [[ "${1:-}" == "--solo" ]]; then
      exec "./$BIN" hw-bench
    fi
    check_mutual_exclusion
    sync_cluster
    "./$BIN" hw-bench --rank 0 --peer "$TB_PEER_IP" --port "$RDMA_PORT" --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" &
    pid0=$!
    sleep 0.5
    ssh -o ConnectTimeout=5 -tt "$REMOTE" \
      "caffeinate -is '$REMOTE_DIR/bin/muse-spark-metal' hw-bench --rank 1 --peer $TB_PEER_IP --port $RDMA_PORT --dev0 $DEV0 --dev1 $DEV1 --dev2 $DEV2 --dev3 $DEV3" &
    pid1=$!
    rc0=0
    wait "$pid0" || rc0=$?
    wait "$pid1" || true
    exit "$rc0"
    ;;
  -h|--help|help)
    usage
    ;;
  *)
    usage >&2
    exit 1
    ;;
esac
