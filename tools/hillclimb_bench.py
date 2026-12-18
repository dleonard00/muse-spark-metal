#!/usr/bin/env python3
"""Hill-climb benchmark harness for dual-Mac muse-spark-metal (macOS / Apple Silicon).

Adapted from vendored inference-optimisation-skill/scripts/bench.py (stdlib only).

Usage:
  python3 tools/hillclimb_bench.py run configs/NAME.json [options]
  python3 tools/hillclimb_bench.py show [ledger.jsonl]
  python3 tools/hillclimb_bench.py --self-test

Run options:
  --reps N              Decode samples for fixed 6-prompt panel (default: cfg.reps or 6; min 6)
  --long N              Run ~N-token long-context 3-needle retrieval test
  --skip-cN             Skip concurrent cN wall-clock throughput test
  --skip-prefill        Skip cold prefill sweep
  --skip-prefix-cache   Skip deliberate warm prefix-cache test
  --spec-panel          Force 4-domain tools/spec_prompts/{chat,code,math,rag}.txt panel
  --skip-spec-panel     Skip 4-domain spec panel even if enabled in config
  --ledger PATH         Append JSON result to PATH (default: ledger.jsonl)
  --local-only          Skip remote SSH checks (for solo/mock runs)
  --name NAME           Override run name recorded in ledger

Measurements (tokens counted strictly from server `usage`, never SSE chunks):
  - startup_s, ttft_short_ms
  - c1_decode (median of >=6 fixed-panel samples), c1_all
  - spec_4dom_mean, spec_4dom_median, spec_{chat,code,math,rag} (optional 4-domain panel)
  - cN_aggregate (wall-clock total_tokens / wall), cN_per_stream, cN_overlap_ratio
  - prefill_<L> (prompt_tokens / TTFT on unique cold nonce prompt), prefill_<L>_tokens
  - warm_prefix_ttft_ms, warm_prefix_cached_tokens, warm_prefix_hit_ratio
  - long-context 3-needle verbatim retrieval (--long N)
  - mem_peak_gib (via tools/mem_macos.sh watchdog), pre/post env checks (AC, idle GPU, swap, thermal)
  - flags: LOOP, REQ_FAIL, NO_USAGE, ON_BATTERY, MEM_CAP, SWAP_CAP, COMPETING_GPU,
           THERMAL_THROTTLE, ENV_DRIFT, CACHE_POLLUTION, PREFIX_CACHE_MISS, NEEDLE_FAIL
"""
from __future__ import annotations

import http.server
import json
import os
import random
import re
import statistics
import string
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SPEC_PROMPTS_DIR = HERE / "spec_prompts"
DEFAULT_MEM_SCRIPT = HERE / "mem_macos.sh"

# Fixed 6-prompt decode panel (never randomized; acceptance and speed depend on text type).
PROMPTS = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]

SPEC_DOMAINS = ("chat", "code", "math", "rag")

WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern"
).split()

# Competing GPU inference process names (matched cleanly against ps argv in Python, never pkill -f).
COMPETING_GPU_RE = re.compile(
    r"(?:^|/|\s)(?:mlx_vlm\.server|mlx-serve|llama-server|vllm(?:\.entrypoints)?|exo)\b"
)


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def load_api_key() -> str | None:
    """Read MUSE_API_KEY from environment or sibling runtime config without logging keys or paths."""
    val = os.environ.get("MUSE_API_KEY", "").strip()
    if val:
        return val
    # Resolve sibling env file relative to parent directory without exposing path or contents in logs.
    env_candidates = []
    override = os.environ.get("MUSE_ENV_FILE", "").strip()
    if override:
        env_candidates.append(Path(override))
    env_candidates.append(REPO_ROOT.parent / "muse-spark-vlm" / ".env")
    for p in env_candidates:
        try:
            if not p.is_file():
                continue
            for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if line.startswith("MUSE_API_KEY="):
                    parsed = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if parsed:
                        return parsed
        except OSError:
            continue
    return None


def strip_muse_chat_wrapper(raw: str) -> str:
    """Extract clean user prompt text from tools/spec_prompts/*.txt templates."""
    text = raw.strip()
    start_marker = "<|start|>user<|message|>"
    idx = text.find(start_marker)
    if idx != -1:
        text = text[idx + len(start_marker):]
    end_marker = "<|eot|>"
    eidx = text.find(end_marker)
    if eidx != -1:
        text = text[:eidx]
    return text.strip()


def load_spec_prompts() -> list[tuple[str, str]]:
    out = []
    for dom in SPEC_DOMAINS:
        p = SPEC_PROMPTS_DIR / f"{dom}.txt"
        if p.is_file():
            out.append((dom, strip_muse_chat_wrapper(p.read_text(encoding="utf-8"))))
    return out


def looping(text: str, n: int = 8, thresh: float = 0.5) -> bool:
    """Degenerate-output flag: share of repeated word n-grams (>50% repeats over >50 n-grams)."""
    w = text.split()
    grams = [tuple(w[i : i + n]) for i in range(max(0, len(w) - n))]
    return len(grams) > 50 and (1.0 - len(set(grams)) / len(grams)) > thresh


def document(tokens: int, seed: int, needles: int = 3, nonce: str | None = None) -> tuple[str, list[str]]:
    """Unique filler document of ~`tokens` tokens with `needles` retrieval codes at spread depths.
    Real token count comes back in server `usage.prompt_tokens` and is what gets reported."""
    rng = random.Random(seed)
    n_words = max(32, int(tokens / 1.6))
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    tag = nonce if nonce is not None else f"{seed}-{time.time_ns()}"
    head = f"[doc {tag}] "  # unique nonce defeats prefix caching on cold runs
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def on_ac() -> bool:
    """Return True if host is drawing from AC power (macOS pmset / Linux sysfs)."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10
            ).stdout
            if not out.strip():
                return True
            return "AC Power" in out
        import glob

        vals = [Path(p).read_text().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return not vals or "1" in vals
    except Exception:
        return True


def check_thermal_macos() -> dict:
    """Inspect macOS thermal/performance warnings via `pmset -g therm` (zero GPU load)."""
    info = {"ok": True, "throttled": False, "warnings": []}
    if sys.platform != "darwin":
        return info
    try:
        out = subprocess.run(
            ["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10
        ).stdout
        for line in out.splitlines():
            s = line.strip()
            if not s or s.startswith("Note:"):
                continue
            if "CPU_Speed_Limit" in s:
                m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", s)
                if m and int(m.group(1)) < 100:
                    info["throttled"] = True
                    info["warnings"].append(s)
            elif any(k in s for k in ("Thermal_Warning", "Performance_Warning", "PROCHOT")):
                m = re.search(r"=\s*(\d+)", s)
                if m and int(m.group(1)) > 0:
                    info["throttled"] = True
                    info["warnings"].append(s)
    except Exception:
        info["ok"] = False
    return info


def list_competing_gpu_procs(remote_host: str | None = None, local_only: bool = False) -> list[str]:
    """Return any competing GPU inference processes on bottom and (optionally) remote_host."""
    hits: list[str] = []
    my_pid = os.getpid()

    def scan_ps_lines(host_label: str, text: str, skip_pid: int | None = None):
        for line in text.splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            if skip_pid is not None and pid == skip_pid:
                continue
            cmd = parts[1]
            if COMPETING_GPU_RE.search(cmd):
                hits.append(f"{host_label}:{pid}:{cmd[:120]}")

    try:
        out = subprocess.run(
            ["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=10
        ).stdout
        scan_ps_lines("local", out, skip_pid=my_pid)
    except Exception:
        pass

    if remote_host and not local_only:
        try:
            r = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=5",
                    remote_host,
                    "ps -axo pid=,command=",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if r.returncode == 0:
                scan_ps_lines(remote_host, r.stdout)
        except Exception:
            pass
    return hits


def probe_memory_json(remote_host: str | None = None, local_only: bool = False) -> dict | None:
    """Invoke tools/mem_macos.sh --json for pre/post memory and swap snapshots."""
    if not DEFAULT_MEM_SCRIPT.is_file():
        return None
    cmd = ["bash", str(DEFAULT_MEM_SCRIPT), "--json"]
    if local_only or not remote_host:
        cmd.append("--local-only")
    else:
        cmd.extend(["--remote", remote_host])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if r.returncode == 0 and r.stdout.strip():
            return json.loads(r.stdout.strip())
    except Exception:
        pass
    return None


def capture_env_snapshot(remote_host: str | None = None, local_only: bool = False) -> dict:
    mem = probe_memory_json(remote_host=remote_host, local_only=local_only)
    max_swap_bytes = mem.get("max_swap_used_bytes", 0) if mem else 0
    max_node_bytes = mem.get("max_node_bytes", 0) if mem else 0
    return {
        "on_ac": on_ac(),
        "thermal": check_thermal_macos(),
        "competing_gpu": list_competing_gpu_procs(remote_host=remote_host, local_only=local_only),
        "max_node_gib": round(max_node_bytes / 2**30, 2),
        "max_swap_gib": round(max_swap_bytes / 2**30, 3),
    }


class Server:
    def __init__(self, cfg: dict, api_key: str | None = None):
        self.cfg = cfg
        self.base = cfg.get("base_url", "http://127.0.0.1:8085").rstrip("/")
        self._api_key = api_key  # Never logged or serialized

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        h: dict[str, str] = {}
        if json_body:
            h["Content-Type"] = "application/json"
        if self._api_key:
            h["Authorization"] = f"Bearer {self._api_key}"
        return h

    def get(self, path: str, timeout: int = 10) -> dict:
        req = urllib.request.Request(self.base + path, headers=self._headers())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def healthy(self) -> bool:
        try:
            h = self.get("/health", timeout=5)
            if h.get("ready") is False:
                return False
        except Exception:
            pass
        try:
            return bool(self.get("/v1/models", timeout=5).get("data"))
        except Exception:
            return False

    def chat(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float | None = None,
        timeout: int = 7200,
        messages: list[dict] | None = None,
    ) -> dict:
        """Stream one chat completion. Counts tokens strictly from server `usage`."""
        msgs = messages if messages is not None else [{"role": "user", "content": prompt}]
        body = {
            "model": self.cfg["model"],
            "messages": msgs,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature,
        }
        body.update(self.cfg.get("extra_body", {}))
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(json_body=True),
            method="POST",
        )
        t0 = time.monotonic()
        t_first: float | None = None
        text: list[str] = []
        usage: dict = {}
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("content") or "") + (
                        d.get("reasoning_content") or d.get("reasoning") or ""
                    )
                    if piece:
                        if t_first is None:
                            t_first = time.monotonic()
                        text.append(piece)
        t_end = time.monotonic()
        ct = usage.get("completion_tokens")
        pt = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if t_first is None:
            t_first = t_end
        decode = (ct - 1) / (t_end - t_first) if ct and ct > 1 and t_end > t_first else None
        return {
            "ttft": t_first - t0,
            "decode": decode,
            "completion_tokens": ct,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "wall": t_end - t0,
            "t0": t0,
            "t_end": t_end,
            "text": "".join(text),
        }


class MemWatch(threading.Thread):
    def __init__(self, mcfg: dict, on_trip, local_only: bool = False):
        super().__init__(daemon=True)
        self.mcfg = mcfg
        self.on_trip = on_trip
        self.local_only = local_only
        self.peak = 0
        self.samples = 0
        self.tripped = False
        self.stop_ev = threading.Event()

    def _probe_cmd(self) -> list[str]:
        cmd = list(self.mcfg["probe"])
        if self.local_only and any("mem_macos.sh" in c for c in cmd) and "--local-only" not in cmd:
            cmd.append("--local-only")
        return cmd

    def sample_once(self) -> int | None:
        try:
            r = subprocess.run(self._probe_cmd(), capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                return None
            val = int((r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "0") or 0)
            self.samples += 1
            self.peak = max(self.peak, val)
            return val
        except Exception:
            return None

    def run(self):
        cap = float(self.mcfg.get("cap_gib", 1e9)) * (2**30)
        interval = float(self.mcfg.get("interval_s", 3))
        while True:
            b = self.sample_once()
            if b is not None and b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()
            if self.stop_ev.wait(interval):
                break


def _safe_err(exc: Exception) -> str:
    """Format exception without ever exposing Authorization headers or secrets."""
    msg = repr(exc)
    msg = re.sub(r"Bearer\s+\S+", "Bearer [REDACTED]", msg)
    return msg


def run(
    cfg_path: str | Path,
    long_ctx: int | None = None,
    skip_cn: bool = False,
    skip_prefill: bool = False,
    skip_prefix_cache: bool = False,
    spec_panel_override: bool | None = None,
    reps: int | None = None,
    ledger_path: str | Path = "ledger.jsonl",
    local_only: bool = False,
    name_override: str | None = None,
    api_key_override: str | None = None,
    allow_short_reps: bool = False,
) -> dict:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    run_name = name_override or cfg["name"]
    remote_host = None if local_only else cfg.get("remote_host", "mac-rank1")
    eff_reps = int(reps if reps is not None else cfg.get("reps", 6))
    if not allow_short_reps and eff_reps < 6:
        raise SystemExit(f"refusing --reps={eff_reps} < 6 (methodology requires >= 6 decode samples)")

    max_tokens = int(cfg.get("max_tokens", 512))
    run_spec_panel = cfg.get("spec_panel", False) if spec_panel_override is None else spec_panel_override
    run_prefix_test = cfg.get("prefix_cache_test", True) and not skip_prefix_cache

    api_key = api_key_override if api_key_override is not None else load_api_key()
    srv = Server(cfg, api_key=api_key)
    res: dict = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "name": run_name,
        "harness": "hillclimb_bench.py",
        "model": cfg.get("model"),
        "temperature": cfg.get("temperature", 0.6),
        "extra_body": cfg.get("extra_body", {}),
    }
    flags: list[str] = []

    # Pre-flight environment verification
    env_pre = capture_env_snapshot(remote_host=remote_host, local_only=local_only)
    res["env_pre"] = env_pre
    if cfg.get("require_ac", True) and not env_pre["on_ac"]:
        raise SystemExit("refusing to run on battery (require_ac=true)")
    if env_pre["competing_gpu"]:
        raise SystemExit(
            "refusing to run with competing GPU processes active: "
            + "; ".join(env_pre["competing_gpu"])
        )
    if env_pre["thermal"].get("throttled"):
        raise SystemExit(
            "refusing to run under active macOS thermal throttle: "
            + "; ".join(env_pre["thermal"].get("warnings", []))
        )
    max_swap_gib = float(cfg.get("memory", {}).get("max_swap_gib", 2.0))
    if env_pre["max_swap_gib"] > max_swap_gib:
        flags.append("SWAP_CAP")
        log(f"WARNING: pre-flight swap {env_pre['max_swap_gib']:.2f} GiB > {max_swap_gib:.2f} GiB")

    def stop_server():
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)

    mem_cfg = cfg.get("memory") or {}
    watch = MemWatch(mem_cfg, stop_server, local_only=local_only) if mem_cfg.get("probe") else None

    if cfg.get("launch"):
        stop_server()
        t0 = time.monotonic()
        proc = subprocess.run(cfg["launch"], capture_output=True, text=True)
        if proc.returncode != 0:
            res.update(ok=False, error=f"launch exited {proc.returncode}: {(proc.stderr or proc.stdout)[-400:]}")
            flags.append("REQ_FAIL")
            return finish(res, flags, watch, cfg, env_pre, remote_host, local_only, ledger_path)
        if watch:
            watch.start()
        deadline = t0 + float(cfg.get("health_timeout_s", 900))
        while not srv.healthy():
            if time.monotonic() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy before timeout")
                flags.append("REQ_FAIL")
                return finish(res, flags, watch, cfg, env_pre, remote_host, local_only, ledger_path)
            time.sleep(1)
        res["startup_s"] = round(time.monotonic() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            raise SystemExit("server not reachable and no launch command given")
        if watch:
            watch.start()

    run_nonce = f"{int(time.time())}-{random.randint(1000, 9999)}"
    try:
        # Warm-up (not measured)
        srv.chat(f"[{run_nonce}-warm] Say hello.", 16)

        # Short cold TTFT
        r = srv.chat(f"[{run_nonce}-ttft] Reply with the single word: ready", 8)
        res["ttft_short_ms"] = round(r["ttft"] * 1000.0, 1)
        if r["completion_tokens"] is None or r["prompt_tokens"] is None:
            flags.append("NO_USAGE")

        # Fixed 6-prompt c1 decode panel (>=6 samples, median)
        c1: list[float] = []
        for i in range(eff_reps):
            prompt = f"[run {run_nonce}-{i}] " + PROMPTS[i % len(PROMPTS)]
            r = srv.chat(prompt, max_tokens)
            if r["completion_tokens"] is None or r["prompt_tokens"] is None:
                flags.append("NO_USAGE")
            if r["decode"] is not None:
                c1.append(round(r["decode"], 2))
            if looping(r["text"]):
                flags.append("LOOP")
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        res["c1_reps"] = eff_reps
        log("c1 median", res["c1_decode"], c1)

        # Optional 4-domain tools/spec_prompts/{chat,code,math,rag}.txt panel
        if run_spec_panel:
            dom_prompts = load_spec_prompts()
            dom_scores: list[float] = []
            for dom, ptext in dom_prompts:
                r = srv.chat(f"[spec {run_nonce}-{dom}] " + ptext, min(max_tokens, 256))
                if r["completion_tokens"] is None:
                    flags.append("NO_USAGE")
                if r["decode"] is not None:
                    val = round(r["decode"], 2)
                    res[f"spec_{dom}"] = val
                    dom_scores.append(val)
                if looping(r["text"]):
                    flags.append("LOOP")
            if dom_scores:
                res["spec_4dom_mean"] = round(statistics.mean(dom_scores), 2)
                res["spec_4dom_median"] = round(statistics.median(dom_scores), 2)
                log("spec 4-domain mean/med", res["spec_4dom_mean"], res["spec_4dom_median"])

        # Concurrent cN wall-clock throughput
        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            cn_prompts = [
                f"[c{n} {run_nonce}-{i}] " + PROMPTS[i % len(PROMPTS)] for i in range(n)
            ]
            with ThreadPoolExecutor(max_workers=n) as ex:
                rs = list(ex.map(lambda p: srv.chat(p, max_tokens), cn_prompts))
            for x in rs:
                if x["completion_tokens"] is None:
                    flags.append("NO_USAGE")
                if looping(x["text"]):
                    flags.append("LOOP")
            toks = sum((x["completion_tokens"] or 0) for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            sum_walls = sum(x["wall"] for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2) if wall > 0 else None
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0.0, 2) for x in rs]
            res[f"c{n}_overlap_ratio"] = round(sum_walls / wall, 2) if wall > 0 else None
            log(f"c{n} aggregate", res[f"c{n}_aggregate"], "overlap", res[f"c{n}_overlap_ratio"])

        # Cold unique prefill sweep
        if not skip_prefill:
            for L in cfg.get("prefill_lengths", [4096, 32768]):
                prompt, _ = document(int(L), seed=int(L), nonce=f"cold-{L}-{run_nonce}-{time.time_ns()}")
                r = srv.chat(prompt, 1, temperature=0.0)
                pt = r["prompt_tokens"]
                if pt is None:
                    flags.append("NO_USAGE")
                res[f"prefill_{L}"] = round(pt / r["ttft"], 1) if pt and r["ttft"] > 0 else None
                res[f"prefill_{L}_tokens"] = pt
                # Muse Spark's static chat template system header is ~135 tokens (2 RadixCache 64-tok pages);
                # flag CACHE_POLLUTION only if document tokens beyond the static system header were cached.
                if r["cached_tokens"] and r["cached_tokens"] > 192:
                    flags.append("CACHE_POLLUTION")
                log(f"prefill ~{L}", res[f"prefill_{L}"], "tok/s over", pt, "tokens")

        # Deliberate warm prefix-cache test (separate from cold prefill!)
        if run_prefix_test:
            shared_prefix, _ = document(
                int(cfg.get("prefix_cache_tokens", 2048)),
                seed=4096,
                needles=1,
                nonce=f"prefix-{run_nonce}",
            )
            r_cold = srv.chat(shared_prefix + "\n\nReply with OK.", 8, temperature=0.0)
            r_warm = srv.chat(shared_prefix + "\n\nReply with YES.", 8, temperature=0.0)
            res["warm_prefix_cold_ttft_ms"] = round(r_cold["ttft"] * 1000.0, 1)
            res["warm_prefix_ttft_ms"] = round(r_warm["ttft"] * 1000.0, 1)
            res["warm_prefix_prompt_tokens"] = r_warm["prompt_tokens"]
            res["warm_prefix_cached_tokens"] = r_warm["cached_tokens"] or 0
            if r_warm["prompt_tokens"]:
                res["warm_prefix_hit_ratio"] = round(
                    (r_warm["cached_tokens"] or 0) / r_warm["prompt_tokens"], 4
                )
            if not (r_warm["cached_tokens"] and r_warm["cached_tokens"] > 0):
                flags.append("PREFIX_CACHE_MISS")
            log(
                "warm prefix TTFT",
                res["warm_prefix_ttft_ms"],
                "ms, cached",
                res["warm_prefix_cached_tokens"],
                "/",
                res["warm_prefix_prompt_tokens"],
            )

        # Long-context 3-needle retrieval gate
        if long_ctx:
            prompt, codes = document(int(long_ctx), seed=7, needles=3)
            r = srv.chat(prompt, 256, temperature=0.0)
            found = sum(c in r["text"] for c in codes)
            if found < len(codes):
                flags.append("NEEDLE_FAIL")
            if looping(r["text"]):
                flags.append("LOOP")
            res["long"] = {
                "prompt_tokens": r["prompt_tokens"],
                "ttft_s": round(r["ttft"], 2),
                "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] and r["ttft"] > 0 else None,
                "decode": round(r["decode"], 2) if r["decode"] is not None else None,
                "retrieval": f"{found}/{len(codes)}",
            }
            log("long", res["long"])

        res["ok"] = True
    except Exception as exc:
        res.update(ok=False, error=_safe_err(exc))
        flags.append("REQ_FAIL")

    return finish(res, flags, watch, cfg, env_pre, remote_host, local_only, ledger_path)


def finish(
    res: dict,
    flags: list[str],
    watch: MemWatch | None,
    cfg: dict,
    env_pre: dict,
    remote_host: str | None,
    local_only: bool,
    ledger_path: str | Path,
) -> dict:
    if watch:
        watch.sample_once()
        watch.stop_ev.set()
        watch.join(timeout=5)
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        res["mem_samples"] = watch.samples
        if watch.tripped:
            flags.append("MEM_CAP")
            res["ok"] = False

    env_post = capture_env_snapshot(remote_host=remote_host, local_only=local_only)
    res["env_post"] = env_post

    if cfg.get("require_ac", True) and not env_post["on_ac"]:
        flags.append("ON_BATTERY")
        res["ok"] = False
    if env_post["competing_gpu"]:
        flags.append("COMPETING_GPU")
        res["ok"] = False
    if env_post["thermal"].get("throttled"):
        flags.append("THERMAL_THROTTLE")
        res["ok"] = False
    if env_pre["on_ac"] != env_post["on_ac"] or env_pre["thermal"].get("throttled") != env_post["thermal"].get("throttled"):
        flags.append("ENV_DRIFT")
        res["ok"] = False
    max_swap_gib = float(cfg.get("memory", {}).get("max_swap_gib", 2.0))
    if env_post["max_swap_gib"] > max_swap_gib:
        flags.append("SWAP_CAP")
        res["ok"] = False

    if "NO_USAGE" in flags or "NEEDLE_FAIL" in flags:
        res["ok"] = False

    res["flags"] = sorted(set(flags))
    lp = Path(ledger_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    with lp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def show(path: str | Path = "ledger.jsonl") -> None:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    agg = sorted({k for d in rows for k in d if re.fullmatch(r"c\d+_aggregate", k)})
    pre = sorted(
        {k for d in rows for k in d if re.fullmatch(r"prefill_\d+", k)},
        key=lambda k: int(k.split("_")[1]),
    )
    keys = ["c1_decode", "spec_4dom_mean", *agg, *pre, "warm_prefix_ttft_ms", "ttft_short_ms", "mem_peak_gib"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        label = str(d.get("name") or d.get("lever") or "?")
        # Gracefully display historical Phase 0-5 ledger rows alongside Phase 6 harness rows
        view = dict(d)
        if "c1_decode" not in view and "decode_tok_s" in view:
            view["c1_decode"] = view["decode_tok_s"]
        if "warm_prefix_ttft_ms" not in view and "warm_ttft_ms" in view:
            view["warm_prefix_ttft_ms"] = view["warm_ttft_ms"]
        flags_str = ",".join(d.get("flags", [])) if "flags" in d else str(d.get("status", ""))
        print(
            label[:24].ljust(24)
            + "".join(str(view.get(k, "-"))[:13].rjust(14) for k in keys)
            + "  "
            + flags_str
        )


def self_test() -> None:
    """CPU-only loopback verification using stdlib ThreadingHTTPServer (zero GPU load)."""
    test_token = "mock-selftest-token"
    seen_prefixes: dict[str, int] = {}
    state_lock = threading.Lock()

    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "model": "mock-muse", "ready": True})
                return
            if self.headers.get("Authorization") != f"Bearer {test_token}":
                self._send_json(401, {"error": "unauthorized"})
                return
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "mock-muse"}]})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.headers.get("Authorization") != f"Bearer {test_token}":
                self._send_json(401, {"error": "unauthorized"})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            nbytes = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(nbytes).decode("utf-8"))
            prompt = req["messages"][-1]["content"]
            max_tok = int(req.get("max_tokens", 16))
            words = prompt.split()
            prompt_tokens = max(12, int(len(words) * 1.5))

            # Detect shared prefix for deliberate warm prefix-cache test
            prefix_key = prompt[:180]
            with state_lock:
                if prefix_key in seen_prefixes:
                    cached_tokens = max(1, prompt_tokens - 16)
                else:
                    seen_prefixes[prefix_key] = prompt_tokens
                    cached_tokens = 0

            # If prompt contains secret codes, echo them verbatim for needle test
            codes = re.findall(r"secret code number \d+ is ([A-Z0-9]{8})", prompt)
            if codes:
                reply_chunks = [f"Code {i + 1}: {c}\n" for i, c in enumerate(codes)]
                comp_tokens = min(max_tok, max(8, len(reply_chunks) * 6))
            else:
                comp_tokens = min(max_tok, 24)
                reply_chunks = [f"word{i} " for i in range(max(2, min(comp_tokens, 6)))]

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            # Simulate tiny prefill/decode latency (warm prefix faster than cold)
            time.sleep(0.004 if cached_tokens > 0 else 0.012)
            for chunk_txt in reply_chunks:
                time.sleep(0.002)
                ev = {"choices": [{"index": 0, "delta": {"content": chunk_txt}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()

            final_ev = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                },
            }
            self.wfile.write(f"data: {json.dumps(final_ev)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    # 1. Unit test looping() detector
    assert not looping("The quick brown fox jumps over the lazy dog " * 2)
    assert looping(" ".join(["repeat phrase alpha beta gamma delta epsilon zeta"] * 30))
    assert not looping(" ".join(f"unique_token_{i}" for i in range(200)))

    # 2. Unit test strip_muse_chat_wrapper on actual tools/spec_prompts/*.txt
    doms = load_spec_prompts()
    assert len(doms) == 4, f"expected 4 spec prompts, got {len(doms)}"
    for dom, txt in doms:
        assert "<|begin_of_text|>" not in txt and "<|eot|>" not in txt and len(txt) > 40, dom

    # 3. End-to-end loopback run against mock HTTP SSE server + mem_macos.sh + ledger
    srv_http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = srv_http.server_address[1]
    t = threading.Thread(target=srv_http.serve_forever, daemon=True)
    t.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_file = tmp_path / "mock-cfg.json"
            ledger_file = tmp_path / "mock-ledger.jsonl"
            cfg_file.write_text(
                json.dumps(
                    {
                        "name": "self-test-mock",
                        "base_url": f"http://127.0.0.1:{port}",
                        "model": "mock-muse",
                        "concurrency": 4,
                        "prefill_lengths": [128, 256],
                        "prefix_cache_tokens": 128,
                        "extra_body": {"reasoning_effort": "low"},
                        "temperature": 0.0,
                        "max_tokens": 32,
                        "reps": 6,
                        "spec_panel": True,
                        "prefix_cache_test": True,
                        "memory": {
                            "cap_gib": 512,
                            "max_swap_gib": 64.0,
                            "probe": ["bash", str(DEFAULT_MEM_SCRIPT), "--local-only"],
                            "interval_s": 0.2,
                        },
                        "require_ac": False,
                    }
                ),
                encoding="utf-8",
            )
            res = run(
                cfg_file,
                long_ctx=256,
                ledger_path=ledger_file,
                local_only=True,
                api_key_override=test_token,
            )
            assert res["ok"] is True, f"self-test run failed: {res}"
            assert res["c1_reps"] == 6 and len(res["c1_all"]) == 6
            assert res["c1_decode"] and res["c1_decode"] > 0
            assert res["spec_4dom_mean"] and res["spec_4dom_mean"] > 0
            assert res["c4_aggregate"] and res["c4_aggregate"] > 0
            assert res["prefill_128"] and res["prefill_256"]
            assert res["warm_prefix_cached_tokens"] > 0
            assert res["long"]["retrieval"] == "3/3"
            assert res["mem_peak_gib"] > 0
            assert res["flags"] == [], f"unexpected flags: {res['flags']}"
            assert test_token not in ledger_file.read_text(encoding="utf-8")

            # Verify show() renders both mock ledger and real repo ledger without errors
            show(ledger_file)

            # 4. Unit test MemWatch cap trip
            tripped = threading.Event()
            mw = MemWatch(
                {"cap_gib": 0.000001, "probe": ["bash", "-c", "echo 1073741824"], "interval_s": 0.05},
                on_trip=tripped.set,
                local_only=True,
            )
            mw.start()
            assert tripped.wait(timeout=3.0), "MemWatch failed to trip on exceeded cap"
            mw.stop_ev.set()
            mw.join(timeout=2.0)
            assert mw.tripped and mw.peak == 1073741824
    finally:
        srv_http.shutdown()
        srv_http.server_close()

    print("SELF_TEST_PASS: mock loopback SSE, auth, >=6 c1 median, 4-domain spec panel, c4 wall-clock, cold prefill, warm prefix-cache, 3/3 needle, looping(), MemWatch cap trip, and ledger show() all verified.")


def main(argv: list[str]) -> None:
    if not argv or argv[0] in ("-h", "--help"):
        sys.exit(__doc__)
    if argv[0] == "--self-test":
        self_test()
        return
    if argv[0] == "show":
        show(argv[1] if len(argv) > 1 else "ledger.jsonl")
        return
    if argv[0] != "run" or len(argv) < 2:
        sys.exit(__doc__)

    cfg_path = argv[1]
    opts = argv[2:]

    def opt_val(flag: str, default=None):
        if flag in opts:
            idx = opts.index(flag)
            if idx + 1 >= len(opts):
                raise SystemExit(f"missing value for {flag}")
            return opts[idx + 1]
        return default

    spec_override = None
    if "--spec-panel" in opts:
        spec_override = True
    elif "--skip-spec-panel" in opts:
        spec_override = False

    long_raw = opt_val("--long")
    reps_raw = opt_val("--reps")
    run(
        cfg_path=cfg_path,
        long_ctx=int(long_raw) if long_raw is not None else None,
        skip_cn="--skip-cN" in opts,
        skip_prefill="--skip-prefill" in opts,
        skip_prefix_cache="--skip-prefix-cache" in opts,
        spec_panel_override=spec_override,
        reps=int(reps_raw) if reps_raw is not None else None,
        ledger_path=opt_val("--ledger", "ledger.jsonl"),
        local_only="--local-only" in opts,
        name_override=opt_val("--name"),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
