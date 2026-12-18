#!/usr/bin/env python3
"""Read-only reference extractor against unmodified $HOME/ai/muse-spark-vlm.

Produces:
  1. Exact FP32 reference logits binary (`MSLG` v1 format) over a multi-domain corpus
     spanning past the 2,048 sliding-window attention boundary (`--mode logits`).
  2. Standardized baseline decode & prefill benchmarks (`--mode bench`).

Must be launched via `mlx.launch` using `$HOME/ai/muse-spark-vlm/cluster.json`
and `$HOME/ai/muse-spark-vlm/.venv/bin/python` (ZERO edits to muse-spark-vlm!).
"""
import argparse
import json
import struct
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_vlm.utils import load_model, load_processor

MODEL_DIR = "$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4"
VOCAB_SIZE = 202048


def run_logits(model, processor, group, args):
    rank = group.rank()
    corpus_text = Path(args.corpus).read_text(encoding="utf-8")
    tokens = processor.tokenizer.encode(corpus_text, add_special_tokens=False)
    if args.max_tokens > 0 and len(tokens) > args.max_tokens:
        tokens = tokens[: args.max_tokens]
    n_tok = len(tokens)
    n_eval = min(args.num_eval, n_tok)
    if n_eval == 1:
        eval_pos = [n_tok - 1]
    else:
        eval_pos = [int(i * (n_tok - 1) // (n_eval - 1)) for i in range(n_eval)]
    eval_set = set(eval_pos)

    if rank == 0:
        print(f"[ref] Evaluating {n_eval} positions across {n_tok} tokens (chunk={args.chunk})...", flush=True)

    cache = model.make_cache()
    lm = model.language_model
    collected = {}

    pos = 0
    t0 = time.perf_counter()
    while pos < n_tok:
        end = min(pos + args.chunk, n_tok)
        chunk_eval = [p for p in range(pos, end) if p in eval_set]
        ids = mx.array([tokens[pos:end]], dtype=mx.int32)
        if not chunk_eval:
            out = lm(ids, cache=cache, logits_to_keep=1)
            mx.eval(out.logits)
        else:
            # Evaluate full logits for the chunk and slice the requested positions
            out = lm(ids, cache=cache, logits_to_keep=0)
            sel_idx = mx.array([p - pos for p in chunk_eval], dtype=mx.int32)
            sel = out.logits[0, sel_idx, :].astype(mx.float32)
            mx.eval(sel)
            if rank == 0:
                arr = np.array(sel, dtype=np.float32)
                for j, p in enumerate(chunk_eval):
                    collected[p] = arr[j]
        pos = end
        if rank == 0 and (pos % 1024 == 0 or pos == n_tok):
            print(f"[ref] progress {pos}/{n_tok} ({time.perf_counter() - t0:.1f}s)", flush=True)

    if rank == 0:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as f:
            f.write(struct.pack("<4sIIII", b"MSLG", 1, n_tok, n_eval, VOCAB_SIZE))
            f.write(np.asarray(tokens, dtype=np.uint32).tobytes())
            f.write(np.asarray(eval_pos, dtype=np.uint32).tobytes())
            for p in eval_pos:
                row = collected[p]
                assert row.shape == (VOCAB_SIZE,), f"Unexpected vocab shape {row.shape}"
                f.write(row.astype(np.float32).tobytes())
        print(f"[ref] Wrote {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.perf_counter() - t0:.1f}s", flush=True)


def run_bench(model, processor, group, args):
    rank = group.rank()
    seed_text = (
        "The Apple M5 Ultra unified memory architecture combines two silicon dies over UltraFusion "
        "with dual-rail Thunderbolt 5 RDMA networking for distributed mixture-of-experts inference. "
        "Write a detailed engineering analysis of memory bandwidth saturation, NVFP4 dequantization, "
        "sliding window attention, and speculative decoding acceptance rates across long contexts. "
    )
    raw = processor.tokenizer.encode(seed_text, add_special_tokens=False)
    prompt = [200000] + [raw[i % len(raw)] for i in range(args.prompt_len - 1)]
    lm = model.language_model

    p_tps_list, d_tps_list, ttft_list = [], [], []
    for it in range(args.warmup + args.runs):
        cache = model.make_cache()
        t0 = time.perf_counter()
        pos = 0
        next_tok = None
        while pos < len(prompt):
            end = min(pos + args.chunk, len(prompt))
            ids = mx.array([prompt[pos:end]], dtype=mx.int32)
            out = lm(ids, cache=cache, logits_to_keep=1)
            if end == len(prompt):
                next_tok = mx.argmax(out.logits[0, -1, :], axis=-1)
                mx.eval(next_tok)
            else:
                mx.eval([c.keys for c in cache if c.keys is not None])
            pos = end
        t1 = time.perf_counter()

        cur = int(next_tok.item())
        for _ in range(args.decode_len - 1):
            ids = mx.array([[cur]], dtype=mx.int32)
            out = lm(ids, cache=cache, logits_to_keep=1)
            nt = mx.argmax(out.logits[0, -1, :], axis=-1)
            mx.eval(nt)
            cur = int(nt.item())
        t2 = time.perf_counter()

        p_ms = (t1 - t0) * 1000.0
        d_ms = (t2 - t1) * 1000.0
        p_tps = len(prompt) * 1000.0 / p_ms
        d_tps = (args.decode_len - 1) * 1000.0 / d_ms
        if rank == 0:
            tag = f"warmup {it+1}" if it < args.warmup else f"run    {it - args.warmup + 1}"
            print(f"  [{tag}] prefill={p_tps:.1f} tok/s ({p_ms:.1f} ms) | decode={d_tps:.2f} tok/s ({d_ms:.1f} ms)", flush=True)
        if it >= args.warmup:
            p_tps_list.append(p_tps)
            d_tps_list.append(d_tps)
            ttft_list.append(p_ms)

    if rank == 0:
        res = {
            "engine": "mlx-vlm-baseline",
            "prompt_len": args.prompt_len,
            "decode_len": args.decode_len,
            "runs": args.runs,
            "prefill_tok_s": round(float(np.median(p_tps_list)), 2),
            "decode_tok_s": round(float(np.median(d_tps_list)), 2),
            "ttft_ms": round(float(np.median(ttft_list)), 2),
        }
        print("REF_BENCH_JSON:", json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["logits", "bench", "both"], required=True)
    ap.add_argument("--model", default=MODEL_DIR)
    ap.add_argument("--corpus", default="$HOME/ai/muse-spark-metal/tools/kld_corpus.txt")
    ap.add_argument("--out", default="$HOME/ai/muse-spark-metal/tools/ref_logits_4k.bin")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--num-eval", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--decode-len", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=6)
    args = ap.parse_args()

    group = mx.distributed.init()
    rank = group.rank()
    if rank == 0:
        print(f"[ref] Loading {args.model} across world_size={group.size()}...", flush=True)

    model_path = Path(args.model)
    model = load_model(model_path, lazy=True)
    model.shard(group)
    mx.eval(model.parameters())
    processor = load_processor(model_path)

    if args.mode in ("logits", "both"):
        run_logits(model, processor, group, args)
    if args.mode in ("bench", "both"):
        run_bench(model, processor, group, args)


if __name__ == "__main__":
    main()
