# `muse-spark-metal` — Bare-Metal Metal 4.1 + TB5 RDMA Engine for Muse-Spark-Open-816B-A42B (Exact & NVFP4)

A standalone, zero-Python **Zig + Apple Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** multimodal inference engine and OpenAI-compatible HTTP/SSE server (`/v1/chat/completions` and native `/v1/responses`) for [`meta-models/Muse-Spark-open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B-NVFP4) across **dual 512 GB Apple M5 Ultra Mac Studios**.

Supports both **100% lossless checkpoint-exact precision (`--mode exact --kv bf16`, default)** and **opt-in all-NVFP4 (`--mode nvfp4`) / FP8 (`--mode fp8`)** modes, full 4-modality input (**Text, Image, Audio, Video**), verified **512K needles & 1M KV allocation**, and lossless **DFlash2 speculative decoding**.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

| Benchmark | Baseline (`mlx-vlm 0.8.0` TP=2) | `muse-spark-metal` (`--mode exact`, Phase 17) | `muse-spark-metal` (`--mode nvfp4`) | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Greedy Decode (`T=0.0`, 4K, DFlash2)** | 20.3–21.2 tok/s | **61.86 tok/s** *(peak **62.06**)* | **65.44 tok/s** *(peak **66.14**)* | **2.99× – 3.15×** |
| **Greedy Cold Prefill (`T=0.0`, 4K)** | 693–802 tok/s | **1,129.0 tok/s** *(peak **1,134.6**)* | **933.6 tok/s** *(peak 937.6)* | **1.41× – 1.63×** |
| **Live HTTP 4K Cold Prefill (`T=0.6`)** | 442.2 tok/s *(P5)* | **914.6 tok/s** | — | **2.07×** vs P5 |
| **Live HTTP 32K Cold Prefill (`T=0.6`)** | 400.4 tok/s *(P5)* | **1,035.2 tok/s** *(3/3 needles PASS)* | — | **2.59×** vs P5 |
| **Live HTTP `c1` 4-Domain Spec (`T=0.6`)** | 24.67 tok/s *(P5)* | **34.11 tok/s mean** *(code **46.64**, peak **46.97**)* | — | **1.38×** vs P5 |
| **Live HTTP `c4` Concurrent Aggregate** | 21.01 tok/s *(P5)* | **58.87 tok/s** *(4 streams)* | — | **2.80×** vs P5 |
| **Short TTFT / Warm Prefix TTFT (96.3% hit)** | ~470 ms | **336.9 ms / 421.2 ms** | — | **-28%** |
| **4K FP64 KLD vs Reference (Top-1 / Top-5)** | Reference | **0.004824** (**100.0% / 100.0%**) | 0.03837 (95.3% / **100.0%**) | Bitwise `128/128` greedy spec |
| **Peak Wired RAM / Mac** | ~252 GiB | **275.6 GiB** (`255.8 + 2.5 GiB` weights) | **~219.0 GiB** (`1M` KV capable) | Zero OOM / Zero warnings |
| **Long Context & Modalities** | — | **512K needles PASS, 1M KV PASS, 15/15 E2E** | **1M ctx** | Text, Image, Audio, Video |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Measured M5 Ultra + TB5 Ceilings (`./ms hw-bench`):**
  - Grid-striped DRAM bandwidth: **990.7 GB/s** per Mac (~1,981 GB/s combined)
  - Metal 4.1 NAX compute: **120.8 TFLOPS** BF16, **128.1 TFLOPS** FP8, **123.7 TFLOPS** FP4 per Mac
  - 4-rail TB5 RDMA: **6.5 µs** 4 KB RTT, **11.7 µs** 16 KB AllReduce, **14.35 GB/s** algbw (~28.7 GB/s bidir wire)
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, Xcode Command Line Tools (`xcrun metal -std=metal4.1`), Zig `0.17+`.

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target Model (Official NVFP4 MoE + BF16 Dense)** | [`meta-models/Muse-Spark-open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-open-816B-A42B-NVFP4) | ~255.8 GiB/Mac (TP=2) |
| **Speculative Draft (DFlash2, recommended)** | [`meta-models/Muse-Spark-Open-DFlash2`](https://huggingface.co/meta-models/Muse-Spark-Open-DFlash2) *(or [`RadixArk/Muse-Spark-Open-DFlash2`](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2))* | 2.52 GiB/rank (TP=2 NVFP4) |
| **Alternative Draft (DSpark, optional)** | [`Inferact/Muse-Spark-Open-DSpark`](https://huggingface.co/Inferact/Muse-Spark-Open-DSpark) | Optional (`--spec dspark`) |

```bash
hf download meta-models/Muse-Spark-open-816B-A42B-NVFP4 --local-dir "$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4"
hf download meta-models/Muse-Spark-Open-DFlash2 --local-dir "$HOME/models/Muse-Spark-Open-DFlash2"
```

*(Sync weights across both Mac Studios at 9+ GB/s using `tbcp`.)*

---

## What Changes Were Made & Metrics Optimized

17 phases of roofline-driven optimization (`ledger.jsonl`, `THEORY.md`, `LEARNINGS.md`) delivered **3× decode speedup** and **2.6× 32K prefill speedup**:

1. **UltraFusion GPU First-Touch & Tile Striping + Metal 4.1 NAX Kernels:**
   - Bit-exact `FP4_PAIR_H[256]` + `fp8_e4m3_to_half` NVFP4 dequantization, high-occupancy 2-SG `16×32` BF16 & NVFP4 `lm_head`, `4 KiB smW` NVFP4 NAX, targeted Split-K=2 striped BF16 NAX, exact FP32 NAX router, and bit-exact NAX `flash_decode_nax_splitk`.
2. **8-Thread GCD Fused NEON + `12 MiB` Ping-Pong TB5 RDMA AllReduce:**
   - Cross-layer causal double-buffered `--prefill-v4` + `--prefill-v5` (`BQ=32, BK=64` FlashPrefill v3, `--chunk 8192`) hides 100% of all 122 RDMA AllReduces behind NAX compute, pushing 32K cold prefill over **1,035 tok/s** and 4K greedy prefill to **1,134.6 tok/s**.
   - Isolated `ctrl_qp` onto its own `ibv_context`/`ctrl_pd`, eliminating 100% of macOS `IORdmaUserClient` teardown warnings.
3. **Full-NVFP4 TP=2 DFlash2 + Lossless Entropy-Adaptive Speculative Tree:**
   - NAX Tensor-Core split-K draft attention (`2.40×` `c1`, `3.02×` `c4`, `9.01 ms/cyc`), post-Token-1 deferred draft ingest, pre-sample lossless entropy-adaptive 16-node tree, and `K=7` `c4` adaptive-K batched speculation.
4. **Paged 64-Token Global KV + `RadixCache` + `RadixDraftCache` + SHA-256 Multimodal Cache (`--mm-fast`):**
   - Cuts alternating multi-session warm TTFT by **-61.9%** and warm image TTFT by **4.94×** (`2,326 → 471 ms`).
5. **Opt-In `--mode nvfp4` & `--mode fp8`:**
   - Converts BF16 dense layers on-the-fly at load for up to **66.14 tok/s** decode and **1M token context (`--ctx 1048576`)** in 219 GiB/Mac.

---

## How We Did It & Skills Used

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Hardware ceiling calculation (`THEORY.md`), serialized `Control → Candidate → Control` A/B benchmarking (`ledger.jsonl`, `best-config.json`), exact FP64 KLD gates, and clean-checkout qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): Structural reframing behind cross-layer causal RDMA-overlapped prefill, UltraFusion first-touch memory striping, and NAX tensor-core split-K draft attention.
- **`tbcp`:** Native macOS Thunderbolt 5 RDMA transfer and link diagnostics (`tbcp doctor` / `tbcp bench`) for moving 500+ GB checkpoints at 9+ GB/s.

---

## Self-Contained Recreation Prompt

Want to recreate this engine from scratch on your own dual Mac Studios? Paste this prompt into your coding agent:

```text
Build a zero-Python Zig + Apple Metal 4.1 (NAX) + 4-rail macOS Thunderbolt 5 RDMA (`libibverbs`)
multimodal inference engine for `meta-models/Muse-Spark-open-816B-A42B-NVFP4` (plus lossless
`Muse-Spark-Open-DFlash2` speculative decoding) across two 512 GB Apple M5 Ultra Mac Studios.

Requirements:
1. Default `--mode exact --kv bf16` preserves official checkpoint weights untouched (BF16 dense + NVFP4 MoE),
   achieving <= 0.005 mean 4K FP64 KLD (100% Top-1/Top-5) and 128/128 bitwise-identical greedy speculative verification.
   Also support opt-in `--mode fp8` and `--mode nvfp4` for up to 1M-token context.
2. Implement Metal 4.1 NAX kernels (BF16/FP8/NVFP4 GEMV & GEMM, FlashPrefill v3, NAX split-K FlashDecode,
   flat tile-parallel MoE prefill, NAX split-K DFlash2 draft attention) with UltraFusion GPU first-touch striping.
3. Implement 8-thread GCD NEON ping-pong TB5 RDMA AllReduce overlapped behind cross-layer causal chunked prefill
   (`--chunk 8192`), with isolated control QP `ibv_context` for zero macOS teardown warnings.
4. Implement 64-token paged KV + LRU `RadixCache` + `RadixDraftCache` + SHA-256 multimodal cache (`--mm-fast`)
   and native macOS `CGImageSource`/`AVAssetReader`/`ExtAudioFile` encoders (Text, Image, Audio, Video).
5. Expose `/v1/chat/completions`, native `/v1/responses`, `/v1/models`, and `/health` with `c1..c4` continuous batching.
6. Run roofline-driven `Control -> Candidate -> Control` hill-climbing until 4K greedy decode >= 60 tok/s,
   4K prefill >= 1,100 tok/s, 32K live HTTP prefill >= 1,000 tok/s, c4 >= 58 tok/s, and 512K needles + 15/15 E2E pass.
```

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build, Test & Sync

```bash
./ms build
./ms test
PEER_HOST=mac-rank1 ./ms sync
```

### 2. Start the Dual-Mac Server

```bash
# Lossless checkpoint-exact mode (default, 256K ctx recommended with --max-batch 4)
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4" \
DRAFT_DIR="$HOME/models/Muse-Spark-Open-DFlash2" \
./ms start --mode exact --ctx 262144

# Fast all-NVFP4 mode (1M token context)
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4" \
DRAFT_DIR="$HOME/models/Muse-Spark-Open-DFlash2" \
./ms start --mode nvfp4 --ctx 1048576
```

*(You can also run `./start.sh`, which forwards directly to `./ms`.)*

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PEER_HOST` / `MUSE_PEER_HOST` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `MUSE_PEER_ROOT` | `$HOME/muse-spark-metal` | Remote binary/log directory on Rank 1 |
| `MODEL_DIR` / `MUSE_MODEL_DIR` | `$HOME/models/Muse-Spark-Open-816B-A42B-NVFP4` | Target model directory on Rank 0 |
| `PEER_MODEL_DIR` | *(same as `MODEL_DIR`)* | Target model directory on Rank 1 |
| `DRAFT_DIR` / `MUSE_DFLASH2_DIR` | `$HOME/models/Muse-Spark-Open-DFlash2` | DFlash2 draft directory on Rank 0 |
| `PEER_DRAFT_DIR` | *(same as `DRAFT_DIR`)* | DFlash2 draft directory on Rank 1 |
| `PORT` / `MUSE_METAL_PORT` | `8085` | HTTP API port |
| `RDMA_PORT` / `MUSE_RDMA_PORT` | `52666` | RDMA handshake TCP port |
| `RANK0_IP` / `MUSE_TB_PEER_IP` | `192.168.0.1` | Rank 0 Thunderbolt Bridge IPv4 |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `API_KEY` / `MUSE_API_KEY` | *(unset)* | Optional Bearer API key (or loaded from `.env`) |
| `SKIP_CONFLICT_CHECK` | `0` | Set to `1` when managed by an external orchestrator |

### 3. API Usage Examples

```bash
# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8085/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B-NVFP4",
    "messages": [{"role": "user", "content": "Explain Apple Metal 4 NAX tensor ops in two sentences."}],
    "reasoning_effort": "low",
    "max_tokens": 256,
    "stream": true
  }'

# Native OpenAI Responses API
curl -s http://127.0.0.1:8085/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Spark-Open-816B-A42B-NVFP4",
    "instructions": "Be concise.",
    "input": "Compute 17 * 23.",
    "reasoning": {"effort": "low"}
  }' | jq .

# Stop cleanly
PEER_HOST=mac-rank1 ./ms stop
```

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
