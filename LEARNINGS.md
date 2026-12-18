# `LEARNINGS.md` — Engineering Lessons from Building `muse-spark-metal`

Key hardware, systems, numerical, and algorithmic findings discovered while building and hill-climbing a native **Zig + Apple Metal 4.1 + dual-rail Thunderbolt 5 RDMA** engine for `Muse-Spark-Open-816B-A42B-NVFP4` across two 512 GiB Apple M5 Ultra Mac Studios.

---

## 1. Apple M5 Ultra UltraFusion Memory Striping (`990.7 GB/s` vs `342 GB/s`)

- In `./ms hw-bench`, a naïve contiguous 2 GiB GPU copy saturated at **`~342 GB/s`** (roughly a single-die memory controller ceiling), whereas striping threadgroups across the buffer immediately unlocked **`990.7 GB/s` per Mac** (`~1,981 GB/s` cluster-wide).
- **Takeaway:** Every memory-bound decode kernel on Apple Ultra silicon must distribute output rows/blocks across threadgroups cleanly so both dies' memory channels stay balanced.

---

## 2. macOS Unified Memory & IOGPU Residency at `252+ GiB/Mac`

Loading half of an 816B checkpoint (`251.96 GiB` per Mac Studio) pushes macOS unified memory and IOGPU residency management far past normal desktop workloads. Four changes eliminated all swap/compressor thrashing and made startup fast (`17 s`, `~15 GiB/s`) and reproducible:

1. **Fine-grained `16 GiB` Metal slabs (`17` slabs vs `2× 240 GiB`):** Huge monolithic `MTLBuffer`s (`64–240 GiB`) triggered massive macOS memory-compressor stalls (up to 149 s warmup stalls with 64 GiB slabs). Splitting into `16 GiB` `StorageModeShared` slabs kept every allocation cleanly mappable.
2. **Call `[residency requestResidency]` *before* weight reads:** Registering slabs and committing residency *before* streaming weights from disk lets IOGPU pin pages proactively instead of faulting 252 GiB into the GPU page tables during the first command buffer.
3. **4 MiB CPU-bounced `F_NOCACHE` `pread`:** Direct `mmap` or cached reads of 252 GiB of safetensors polluted the macOS unified buffer cache, competing directly against wired GPU residency. Reading through reusable 4 MiB thread-local `F_NOCACHE` buffers and copying into `MTLBuffer`s achieved **`14.8–15.3 GiB/s`** sustained load speed with zero buffer-cache bloat.
4. **`iogpu.dynamic_lwm=1` Clean-Page Reclaim Threshold (~`256 GiB`):** On macOS (`iogpu.wired_limit_mb: 0`, `iogpu.dynamic_lwm: 1`), when total wired GPU memory exceeds `~256 GiB` (e.g., `252 GiB` weights + `5 GiB` DFlash2 or `32.3 GiB` 1M BF16 KV) while `~228 GiB` of clean file-backed pages sit in the OS cache, macOS occasionally triggers a one-time `~215–260 s` clean-page reclaim on the first command buffer; subsequent inferences have `<1%` variance and zero swap. Using `--kv fp8` at 1M context (`16.13 GiB/Mac`) stayed under the reclaim cliff and ran immediately at `13.65 tok/s`.
5. **Graceful `SIGTERM` drain in `./ms stop`:** Killing processes holding `252 GiB` of wired Metal buffers with `SIGKILL` leaves kernel teardown lag; sending `SIGTERM` first and waiting for clean `MTLResidencySet` release keeps back-to-back runs rock-solid.

---

## 3. Metal 4.1 Command Encoding & Synchronization

- **Redundant `useResidencySet` overhead (L1):** Attaching the static weight residency set only once per command queue (`residency_attach_countdown = 1`) instead of re-attaching on every command buffer cut CPU encoding overhead from `0.75 ms` → `0.34 ms`.
- **Spin-waiting `MTLSharedEvent.signaledValue` hurt Metal throughput:** Polling `signaledValue` in a 2 ms busy-loop caused Metal driver lock contention and regressed decode from `12.1 → 9.2 tok/s`. Blocking wait (`waitUntilSignaledValue`) was strictly faster and cleaner.

---

## 4. Dual-Rail Thunderbolt 5 RDMA (`7.35 ms → 4.76 ms` per Token)

- Hardware microbenchmarks showed dual-rail `rdma_en13` + `rdma_en4` zero-copy `MTLBuffer` `ibv_reg_mr` AllReduce takes only **`11.7 µs`** (16 KB) and **`12.3 µs`** (64 KB), totaling `1.49 ms` raw wire time across 62 layers (`8.45 GB/s` algbw / `~16.9 GB/s` bidir at 16 MiB).
- **L2a (`ACCEPTED`):** Upgrading to **`IBV_MTU_4096`**, **`WIRE_CHUNK_BYTES = 1 MiB`**, and **`DUAL_RAIL_THRESHOLD = 32 KiB`** cut end-to-end 62-layer decode RDMA time by **`-35%`** (`7.35 → 4.76 ms/tok`) and stabilized run-to-run variance to `<1%`.
- **L2b (`REJECTED` for `B=1` default):** Splitting expert projections (`--split-expert-projs`) added +124 command-buffer syncs and +124 AllGathers per token, regressing `B=1` decode from `12.10 → 9.78 tok/s`. Kept opt-in only.

---

## 5. Apple M5 Ultra GPU Microarchitecture: Occupancy Beats Unrolling

- **L3a (`gemv_bf16_b1` 2× unroll REJECTED):** Unrolling the inner loop of BF16 `B=1` GEMV by 2× doubled live registers and dropped SIMD-group occupancy on M5 Ultra, collapsing decode from **`12.83 → 7.37 tok/s`**. Keeping register footprints lean (`nvfp4_dot8_bf16` streaming dequant, 256-TG split-K `router_gemv_f32_b1` `3.2×`, vec4 `norm_add_norm` & `post_expert_norm_combine` `2.4×`) gained **`+6.0%`** (`12.10 → 12.83 tok/s`) with **100.0% Top-1 KLD parity**.
- **L4 (`mpp::tensor_ops::matmul2d` NAX Prefill — `BM=32` vs `BM=64`):**
  - On Metal 4.1 NAX, `BM=64` MoE prefill tiles spilled registers to stack memory and underperformed. Tightening to **`BM=32, BN=64, BK=64`** eliminated spills, accelerated MoE prefill **`3.3×`**, and combined with NAX FlashAttention-2 (`BQ=32, BK=32`) + `--chunk 1024` boosted cold prefill **`2.28–2.47×`** (**`486.7 tok/s` @ 1024**, **`527.0 tok/s` @ 2048**).
  - Switching MoE prefill dequant to bit-exact NVFP4→BF16 conversion *improved* 4K FP64 KLD from **`0.007610 → 0.004592`** (`98.44%` Top-1, `100.00%` Top-5).

---

## 6. Lossless Speculative Decoding (`DFlash2` vs `DSpark` vs `PLD`)

### Exact Architectural Parity for `DSpark` (`acc_len 1.61 → 4.10`)
Initial `DSpark` bring-up produced only `1.61` mean accepted tokens (`8.8%` acceptance). Auditing against the official vLLM `MuseSparkDSparkModel` revealed four critical invariants:
1. `DSpark` embeds tokens with **raw `embed_tokens`** (no `embed_norm`), projecting straight into the FP32 stream + `pre_qkv_proj_norm`.
2. Context KV ingestion must apply **each draft layer's `pre_qkv_proj_norm(hidden_norm(fc(ctx)))`** before `k_proj`/`v_proj`.
3. Both **`output_multiplier` (`0.1767767`)** and **`softcap` (`20.0`)** must be applied **after** summing `(base_logits + markov_bias)`.
4. `DSpark`'s `lm_head.weight` is bitwise identical (`max_abs_diff == 0.0`) to the target model's `lm_head.weight`.

Applying those fixes jumped `DSpark` immediately to **`acc_len = 4.10` on math** (matching the published `3.94` GSM8K number) and `26.10 tok/s` mean (`38.23 tok/s` RAG).

### Why `DFlash2` (`K=7`) Won & Why Streaming `moe_verify` Beat NAX at `B=8`
- **`DFlash2` (`K=7`)** beat `DSpark` across all 4 domains (`24.73 / 28.97 / 29.55 / 44.59` → **`31.96 tok/s` mean**, **`2.41×`** over `off`, **`1.54×`** over `mlx-vlm`) and beat `K=5` (`28.96 tok/s`) on all 4 domains (`acc_len = 3.85–7.06`, `draft = 16.4 ms/cyc`).
- **Why NAX `moe_prefill` regressed `B=8` verify (`148.9 → 170.1 ms/cyc`):** With 256 experts and top-8 routing, a batch of `B=8` tokens sends only `1–2` tokens to most active experts, wasting `>93%` of a `BM=32` NAX matrix tile.
- **Deduplicated streaming `moe_verify_{nvfp4,bf16}` (`-10.7 ms/cyc`, `+7.5%`):** Sorting active routes by expert ID and processing **4 routes/pass on `gate+up`** (8 float accumulators — preserving full M5 Ultra occupancy) and **8 routes/pass on `down`** amortized every expert weight load across duplicate hits without any tile waste (`138.2 ms/cyc`).
- **Bitwise greedy verification hygiene (`--spec-verify`):**
  - `B=1` originally called split-K `router_gemv_f32_b1` while `B=8` called scalar `router_gemv_f32`, causing a 1-token routing flip on `chat.txt` (`idx=82`). Generalizing `router_gemv_f32_b1` to `(E, B, 1)` for all `B <= 8` achieved **128/128 bitwise identity** on `chat`, `math`, and `rag`.
  - A single near-tie flip on `code.txt` (`idx=55`) was isolated with `--no-moe-verify` (`128/128`) and an `E=256` GPU unit test verifying **0/24,576 bit diffs** between `moe_verify_*` and `moe_decode_*`, confirming a benign 1-ULP `-ffast-math` accumulation-order tie.

---

## 7. Long Context (`32K–512K` & `1M` KV) and Prefix Caching

- **Why Muse Spark Scales to 1M on Two Mac Studios:** Because 46 of 62 layers use a fixed `2,048`-token sliding window (`0.19 GiB/Mac` total regardless of context length) and only 16 layers use global NoPE attention, full `1,048,576`-token KV cache fits comfortably in **`32.27 GiB/Mac` (`bf16`)**, **`16.13 GiB/Mac` (`fp8`)**, or **`9.08 GiB/Mac` (`q4`)** alongside `252 GiB` weights.
- **512K Needle Retrieval (`MUSE-512K-SIGMA-6291`):** Passed verbatim at `524,288` tokens (`depth=0.5`, `--kv fp8`, `8.24 GiB/Mac` KV, `95.4 tok/s` prefill, `7.17 tok/s` decode, `< 50 MiB` swap).
- **Multi-Turn Prefix Cache Invariant (`L9`):** When resuming a conversation whose previous turn ended by sampling a final token (not yet forwarded through the model), clamping `valid_kv_len = @min(cached_tokens.len, kv_len, spec.ctx_len)` avoids discarding the cached prefix. Result: **`4,095 / 4,096` cached tokens**, **`79.66 ms` warm TTFT** (`~106×` faster than cold 4K prefill).

---

## 8. Phase 6 Hill-Climbing & M5 Ultra Silicon Surprises (`P6-L1`..`P6-L10a`)

Phase 6 systematically applied `sybil-solutions/inference-optimisation-skill` (microbench-first, strictly serialized `Control → Candidate → Control` A/B, `>= 6` medians, `tools/mem_macos.sh` unified-memory watchdog, clean-worktree A/B). Six empirical findings stood out:

1. **Solo Microbench (`996.7 GB/s`) vs 252 GiB Multi-Slab Reality (`P6-L1` `-17.0%` REJECTED):**
   - `gemv_bf16_b1` (`BN=16`, 4 concurrent row streams per SIMD-group + threadgroup `smX` caching) saturated **`996.7 GB/s`** (`100.6%` of D2D ceiling) on a single warm 144 MiB buffer in `./ms hw-bench --solo`.
   - Yet on the live 62-layer 252 GiB model (`17× 16 GiB` slabs, `--spec off`), it **regressed `-17.0%`** (`11.10 → 9.04 tok/s`, post-control `10.70 tok/s`). Four simultaneous row streams per SG + `smX` barriers reduced occupancy and thrashed DRAM/TLB across 17 cold slabs vs the lean 1-row/SG kernel. This validated why live `Control → Candidate → Control` gating is non-negotiable.
2. **Small-NAX `B=4..8` Verify + Zero-Barrier MoE (`P6-L2`) & Lossless FP8 `DFlash2` (`P6-L7a`):**
   - Routing `B=4..8` dense verify projections through small-NAX tiles (`BM=8`) and removing barriers in `moe_verify_nvfp4_v2` cut verify cycle time by **`-14.0 ms/cyc`** (`156.25 → 142.23 ms`) and lifted `hillclimb_bench.py` `spec_4dom_mean` **`+13.5%`** (`23.8 → 27.05 tok/s`).
   - Quantizing `DFlash2` linear weights to FP8 E4M3 at load time (`--draft-mode fp8`) with row-chunked NAX `fc_w` shrunk draft GPU RAM **`4.96 → 2.67 GiB/Mac`** (**`-2.29 GiB/Mac`**) and cut draft cycle time **`16.4 → 12.8–13.4 ms`**, pushing 4-domain greedy `T=0.0` decode from **`31.96 → 34.98 tok/s`** (`chat +43.4%` to `35.47 tok/s`, `1.69×` vs `mlx-vlm`) while staying **100% lossless** (target verify determines every emitted token).
3. **Hardware NAX FP8/FP4 Prefill (`P6-L5`) & `BQ=64, BK=64` FlashPrefill (`P6-L6`):**
   - Direct-store `128×64` NAX BF16 GEMM + 2-barrier MoE prefill lifted exact cold prefill `+1.7–2.1%`, while hardware `metal_fp8_e4m3_format` and block-16 `metal_fp4_e2m1_format` NAX tiles accelerated opt-in `--mode fp8` prefill **`2.31×`** (`214.3 → 495.0 tok/s`) and `--mode nvfp4` prefill **`2.57×`** (`196.5 → 504.5 tok/s`).
   - Upgrading FlashPrefill to `BQ=64, BK=64` vectorized KV loads (`P6-L6`) boosted 32K prefill **`+8.5%`** (`409.4 → 444.4 tok/s`) and **128K needle prefill `+41.3%`** (`239.7 → 338.8 tok/s`).
4. **Why Hardware Dispatch Beat Indirect Compaction (`P6-L3`), Static ArgTables (`P6-L4`), and Adaptive-K (`P6-L7b`):**
   - All three were cleanly **REJECTED** under Rule 2: M5 Ultra retires empty early-exit MoE threadgroups nearly for free (`P6-L3`); CPU argtable encoding is `< 0.3%` of cycle time (`P6-L4`); shrinking `K` saves almost zero bandwidth while capping acceptance (`P6-L7b`).
5. **Why Selective `-fno-fast-math` (`P6-L8`) *Raised* 4K KLD (`0.004411 → 0.005083`):**
   - `mlx-vlm` itself compiles Metal shaders with `-ffast-math`. Disabling `-ffast-math` on `kernels_muse.metal` moved slightly *away* from MLX's rounding order while the residual `0.0044` KLD (`98.44%` Top-1, `100.00%` Top-5) originates in Metal 4.1 NAX `matmul2d` vs MLX `steel` reduction order across 62 layers.
6. **64-Tok Paged LRU `RadixCache` (`P6-L9`) & `c4` Continuous Batching (`P6-L10a`):**
   - Hashing normalized multimodal attachments with SHA-256 alongside text token IDs enabled **`1,408 / 1,456` (`96.7%`)** cached image tokens to be reused directly across endpoints (warmed via `/v1/responses`, hit immediately by `/v1/chat/completions`).
   - Shared paged global KV + `EngineBatchScheduler` (`--max-batch 4`) lifted 4-stream aggregate throughput **`+35.5%`** (`21.01 → 28.45–28.52 tok/s`) with **`3.99 / 4.00`** lockstep stream overlap (`[7.31, 7.36, 7.35, 7.35]` tok/s).
7. **macOS 27.2.1 `IORdmaUserClient` Teardown Log (`IOConnectUnmapMemory failed: kr=0xe00002c2`):**
   - Enforcing strict LIFO `QP → CQ → MR` destruction in `native/rdma_transport.c` verified clean userspace RDMA teardown; running bare `./ms hw-bench` (zero model weights, two TB5 RDMA devices) proved the remaining 2 stderr lines per node are emitted unconditionally inside Apple's macOS 27.2.1 `IORdmaUserClient` driver on `ibv_close_device` (once per rail: `rdma_en13`, `rdma_en4`) with zero leaked memory or processes.

---

## 9. Remaining Headroom (Next-Horizon Levers Beyond Phase 6)

With Phase 6 reaching **`54.3%`** of the `c1` FP8-draft ceiling (`34.98 / 64.4 tok/s`), **`35.4%`** of the `c4` no-spec ceiling (`28.5 / 80.6 tok/s`), and **`34–35%`** of the `MFU=0.5` prefill ceiling across `1K–128K` and all precisions (`exact`, `fp8`, `nvfp4`), four structural levers define the next performance frontier:
1. **Batched Speculative Verification for `c2..c4` (`K=3..4`, `B_total=12..16`):** Currently `EngineBatchScheduler` disables `DFlash2` when `B >= 2`. Running FP8 `DFlash2` across concurrent slots and verifying `B_total=12..16` tokens together amortizes dense + MoE weights and could lift `c4_aggregate` from `28.5` toward **`55–75+ tok/s`**.
2. **Load-Time Weight Repacking for Coalesced NVFP4/BF16 `qmv` (`B=1..8`):** Keeping raw row-major safetensors layout hit the M5 Ultra occupancy cliff in `P6-L1`. Repacking NVFP4 nibbles + E4M3 scales into 32-lane coalesced tiles during the `17 s` load could unlock `70–85%` of `1,981 GB/s` without increasing per-SG registers — compounding directly with `DFlash2` toward **`48–56+ tok/s`** in lossless `--mode exact`.
3. **Chunked `B=2048` + Expert-Grouped MoE Prefill:** At `B=1024`, 256 experts average only `32` tokens/expert (`BM=32`), keeping MoE prefill partially bandwidth-bound. Doubling to `B=2048` (`64` tokens/expert) pushes `moe_prefill` into compute-bound NAX `BM=64` territory (`700–950 tok/s`).
4. **Per-Radix-Block `DFlash2` Draft Context Snapshots:** Storing lightweight 5-layer draft KV references alongside `RadixCache` blocks would let fresh slots branching from `< 2K` cached prefixes avoid capping `prefix_hit` at `draft_tail_start`.

---

## 10. Phases 7–9 Deep Engineering Learnings (`f627ccd` → `e6cf865` → `7ac4a90`)

1. **Root Cause & 100% Elimination of macOS `IOConnectUnmapMemory failed: kr=0xe00002c2`:**
   Apple's `IORdmaUserClient` (`librdma.dylib`) emits two `kr=0xe00002c2` (`kIOReturnBadArgument`) warnings on `ibv_close_device` whenever a second QP is created and destroyed on the **same `ibv_context`** after a first QP was already used and destroyed. Isolating `ctrl_qp` onto its own `ibv_open_device` (`ctrl_ctx` + `ctrl_pd`) in `native/rdma_transport.c` eliminated **100% of exit warnings** across `hw-bench`, `bench`, `kld`, `longctx`, and `serve` on both Macs.
2. **Metal 4 `MTL4CommandQueue` Concurrent-CB Synchronization:**
   In Metal 4, encoding a second `MTL4CommandBuffer` while an earlier CB is still in flight on the same queue can clobber shared `MTL4ArgumentTable` slots unless argument tables are ring-buffered (`at_ring[4]`) and in-flight CBs are strictly bounded (`<= 1`). Enforcing this invariant kept double-buffered RDMA overlap bit-exact with zero intermittent NaNs.
3. **Fused Weight Bit-Exactness (`unpack_bf16x8` + `fma`):**
   Naive FP32 multiplication inside `moe_gate_up_swiglu_bf16_fused` nudged 4K KLD from `0.004411 → 0.004865`. Matching `unpack_bf16x8` + nested `fma` restored bit-identical `0.004411` (`98.44%` Top-1), and Phase 9's `--prefill-v4` achieved **`100.00%` Top-1 (64/64) and `100.00%` Top-5** on 4K FP64 KLD.
4. **SWA-2048 L2 Residency vs. Global Attention DRAM Wall:**
   SWA-2048 KV is only `4.19 MiB/layer` — 100% resident in M5 Ultra L2 cache. Running `flash_decode_shared_kv_v2` (72 float registers/thread, 64 TGs) on SWA layers regressed `verify_ms_cyc` from `145 → 185 ms` due to register spilling and low occupancy. Gating `flash_decode_shared_kv_v2` strictly to **`is_full_attention && eff_kv >= 16384`** preserved short-context speed while slashing global KV DRAM bandwidth 4–6× at 32K–128K+.
5. **Small-Batch MoE Verify vs. Prefill Crossover (`B = 160`):**
   Direct M5 Ultra microbenchmarks (`hw-bench --p8`) showed fused `moe_verify_v3` beats `moe_prefill` `BM=32` by **`2.13×` (`B=16`) to `1.31×` (`B=128`)**, crossing over around `B ≈ 160`. Setting `--moe-prefill-min 161` cut short-prompt TTFT by **`-15.3%`** (`450 → 388 ms`, sub-400 ms end-to-end) and boosted `c4` verify throughput.
6. **8-Thread 16-Wide GCD NEON RDMA Reduction:**
   At `B=4096` (`2×2048` micro-batches), single-threaded scalar BF16 reduction became a measurable CPU bottleneck inside dual-rail TB5 AllReduce. Parallelizing `rdma_allreduce_sum_bf16` via `dispatch_apply_f` across 8 threads with 16-wide NEON intrinsics lifted every `p7-winner` prefill and decode metric (`p4k: 543 → 580`, `p32k: 528 → 558`, `c4: 41.6 → 42.7`).
7. **Convex `c4` Batched Speculative Optimum (`K=4`):**
   Collapsing `4×` sequential `DFlash2` passes into `1×` batched pass (`--batched-draft --batched-draft-k 4`, `MAX_DECODE_B=32`) paired with NAX BF16 `lm_head` (`781 GB/s`, `2.08×–3.90×`) lifted `c4` from `28.52 → 45.73–50.62 tok/s`. Sweeping `K ∈ {3, 4, 5, 7}` proved an exact empirical peak at `K=4` (`K=3` left acceptance on the table at `44.88`; `K=5` bloated the MoE expert union and dropped to `44.65`).
8. **Cross-Layer Causal Double-Buffered Prefill (`--prefill-v4`):**
   Standard intra-layer split-M (`--prefill-v3`) hides attention `o_proj(mb0)` RDMA behind `MoE(mb0)`, but leaves `moe_down(mb1)` (`134 MiB` at `B=4096`) exposed at the end of every layer. Because self-attention is strictly causal, **`mb0` of layer `l+1` has zero dependency on `mb1` of layer `l`**. Scheduling `PostExp(mb0) + Layer(l+1) Attn(mb0) + o_proj(mb0)` concurrently with `moe_down(mb1)` RDMA hid **100% of all 122 RDMA AllReduces** with **zero extra RAM**, propelling cold prefill to **`837.61 tok/s`** (raw 4K), **`738.2 tok/s`** (HTTP 32K), **`648.1 tok/s`** (55.7K needle), and **`516.4 tok/s`** (128K needle).


---

## 11. Phase 10 Silicon & Metal 4 Synchronization Learnings (`cb34eaa`)

1. **`QOS_CLASS_USER_INTERACTIVE` + `PRIO_DARWIN_PROCESS=0` Eliminates Background/SSH E-Core Throttling (`+11.0%` Free Speedup):**
   macOS can demote `nohup` server threads (`EngineBatchScheduler`) and SSH-launched Rank-1 workers onto Efficiency Cores or background QoS. Pinning `Engine.init` and `EngineBatchScheduler.schedulerThreadMain` to `QOS_CLASS_USER_INTERACTIVE` with `setpriority(PRIO_DARWIN_PROCESS, 0, 0)` immediately dropped `code.txt --spec-tree on` verify latency from `154.71 → 139.41 ms/cyc` (`31.38 → 34.84 tok/s`, `+11.0%`) and `B=1` decode from `93.60 → 83.94 ms/tok` with zero code complexity or memory cost.
2. **Apple M5 Ultra Metal 4 `MTLSharedEvent` Polling & `[queue waitForEvent:]` Cliff at 255 GiB:**
   - On small microbenchmarks (`32 MiB`–`1 GiB`, `bench_dram`, and 8-layer `46.75 GiB`), userspace `ev.signaledValue` polling beat blocking Mach `waitUntilSignaledValue:` by `11–15 ms` (and `2.18×` on 1 GiB single-die DRAM!).
   - Yet on the live **62-layer `255.78 GiB` model**, both `--spin-wait` (5 µs paced or tight polling) and `--async-rdma-graph` (`[queue waitForEvent:rdma_ev]` lookahead) suffered severe GPU power/bandwidth drops during sustained `serve` decode (`tail_gpu` doubled `2.66 → 5.45 ms`, `moe_gpu` jumped `74 → 121 ms`, `serve` `c1` regressed `-20%` to `-30%`), even though the exact same binary could burst to `64.91 tok/s` (`109.03 ms/cyc`) for 1–2 seconds immediately following a heavy `prefill_v4` chunk.
   - **Takeaway:** Always gate Metal 4 synchronization changes on **cold-start sustained 62-layer `255 GiB` `serve` benchmarks**, never on `< 50 GiB` microbenches or post-prefill bursts alone. Standard blocking `[event waitUntilSignaledValue:]` + `USER_INTERACTIVE` QoS is strictly superior for sustained 255 GiB serving.
3. **Why `gemv_bf16_v4` (`tg=64`) & `Split-K NAX` (`SK=4`) Lost on Cold Multi-Slab 62L:**
   Just like `P6-L1`, `gemv_bf16_v4` (`2 SGs × 4 rows`) scored `1.35×–4.03×` on warm solo microbench buffers but regressed real 8L `B=1` DRAM decode by `-37%` (`11.24 → 17.18 ms/call`) due to low thread occupancy. Likewise, `Split-K=4` added `248` extra `splitk_reduce_bf16` barriers per step, regressing 62L `B=12` tree verify (`139.41 → 146.06 ms/cyc`).
4. **16-Node 3-Way Early-Branching Lossless Tree (`--spec-tree-16`) + `K=5` Batched `c4` Draft:**
   With `USER_INTERACTIVE` QoS lowering per-cycle latency across both target and draft, expanding the lossless `CandidateSelector` tree from 12→16 nodes (up to 3 children at early high-entropy positions) and raising `c4` batched draft `K=4 → 5` beat both bracketed `p10-ctl` controls across every single metric (`c1 +5.2%`, `c4 +19.0%` to `49.95 tok/s`, `spM +9.0%`, `rag +21.7%` to `31.58 tok/s` clean-build, `ttft -9.2%`, `warm -6.6%`) at `+0.0 GiB` RAM.
5. **Opt-In `--mode nvfp4` Hits `64.26 tok/s` Decode & `872.56 tok/s` 4K Prefill (`95.31%` Top-1, `100%` Top-5):**
   Quantizing BF16 dense projections to NVFP4 at load (`222.80 GiB/Mac`, `-33.0 GiB/Mac`) while keeping official NVFP4 experts untouched pushes 4K cold prefill to **`872.56 tok/s`** and `DFlash2` decode to **`64.26 tok/s`** (`verify = 99.57 ms/cyc`, `3.10×` faster than `mlx-vlm`!), with `--mode exact --kv bf16` remaining the sole 100% lossless default (`100.00%` Top-1, KLD `0.005528`).


## Phases 11–13: Silicon-Verified Learnings (`fa1edac` → `966eff8`)

1. **UltraFusion Dual-Die GPU First-Touch Eliminates Rank Skew (`+14–22%` Across All Workloads):**
   When macOS faults 16 GiB unified-memory slabs via CPU `pread` threads, XNU can bias physical pages onto a single UltraFusion die, causing a `3.15×` bandwidth drop and a `+8.27 ms` Rank-1 `moe_gpu` straggler stall. Running a one-shot grid-striped `gpu_first_touch_pages` Metal kernel right after `arena.commit()` (before `pread`) + adding `stripe_tile_id` to `moe_verify_*` collapsed inter-rank skew from `+8.27 ms` to **`0.05 ms`**, halved `rank=0 moe_rdma` (`16.74 → 7.50 ms`), and lifted `moe_verify_v3` to **`971–1,010 GB/s`** (`99–100%` of M5 Ultra's `985 GB/s` DRAM ceiling) — making complex weight-repacking super-blocks (`P11-L3`) redundant (`+0.3%` only).
2. **Avoid Dynamic Register-Array Loops in Metal 4 GEMV/Attention (`gemv_bf16_mb`, `router_gemv_f32`, `flash_decode_shared_kv_v2`):**
   Dynamic `for (b = 0..b_cnt) acc[b]` loops spill to thread-local stack memory on `applegpu_g17d`. Hoisting `float a0..a7` into explicit scalar registers yielded **`1.81×`** on `gemv_bf16_mb` (`M=8`) and **`9.4×`** on `router_gemv_f32` (`B=16`: `10.61 → 1.13 ms`). Meanwhile, `flash_decode_shared_kv_v2`'s 72-float arrays spilled so badly it was **`3.3–5.5×` slower** (`77.6 ms` at `32K`) than `splitk_v2`.
3. **NAX Tensor-Core `flash_decode_nax_splitk` & Exact FP32 `router_gemm_f32_nax`:**
   Packing `GQA(8) × (<=8 tokens) = 64` queries per KV head into a `32×64×64` NAX `matmul2d` tile (with `SlotGroup` tables for linear, 16-node tree, AND batched `c4` multi-slot decode) achieved **`0.000e0` BF16 max error** and **`3.3–11.0×` speedup at 32K** (`77.6 → 7.05 ms` @ `B=8`; `44.9 → 11.38 ms` @ `B=16`; `66.6 → 18.80 ms` @ `B=24`). Likewise, Metal 4.1 `matmul2d` supports native `float × float → float`, cutting `4K` prefill router time `4.5×` (`276.4 → 61.2 ms`) with `2.86e-5` FP32 accuracy and improving 4K FP64 KLD (`0.005528 → 0.004824`).
4. **Metal 4.1 `metal_fp4_e2m1_format` & `MTLSharedEvent` Spin Limits:**
   Hardware `metal_fp4_e2m1_format` NAX enforces `K % 32 == 0` (incompatible with NVFP4 `group_size=16`) and ran `-145%` slower even at `K=32` due to per-group scale accumulation. Hybrid CPU spin-wait on `MTLSharedEvent.signaledValue` matched `waitUntilSignaledValue` (`31.92` vs `31.53 ms` over 124 tiny CBs), confirming the `~255 µs` empty-CB floor is Metal 4 firmware scheduling rather than kernel wake jitter.
5. **macOS `iogpu.dynamic_lwm` Wired Ceiling at `512K` `bf16` Context:**
   With default `iogpu.wired_limit_mb=0`, allocating `~295 GiB` (`--ctx 524288 --max-batch 4 --kv bf16`) crosses macOS's dynamic wired watermark and triggers slab eviction; `--ctx 262144` (`278.9 GiB` exact / `242.1 GiB` nvfp4) remains 100% wired with zero eviction (`285.1 GiB` wired measured).

---

## 13. Phase 14 Learnings: Pipelined RDMA, TP=2 NVFP4 `DFlash2`, Lossless Pre-Sample Adaptive Trees & SLC Microbench Pitfalls

1. **M5 Ultra `~192 MiB` SLC Cache-Hit Trap in Same-Slab Microbenchmarks:**
   Running `base` then `cand` sequentially on the same `67–84 MB` weight slab lets `cand` hit M5 Ultra's `~192 MiB` System Level Cache — falsely reporting `1,361 GB/s` (`-4.6 ms`) for `gemv_bf16_mb_2r_smx`. On real 255 GiB cold DRAM, threadgroup `smX` barriers actually *regressed* `verify_ms_cyc` by `+2.2 ms` (reverted!). **Rule:** Always alternate disjoint cold slabs (`slabs[(it*2) % N]` vs `slabs[(it*2+1) % N]`) AND verify on full 62L 255 GiB dual-Mac runs.
2. **TP=2 NVFP4 Beats Both TP=2 FP8 AND TP=1 NVFP4 for `DFlash2`:**
   Two M5 Ultras supply `2×` DRAM bandwidth (`~2 TB/s`) and `2×` SIMT FP32 ALU. Paying only `~0.8 ms` for 11 tiny `128 KiB` RDMA syncs to halve 5L + `lm_head` + `attn` + `topk` compute beat TP=1 NVFP4 (`9.51 ms` vs `10.99 ms`; `58.53` vs `55.38 tok/s`) AND beat TP=2 FP8 (`9.51 ms` vs `11.58 ms`), while also saving `1.48 GiB/rank` (`2.96 GiB` cluster-wide) and cutting startup `43.7 → 34.7 s` (`-20.6%`). Quantizing `conv_proj` (`[2048×8192]`) to NVFP4 (`512` TGs saturating all 80 cores vs `32` TGs in FP8) alone saved `-0.84 ms` with zero acceptance loss (`7.47`, `128/128`).
3. **Why Targeted Split-K=2 (`--bf16-sk2`) Won Where Blanket Split-K=4 (`P10-L4a`) Lost:**
   Restricting `Split-K=2` strictly to `M = 9..32` on `qkvg [5120×8192]` & `pre [4096×8192]` (where `tile_N=32` launched only `160` and `128` TGs across 80 GPU cores) doubled wave occupancy to `320` and `256` TGs using only `<= 1.25 MiB` of L2-resident FP32 partials (`0.00e0` max error), lifting 6-rep HTTP A/B across the board (`c1 +4.9%`, `spec_4dom_mean +10.6%`, `c4 +9.8%`).
4. **Pre-Sample Online Stopping Is Required for Mathematically Lossless Adaptive Trees:**
   Pruning a candidate tree node *after* inspecting its sampled token `tok` introduces post-selection bias that breaks exact SpecInfer rejection sampling (immediately caught by a 200k-trial Monte Carlo L1 unit test). Computing `E_acc = sum_v q_dist(v) * q_orig(v)` strictly *before* sampling each node preserves 100.000% exact target distribution (L1 `< 0.005`, 88/88 tests PASS) while cutting wasted MoE expert reads on high-entropy and high-confidence steps.
5. **Ping-Pong `2×4 MiB` Pipelined Dual-Rail TB5 RDMA:**
   Splitting each existing `8 MiB` MR into two `4 MiB` ping-pong slots (`post_slot_async_exchange`) overlapped `memcpy + neon_add_bf16` with wire transfer on `128 MiB` `moe_down` AllReduces, hitting **`14.35 GB/s` algbw (`28.7 GB/s` bidirectional wire, `9.355 ms`)** with zero extra MR registrations.

---

## 14. Phase 15 Learnings: Flat Tile-Parallel MoE Prefill, 5-Barrier `FlashPrefill v3` & Cold-Slab Microbench Discipline

1. **Flat Tile-Parallel 8-SG MoE Prefill + Dynamic `cnt <= 32` Fast Path (`1.21×`, `-197 ms` on Skewed `B0=2048`):**
   In `moe_prefill_*_bm64`, one threadgroup looped serially over all 64-token chunks of a hot expert, creating severe GPU wave-tail stragglers on realistic skewed routing (e.g., 5–10× mean load on popular experts), while small experts (`cnt <= 32`) wasted half of every `64×64×64` NAX tile. Building a flat `uint2(expert, base)` work-tile table (`8 KiB`) on GPU and dispatching each 64-token chunk as an independent TG — while keeping **8 SIMD groups** and dynamically branching to `32×64×64` when `cnt <= 32` — delivered `1.21×` speedup on skewed routing with `0.0e0` error and zero regression on uniform routing (whereas 4-SG lost on uniform Down).
2. **5-Barrier `BQ=32, BK=64` `FlashPrefill v3` & SWA `p_min` Alignment (`1.24–1.43×`, `0.004824` Bit-Exact KLD):**
   Cutting `BQ` from `64 → 32` while keeping `BK=64` shrunk threadgroup SRAM (`32 → 24.1 KiB`), halved live cooperative accumulator registers (`2× cO → 1× cO`), cut barriers per KV tile from `11 → 5` (`-55%`), and added an unmasked interior-tile fast path — delivering `1.24–1.43×` speedup and propelling `32K` HTTP prefill to **`1,018.0 tok/s` (`+24.5%`)**. Crucially, aligning SWA `p_min` to `q_base64 = q_base & ~63u` prevented a 32-token SWA starting-tile shift that had caused a 1-ULP online-softmax tie flip on 1/64 KLD tokens (`98.44%` → **`100.00%` Top-1, bit-identical `0.004824` KLD**).
3. **Disjoint Cold-Slab Microbenching (`>= 840 MiB` Rotating Slabs) Eliminated 4 Dead Ends in Minutes:**
   Testing `gemv_bf16_mb_2r` (`795 vs 852 GB/s`), `gemv_nvfp4_mb_u4` (`350 vs 435 GB/s`), `gemv_nvfp4_mb_2r` (`335 vs 435 GB/s`), and `gemm_nvfp4_nax_8x32` (`0.162 vs 0.130 ms`) across 15–16 disjoint GPU-first-touched slabs immediately rejected all four before any engine integration, while cleanly identifying `gemm_nvfp4_nax_16x32` (`4 KiB smW`, `1.20×` at `M=16`, `0.0e0` err) as a genuine winner.

---

## 15. Phase 16 Learnings: Bit-Exact FP16-Rate NVFP4 Dequant (`FP4_PAIR_H`), `4 KiB smW` NAX Occupancy & `prefill_v4` RDMA Hiding

1. **Mathematical Bit-Exactness of `FP4_PAIR_H[256]` + `fp8_e4m3_to_half` (`0.0e0` Diff Across All 4,096 Pairs):**
   Every `FP4_E2M1` nibble has `<= 2` significant bits (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) and every finite `FP8_E4M3FN` scale has `<= 4` significant bits in `[2^-9, 448]`. Their product has `<= 6` significant bits in `[2^-10, 2688]` — strictly inside IEEE FP16 normal range (`[2^-14, 65504]`, `11` sig bits, zero FTZ!) and BF16 (`8` sig bits). Replacing `16` shift/mask `FP4_LUT` ops with `8` lookups into a `1 KiB` L0-resident `FP4_PAIR_H[256]` table + pure bit-op `fp8_e4m3_to_half` (strictly faster than a second `FP8_E4M3_H[256]` LUT due to zero constant-cache contention) delivered `1.114×` on `gemv_nvfp4_mb`, `1.059–1.137×` on cold-slab `moe_prefill_*_flat`, and `-2.77 ms/cyc` on live 62L `verify_ms_cyc` (`119.34 → 116.57 ms`) with **bit-identical `0.004824` 4K KLD**.
2. **`4 KiB smW[32][64]` High-Occupancy NVFP4 NAX (`2-SG 16×32` & `4-SG 32×32`) Beat `8 KiB smW[64][64]` Across the Board:**
   Halving threadgroup SRAM (`8 KiB → 4 KiB`) and doubling TG wave count across M5 Ultra's 80 cores lifted `lm_head_sharded_nvfp4_nax16` **`1.173×`** (`530 GB/s`), `lm_head_sharded_nvfp4_nax32` **`1.132×`** (`456 GB/s`), and `gemm_nvfp4_nax_32x32` **`1.100×`**, dropping `DFlash2` draft latency to **`9.29 ms/cyc`** and pushing exact-mode 4K decode to **`59.33 tok/s` median / `59.89 tok/s` peak** (`c1` `T=0.6` median **`31.00 tok/s`**, peak **`46.23`**).
3. **Why MoE Prefill ALU Wins Were Masked in Full 62L `prefill_v4` (`1,105 → 1,107 tok/s`):**
   Even though `FP4_PAIR_H` cut cold-slab `moe_prefill` by `-1.32 ms/half`, 62L `prefill_v4` overlaps `GPU[MoE(mb1)]` and `GPU[PostExp + Attn(mb0)]` directly against **`128 MiB` `RDMA[moe_down]` AllReduces** — making `prefill_v4` segment-wall timing the critical profile target for Phase 17.

---

## 16. Phase 17 Learnings: 8-Thread GCD RDMA Under GPU Load, NAX Draft Attention & macOS `273 GiB` Free-Page Cliff

1. **Why 1-Threaded RDMA Ping-Pong Lost `23%` Bandwidth Under Concurrent 80-Core GPU Load (`11.0 → 12.8+ GB/s`):**
   Instrumenting `use_prefill_v4` revealed `Seg C0` was **100% RDMA-bound (`dn_rdma = 733 ms, gpu_w = 0.0 ms`)** because 1 CPU core running `neon_add_bf16_range + memcpy` (`20 MiB` DRAM/chunk) starved behind the 80-core GPU (`800 GB/s`). Parallelizing both into a single fused 8-thread GCD `pipe_cpu_worker` + bumping `RDMA_SLOT_BYTES` `8 → 12 MiB` (`2×6 MiB` ping-pong) cut `C0 dn_rdma` by **`-106 ms` (`733 → 627 ms`)**, lifting raw `4K` prefill to **`1,129–1,135 tok/s`**, HTTP `4K` prefill **`+9.2%` (`837.6 → 914.6 tok/s`)**, and HTTP `32K` prefill to **`1,035.2 tok/s`**.
2. **Never Alias `float smS` and `bfloat smP` in a `union` Across Multiple SIMD Groups:**
   When `sg=2` wrote `bfloat smP[8..11]` (stride 64 B) concurrently with `sg=1` reading `float smS[4..7]` (stride 128 B), a `simdgroup_barrier` did not synchronize across SIMD groups — causing a subtle non-deterministic data race (`acc_len 6.68–7.06`). Separating `smS` (`2 KiB`) and `smP` (`1 KiB`) (`23.2 KiB` TG SRAM total) made NAX split-K `draft_qwen3_attn_d128_nax_splitk` 100% deterministic (`2.40×` `c1`, `3.02×` `c4`), breaking **`61.86 / 62.06 tok/s` lossless exact decode (`2.99×` `mlx-vlm`)** and lifting `c4` **`+6.1%` (`55.46 → 58.87 tok/s`)**.
3. **macOS `273 GiB` Free-Page Threshold & 4-Slot SWA Prefill Ring Bloat (`P18` Target):**
   With `~225–228 GiB` of clean file-backed OS cache sitting on each 512 GiB Mac Studio (`vm_stat`), only `~273 GiB` stays immediately free; allocating `> 275 GiB` (`--chunk 8192` added `+5.3 GiB` because `swa_cap = 2048 + chunk` multiplied across all 4 batch slots + `tap_buf` sized to `chunk` instead of `2048`!) crosses macOS's `iogpu.dynamic_lwm` reclaim cliff (`217 s` startup stall). Fixing `swa_cap` + `tap_buf` in Phase 18 will shrink `serve` below `273 GiB` while unlocking `--chunk 8192`'s `+5.94%` (`1,155 tok/s`) long-prefill speedup cleanly.
