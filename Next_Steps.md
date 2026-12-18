# `Next_Steps.md` — Post-Phase 17 Headroom & Phase 18+ Roadmap (`muse-spark-metal`)

**Current Locked Engine:** Phase 17 Production Engine (`.metallib` SHA-256 `19fca8659f955a0f7291fc4991c4738da1c7ce9143622e988b791c0defdbabd6`, `--mode exact --kv bf16` default)  
**Cluster:** 2× 512 GiB Apple M5 Ultra Mac Studios (`bottom` + `mac-rank1`) over dual-rail Thunderbolt 5 RDMA (`rdma_en13` + `rdma_en4`)

---

## Executive Summary: Where Phase 17 Landed

Phase 17 **smashed `60+ tok/s` in 100% lossless exact mode for the first time (`61.86 / 62.06 tok/s` greedy `4K`, `2.99×` `mlx-vlm`!)** and set **all-time prefill records** across every length (`1,129 / 1,135 tok/s` raw `4K`, **`914.6 tok/s`** HTTP `4K`, **`1,035.2 tok/s`** HTTP `32K`), with **91/91** unit tests PASS, `128/128` bitwise `--spec-verify`, `4K` KLD **`0.004824`** (`100.00%` Top-1/Top-5), and `flags: []`:

| Workload (`--mode exact --kv bf16`) | Phase 16 (`5f425cf`) | **Phase 17 Final** | Delta vs P16 | Phase 18 Target |
|---|---:|---:|---:|---|
| **`c1` Greedy Decode (`4K`, `T=0.0`, `K=7`)** | `59.33` *(pk `59.89`)* | **`61.86 tok/s`** *(pk **`62.06`**, `draft 9.01 ms`)* | **`+4.3%`** (`2.99×` `mlx-vlm`!) | **`63+ tok/s`** |
| **Cold Prefill (`4K` raw `./ms bench`)** | `1,100.98 tok/s` | **`1,129.02 tok/s`** *(pk **`1,134.6`**)* | **`+2.5%`** | **`1,160+ tok/s`** |
| **Cold Prefill (`4K` HTTP `2,923` tok)** | `837.6 tok/s` | **`914.6 tok/s`** | **`+9.2%`** (`2.07×` P5!) | **`930+ tok/s`** |
| **Cold Prefill (`32K` HTTP `21,659` tok)** | `1,014.7 tok/s` | **`1,035.2 tok/s`** *(`3/3` @ **`1,028.3`**)* | **`+2.0%`** (`2.59×` P5!) | **`1,100+ tok/s`** |
| **`c4` Concurrent Aggregate (`T=0.6`, 4 streams)** | `55.46 tok/s` | **`58.87 tok/s`** *(fast stream `23.67`)* | **`+6.1%`** | **`61–64+ tok/s`** |
| **Peak Wired RAM / Mac (`serve`, 4 slots)** | `275.05 GiB` | `275.63 GiB` | `+0.58 GiB` | **`<= 272.0 GiB`** *(below `273 GiB` reclaim cliff!)* |

---

## Ranked Phase 18 Lossless Targets

1. **Eliminate 4-Slot SWA Prefill Ring & `DFlash2` `tap_buf` Bloat + Unlock `--chunk 8192` (`P18-L1`):**
   - Currently `KV = 6.16 GiB` at `chunk=4096` (`7.59 GiB` at `chunk=8192`) because `swa_cap = 2048 + prefill_chunk` is allocated across all 4 batch slots (`4 × 46` SWA layers), even though **only 1 slot prefills at a time** while decode slots only ever need `2048 + 32 = 2080` slots!
   - Also `DFlash2::tap_buf` + `ctx_*` scratch currently size to `prefill_chunk` (`4096` or `8192`), even though `DFlash2` only ever ingests the **last `<= 2,048` tokens** (`DRAFT_SWA_WINDOW = 2048`)!
   - Fixing `tap_buf` cap (`<= 2048`, `-0.35 GiB` @ 4K / `-0.75 GiB` @ 8K) and decoupling SWA decode ring (`2080` slots × 4 = `1.32 GiB` vs `3.91 GiB` @ 4K / `5.34 GiB` @ 8K!) cuts wired RAM by **`~3.0–4.5 GiB/Mac`** (well below macOS's `273 GiB` free-page reclaim cliff -> permanently eliminates `217 s` reclaim stalls and `c1` startup jitter!) AND unlocks **`--chunk 8192`** (**`+5.94%` proven on `16K`: `1,090 → 1,155 tok/s`**, projecting **`1,100+ tok/s` on `32K` HTTP prefill!!**).
2. **`RDMA_SLOT_BYTES = 14 MiB` (`2×7 MiB`) + Overlap `C0 dn_rdma` (`627 ms` vs `C1 GPU 515 ms`, `P18-L2`):**
   - `Seg C0` in `prefill_v4` still has `~110 ms` of exposed `dn_rdma` (`627 ms` vs `515 ms` GPU)! Test `14 MiB` (`2×7 MiB`) slots (or `2 MiB` WQE if supported cleanly on TB5 RDMA) + pipelined `o_proj`/`moe_down` improvements.
3. **`DFlash2` `gemv_nvfp4_mb` (`M=8`, `5L_mlp_cb = 3.59 ms`) & Target `verify (B=8)` Sub-Op Audit (`P18-L3`):**
   - Profile every kernel inside `attn_gpu` (`39–41 ms`) & `moe_gpu` (`54–58 ms`) at `B=8` and attack the top 1–2 kernels via disjoint cold-slab microbenches (`gemv_nvfp4_mb` currently `505 GB/s` vs `985 GB/s` ceiling!).
