#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct BwParams {
    uint64_t num_vec; // number of ulong2 (16-byte) elements
};

// Pure GPU DRAM read bandwidth benchmark (coalesced 4x float4 per thread per iteration)
kernel void bench_read_bw(
    device const float4* src [[buffer(0)]],
    device float* sink       [[buffer(1)]],
    constant BwParams& p     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]],
    uint grid_size           [[threads_per_grid]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint lane                [[thread_position_in_threadgroup]]
) {
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    float4 a2 = float4(0.0f);
    float4 a3 = float4(0.0f);
    uint64_t n = p.num_vec;
    // Each threadgroup processes a contiguous tile so L2/DRAM bursts are 100% coalesced
    uint64_t tg_total = (n + (uint64_t)(grid_size / 256) - 1) / (uint64_t)(grid_size / 256);
    uint64_t start = (uint64_t)tgid * tg_total + (uint64_t)lane;
    uint64_t end = min(((uint64_t)tgid + 1) * tg_total, n);
    for (uint64_t i = start; i + 768 < end; i += 1024) {
        a0 += src[i];
        a1 += src[i + 256];
        a2 += src[i + 512];
        a3 += src[i + 768];
    }
    float4 s = (a0 + a1) + (a2 + a3);
    float v = simd_sum(s.x + s.y + s.z + s.w);
    if (lane == 0) {
        sink[tgid] = v;
    }
}

// GPU D2D copy bandwidth benchmark (coalesced 16-byte read + write)
kernel void bench_copy_bw(
    device const ulong2* src [[buffer(0)]],
    device ulong2* dst       [[buffer(1)]],
    constant BwParams& p     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]],
    uint grid_size           [[threads_per_grid]]
) {
    uint64_t n = p.num_vec;
    for (uint64_t i = (uint64_t)tid; i < n; i += (uint64_t)grid_size) {
        dst[i] = src[i];
    }
}

// GPU first-touch fill (touches all pages across both M5 Ultra dies in parallel)
kernel void bench_fill_bw(
    device ulong2* dst       [[buffer(0)]],
    constant BwParams& p     [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]],
    uint grid_size           [[threads_per_grid]]
) {
    uint64_t n = p.num_vec;
    ulong2 v = ulong2(0x3F803F803F803F80ull, 0x3F803F803F803F80ull);
    for (uint64_t i = (uint64_t)tid; i < n; i += (uint64_t)grid_size) {
        dst[i] = v;
    }
}

struct MatMulParams {
    int32_t M;
    int32_t N;
    int32_t K;
};

// Metal 4.1 NAX BF16 x BF16 -> FP32 GEMM (C = A * B^T, A:[M,K], B:[N,K], C:[M,N])
kernel void bench_mpp_matmul_bf16(
    device bfloat* A         [[buffer(0)]],
    device bfloat* B         [[buffer(1)]],
    device float* C          [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));

    auto mA = tA.slice(0, (int32_t)(tgid.y * 64));
    auto mB = tB.slice(0, (int32_t)(tgid.x * 64));
    auto mC = tC.slice((int32_t)(tgid.x * 64), (int32_t)(tgid.y * 64));
    op.run(mA, mB, mC);
}

// Metal 4.1 NAX FP16 x FP16 -> FP32 GEMM
kernel void bench_mpp_matmul_fp16(
    device half* A           [[buffer(0)]],
    device half* B           [[buffer(1)]],
    device float* C          [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));

    auto mA = tA.slice(0, (int32_t)(tgid.y * 64));
    auto mB = tB.slice(0, (int32_t)(tgid.x * 64));
    auto mC = tC.slice((int32_t)(tgid.x * 64), (int32_t)(tgid.y * 64));
    op.run(mA, mB, mC);
}

// Metal 4.1 NAX FP16 x FP8(E4M3) -> FP32 GEMM
kernel void bench_mpp_matmul_fp8(
    device half* A           [[buffer(0)]],
    device uchar* B          [[buffer(1)]],
    device float* C          [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));

    auto mA = tA.slice(0, (int32_t)(tgid.y * 64));
    auto mB = tB.slice(0, (int32_t)(tgid.x * 64));
    auto mC = tC.slice((int32_t)(tgid.x * 64), (int32_t)(tgid.y * 64));
    op.run(mA, mB, mC);
}

// Metal 4.1 NAX FP16 x FP4(E2M1) -> FP32 GEMM
kernel void bench_mpp_matmul_fp4(
    device half* A           [[buffer(0)]],
    device uchar* B          [[buffer(1)]],
    device float* C          [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));

    auto mA = tA.slice(0, (int32_t)(tgid.y * 64));
    auto mB = tB.slice(0, (int32_t)(tgid.x * 64));
    auto mC = tC.slice((int32_t)(tgid.x * 64), (int32_t)(tgid.y * 64));
    op.run(mA, mB, mC);
}

// ============================================================================
// Phase 6 Microbench-First Candidate Kernels (Silicon Tile & ALU Sweep)
// ============================================================================

struct BenchGemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags;
};

struct BenchMoeParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t group_size;
    uint32_t _pad;
};

// --- E2M1 Dequant ALU Variants ---

inline float4 fp4x4_alu_bits(uint p16) {
    uint4 n = (uint4(p16) >> uint4(0u, 4u, 8u, 12u)) & 0xFu;
    uint4 s = (n & 8u) << 28u;
    uint4 e = (n >> 1u) & 3u;
    uint4 m = n & 1u;
    uint4 norm_bits = s | ((e + 126u) << 23u) | (m << 22u);
    uint4 sub_bits  = s | (m * 0x3F000000u);
    return as_type<float4>(select(norm_bits, sub_bits, e == 0u));
}

// Exact 2x magnitude integer table packed into 32-bit immediate:
// mag: 0->0, 1->1, 2->2, 3->3, 4->4, 5->6, 6->8, 7->12 (caller multiplies scale by 0.5f)
inline float4 fp4x4_alu_shift_x2(uint p16) {
    uint4 n = (uint4(p16) >> uint4(0u, 4u, 8u, 12u)) & 0xFu;
    uint4 mag2 = (uint4(0xC8643210u) >> ((n & 7u) << 2u)) & 0xFu;
    float4 v = float4(mag2);
    return select(v, -v, (n & 8u) != 0u);
}

inline float nvfp4_dot8_bf16_alu_bits(uint packed32, ulong2 xraw) {
    float4 x0 = float4(as_type<bfloat4>(xraw.x));
    float4 x1 = float4(as_type<bfloat4>(xraw.y));
    return dot(fp4x4_alu_bits(packed32), x0) + dot(fp4x4_alu_bits(packed32 >> 16u), x1);
}

inline float nvfp4_dot8_bf16_alu_shift_x2(uint packed32, ulong2 xraw) {
    float4 x0 = float4(as_type<bfloat4>(xraw.x));
    float4 x1 = float4(as_type<bfloat4>(xraw.y));
    return dot(fp4x4_alu_shift_x2(packed32), x0) + dot(fp4x4_alu_shift_x2(packed32 >> 16u), x1);
}

inline float nvfp4_dot8_bf16_simd_lut(uint packed32, ulong2 xraw, float lut_reg) {
    float4 x0 = float4(as_type<bfloat4>(xraw.x));
    float4 x1 = float4(as_type<bfloat4>(xraw.y));
    float4 w0 = float4(
        simd_shuffle(lut_reg, (ushort)( packed32        & 0xFu)),
        simd_shuffle(lut_reg, (ushort)((packed32 >>  4) & 0xFu)),
        simd_shuffle(lut_reg, (ushort)((packed32 >>  8) & 0xFu)),
        simd_shuffle(lut_reg, (ushort)((packed32 >> 12) & 0xFu))
    );
    float4 w1 = float4(
        simd_shuffle(lut_reg, (ushort)((packed32 >> 16) & 0xFu)),
        simd_shuffle(lut_reg, (ushort)((packed32 >> 20) & 0xFu)),
        simd_shuffle(lut_reg, (ushort)((packed32 >> 24) & 0xFu)),
        simd_shuffle(lut_reg, (ushort)((packed32 >> 28) & 0xFu))
    );
    return dot(w0, x0) + dot(w1, x1);
}

// --- Group 1: BF16 B=1 GEMV Candidates ---

// V1: 4 SGs x 2 rows/SG = 8 rows/TG, TG smX[1024], bfloat4 dot, striped
kernel void bench_gemv_bf16_b1_bn8_smx(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint r0 = tile * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    bool v0 = (r0 < p.N);
    bool v1 = (r1 < p.N);
    device const bfloat* w0 = W + (uint64_t)(v0 ? r0 : 0u) * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)(v1 ? r1 : 0u) * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = lane * 8u; kk < 1024u; kk += 256u) {
            ulong2 xr = *(threadgroup const ulong2*)(smX + kk);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            if (v0) {
                ulong2 wr0 = *(device const ulong2*)(w0 + k0 + kk);
                acc0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            }
            if (v1) {
                ulong2 wr1 = *(device const ulong2*)(w1 + k0 + kk);
                acc1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (v0) Y[r0] = (bfloat)s0;
        if (v1) Y[r1] = (bfloat)s1;
    }
}

// V2: 4 SGs x 4 rows/SG = 16 rows/TG, TG smX[1024], bfloat4 dot, striped
kernel void bench_gemv_bf16_b1_bn16_smx(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 15u) >> 4;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint rb = tile * 16u + sg * 4u;
    device const bfloat* w0 = W + (uint64_t)min(rb + 0u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)min(rb + 1u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)min(rb + 2u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)min(rb + 3u, p.N - 1u) * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = lane * 8u; kk < 1024u; kk += 256u) {
            ulong2 xr = *(threadgroup const ulong2*)(smX + kk);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            ulong2 wr0 = *(device const ulong2*)(w0 + k0 + kk);
            ulong2 wr1 = *(device const ulong2*)(w1 + k0 + kk);
            ulong2 wr2 = *(device const ulong2*)(w2 + k0 + kk);
            ulong2 wr3 = *(device const ulong2*)(w3 + k0 + kk);
            a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
            a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)s0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)s1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)s2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)s3;
    }
}

// V3: 4 SGs x 2 rows/SG = 8 rows/TG, NO smX (zero barriers), bfloat4 dot, striped
kernel void bench_gemv_bf16_b1_bn8_nosmx(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint r0 = tile * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    if (r0 >= p.N) return;
    bool v1 = (r1 < p.N);
    device const bfloat* w0 = W + (uint64_t)r0 * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)(v1 ? r1 : r0) * (uint64_t)p.K;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        acc0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        acc1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[r0] = (bfloat)s0;
        if (v1) Y[r1] = (bfloat)s1;
    }
}

// V4: 4 SGs x 1 row/SG = 4 rows/TG, lean 1-acc, bfloat4 dot, striped, zero barriers
kernel void bench_gemv_bf16_b1_bn4_vec(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint row = tile * 4u + sg;
    if (row >= p.N) return;
    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        ulong2 wr = *(device const ulong2*)(w_row + k);
        acc += dot(float4(as_type<bfloat4>(wr.x)), float4(as_type<bfloat4>(xr.x)))
             + dot(float4(as_type<bfloat4>(wr.y)), float4(as_type<bfloat4>(xr.y)));
    }
    float s = simd_sum(acc);
    if (lane == 0u) Y[row] = (bfloat)s;
}

// V5: 8 SGs (256 thr) x 1 row/SG = 8 rows/TG, TG smX[1024], bfloat4 dot, striped
kernel void bench_gemv_bf16_b1_bn8_tg256_smx(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint row = tile * 8u + sg;
    bool valid = (row < p.N);
    device const bfloat* w_row = W + (uint64_t)(valid ? row : 0u) * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        if (tid < 128u) {
            *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) {
            for (uint kk = lane * 8u; kk < 1024u; kk += 256u) {
                ulong2 xr = *(threadgroup const ulong2*)(smX + kk);
                ulong2 wr = *(device const ulong2*)(w_row + k0 + kk);
                acc += dot(float4(as_type<bfloat4>(wr.x)), float4(as_type<bfloat4>(xr.x)))
                     + dot(float4(as_type<bfloat4>(wr.y)), float4(as_type<bfloat4>(xr.y)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s = simd_sum(acc);
    if (lane == 0u && valid) Y[row] = (bfloat)s;
}

// V6: 8 SGs (256 thr) x 1 row/SG = 8 rows/TG, NO smX, zero barriers, bfloat4 dot, striped
kernel void bench_gemv_bf16_b1_bn8_tg256_nosmx(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint row = tile * 8u + sg;
    if (row >= p.N) return;
    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    float acc = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        ulong2 wr = *(device const ulong2*)(w_row + k);
        acc += dot(float4(as_type<bfloat4>(wr.x)), float4(as_type<bfloat4>(xr.x)))
             + dot(float4(as_type<bfloat4>(wr.y)), float4(as_type<bfloat4>(xr.y)));
    }
    float s = simd_sum(acc);
    if (lane == 0u) Y[row] = (bfloat)s;
}

// V7: 4 SGs x 2 rows/SG, smX[1024], NO striping (control for stripe_tile_id!)
kernel void bench_gemv_bf16_b1_bn8_smx_nostripe(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint r0 = tgid * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    bool v0 = (r0 < p.N);
    bool v1 = (r1 < p.N);
    device const bfloat* w0 = W + (uint64_t)(v0 ? r0 : 0u) * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)(v1 ? r1 : 0u) * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = lane * 8u; kk < 1024u; kk += 256u) {
            ulong2 xr = *(threadgroup const ulong2*)(smX + kk);
            float4 x0 = float4(as_type<bfloat4>(xr.x));
            float4 x1 = float4(as_type<bfloat4>(xr.y));
            if (v0) {
                ulong2 wr0 = *(device const ulong2*)(w0 + k0 + kk);
                acc0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
            }
            if (v1) {
                ulong2 wr1 = *(device const ulong2*)(w1 + k0 + kk);
                acc1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s0 = simd_sum(acc0);
    float s1 = simd_sum(acc1);
    if (lane == 0u) {
        if (v0) Y[r0] = (bfloat)s0;
        if (v1) Y[r1] = (bfloat)s1;
    }
}

// V8: Split-K=2 per row (2 SGs collaborate on 1 row, 4 SGs = 2 rows/TG, 2x TGs, striped!)
kernel void bench_gemv_bf16_b1_splitk2(
    device const bfloat* X     [[buffer(0)]],
    device const bfloat* W     [[buffer(1)]],
    device bfloat* Y           [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 1u) >> 1;
    uint tile = stripe_tile_id(tgid, num_tiles);
    uint local_row = sg >> 1;
    uint k_part    = sg & 1u;
    uint row = tile * 2u + local_row;
    if (row >= p.N) return;
    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    float acc = 0.0f;
    for (uint k = (k_part * 32u + lane) * 8u; k < p.K; k += 512u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        ulong2 wr = *(device const ulong2*)(w_row + k);
        acc += dot(float4(as_type<bfloat4>(wr.x)), float4(as_type<bfloat4>(xr.x)))
             + dot(float4(as_type<bfloat4>(wr.y)), float4(as_type<bfloat4>(xr.y)));
    }
    float s = simd_sum(acc);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && k_part == 0u) {
        Y[row] = (bfloat)(sm[local_row * 2u] + sm[local_row * 2u + 1u]);
    }
}

// --- Group 2: NVFP4 B=1 GEMV & E2M1 Dequant ALU Sweep ---

kernel void bench_nvfp4_e2m1_lut(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    device const uchar* wr = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* sr = scales + (uint64_t)row * (uint64_t)(p.K >> 4);
    float acc = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 w4 = *(device const uint4*)(wr + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(sr[g0]);
        float sc1 = fp8_e4m3_to_float(sr[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16(w4.x, xr0) + nvfp4_dot8_bf16(w4.y, xr1), sc0, acc);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        acc = fma(nvfp4_dot8_bf16(w4.z, xr2) + nvfp4_dot8_bf16(w4.w, xr3), sc1, acc);
    }
    float s = simd_sum(acc) * scale2[0];
    if (lane == 0u) Y[row] = (bfloat)s;
}

kernel void bench_nvfp4_e2m1_alu_bits(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    device const uchar* wr = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* sr = scales + (uint64_t)row * (uint64_t)(p.K >> 4);
    float acc = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 w4 = *(device const uint4*)(wr + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(sr[g0]);
        float sc1 = fp8_e4m3_to_float(sr[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16_alu_bits(w4.x, xr0) + nvfp4_dot8_bf16_alu_bits(w4.y, xr1), sc0, acc);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        acc = fma(nvfp4_dot8_bf16_alu_bits(w4.z, xr2) + nvfp4_dot8_bf16_alu_bits(w4.w, xr3), sc1, acc);
    }
    float s = simd_sum(acc) * scale2[0];
    if (lane == 0u) Y[row] = (bfloat)s;
}

kernel void bench_nvfp4_e2m1_alu_shift(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    device const uchar* wr = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* sr = scales + (uint64_t)row * (uint64_t)(p.K >> 4);
    float acc = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 w4 = *(device const uint4*)(wr + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(sr[g0]);
        float sc1 = fp8_e4m3_to_float(sr[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16_alu_shift_x2(w4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(w4.y, xr1), sc0, acc);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        acc = fma(nvfp4_dot8_bf16_alu_shift_x2(w4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(w4.w, xr3), sc1, acc);
    }
    float s = simd_sum(acc) * (0.5f * scale2[0]);
    if (lane == 0u) Y[row] = (bfloat)s;
}

kernel void bench_nvfp4_e2m1_simd_lut(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    float lut_reg = FP4_LUT[lane & 15u];
    device const uchar* wr = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* sr = scales + (uint64_t)row * (uint64_t)(p.K >> 4);
    float acc = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 w4 = *(device const uint4*)(wr + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(sr[g0]);
        float sc1 = fp8_e4m3_to_float(sr[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        acc = fma(nvfp4_dot8_bf16_simd_lut(w4.x, xr0, lut_reg) + nvfp4_dot8_bf16_simd_lut(w4.y, xr1, lut_reg), sc0, acc);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        acc = fma(nvfp4_dot8_bf16_simd_lut(w4.z, xr2, lut_reg) + nvfp4_dot8_bf16_simd_lut(w4.w, xr3, lut_reg), sc1, acc);
    }
    float s = simd_sum(acc) * scale2[0];
    if (lane == 0u) Y[row] = (bfloat)s;
}

kernel void bench_nvfp4_b1_bn8_smx(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    bool v0 = (r0 < p.N);
    bool v1 = (r1 < p.N);
    uint64_t kb = p.K >> 1;
    uint64_t kg = p.K >> 4;
    device const uchar* w0 = W + (uint64_t)(v0 ? r0 : 0u) * kb;
    device const uchar* s0 = scales + (uint64_t)(v0 ? r0 : 0u) * kg;
    device const uchar* w1 = W + (uint64_t)(v1 ? r1 : 0u) * kb;
    device const uchar* s1 = scales + (uint64_t)(v1 ? r1 : 0u) * kg;

    threadgroup bfloat smX[1024];
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kk = lane * 32u;
        uint k = k0 + kk;
        uint g0 = k >> 4;
        ulong2 xr0 = *(threadgroup const ulong2*)(smX + kk);
        ulong2 xr1 = *(threadgroup const ulong2*)(smX + kk + 8u);
        ulong2 xr2 = *(threadgroup const ulong2*)(smX + kk + 16u);
        ulong2 xr3 = *(threadgroup const ulong2*)(smX + kk + 24u);
        if (v0) {
            uint4 w4 = *(device const uint4*)(w0 + (k >> 1));
            acc0 = fma(nvfp4_dot8_bf16_alu_shift_x2(w4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(w4.y, xr1), fp8_e4m3_to_float(s0[g0]), acc0);
            acc0 = fma(nvfp4_dot8_bf16_alu_shift_x2(w4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(w4.w, xr3), fp8_e4m3_to_float(s0[g0 + 1u]), acc0);
        }
        if (v1) {
            uint4 w4 = *(device const uint4*)(w1 + (k >> 1));
            acc1 = fma(nvfp4_dot8_bf16_alu_shift_x2(w4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(w4.y, xr1), fp8_e4m3_to_float(s1[g0]), acc1);
            acc1 = fma(nvfp4_dot8_bf16_alu_shift_x2(w4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(w4.w, xr3), fp8_e4m3_to_float(s1[g0 + 1u]), acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float hs2 = 0.5f * scale2[0];
    float o0 = simd_sum(acc0) * hs2;
    float o1 = simd_sum(acc1) * hs2;
    if (lane == 0u) {
        if (v0) Y[r0] = (bfloat)o0;
        if (v1) Y[r1] = (bfloat)o1;
    }
}

// --- Group 3: MoE NVFP4 Decode Candidates (BN=8 smX vs BN=4 ALU) ---

kernel void bench_moe_gu_nvfp4_bn8_smx(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]],
    device const uchar* gate_scales  [[buffer(3)]],
    device const float* gate_scale2  [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]],
    device const uchar* up_scales    [[buffer(6)]],
    device const float* up_scale2    [[buffer(7)]],
    device bfloat* mid               [[buffer(8)]],
    constant BenchMoeParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint tok = route / p.top_k;
    uint e = inds[route];

    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    bool v0 = (r0 < p.N);
    bool v1 = (r1 < p.N);

    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t w_off0 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)(v0 ? r0 : 0u)) * kb;
    uint64_t s_off0 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)(v0 ? r0 : 0u)) * kg;
    uint64_t w_off1 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)(v1 ? r1 : 0u)) * kb;
    uint64_t s_off1 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)(v1 ? r1 : 0u)) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    threadgroup bfloat smX[1024];
    float g0_acc = 0.0f, u0_acc = 0.0f;
    float g1_acc = 0.0f, u1_acc = 0.0f;

    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(x_tok + k0 + tid * 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kk = lane * 32u;
        uint k = k0 + kk;
        uint g = k >> 4;
        ulong2 xr0 = *(threadgroup const ulong2*)(smX + kk);
        ulong2 xr1 = *(threadgroup const ulong2*)(smX + kk + 8u);
        ulong2 xr2 = *(threadgroup const ulong2*)(smX + kk + 16u);
        ulong2 xr3 = *(threadgroup const ulong2*)(smX + kk + 24u);
        if (v0) {
            uint4 gw4 = *(device const uint4*)(gate_w + w_off0 + (k >> 1));
            uint4 uw4 = *(device const uint4*)(up_w + w_off0 + (k >> 1));
            g0_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(gw4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(gw4.y, xr1), fp8_e4m3_to_float(gate_scales[s_off0 + g]), g0_acc);
            g0_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(gw4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(gw4.w, xr3), fp8_e4m3_to_float(gate_scales[s_off0 + g + 1u]), g0_acc);
            u0_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(uw4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(uw4.y, xr1), fp8_e4m3_to_float(up_scales[s_off0 + g]), u0_acc);
            u0_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(uw4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(uw4.w, xr3), fp8_e4m3_to_float(up_scales[s_off0 + g + 1u]), u0_acc);
        }
        if (v1) {
            uint4 gw4 = *(device const uint4*)(gate_w + w_off1 + (k >> 1));
            uint4 uw4 = *(device const uint4*)(up_w + w_off1 + (k >> 1));
            g1_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(gw4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(gw4.y, xr1), fp8_e4m3_to_float(gate_scales[s_off1 + g]), g1_acc);
            g1_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(gw4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(gw4.w, xr3), fp8_e4m3_to_float(gate_scales[s_off1 + g + 1u]), g1_acc);
            u1_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(uw4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(uw4.y, xr1), fp8_e4m3_to_float(up_scales[s_off1 + g]), u1_acc);
            u1_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(uw4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(uw4.w, xr3), fp8_e4m3_to_float(up_scales[s_off1 + g + 1u]), u1_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float gs2 = 0.5f * gate_scale2[e];
    float us2 = 0.5f * up_scale2[e];
    float g0v = simd_sum(g0_acc) * gs2, u0v = simd_sum(u0_acc) * us2;
    float g1v = simd_sum(g1_acc) * gs2, u1v = simd_sum(u1_acc) * us2;
    if (lane == 0u) {
        if (v0) mid[(uint64_t)route * (uint64_t)p.N + r0] = (bfloat)(silu_f32((float)(bfloat)g0v) * (float)(bfloat)u0v);
        if (v1) mid[(uint64_t)route * (uint64_t)p.N + r1] = (bfloat)(silu_f32((float)(bfloat)g1v) * (float)(bfloat)u1v);
    }
}

kernel void bench_moe_gu_nvfp4_bn4_alu(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]],
    device const uchar* gate_scales  [[buffer(3)]],
    device const float* gate_scale2  [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]],
    device const uchar* up_scales    [[buffer(6)]],
    device const float* up_scale2    [[buffer(7)]],
    device bfloat* mid               [[buffer(8)]],
    constant BenchMoeParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint tok = route / p.top_k;
    uint e = inds[route];

    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t w_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * kb;
    uint64_t s_off = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row) * kg;
    device const uchar* gw = gate_w + w_off;
    device const uchar* gs = gate_scales + s_off;
    device const uchar* uw = up_w + w_off;
    device const uchar* us = up_scales + s_off;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;

    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g0 = k >> 4;
        uint4 gw4 = *(device const uint4*)(gw + (k >> 1));
        uint4 uw4 = *(device const uint4*)(uw + (k >> 1));
        float gsc0 = fp8_e4m3_to_float(gs[g0]);
        float gsc1 = fp8_e4m3_to_float(gs[g0 + 1u]);
        float usc0 = fp8_e4m3_to_float(us[g0]);
        float usc1 = fp8_e4m3_to_float(us[g0 + 1u]);
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        g_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(gw4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(gw4.y, xr1), gsc0, g_acc);
        u_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(uw4.x, xr0) + nvfp4_dot8_bf16_alu_shift_x2(uw4.y, xr1), usc0, u_acc);
        ulong2 xr2 = *(device const ulong2*)(x_tok + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(x_tok + k + 24u);
        g_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(gw4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(gw4.w, xr3), gsc1, g_acc);
        u_acc = fma(nvfp4_dot8_bf16_alu_shift_x2(uw4.z, xr2) + nvfp4_dot8_bf16_alu_shift_x2(uw4.w, xr3), usc1, u_acc);
    }
    float gv = simd_sum(g_acc) * (0.5f * gate_scale2[e]);
    float uv = simd_sum(u_acc) * (0.5f * up_scale2[e]);
    if (lane == 0u) {
        mid[(uint64_t)route * (uint64_t)p.N + row] = (bfloat)(silu_f32((float)(bfloat)gv) * (float)(bfloat)uv);
    }
}

// --- Group 4: NAX Prefill Tile & Quantization Sweep ---

template <int BM, int BN, int NSG>
inline void bench_nax_bf16_direct_impl(
    device bfloat* A, device bfloat* B, device bfloat* C,
    constant MatMulParams& p, uint2 tgid
) {
    int32_t m0 = (int32_t)(tgid.y * (uint)BM);
    int32_t n0 = (int32_t)(tgid.x * (uint)BN);
    if (m0 >= p.M || n0 >= p.N) return;
    constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

kernel void bench_nax_bf16_64x64_sg4(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    bench_nax_bf16_direct_impl<64, 64, 4>(A, B, C, p, tgid);
}
kernel void bench_nax_bf16_128x64_sg4(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    bench_nax_bf16_direct_impl<128, 64, 4>(A, B, C, p, tgid);
}
kernel void bench_nax_bf16_64x128_sg4(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    bench_nax_bf16_direct_impl<64, 128, 4>(A, B, C, p, tgid);
}
kernel void bench_nax_bf16_64x128_sg8(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    bench_nax_bf16_direct_impl<64, 128, 8>(A, B, C, p, tgid);
}
kernel void bench_nax_bf16_128x64_sg8(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    bench_nax_bf16_direct_impl<128, 64, 8>(A, B, C, p, tgid);
}
kernel void bench_nax_bf16_128x128_sg8(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    bench_nax_bf16_direct_impl<128, 128, 8>(A, B, C, p, tgid);
}

// Native hardware NAX FP8 dense GEMM: A_bf16[M,K] -> TG half[64][64] x W_fp8[N,K]^T * row_scale[N] -> C_bf16[M,N]
kernel void bench_nax_fp8_64x64_sg4(
    device const bfloat* A   [[buffer(0)]],
    device uchar* B          [[buffer(1)]],
    device const float* sc   [[buffer(2)]],
    device bfloat* C         [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup half smA[64][64];
    auto tA = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));

    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB.slice(0, n0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r0 = tid >> 1;        // 0..63
    uint c0 = (tid & 1u) << 5; // 0 or 32
    for (int32_t k = 0; k < p.K; k += 64) {
        int32_t gr = m0 + (int32_t)r0;
        if (gr < p.M && k + (int32_t)c0 + 32 <= p.K) {
            device const bfloat* src = A + (uint64_t)gr * (uint64_t)p.K + (uint64_t)(k + (int32_t)c0);
            for (uint j = 0u; j < 32u; j += 8u) {
                ulong2 br = *(device const ulong2*)(src + j);
                half4 h0 = half4(float4(as_type<bfloat4>(br.x)));
                half4 h1 = half4(float4(as_type<bfloat4>(br.y)));
                *(threadgroup half4*)(&smA[r0][c0 + j])      = h0;
                *(threadgroup half4*)(&smA[r0][c0 + j + 4u]) = h1;
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) {
                int32_t gc = k + (int32_t)(c0 + j);
                smA[r0][c0 + j] = (gr < p.M && gc < p.K) ? (half)(float)A[(uint64_t)gr * (uint64_t)p.K + (uint64_t)gc] : (half)0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mB = tB.slice(k, n0);
        op.run(tA, mB, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * sc[col]);
            }
        }
    }
}

// NVFP4 dense NAX GEMM (block-16 TG dequant -> BF16 NAX matmul2d, 8 KiB TG mem, bit-exact scaling!)
kernel void bench_nax_nvfp4_64x64_sg4(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant MatMulParams& p  [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    int32_t m0 = (int32_t)(tgid.y * 64u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[64][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint w_r = tid >> 1;
    uint w_h = tid & 1u;
    uint w_col = w_h << 5;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1);
    uint64_t kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb;
    uint64_t rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 32u) <= (uint)p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            float s0 = 0.5f * fp8_e4m3_to_float(sc[sp]);
            float s1 = 0.5f * fp8_e4m3_to_float(sc[sp + 1u]);
            *(threadgroup ulong2*)(&smW[w_r][w_col])       = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.x) * s0)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.x >> 16u) * s0)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u])  = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.y) * s0)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.y >> 16u) * s0)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 16u]) = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.z) * s1)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.z >> 16u) * s1)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 24u]) = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.w) * s1)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.w >> 16u) * s1)));
        } else {
            *(threadgroup ulong2*)(&smW[w_r][w_col])       = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u])  = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 16u]) = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 24u]) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float s2 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}




// --- Round-2 Microbench Candidates (Silicon Validation for L1/L2/L5/L6) ---

// NVFP4 B=1: BN=8 no-smX (4sg x 2r, FP4_LUT) vs BN=16 smX (4sg x 4r, FP4_LUT)
kernel void bench_nvfp4_b1_bn8_nosmx_lut(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    if (r0 >= p.N) return;
    bool v1 = (r1 < p.N);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* w0 = W + (uint64_t)r0 * kb;
    device const uchar* s0 = scales + (uint64_t)r0 * kg;
    device const uchar* w1 = W + (uint64_t)(v1 ? r1 : r0) * kb;
    device const uchar* s1 = scales + (uint64_t)(v1 ? r1 : r0) * kg;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g0 = k >> 4;
        ulong2 xr0 = *(device const ulong2*)(X + k);
        ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
        ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
        uint4 w0_4 = *(device const uint4*)(w0 + (k >> 1));
        uint4 w1_4 = *(device const uint4*)(w1 + (k >> 1));
        a0 = fma(nvfp4_dot8_bf16(w0_4.x, xr0) + nvfp4_dot8_bf16(w0_4.y, xr1), fp8_e4m3_to_float(s0[g0]), a0);
        a0 = fma(nvfp4_dot8_bf16(w0_4.z, xr2) + nvfp4_dot8_bf16(w0_4.w, xr3), fp8_e4m3_to_float(s0[g0 + 1u]), a0);
        a1 = fma(nvfp4_dot8_bf16(w1_4.x, xr0) + nvfp4_dot8_bf16(w1_4.y, xr1), fp8_e4m3_to_float(s1[g0]), a1);
        a1 = fma(nvfp4_dot8_bf16(w1_4.z, xr2) + nvfp4_dot8_bf16(w1_4.w, xr3), fp8_e4m3_to_float(s1[g0 + 1u]), a1);
    }
    float s2 = scale2[0];
    float o0 = simd_sum(a0) * s2, o1 = simd_sum(a1) * s2;
    if (lane == 0u) {
        Y[r0] = (bfloat)o0;
        if (v1) Y[r1] = (bfloat)o1;
    }
}

kernel void bench_nvfp4_b1_bn16_smx_lut(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 15u) >> 4;
    uint rb = stripe_tile_id(tgid, num_tiles) * 16u + sg * 4u;
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r0 = min(rb + 0u, p.N - 1u), r1 = min(rb + 1u, p.N - 1u);
    uint r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const uchar* w0 = W + (uint64_t)r0 * kb; device const uchar* s0 = scales + (uint64_t)r0 * kg;
    device const uchar* w1 = W + (uint64_t)r1 * kb; device const uchar* s1 = scales + (uint64_t)r1 * kg;
    device const uchar* w2 = W + (uint64_t)r2 * kb; device const uchar* s2p = scales + (uint64_t)r2 * kg;
    device const uchar* w3 = W + (uint64_t)r3 * kb; device const uchar* s3 = scales + (uint64_t)r3 * kg;

    threadgroup bfloat smX[1024];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k0 = 0u; k0 < p.K; k0 += 1024u) {
        *(threadgroup ulong2*)(smX + tid * 8u) = *(device const ulong2*)(X + k0 + tid * 8u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint kk = lane * 32u;
        uint k = k0 + kk;
        uint g0 = k >> 4;
        ulong2 xr0 = *(threadgroup const ulong2*)(smX + kk);
        ulong2 xr1 = *(threadgroup const ulong2*)(smX + kk + 8u);
        ulong2 xr2 = *(threadgroup const ulong2*)(smX + kk + 16u);
        ulong2 xr3 = *(threadgroup const ulong2*)(smX + kk + 24u);
        uint4 q0 = *(device const uint4*)(w0 + (k >> 1));
        uint4 q1 = *(device const uint4*)(w1 + (k >> 1));
        uint4 q2 = *(device const uint4*)(w2 + (k >> 1));
        uint4 q3 = *(device const uint4*)(w3 + (k >> 1));
        a0 = fma(nvfp4_dot8_bf16(q0.x, xr0) + nvfp4_dot8_bf16(q0.y, xr1), fp8_e4m3_to_float(s0[g0]), a0);
        a0 = fma(nvfp4_dot8_bf16(q0.z, xr2) + nvfp4_dot8_bf16(q0.w, xr3), fp8_e4m3_to_float(s0[g0 + 1u]), a0);
        a1 = fma(nvfp4_dot8_bf16(q1.x, xr0) + nvfp4_dot8_bf16(q1.y, xr1), fp8_e4m3_to_float(s1[g0]), a1);
        a1 = fma(nvfp4_dot8_bf16(q1.z, xr2) + nvfp4_dot8_bf16(q1.w, xr3), fp8_e4m3_to_float(s1[g0 + 1u]), a1);
        a2 = fma(nvfp4_dot8_bf16(q2.x, xr0) + nvfp4_dot8_bf16(q2.y, xr1), fp8_e4m3_to_float(s2p[g0]), a2);
        a2 = fma(nvfp4_dot8_bf16(q2.z, xr2) + nvfp4_dot8_bf16(q2.w, xr3), fp8_e4m3_to_float(s2p[g0 + 1u]), a2);
        a3 = fma(nvfp4_dot8_bf16(q3.x, xr0) + nvfp4_dot8_bf16(q3.y, xr1), fp8_e4m3_to_float(s3[g0]), a3);
        a3 = fma(nvfp4_dot8_bf16(q3.z, xr2) + nvfp4_dot8_bf16(q3.w, xr3), fp8_e4m3_to_float(s3[g0 + 1u]), a3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float s2v = scale2[0];
    float o0 = simd_sum(a0) * s2v, o1 = simd_sum(a1) * s2v, o2 = simd_sum(a2) * s2v, o3 = simd_sum(a3) * s2v;
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)o0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)o1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)o2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)o3;
    }
}

// MoE NVFP4 B=1: BN=8 no-smX (4sg x 2r, FP4_LUT)
kernel void bench_moe_gu_nvfp4_bn8_nosmx_lut(
    device const bfloat* X           [[buffer(0)]],
    device const uint32_t* inds      [[buffer(1)]],
    device const uchar* gate_w       [[buffer(2)]],
    device const uchar* gate_scales  [[buffer(3)]],
    device const float* gate_scale2  [[buffer(4)]],
    device const uchar* up_w         [[buffer(5)]],
    device const uchar* up_scales    [[buffer(6)]],
    device const float* up_scale2    [[buffer(7)]],
    device bfloat* mid               [[buffer(8)]],
    constant BenchMoeParams& p       [[buffer(9)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint tok = route / p.top_k;
    uint e = inds[route];
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint r1 = r0 + 1u;
    if (r0 >= p.N) return;
    bool v1 = (r1 < p.N);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t w0 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)r0) * kb;
    uint64_t s0 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)r0) * kg;
    uint64_t w1 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)(v1 ? r1 : r0)) * kb;
    uint64_t s1 = ((uint64_t)e * (uint64_t)p.N + (uint64_t)(v1 ? r1 : r0)) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * (uint64_t)p.K;
    float g0a = 0.0f, u0a = 0.0f, g1a = 0.0f, u1a = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g = k >> 4;
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        ulong2 xr2 = *(device const ulong2*)(x_tok + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(x_tok + k + 24u);
        uint4 gw0 = *(device const uint4*)(gate_w + w0 + (k >> 1));
        uint4 uw0 = *(device const uint4*)(up_w + w0 + (k >> 1));
        uint4 gw1 = *(device const uint4*)(gate_w + w1 + (k >> 1));
        uint4 uw1 = *(device const uint4*)(up_w + w1 + (k >> 1));
        g0a = fma(nvfp4_dot8_bf16(gw0.x, xr0) + nvfp4_dot8_bf16(gw0.y, xr1), fp8_e4m3_to_float(gate_scales[s0 + g]), g0a);
        g0a = fma(nvfp4_dot8_bf16(gw0.z, xr2) + nvfp4_dot8_bf16(gw0.w, xr3), fp8_e4m3_to_float(gate_scales[s0 + g + 1u]), g0a);
        u0a = fma(nvfp4_dot8_bf16(uw0.x, xr0) + nvfp4_dot8_bf16(uw0.y, xr1), fp8_e4m3_to_float(up_scales[s0 + g]), u0a);
        u0a = fma(nvfp4_dot8_bf16(uw0.z, xr2) + nvfp4_dot8_bf16(uw0.w, xr3), fp8_e4m3_to_float(up_scales[s0 + g + 1u]), u0a);
        g1a = fma(nvfp4_dot8_bf16(gw1.x, xr0) + nvfp4_dot8_bf16(gw1.y, xr1), fp8_e4m3_to_float(gate_scales[s1 + g]), g1a);
        g1a = fma(nvfp4_dot8_bf16(gw1.z, xr2) + nvfp4_dot8_bf16(gw1.w, xr3), fp8_e4m3_to_float(gate_scales[s1 + g + 1u]), g1a);
        u1a = fma(nvfp4_dot8_bf16(uw1.x, xr0) + nvfp4_dot8_bf16(uw1.y, xr1), fp8_e4m3_to_float(up_scales[s1 + g]), u1a);
        u1a = fma(nvfp4_dot8_bf16(uw1.z, xr2) + nvfp4_dot8_bf16(uw1.w, xr3), fp8_e4m3_to_float(up_scales[s1 + g + 1u]), u1a);
    }
    float gs2 = gate_scale2[e], us2 = up_scale2[e];
    float g0v = simd_sum(g0a) * gs2, u0v = simd_sum(u0a) * us2;
    float g1v = simd_sum(g1a) * gs2, u1v = simd_sum(u1a) * us2;
    if (lane == 0u) {
        mid[(uint64_t)route * (uint64_t)p.N + r0] = (bfloat)(silu_f32((float)(bfloat)g0v) * (float)(bfloat)u0v);
        if (v1) mid[(uint64_t)route * (uint64_t)p.N + r1] = (bfloat)(silu_f32((float)(bfloat)g1v) * (float)(bfloat)u1v);
    }
}

// NAX FP8 128x64 sg4 reading device half* A directly (no TG staging, zero barriers!)
kernel void bench_nax_fp8_128x64_sg4_directA(
    device half* A           [[buffer(0)]],
    device uchar* B          [[buffer(1)]],
    device const float* sc   [[buffer(2)]],
    device bfloat* C         [[buffer(3)]],
    constant MatMulParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]]
) {
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * sc[col]);
            }
        }
    }
}

// NAX NVFP4 128x64 sg4 (smW[64][64] = 8 KiB, 2x M tile reuse per dequant!)
kernel void bench_nax_nvfp4_128x64_sg4(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant MatMulParams& p  [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[64][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint w_r = tid >> 1;
    uint w_col = (tid & 1u) << 5;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1), kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb, rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 32u) <= (uint)p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            float s0 = 0.5f * fp8_e4m3_to_float(sc[sp]);
            float s1 = 0.5f * fp8_e4m3_to_float(sc[sp + 1u]);
            *(threadgroup ulong2*)(&smW[w_r][w_col])       = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.x) * s0)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.x >> 16u) * s0)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u])  = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.y) * s0)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.y >> 16u) * s0)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 16u]) = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.z) * s1)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.z >> 16u) * s1)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 24u]) = ulong2(as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.w) * s1)), as_type<ulong>(bfloat4(fp4x4_alu_shift_x2(w4.w >> 16u) * s1)));
        } else {
            *(threadgroup ulong2*)(&smW[w_r][w_col])       = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u])  = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 16u]) = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 24u]) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float s2 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}




// NAX NVFP4 128x64 sg4 with FP4_LUT dequant (compare vs alu_shift_x2!)
kernel void bench_nax_nvfp4_128x64_sg4_lut(
    device bfloat* A          [[buffer(0)]],
    device const uchar* W     [[buffer(1)]],
    device const uchar* sc    [[buffer(2)]],
    device const float* sc2   [[buffer(3)]],
    device bfloat* C          [[buffer(4)]],
    constant MatMulParams& p  [[buffer(5)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    int32_t m0 = (int32_t)(tgid.y * 128u);
    int32_t n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smW[64][64];
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    auto cT = op.get_destination_cooperative_tensor<decltype(tA.slice(0, m0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint w_r = tid >> 1;
    uint w_col = (tid & 1u) << 5;
    uint row_g = (uint)n0 + w_r;
    bool valid_r = (row_g < (uint)p.N);
    uint64_t kb = (uint64_t)(p.K >> 1), kg = (uint64_t)(p.K >> 4);
    uint64_t rw = (uint64_t)row_g * kb, rs = (uint64_t)row_g * kg;

    for (int32_t k = 0; k < p.K; k += 64) {
        uint k_col = (uint)k + w_col;
        if (valid_r && (k_col + 32u) <= (uint)p.K) {
            uint4 w4 = *(device const uint4*)(W + rw + (uint64_t)(k_col >> 1));
            uint64_t sp = rs + (uint64_t)(k_col >> 4);
            float s0 = fp8_e4m3_to_float(sc[sp]);
            float s1 = fp8_e4m3_to_float(sc[sp + 1u]);
            uint a = w4.x, b = w4.y, c = w4.z, d = w4.w;
            *(threadgroup ulong2*)(&smW[w_r][w_col])       = ulong2(as_type<ulong>(bfloat4(float4(FP4_LUT[a&15u], FP4_LUT[(a>>4)&15u], FP4_LUT[(a>>8)&15u], FP4_LUT[(a>>12)&15u])*s0)), as_type<ulong>(bfloat4(float4(FP4_LUT[(a>>16)&15u], FP4_LUT[(a>>20)&15u], FP4_LUT[(a>>24)&15u], FP4_LUT[(a>>28)&15u])*s0)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u])  = ulong2(as_type<ulong>(bfloat4(float4(FP4_LUT[b&15u], FP4_LUT[(b>>4)&15u], FP4_LUT[(b>>8)&15u], FP4_LUT[(b>>12)&15u])*s0)), as_type<ulong>(bfloat4(float4(FP4_LUT[(b>>16)&15u], FP4_LUT[(b>>20)&15u], FP4_LUT[(b>>24)&15u], FP4_LUT[(b>>28)&15u])*s0)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 16u]) = ulong2(as_type<ulong>(bfloat4(float4(FP4_LUT[c&15u], FP4_LUT[(c>>4)&15u], FP4_LUT[(c>>8)&15u], FP4_LUT[(c>>12)&15u])*s1)), as_type<ulong>(bfloat4(float4(FP4_LUT[(c>>16)&15u], FP4_LUT[(c>>20)&15u], FP4_LUT[(c>>24)&15u], FP4_LUT[(c>>28)&15u])*s1)));
            *(threadgroup ulong2*)(&smW[w_r][w_col + 24u]) = ulong2(as_type<ulong>(bfloat4(float4(FP4_LUT[d&15u], FP4_LUT[(d>>4)&15u], FP4_LUT[(d>>8)&15u], FP4_LUT[(d>>12)&15u])*s1)), as_type<ulong>(bfloat4(float4(FP4_LUT[(d>>16)&15u], FP4_LUT[(d>>20)&15u], FP4_LUT[(d>>24)&15u], FP4_LUT[(d>>28)&15u])*s1)));
        } else {
            *(threadgroup ulong2*)(&smW[w_r][w_col])       = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 8u])  = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 16u]) = ulong2(0ull);
            *(threadgroup ulong2*)(&smW[w_r][w_col + 24u]) = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice(k, m0);
        op.run(mA, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float s2 = sc2[0];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0];
            int32_t row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * s2);
            }
        }
    }
}






// --- Round-3 Microbench Candidates: B=8 GEMV, MoE Prefill 2-barrier, FlashPrefill BQ=32/64 BK=64 ---

kernel void bench_gemv_bf16_mb_vec(
    device const bfloat* X      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device bfloat* Y            [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr = *(device const ulong2*)(w_row + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        for (uint b = 0u; b < b_cnt; ++b) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k);
            acc[b] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
        }
    }
    for (uint b = 0u; b < b_cnt; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)s;
    }
}

kernel void bench_gemv_fp8_mb_vec(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const float* scales  [[buffer(2)]],
    device bfloat* Y            [[buffer(3)]],
    constant BenchGemvParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    device const uchar* w_row = W + (uint64_t)row * (uint64_t)p.K;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint4 wp = *(device const uint4*)(w_row + k);
        float4 w0 = float4(fp8_e4m3_to_float((uchar)(wp.x)), fp8_e4m3_to_float((uchar)(wp.x>>8)), fp8_e4m3_to_float((uchar)(wp.x>>16)), fp8_e4m3_to_float((uchar)(wp.x>>24)));
        float4 w1 = float4(fp8_e4m3_to_float((uchar)(wp.y)), fp8_e4m3_to_float((uchar)(wp.y>>8)), fp8_e4m3_to_float((uchar)(wp.y>>16)), fp8_e4m3_to_float((uchar)(wp.y>>24)));
        float4 w2 = float4(fp8_e4m3_to_float((uchar)(wp.z)), fp8_e4m3_to_float((uchar)(wp.z>>8)), fp8_e4m3_to_float((uchar)(wp.z>>16)), fp8_e4m3_to_float((uchar)(wp.z>>24)));
        float4 w3 = float4(fp8_e4m3_to_float((uchar)(wp.w)), fp8_e4m3_to_float((uchar)(wp.w>>8)), fp8_e4m3_to_float((uchar)(wp.w>>16)), fp8_e4m3_to_float((uchar)(wp.w>>24)));
        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            ulong2 xr0 = *(device const ulong2*)(xp);
            ulong2 xr1 = *(device const ulong2*)(xp + 8u);
            acc[b] += dot(w0, float4(as_type<bfloat4>(xr0.x))) + dot(w1, float4(as_type<bfloat4>(xr0.y)))
                    + dot(w2, float4(as_type<bfloat4>(xr1.x))) + dot(w3, float4(as_type<bfloat4>(xr1.y)));
        }
    }
    float rs = scales[row];
    for (uint b = 0u; b < b_cnt; ++b) {
        float s = simd_sum(acc[b]) * rs;
        if (lane == 0u) Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)s;
    }
}

kernel void bench_gemv_nvfp4_mb_vec(
    device const bfloat* X      [[buffer(0)]],
    device const uchar* W       [[buffer(1)]],
    device const uchar* scales  [[buffer(2)]],
    device const float* scale2  [[buffer(3)]],
    device bfloat* Y            [[buffer(4)]],
    constant BenchGemvParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint b0 = tgid.y * 8u;
    if (b0 >= p.M) return;
    uint b_cnt = min(8u, p.M - b0);
    float acc[8] = {0,0,0,0,0,0,0,0};
    device const uchar* wr = W + (uint64_t)row * (uint64_t)(p.K >> 1);
    device const uchar* sr = scales + (uint64_t)row * (uint64_t)(p.K >> 4);
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint4 w4 = *(device const uint4*)(wr + (k >> 1));
        uint g0 = k >> 4;
        float sc0 = fp8_e4m3_to_float(sr[g0]);
        float sc1 = fp8_e4m3_to_float(sr[g0 + 1u]);
        for (uint b = 0u; b < b_cnt; ++b) {
            device const bfloat* xp = X + (uint64_t)(b0 + b) * (uint64_t)p.K + k;
            ulong2 xr0 = *(device const ulong2*)(xp);
            ulong2 xr1 = *(device const ulong2*)(xp + 8u);
            acc[b] = fma(nvfp4_dot8_bf16(w4.x, xr0) + nvfp4_dot8_bf16(w4.y, xr1), sc0, acc[b]);
            ulong2 xr2 = *(device const ulong2*)(xp + 16u);
            ulong2 xr3 = *(device const ulong2*)(xp + 24u);
            acc[b] = fma(nvfp4_dot8_bf16(w4.z, xr2) + nvfp4_dot8_bf16(w4.w, xr3), sc1, acc[b]);
        }
    }
    float s2 = scale2[0];
    for (uint b = 0u; b < b_cnt; ++b) {
        float s = simd_sum(acc[b]) * s2;
        if (lane == 0u) Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)s;
    }
}

struct BenchMoePrefillP {
    uint32_t B;
    uint32_t N;
    uint32_t K;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t group_size;
};

inline void bench_deq_nvfp4_16(uint2 w2, uchar sc_byte, threadgroup bfloat* dst) {
    float sc = fp8_e4m3_to_float(sc_byte);
    uint lo = w2.x, hi = w2.y;
    bfloat4 b0 = bfloat4(float4(FP4_LUT[lo&15u], FP4_LUT[(lo>>4)&15u], FP4_LUT[(lo>>8)&15u], FP4_LUT[(lo>>12)&15u]) * sc);
    bfloat4 b1 = bfloat4(float4(FP4_LUT[(lo>>16)&15u], FP4_LUT[(lo>>20)&15u], FP4_LUT[(lo>>24)&15u], FP4_LUT[(lo>>28)&15u]) * sc);
    bfloat4 b2 = bfloat4(float4(FP4_LUT[hi&15u], FP4_LUT[(hi>>4)&15u], FP4_LUT[(hi>>8)&15u], FP4_LUT[(hi>>12)&15u]) * sc);
    bfloat4 b3 = bfloat4(float4(FP4_LUT[(hi>>16)&15u], FP4_LUT[(hi>>20)&15u], FP4_LUT[(hi>>24)&15u], FP4_LUT[(hi>>28)&15u]) * sc);
    *(threadgroup ulong2*)(dst)      = ulong2(as_type<ulong>(b0), as_type<ulong>(b1));
    *(threadgroup ulong2*)(dst + 8u) = ulong2(as_type<ulong>(b2), as_type<ulong>(b3));
}

kernel void bench_moe_prefill_gu_2bar(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_w          [[buffer(3)]],
    device const uchar* gate_scales     [[buffer(4)]],
    device const float* gate_scale2     [[buffer(5)]],
    device const uchar* up_w            [[buffer(6)]],
    device const uchar* up_scales       [[buffer(7)]],
    device const float* up_scale2       [[buffer(8)]],
    device bfloat* mid                  [[buffer(9)]],
    constant BenchMoePrefillP& p        [[buffer(10)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    threadgroup bfloat smA[32][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[32];
    threadgroup uint sm_toks[32];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 32>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint w_r = tid >> 1, w_col = (tid & 1u) << 5;
    uint row_g = n0 + w_r;
    bool valid_w = (row_g < p.N);
    uint64_t rw = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row_g) * kb;
    uint64_t rs = ((uint64_t)e * (uint64_t)p.N + (uint64_t)row_g) * kg;
    float gs2 = gate_scale2[e], us2 = up_scale2[e];
    uint a_r = tid >> 2, a_c = (tid & 3u) << 3;

    for (uint base = start; base < end; base += 32u) {
        uint cnt = min(32u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (a_r < cnt) ? sm_toks[a_r] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            uint64_t x_off = (uint64_t)tok_r * (uint64_t)p.K + k;
            if (a_r < cnt) {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = *(device const ulong2*)(X + x_off + a_c);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = *(device const ulong2*)(X + x_off + a_c + 32u);
            } else {
                *(threadgroup ulong2*)&smA[a_r][a_c]       = ulong2(0ull);
                *(threadgroup ulong2*)&smA[a_r][a_c + 32u] = ulong2(0ull);
            }
            uint k_col = k + w_col;
            if (valid_w) {
                uint64_t wp = rw + (uint64_t)(k_col >> 1), sp = rs + (uint64_t)(k_col >> 4);
                uint4 gw4 = *(device const uint4*)(gate_w + wp);
                uint4 uw4 = *(device const uint4*)(up_w + wp);
                bench_deq_nvfp4_16(gw4.xy, gate_scales[sp],      &smG[w_r][w_col]);
                bench_deq_nvfp4_16(gw4.zw, gate_scales[sp + 1u], &smG[w_r][w_col + 16u]);
                bench_deq_nvfp4_16(uw4.xy, up_scales[sp],        &smU[w_r][w_col]);
                bench_deq_nvfp4_16(uw4.zw, up_scales[sp + 1u],   &smU[w_r][w_col + 16u]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * gs2);
                    float u_bf = (float)(bfloat)(cU[i] * us2);
                    mid[(uint64_t)sm_rts[r] * (uint64_t)p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct BenchFlashPrefillP {
    uint32_t B, HQ, HK, D, pos_offset, window_size, kv_capacity, is_sliding, kv_mode, gate_row_stride, gate_col_offset;
    float attn_scale, rms_eps;
    uint32_t _pad;
};

// FlashPrefill BQ=32, BK=64 vectorized BF16 KV loads (28.25 KiB TG mem!)
kernel void bench_flash_prefill_bq32_bk64(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache     [[buffer(1)]],
    device const uchar* v_cache     [[buffer(2)]],
    device const half2* k_scales    [[buffer(3)]],
    device const half2* v_scales    [[buffer(4)]],
    device const bfloat* gate_buf   [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant BenchFlashPrefillP& p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 32u, qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;
    uint kh = qh / (p.HQ / p.HK);
    uint q_cnt = min(32u, p.B - q_base);
    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base + 1u) > p.window_size) ? (p.pos_offset + q_base + 1u - p.window_size) : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    threadgroup bfloat smQ[32][64];
    threadgroup bfloat smKV[64][64];
    threadgroup union { float smS[32][64]; bfloat smP[32][64]; } smSP;
    threadgroup float smO[32][64];
    threadgroup float sm_m[32];
    threadgroup float sm_l[32];

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],       extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0],      extents<int32_t, 64, 64>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smSP.smS[0][0],  extents<int32_t, 64, 32>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smSP.smP[0][0],  extents<int32_t, 64, 32>());
    auto tO  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smO[0][0],       extents<int32_t, 64, 32>());

    uint qr = tid >> 2, qc = (tid & 3u) << 4;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(Q + q_off + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    for (uint j = 0u; j < 16u; ++j) smO[qr][qc + j] = 0.0f;
    if (tid < 32u) { sm_m[tid] = -1e38f; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;
    uint kv_r = tid >> 1, kv_c = (tid & 1u) << 5; // 64 rows x 2 halves of 32 elems (4x ulong2 per thread!)

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);
        if (kv_r < tile_cnt) {
            uint k_pos = kp + kv_r;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            device const bfloat* kp_ptr = (device const bfloat*)k_cache + hs * 64ull + kv_c;
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = *(device const ulong2*)(kp_ptr);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = *(device const ulong2*)(kp_ptr + 8u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = *(device const ulong2*)(kp_ptr + 16u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = *(device const ulong2*)(kp_ptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Softmax across 64 cols (lane & lane+32) in-place smS -> smP + rescale smO
        uint k_pos0 = kp + lane, k_pos1 = kp + lane + 32u;
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                float s0 = v0 ? (smSP.smS[r][lane] * qscale) : -1e38f;
                float s1 = v1 ? (smSP.smS[r][lane + 32u] * qscale) : -1e38f;
                float row_max = simd_max(max(s0, s1));
                float m_old = sm_m[r];
                float m_new = max(m_old, row_max);
                float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                float row_l = simd_sum(p0 + p1);
                // Safe in-place write (all 32 lanes of this SG already read row r's smS!)
                simdgroup_barrier(mem_flags::mem_threadgroup);
                smSP.smP[r][lane]       = (bfloat)p0;
                smSP.smP[r][lane + 32u] = (bfloat)p1;
                smO[r][lane]       *= alpha;
                smO[r][lane + 32u] *= alpha;
                if (lane == 0u) { sm_l[r] = sm_l[r] * alpha + row_l; sm_m[r] = m_new; }
            } else {
                smSP.smP[r][lane]       = (bfloat)0.0f;
                smSP.smP[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kv_r < tile_cnt) {
            uint k_pos = kp + kv_r;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            device const bfloat* vp_ptr = (device const bfloat*)v_cache + hs * 64ull + kv_c;
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = *(device const ulong2*)(vp_ptr);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = *(device const ulong2*)(vp_ptr + 8u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = *(device const ulong2*)(vp_ptr + 16u);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = *(device const ulong2*)(vp_ptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kv_r][kv_c]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kv_r][kv_c + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP, tKV, tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (sm_l[r] > 0.0f) ? (1.0f / sm_l[r]) : 0.0f;
            float o0 = smO[r][lane] * inv_l, o1 = smO[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

// FlashPrefill BQ=64, BK=64 vectorized (2x 32x64 Q halves sharing K/V loads in 32 KiB TG mem + register cO!)
kernel void bench_flash_prefill_bq64_bk64(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache     [[buffer(1)]],
    device const uchar* v_cache     [[buffer(2)]],
    device const half2* k_scales    [[buffer(3)]],
    device const half2* v_scales    [[buffer(4)]],
    device const bfloat* gate_buf   [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant BenchFlashPrefillP& p  [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint q_base = tgid.x * 64u, qh = tgid.y;
    if (q_base >= p.B || qh >= p.HQ) return;
    uint kh = qh / (p.HQ / p.HK);
    uint q_cnt = min(64u, p.B - q_base);
    uint p_min = (p.is_sliding != 0u && (p.pos_offset + q_base + 1u) > p.window_size) ? (p.pos_offset + q_base + 1u - p.window_size) : 0u;
    uint p_max = p.pos_offset + q_base + q_cnt;

    constexpr auto desc_qk = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    // Exact 32.0 KiB TG SRAM: smQ(8K) + smKV(8K) + smP0(4K) + smP1(4K) + smWork(8K) = 32K!
    threadgroup bfloat smQ[64][64];
    threadgroup bfloat smKV[64][64];
    threadgroup bfloat smP0[32][64];
    threadgroup bfloat smP1[32][64];
    threadgroup union { float smS[32][64]; float sm_alpha[32]; } smW;

    auto tQ0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[0][0],   extents<int32_t, 64, 32>());
    auto tQ1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smQ[32][0],  extents<int32_t, 64, 32>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smKV[0][0],  extents<int32_t, 64, 64>());
    auto tP0 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP0[0][0],  extents<int32_t, 64, 32>());
    auto tP1 = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP1[0][0],  extents<int32_t, 64, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 64, 32>, tensor_inline>(&smW.smS[0][0], extents<int32_t, 64, 32>());

    auto cO0 = op_pv.get_destination_cooperative_tensor<decltype(tP0), decltype(tKV), float>();
    auto cO1 = op_pv.get_destination_cooperative_tensor<decltype(tP1), decltype(tKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }
    }

    // Load 64x64 Q (64 rows x 2 halves of 32 elems)
    uint qr = tid >> 1, qc = (tid & 1u) << 5;
    if (qr < q_cnt) {
        uint64_t q_off = ((uint64_t)(q_base + qr) * (uint64_t)p.HQ + (uint64_t)qh) * 64ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]       = *(device const ulong2*)(Q + q_off);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = *(device const ulong2*)(Q + q_off + 8u);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = *(device const ulong2*)(Q + q_off + 16u);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = *(device const ulong2*)(Q + q_off + 24u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]       = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u]  = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 16u] = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 24u] = ulong2(0ull);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m0[8], l0[8], m1[8], l1[8];
    for (uint i = 0u; i < 8u; ++i) { m0[i] = -1e38f; l0[i] = 0.0f; m1[i] = -1e38f; l1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    for (uint kp = p_min; kp < p_max; kp += 64u) {
        uint tile_cnt = min(64u, p_max - kp);
        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            device const bfloat* kp_ptr = (device const bfloat*)k_cache + hs * 64ull + qc;
            *(threadgroup ulong2*)&smKV[qr][qc]       = *(device const ulong2*)(kp_ptr);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = *(device const ulong2*)(kp_ptr + 8u);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = *(device const ulong2*)(kp_ptr + 16u);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = *(device const ulong2*)(kp_ptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 0 (rows 0..31)
        op_qk.run(tQ0, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint k_pos0 = kp + lane, k_pos1 = kp + lane + 32u;
        float a0_reg[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            if (r < q_cnt) {
                uint q_pos = p.pos_offset + q_base + r;
                bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                float m_new = max(m0[i], simd_max(max(s0, s1)));
                float alpha = (m0[i] > -1e30f && m_new > -1e30f) ? exp2(m0[i] - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                l0[i] = l0[i] * alpha + simd_sum(p0 + p1);
                m0[i] = m_new;
                a0_reg[i] = alpha;
                smP0[r][lane] = (bfloat)p0;
                smP0[r][lane + 32u] = (bfloat)p1;
            } else {
                a0_reg[i] = 1.0f;
                smP0[r][lane] = (bfloat)0.0f;
                smP0[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a0_reg[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                cO0[i] *= smW.sm_alpha[(uint)idx[1]];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Half 1 (rows 32..63)
        op_qk.run(tQ1, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float a1_reg[8];
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg * 8u + i;
            uint rq = 32u + r;
            if (rq < q_cnt) {
                uint q_pos = p.pos_offset + q_base + rq;
                bool v0 = (lane < tile_cnt) && (k_pos0 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos0 + p.window_size));
                bool v1 = ((lane + 32u) < tile_cnt) && (k_pos1 <= q_pos) && ((p.is_sliding == 0u) || (q_pos < k_pos1 + p.window_size));
                float s0 = v0 ? (smW.smS[r][lane] * qscale) : -1e38f;
                float s1 = v1 ? (smW.smS[r][lane + 32u] * qscale) : -1e38f;
                float m_new = max(m1[i], simd_max(max(s0, s1)));
                float alpha = (m1[i] > -1e30f && m_new > -1e30f) ? exp2(m1[i] - m_new) : 0.0f;
                float p0 = (v0 && m_new > -1e30f) ? exp2(s0 - m_new) : 0.0f;
                float p1 = (v1 && m_new > -1e30f) ? exp2(s1 - m_new) : 0.0f;
                l1[i] = l1[i] * alpha + simd_sum(p0 + p1);
                m1[i] = m_new;
                a1_reg[i] = alpha;
                smP1[r][lane] = (bfloat)p0;
                smP1[r][lane + 32u] = (bfloat)p1;
            } else {
                a1_reg[i] = 1.0f;
                smP1[r][lane] = (bfloat)0.0f;
                smP1[r][lane + 32u] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) { for (uint i = 0u; i < 8u; ++i) smW.sm_alpha[sg * 8u + i] = a1_reg[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cO1.get_capacity(); ++i) {
            if (cO1.is_valid_element(i)) {
                auto idx = cO1.get_multidimensional_index(i);
                cO1[i] *= smW.sm_alpha[(uint)idx[1]];
            }
        }

        // Load V[64][64] ONCE for BOTH halves!
        if (qr < tile_cnt) {
            uint k_pos = kp + qr;
            uint slot = (p.is_sliding != 0u) ? (k_pos % p.kv_capacity) : k_pos;
            uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
            device const bfloat* vp_ptr = (device const bfloat*)v_cache + hs * 64ull + qc;
            *(threadgroup ulong2*)&smKV[qr][qc]       = *(device const ulong2*)(vp_ptr);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = *(device const ulong2*)(vp_ptr + 8u);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = *(device const ulong2*)(vp_ptr + 16u);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = *(device const ulong2*)(vp_ptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[qr][qc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[qr][qc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(tP0, tKV, cO0);
        op_pv.run(tP1, tKV, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue half 0: store cO0 -> smW.smS[32][64] -> norm+gate
    cO0.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        if (r < q_cnt) {
            uint b = q_base + r;
            float inv_l = (l0[i] > 0.0f) ? (1.0f / l0[i]) : 0.0f;
            float o0 = smW.smS[r][lane] * inv_l, o1 = smW.smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Epilogue half 1
    cO1.store(tS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg * 8u + i;
        uint rq = 32u + r;
        if (rq < q_cnt) {
            uint b = q_base + rq;
            float inv_l = (l1[i] > 0.0f) ? (1.0f / l1[i]) : 0.0f;
            float o0 = smW.smS[r][lane] * inv_l, o1 = smW.smS[r][lane + 32u] * inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// Test NAX matmul2d at small M=2..8 (speculative verify B=8 & continuous batching B=2..4!)
kernel void bench_nax_bf16_m8_16x64_sg4(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int32_t m0 = (int32_t)(tgid.y * 16u), n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0); auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

kernel void bench_nax_bf16_m8_32x64_sg4(device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device bfloat* C [[buffer(2)]], constant MatMulParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int32_t m0 = (int32_t)(tgid.y * 32u), n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    constexpr auto desc = matmul2d_descriptor(32, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(p.N, p.M));
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0); auto mC = tC.slice(n0, m0);
    op.run(mA, mB, mC);
}

kernel void bench_nax_fp8_m8_16x64_sg4(device half* A [[buffer(0)]], device uchar* B [[buffer(1)]], device const float* sc [[buffer(2)]], device bfloat* C [[buffer(3)]], constant MatMulParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]) {
    int32_t m0 = (int32_t)(tgid.y * 16u), n0 = (int32_t)(tgid.x * 64u);
    if (m0 >= p.M || n0 >= p.N) return;
    constexpr auto desc = matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    auto mA = tA.slice(0, m0); auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
    op.run(mA, mB, cT);
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) C[(uint64_t)row * (uint64_t)p.N + (uint64_t)col] = (bfloat)(cT[i] * sc[col]);
        }
    }
}

// B=8 BF16 GEMV split into 2 passes of b_cnt=4 (4 accs -> HALF the registers, higher occupancy!)
kernel void bench_gemv_bf16_mb4_vec(
    device const bfloat* X      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device bfloat* Y            [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint b0 = tgid.y * 4u;
    if (b0 >= p.M) return;
    uint b_cnt = min(4u, p.M - b0);
    float acc[4] = {0,0,0,0};
    device const bfloat* w_row = W + (uint64_t)row * (uint64_t)p.K;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 wr = *(device const ulong2*)(w_row + k);
        float4 w0 = float4(as_type<bfloat4>(wr.x));
        float4 w1 = float4(as_type<bfloat4>(wr.y));
        for (uint b = 0u; b < b_cnt; ++b) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * (uint64_t)p.K + k);
            acc[b] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
        }
    }
    for (uint b = 0u; b < b_cnt; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) Y[(uint64_t)(b0 + b) * (uint64_t)p.N + row] = (bfloat)s;
    }
}


// ============================================================================
// Phase 7 Multi-Slab Cold-Streaming Solo Microbenchmark Candidates (P7-L0)
// ============================================================================

inline uint coarse_stripe_2die(uint tgid, uint num_tiles) {
    if (num_tiles <= 16u) return tgid;
    uint block = tgid >> 3;
    uint in_blk = tgid & 7u;
    uint num_blocks = (num_tiles + 7u) >> 3;
    uint half_blocks = (num_blocks + 1u) >> 1;
    uint mapped_blk = ((block & 1u) == 0u) ? (block >> 1) : (half_blocks + (block >> 1));
    uint t = (mapped_blk << 3) + in_blk;
    return (t < num_tiles) ? t : tgid;
}

// FTZ-proof BF16 bitwise E2M1 dequant (every E2M1 value including 0.5=0x3F00 is normal in BF16!)
inline float4 fp4x4_alu_bf16(uint p16) {
    ushort4 n = ushort4(p16 & 0xFu, (p16 >> 4u) & 0xFu, (p16 >> 8u) & 0xFu, (p16 >> 12u) & 0xFu);
    ushort4 s = (n & 8u) << 12u;
    ushort4 e = (n >> 1u) & 3u;
    ushort4 m = n & 1u;
    ushort4 norm = s | ((e + 126u) << 7u) | (m << 6u);
    ushort4 sub  = s | (m * (ushort)0x3F00u);
    return float4(as_type<bfloat4>(select(norm, sub, e == 0u)));
}

inline float nvfp4_dot8_f4_alu_bits(uint p32, float4 x0, float4 x1) {
    return dot(fp4x4_alu_bits(p32), x0) + dot(fp4x4_alu_bits(p32 >> 16u), x1);
}

inline float nvfp4_dot8_f4_alu_bf16(uint p32, float4 x0, float4 x1) {
    return dot(fp4x4_alu_bf16(p32), x0) + dot(fp4x4_alu_bf16(p32 >> 16u), x1);
}

inline float nvfp4_dot8_f4_alu_shift_x2(uint p32, float4 x0, float4 x1) {
    return dot(fp4x4_alu_shift_x2(p32), x0) + dot(fp4x4_alu_shift_x2(p32 >> 16u), x1);
}

inline float nvfp4_dot8_f4_lut(uint p32, float4 x0, float4 x1) {
    float4 w0 = float4(FP4_LUT[p32 & 15u], FP4_LUT[(p32 >> 4u) & 15u], FP4_LUT[(p32 >> 8u) & 15u], FP4_LUT[(p32 >> 12u) & 15u]);
    float4 w1 = float4(FP4_LUT[(p32 >> 16u) & 15u], FP4_LUT[(p32 >> 20u) & 15u], FP4_LUT[(p32 >> 24u) & 15u], FP4_LUT[(p32 >> 28u) & 15u]);
    return dot(w0, x0) + dot(w1, x1);
}

// --- P7-L1A: Barrier-free BF16 B=1 qmv_fast (tg=64 2SGx4R, nostripe vs coarse vs tg=128 4SGx4R) ---

kernel void p7_bf16_tg64_bn8_nostripe(
    device const bfloat* X      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device bfloat* Y            [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.N) return;
    device const bfloat* w0 = W + (uint64_t)min(rb + 0u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)min(rb + 1u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)min(rb + 2u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)min(rb + 3u, p.N - 1u) * (uint64_t)p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)s0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)s1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)s2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)s3;
    }
}

kernel void p7_bf16_tg64_bn8_coarse(
    device const bfloat* X      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device bfloat* Y            [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint tile = coarse_stripe_2die(tgid, num_tiles);
    uint rb = tile * 8u + sg * 4u;
    if (rb >= p.N) return;
    device const bfloat* w0 = W + (uint64_t)min(rb + 0u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)min(rb + 1u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)min(rb + 2u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)min(rb + 3u, p.N - 1u) * (uint64_t)p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)s0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)s1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)s2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)s3;
    }
}

kernel void p7_bf16_tg128_bn16_nosmx(
    device const bfloat* X      [[buffer(0)]],
    device const bfloat* W      [[buffer(1)]],
    device bfloat* Y            [[buffer(2)]],
    constant BenchGemvParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint rb = tgid * 16u + sg * 4u;
    if (rb >= p.N) return;
    device const bfloat* w0 = W + (uint64_t)min(rb + 0u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w1 = W + (uint64_t)min(rb + 1u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w2 = W + (uint64_t)min(rb + 2u, p.N - 1u) * (uint64_t)p.K;
    device const bfloat* w3 = W + (uint64_t)min(rb + 3u, p.N - 1u) * (uint64_t)p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        ulong2 xr = *(device const ulong2*)(X + k);
        float4 x0 = float4(as_type<bfloat4>(xr.x));
        float4 x1 = float4(as_type<bfloat4>(xr.y));
        ulong2 wr0 = *(device const ulong2*)(w0 + k);
        ulong2 wr1 = *(device const ulong2*)(w1 + k);
        ulong2 wr2 = *(device const ulong2*)(w2 + k);
        ulong2 wr3 = *(device const ulong2*)(w3 + k);
        a0 += dot(float4(as_type<bfloat4>(wr0.x)), x0) + dot(float4(as_type<bfloat4>(wr0.y)), x1);
        a1 += dot(float4(as_type<bfloat4>(wr1.x)), x0) + dot(float4(as_type<bfloat4>(wr1.y)), x1);
        a2 += dot(float4(as_type<bfloat4>(wr2.x)), x0) + dot(float4(as_type<bfloat4>(wr2.y)), x1);
        a3 += dot(float4(as_type<bfloat4>(wr3.x)), x0) + dot(float4(as_type<bfloat4>(wr3.y)), x1);
    }
    float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)s0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)s1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)s2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)s3;
    }
}

// --- P7-L1B: Barrier-free NVFP4 B=1 qmv_fast (tg=64 2SGx4R, 16-elem/step vs 32-elem/step, LUT vs ALU) ---

template <int ALU_MODE>
inline float nvfp4_dot8_f4_mode(uint p32, float4 x0, float4 x1) {
    if (ALU_MODE == 0) return nvfp4_dot8_f4_lut(p32, x0, x1);
    if (ALU_MODE == 1) return nvfp4_dot8_f4_alu_bits(p32, x0, x1);
    if (ALU_MODE == 2) return nvfp4_dot8_f4_alu_bf16(p32, x0, x1);
    return nvfp4_dot8_f4_alu_shift_x2(p32, x0, x1);
}

template <int ALU_MODE, bool STEP16>
inline void p7_nvfp4_tg64_4r_impl(
    device const bfloat* X,
    device const uchar* W,
    device const uchar* scales,
    device const float* scale2,
    device bfloat* Y,
    constant BenchGemvParams& p,
    uint tgid, uint sg, uint lane
) {
    uint rb = tgid * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint64_t kb = p.K >> 1;
    uint64_t kg = p.K >> 4;
    uint r0 = min(rb + 0u, p.N - 1u), r1 = min(rb + 1u, p.N - 1u);
    uint r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const uchar* w0 = W + (uint64_t)r0 * kb;
    device const uchar* w1 = W + (uint64_t)r1 * kb;
    device const uchar* w2 = W + (uint64_t)r2 * kb;
    device const uchar* w3 = W + (uint64_t)r3 * kb;
    device const uchar* s0 = scales + (uint64_t)r0 * kg;
    device const uchar* s1 = scales + (uint64_t)r1 * kg;
    device const uchar* s2 = scales + (uint64_t)r2 * kg;
    device const uchar* s3 = scales + (uint64_t)r3 * kg;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (STEP16) {
        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4;
            uint off = k >> 1;
            ulong2 xr0 = *(device const ulong2*)(X + k);
            ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x));
            float4 x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x));
            float4 x3 = float4(as_type<bfloat4>(xr1.y));
            uint2 v0 = *(device const uint2*)(w0 + off);
            uint2 v1 = *(device const uint2*)(w1 + off);
            uint2 v2 = *(device const uint2*)(w2 + off);
            uint2 v3 = *(device const uint2*)(w3 + off);
            a0 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v0.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v0.y, x2, x3), fp8_e4m3_to_float(s0[g]), a0);
            a1 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v1.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v1.y, x2, x3), fp8_e4m3_to_float(s1[g]), a1);
            a2 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v2.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v2.y, x2, x3), fp8_e4m3_to_float(s2[g]), a2);
            a3 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v3.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v3.y, x2, x3), fp8_e4m3_to_float(s3[g]), a3);
        }
    } else {
        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint g = k >> 4;
            uint off = k >> 1;
            ulong2 xr0 = *(device const ulong2*)(X + k);
            ulong2 xr1 = *(device const ulong2*)(X + k + 8u);
            float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
            float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
            uint4 v0 = *(device const uint4*)(w0 + off);
            uint4 v1 = *(device const uint4*)(w1 + off);
            uint4 v2 = *(device const uint4*)(w2 + off);
            uint4 v3 = *(device const uint4*)(w3 + off);
            a0 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v0.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v0.y, x2, x3), fp8_e4m3_to_float(s0[g]), a0);
            a1 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v1.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v1.y, x2, x3), fp8_e4m3_to_float(s1[g]), a1);
            a2 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v2.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v2.y, x2, x3), fp8_e4m3_to_float(s2[g]), a2);
            a3 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v3.x, x0, x1) + nvfp4_dot8_f4_mode<ALU_MODE>(v3.y, x2, x3), fp8_e4m3_to_float(s3[g]), a3);
            ulong2 xr2 = *(device const ulong2*)(X + k + 16u);
            ulong2 xr3 = *(device const ulong2*)(X + k + 24u);
            float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
            float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
            a0 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v0.z, x4, x5) + nvfp4_dot8_f4_mode<ALU_MODE>(v0.w, x6, x7), fp8_e4m3_to_float(s0[g + 1u]), a0);
            a1 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v1.z, x4, x5) + nvfp4_dot8_f4_mode<ALU_MODE>(v1.w, x6, x7), fp8_e4m3_to_float(s1[g + 1u]), a1);
            a2 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v2.z, x4, x5) + nvfp4_dot8_f4_mode<ALU_MODE>(v2.w, x6, x7), fp8_e4m3_to_float(s2[g + 1u]), a2);
            a3 = fma(nvfp4_dot8_f4_mode<ALU_MODE>(v3.z, x4, x5) + nvfp4_dot8_f4_mode<ALU_MODE>(v3.w, x6, x7), fp8_e4m3_to_float(s3[g + 1u]), a3);
        }
    }
    float mult = (ALU_MODE == 3) ? (0.5f * scale2[0]) : scale2[0];
    float o0 = simd_sum(a0) * mult, o1 = simd_sum(a1) * mult, o2 = simd_sum(a2) * mult, o3 = simd_sum(a3) * mult;
    if (lane == 0u) {
        if (rb + 0u < p.N) Y[rb + 0u] = (bfloat)o0;
        if (rb + 1u < p.N) Y[rb + 1u] = (bfloat)o1;
        if (rb + 2u < p.N) Y[rb + 2u] = (bfloat)o2;
        if (rb + 3u < p.N) Y[rb + 3u] = (bfloat)o3;
    }
}

kernel void p7_nvfp4_tg64_4r_s16_lut(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* s [[buffer(2)]], device const float* s2 [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant BenchGemvParams& p [[buffer(5)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { p7_nvfp4_tg64_4r_impl<0, true>(X, W, s, s2, Y, p, tgid, sg, lane); }
kernel void p7_nvfp4_tg64_4r_s16_bits(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* s [[buffer(2)]], device const float* s2 [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant BenchGemvParams& p [[buffer(5)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { p7_nvfp4_tg64_4r_impl<1, true>(X, W, s, s2, Y, p, tgid, sg, lane); }
kernel void p7_nvfp4_tg64_4r_s16_bf16(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* s [[buffer(2)]], device const float* s2 [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant BenchGemvParams& p [[buffer(5)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { p7_nvfp4_tg64_4r_impl<2, true>(X, W, s, s2, Y, p, tgid, sg, lane); }
kernel void p7_nvfp4_tg64_4r_s16_shift(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* s [[buffer(2)]], device const float* s2 [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant BenchGemvParams& p [[buffer(5)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { p7_nvfp4_tg64_4r_impl<3, true>(X, W, s, s2, Y, p, tgid, sg, lane); }
kernel void p7_nvfp4_tg64_4r_s32_bits(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* s [[buffer(2)]], device const float* s2 [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant BenchGemvParams& p [[buffer(5)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { p7_nvfp4_tg64_4r_impl<1, false>(X, W, s, s2, Y, p, tgid, sg, lane); }
kernel void p7_nvfp4_tg64_4r_s32_shift(device const bfloat* X [[buffer(0)]], device const uchar* W [[buffer(1)]], device const uchar* s [[buffer(2)]], device const float* s2 [[buffer(3)]], device bfloat* Y [[buffer(4)]], constant BenchGemvParams& p [[buffer(5)]], uint tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { p7_nvfp4_tg64_4r_impl<3, false>(X, W, s, s2, Y, p, tgid, sg, lane); }

// --- P7-L1C / P7-L3: Cold MoE NVFP4 B=1 (tg=64 2SGx2R, split vs co-located fused [gate;up] + uchar2 scales) ---

kernel void p7_moe_gu_tg64_2r_split(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* inds     [[buffer(1)]],
    device const uchar* gate_w      [[buffer(2)]],
    device const uchar* gate_scales [[buffer(3)]],
    device const float* gate_scale2 [[buffer(4)]],
    device const uchar* up_w        [[buffer(5)]],
    device const uchar* up_scales   [[buffer(6)]],
    device const float* up_scale2   [[buffer(7)]],
    device bfloat* mid              [[buffer(8)]],
    constant BenchMoeParams& p      [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t w0 = ((uint64_t)e * p.N + r0) * kb, w1 = ((uint64_t)e * p.N + r1) * kb;
    uint64_t s0 = ((uint64_t)e * p.N + r0) * kg, s1 = ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * p.K;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        uint2 gw0 = *(device const uint2*)(gate_w + w0 + off);
        uint2 uw0 = *(device const uint2*)(up_w   + w0 + off);
        uint2 gw1 = *(device const uint2*)(gate_w + w1 + off);
        uint2 uw1 = *(device const uint2*)(up_w   + w1 + off);
        g0 = fma(nvfp4_dot8_f4_alu_shift_x2(gw0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(gw0.y, x2, x3), fp8_e4m3_to_float(gate_scales[s0 + g]), g0);
        u0 = fma(nvfp4_dot8_f4_alu_shift_x2(uw0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(uw0.y, x2, x3), fp8_e4m3_to_float(up_scales[s0 + g]),   u0);
        g1 = fma(nvfp4_dot8_f4_alu_shift_x2(gw1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(gw1.y, x2, x3), fp8_e4m3_to_float(gate_scales[s1 + g]), g1);
        u1 = fma(nvfp4_dot8_f4_alu_shift_x2(uw1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(uw1.y, x2, x3), fp8_e4m3_to_float(up_scales[s1 + g]),   u1);
    }
    float gs2 = 0.5f * gate_scale2[e], us2 = 0.5f * up_scale2[e];
    float gv0 = simd_sum(g0) * gs2, uv0 = simd_sum(u0) * us2;
    float gv1 = simd_sum(g1) * gs2, uv1 = simd_sum(u1) * us2;
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
        if (rb + 1u < p.N) mid[(uint64_t)route * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
    }
}

kernel void p7_moe_gu_tg64_2r_fused(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* inds        [[buffer(1)]],
    device const uchar* gate_up_w      [[buffer(2)]],
    device const uchar2* gate_up_sc    [[buffer(3)]],
    device const float2* gate_up_sc2   [[buffer(4)]],
    device bfloat* mid                 [[buffer(5)]],
    constant BenchMoeParams& p         [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t exp_w = (uint64_t)e * 2ull * exp_half;
    device const uchar* gw0p = gate_up_w + exp_w + (uint64_t)r0 * kb;
    device const uchar* uw0p = gw0p + exp_half;
    device const uchar* gw1p = gate_up_w + exp_w + (uint64_t)r1 * kb;
    device const uchar* uw1p = gw1p + exp_half;
    device const uchar2* sc0p = gate_up_sc + ((uint64_t)e * p.N + r0) * kg;
    device const uchar2* sc1p = gate_up_sc + ((uint64_t)e * p.N + r1) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * p.K;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        uchar2 s0 = sc0p[g];
        uchar2 s1 = sc1p[g];
        uint2 gw0 = *(device const uint2*)(gw0p + off);
        uint2 uw0 = *(device const uint2*)(uw0p + off);
        uint2 gw1 = *(device const uint2*)(gw1p + off);
        uint2 uw1 = *(device const uint2*)(uw1p + off);
        g0 = fma(nvfp4_dot8_f4_alu_shift_x2(gw0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(gw0.y, x2, x3), fp8_e4m3_to_float(s0.x), g0);
        u0 = fma(nvfp4_dot8_f4_alu_shift_x2(uw0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(uw0.y, x2, x3), fp8_e4m3_to_float(s0.y), u0);
        g1 = fma(nvfp4_dot8_f4_alu_shift_x2(gw1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(gw1.y, x2, x3), fp8_e4m3_to_float(s1.x), g1);
        u1 = fma(nvfp4_dot8_f4_alu_shift_x2(uw1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(uw1.y, x2, x3), fp8_e4m3_to_float(s1.y), u1);
    }
    float2 sc2 = gate_up_sc2[e] * 0.5f;
    float gv0 = simd_sum(g0) * sc2.x, uv0 = simd_sum(u0) * sc2.y;
    float gv1 = simd_sum(g1) * sc2.x, uv1 = simd_sum(u1) * sc2.y;
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
        if (rb + 1u < p.N) mid[(uint64_t)route * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
    }
}

kernel void p7_moe_dn_tg64_4r(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* inds     [[buffer(1)]],
    device const uchar* down_w      [[buffer(2)]],
    device const uchar* down_scales [[buffer(3)]],
    device const float* down_scale2 [[buffer(4)]],
    device bfloat* out              [[buffer(5)]],
    constant BenchMoeParams& p      [[buffer(6)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint rb = tgid.x * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* s0 = down_scales + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_scales + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* s2 = down_scales + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* s3 = down_scales + ((uint64_t)e * p.N + r3) * kg;
    device const bfloat* mr = mid + (uint64_t)route * p.K;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 4, off = k >> 1;
        ulong2 xr0 = *(device const ulong2*)(mr + k);
        ulong2 xr1 = *(device const ulong2*)(mr + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        uint2 v0 = *(device const uint2*)(d0 + off);
        uint2 v1 = *(device const uint2*)(d1 + off);
        uint2 v2 = *(device const uint2*)(d2 + off);
        uint2 v3 = *(device const uint2*)(d3 + off);
        a0 = fma(nvfp4_dot8_f4_alu_shift_x2(v0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v0.y, x2, x3), fp8_e4m3_to_float(s0[g]), a0);
        a1 = fma(nvfp4_dot8_f4_alu_shift_x2(v1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v1.y, x2, x3), fp8_e4m3_to_float(s1[g]), a1);
        a2 = fma(nvfp4_dot8_f4_alu_shift_x2(v2.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v2.y, x2, x3), fp8_e4m3_to_float(s2[g]), a2);
        a3 = fma(nvfp4_dot8_f4_alu_shift_x2(v3.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v3.y, x2, x3), fp8_e4m3_to_float(s3[g]), a3);
    }
    float ds2 = 0.5f * down_scale2[e];
    float o0 = simd_sum(a0) * ds2, o1 = simd_sum(a1) * ds2, o2 = simd_sum(a2) * ds2, o3 = simd_sum(a3) * ds2;
    if (lane == 0u) {
        uint64_t base = (uint64_t)route * p.N;
        out[base + r0] = (bfloat)o0;
        if (rb + 1u < p.N) out[base + r1] = (bfloat)o1;
        if (rb + 2u < p.N) out[base + r2] = (bfloat)o2;
        if (rb + 3u < p.N) out[base + r3] = (bfloat)o3;
    }
}

// --- P7-L2: Grouped Multi-Row x Multi-Route MoE Verify (tg=64, 2R x 4T & 4R x 2T) ---

kernel void p7_moe_verify_gu_2r4t(
    device const bfloat* X          [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const uchar* gate_w      [[buffer(3)]],
    device const uchar* gate_scales [[buffer(4)]],
    device const float* gate_scale2 [[buffer(5)]],
    device const uchar* up_w        [[buffer(6)]],
    device const uchar* up_scales   [[buffer(7)]],
    device const float* up_scale2   [[buffer(8)]],
    device bfloat* mid              [[buffer(9)]],
    constant BenchMoePrefillP& p    [[buffer(10)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t w0 = ((uint64_t)e * p.N + r0) * kb, w1 = ((uint64_t)e * p.N + r1) * kb;
    uint64_t s0 = ((uint64_t)e * p.N + r0) * kg, s1 = ((uint64_t)e * p.N + r1) * kg;
    float gs2 = 0.5f * gate_scale2[e], us2 = 0.5f * up_scale2[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 gw0 = *(device const uint2*)(gate_w + w0 + off);
            uint2 uw0 = *(device const uint2*)(up_w   + w0 + off);
            uint2 gw1 = *(device const uint2*)(gate_w + w1 + off);
            uint2 uw1 = *(device const uint2*)(up_w   + w1 + off);
            float gsc0 = fp8_e4m3_to_float(gate_scales[s0 + g]);
            float usc0 = fp8_e4m3_to_float(up_scales[s0 + g]);
            float gsc1 = fp8_e4m3_to_float(gate_scales[s1 + g]);
            float usc1 = fp8_e4m3_to_float(up_scales[s1 + g]);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* xp = X + (uint64_t)toks[i] * p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g0[i] = fma(nvfp4_dot8_f4_alu_shift_x2(gw0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(gw0.y, x2, x3), gsc0, g0[i]);
                u0[i] = fma(nvfp4_dot8_f4_alu_shift_x2(uw0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(uw0.y, x2, x3), usc0, u0[i]);
                g1[i] = fma(nvfp4_dot8_f4_alu_shift_x2(gw1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(gw1.y, x2, x3), gsc1, g1[i]);
                u1[i] = fma(nvfp4_dot8_f4_alu_shift_x2(uw1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(uw1.y, x2, x3), usc1, u1[i]);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]) * gs2, uv0 = simd_sum(u0[i]) * us2;
            float gv1 = simd_sum(g1[i]) * gs2, uv1 = simd_sum(u1[i]) * us2;
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

kernel void p7_moe_verify_dn_4r2t(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const uchar* down_w      [[buffer(3)]],
    device const uchar* down_scales [[buffer(4)]],
    device const float* down_scale2 [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant BenchMoePrefillP& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint rb = tgid.x * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* s0 = down_scales + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_scales + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* s2 = down_scales + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* s3 = down_scales + ((uint64_t)e * p.N + r3) * kg;
    float ds2 = 0.5f * down_scale2[e];

    for (uint base = start; base < end; base += 2u) {
        uint cnt = min(2u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        device const bfloat* m0 = mid + (uint64_t)rt0 * p.K;
        device const bfloat* m1 = mid + (uint64_t)rt1 * p.K;
        float a00 = 0, a10 = 0, a20 = 0, a30 = 0;
        float a01 = 0, a11 = 0, a21 = 0, a31 = 0;
        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 v0 = *(device const uint2*)(d0 + off);
            uint2 v1 = *(device const uint2*)(d1 + off);
            uint2 v2 = *(device const uint2*)(d2 + off);
            uint2 v3 = *(device const uint2*)(d3 + off);
            float sc0 = fp8_e4m3_to_float(s0[g]), sc1 = fp8_e4m3_to_float(s1[g]);
            float sc2 = fp8_e4m3_to_float(s2[g]), sc3 = fp8_e4m3_to_float(s3[g]);
            {
                ulong2 xr0 = *(device const ulong2*)(m0 + k);
                ulong2 xr1 = *(device const ulong2*)(m0 + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a00 = fma(nvfp4_dot8_f4_alu_shift_x2(v0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v0.y, x2, x3), sc0, a00);
                a10 = fma(nvfp4_dot8_f4_alu_shift_x2(v1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v1.y, x2, x3), sc1, a10);
                a20 = fma(nvfp4_dot8_f4_alu_shift_x2(v2.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v2.y, x2, x3), sc2, a20);
                a30 = fma(nvfp4_dot8_f4_alu_shift_x2(v3.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v3.y, x2, x3), sc3, a30);
            }
            if (cnt > 1u) {
                ulong2 xr0 = *(device const ulong2*)(m1 + k);
                ulong2 xr1 = *(device const ulong2*)(m1 + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a01 = fma(nvfp4_dot8_f4_alu_shift_x2(v0.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v0.y, x2, x3), sc0, a01);
                a11 = fma(nvfp4_dot8_f4_alu_shift_x2(v1.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v1.y, x2, x3), sc1, a11);
                a21 = fma(nvfp4_dot8_f4_alu_shift_x2(v2.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v2.y, x2, x3), sc2, a21);
                a31 = fma(nvfp4_dot8_f4_alu_shift_x2(v3.x, x0, x1) + nvfp4_dot8_f4_alu_shift_x2(v3.y, x2, x3), sc3, a31);
            }
        }
        float o00 = simd_sum(a00) * ds2, o10 = simd_sum(a10) * ds2, o20 = simd_sum(a20) * ds2, o30 = simd_sum(a30) * ds2;
        if (lane == 0u) {
            uint64_t b0 = (uint64_t)rt0 * p.N;
            out[b0 + r0] = (bfloat)o00;
            if (rb + 1u < p.N) out[b0 + r1] = (bfloat)o10;
            if (rb + 2u < p.N) out[b0 + r2] = (bfloat)o20;
            if (rb + 3u < p.N) out[b0 + r3] = (bfloat)o30;
        }
        if (cnt > 1u) {
            float o01 = simd_sum(a01) * ds2, o11 = simd_sum(a11) * ds2, o21 = simd_sum(a21) * ds2, o31 = simd_sum(a31) * ds2;
            if (lane == 0u) {
                uint64_t b1 = (uint64_t)rt1 * p.N;
                out[b1 + r0] = (bfloat)o01;
                if (rb + 1u < p.N) out[b1 + r1] = (bfloat)o11;
                if (rb + 2u < p.N) out[b1 + r2] = (bfloat)o21;
                if (rb + 3u < p.N) out[b1 + r3] = (bfloat)o31;
            }
        }
    }
}

// --- P7-L5: 8-SG (tg=256) BM=64, BN=64, BK=64 NAX MoE Prefill (24 KiB GU / 16 KiB DN) ---

kernel void p7_moe_prefill_gu_bm64_sg8(
    device const bfloat* X              [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* gate_w          [[buffer(3)]],
    device const uchar* gate_scales     [[buffer(4)]],
    device const float* gate_scale2     [[buffer(5)]],
    device const uchar* up_w            [[buffer(6)]],
    device const uchar* up_scales       [[buffer(7)]],
    device const float* up_scale2       [[buffer(8)]],
    device bfloat* mid                  [[buffer(9)]],
    constant BenchMoePrefillP& p        [[buffer(10)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smG[64][64];
    threadgroup bfloat smU[64][64];
    threadgroup uint sm_rts[64];
    threadgroup uint sm_toks[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smG[0][0], extents<int32_t, 64, 64>());
    auto tU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smU[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r64 = tid >> 2;
    uint c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t rw = ((uint64_t)e * p.N + row_g) * kb;
    uint64_t rs = ((uint64_t)e * p.N + row_g) * kg;
    float gs2 = gate_scale2[e], us2 = up_scale2[e];

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) {
            uint rt = sorted_rts[base + tid];
            sm_rts[tid] = rt;
            sm_toks[tid] = rt / p.top_k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cG = op.get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cU = op.get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
        }
        uint tok_r = (r64 < cnt) ? sm_toks[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt) {
                uint64_t x_off = (uint64_t)tok_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(X + x_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(X + x_off + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = ulong2(0ull);
            }
            uint k_col = k + c16;
            if (valid_w) {
                uint64_t wp = rw + (uint64_t)(k_col >> 1);
                uint64_t sp = rs + (uint64_t)(k_col >> 4);
                bench_deq_nvfp4_16(*(device const uint2*)(gate_w + wp), gate_scales[sp], &smG[r64][c16]);
                bench_deq_nvfp4_16(*(device const uint2*)(up_w   + wp), up_scales[sp],   &smU[r64][c16]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cG);
            op.run(tA, tU, cU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
            if (cG.is_valid_element(i)) {
                auto idx = cG.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) {
                    float g_bf = (float)(bfloat)(cG[i] * gs2);
                    float u_bf = (float)(bfloat)(cU[i] * us2);
                    mid[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(silu_f32(g_bf) * u_bf);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void p7_moe_prefill_dn_bm64_sg8(
    device const bfloat* mid            [[buffer(0)]],
    device const uint32_t* expert_offs  [[buffer(1)]],
    device const uint32_t* sorted_rts   [[buffer(2)]],
    device const uchar* down_w          [[buffer(3)]],
    device const uchar* down_scales     [[buffer(4)]],
    device const float* down_scale2     [[buffer(5)]],
    device bfloat* out                  [[buffer(6)]],
    constant BenchMoePrefillP& p        [[buffer(7)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = expert_offs[e], end = expert_offs[e + 1u];
    if (start >= end) return;
    uint n0 = tgid.x * 64u;
    if (n0 >= p.N) return;

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;

    threadgroup bfloat smA[64][64];
    threadgroup bfloat smW[64][64];
    threadgroup uint sm_rts[64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smA[0][0], extents<int32_t, 64, 64>());
    auto tW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(&smW[0][0], extents<int32_t, 64, 64>());

    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;
    uint row_g = n0 + r64;
    bool valid_w = (row_g < p.N);
    uint64_t rw = ((uint64_t)e * p.N + row_g) * kb;
    uint64_t rs = ((uint64_t)e * p.N + row_g) * kg;
    float ds2 = down_scale2[e];

    for (uint base = start; base < end; base += 64u) {
        uint cnt = min(64u, end - base);
        if (tid < cnt) sm_rts[tid] = sorted_rts[base + tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) { if (cT.is_valid_element(i)) cT[i] = 0.0f; }
        uint rt_r = (r64 < cnt) ? sm_rts[r64] : 0u;

        for (uint k = 0u; k < p.K; k += 64u) {
            if (r64 < cnt) {
                uint64_t m_off = (uint64_t)rt_r * p.K + k + c16;
                *(threadgroup ulong2*)&smA[r64][c16]      = *(device const ulong2*)(mid + m_off);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = *(device const ulong2*)(mid + m_off + 8u);
            } else {
                *(threadgroup ulong2*)&smA[r64][c16]      = ulong2(0ull);
                *(threadgroup ulong2*)&smA[r64][c16 + 8u] = ulong2(0ull);
            }
            uint k_col = k + c16;
            if (valid_w) {
                uint64_t wp = rw + (uint64_t)(k_col >> 1);
                uint64_t sp = rs + (uint64_t)(k_col >> 4);
                bench_deq_nvfp4_16(*(device const uint2*)(down_w + wp), down_scales[sp], &smW[r64][c16]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tW, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                uint col = n0 + (uint)idx[0], r = (uint)idx[1];
                if (r < cnt && col < p.N) out[(uint64_t)sm_rts[r] * p.N + col] = (bfloat)(cT[i] * ds2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- P7-L8: Long-Context BK=64 Vectorized FlashDecode & Shared-KV Multi-Query Tree Decode ---

struct BenchFlashDecodeP {
    uint32_t B, HQ, HK, D, pos_offset, window_size, kv_capacity, is_sliding, kv_mode, num_splits, gate_row_stride, gate_col_offset;
    float attn_scale, rms_eps;
};

kernel void p7_flash_decode_bk64_splitk(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache     [[buffer(1)]],
    device const uchar* v_cache     [[buffer(2)]],
    device const half2* k_scales    [[buffer(3)]],
    device const half2* v_scales    [[buffer(4)]],
    device float* partial_o         [[buffer(5)]],
    device float2* partial_ml       [[buffer(6)]],
    constant BenchFlashDecodeP& p   [[buffer(7)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x, kh = tgid.y, b = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || b >= p.B) return;
    uint gqa = p.HQ / p.HK;
    uint q_pos = p.pos_offset + b;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = q_pos + 1u;
    uint total_len = p_end - p_start;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup bfloat sm_k[64][64];
    threadgroup bfloat sm_v[64][64];

    uint qh = kh * gqa + sg;
    bool active_q = (sg < gqa);
    float q0 = 0.0f, q1 = 0.0f;
    if (active_q) {
        uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 64ull;
        q0 = (float)Q[q_off + lane] * p.attn_scale;
        q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
    }

    float m_i = -INFINITY, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;
    uint r64 = tid >> 2;
    uint c16 = (tid & 3u) << 4;

    for (uint kp = sp_start; kp < sp_end; kp += 64u) {
        uint tile_cnt = min(64u, sp_end - kp);
        if (r64 < tile_cnt) {
            uint pos_t = kp + r64;
            uint slot = (p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t;
            uint64_t hs = (uint64_t)kh * p.kv_capacity + slot;
            device const bfloat* kp_ptr = (device const bfloat*)k_cache + hs * 64ull + c16;
            device const bfloat* vp_ptr = (device const bfloat*)v_cache + hs * 64ull + c16;
            *(threadgroup ulong2*)&sm_k[r64][c16]      = *(device const ulong2*)(kp_ptr);
            *(threadgroup ulong2*)&sm_k[r64][c16 + 8u] = *(device const ulong2*)(kp_ptr + 8u);
            *(threadgroup ulong2*)&sm_v[r64][c16]      = *(device const ulong2*)(vp_ptr);
            *(threadgroup ulong2*)&sm_v[r64][c16 + 8u] = *(device const ulong2*)(vp_ptr + 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            for (uint t = 0u; t < tile_cnt; ++t) {
                float dot_v = simd_sum(q0 * (float)sm_k[t][lane] + q1 * (float)sm_k[t][lane + 32u]);
                float m_new = max(m_i, dot_v);
                float alpha = (m_i > -INFINITY) ? exp(m_i - m_new) : 0.0f;
                float pw = exp(dot_v - m_new);
                l_i = l_i * alpha + pw;
                o0 = o0 * alpha + pw * (float)sm_v[t][lane];
                o1 = o1 * alpha + pw * (float)sm_v[t][lane + 32u];
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        partial_o[idx * 64ull + lane]       = o0 * inv_l;
        partial_o[idx * 64ull + lane + 32u] = o1 * inv_l;
        if (lane == 0u) partial_ml[idx] = float2(m_i, l_i);
    }
}

kernel void p7_flash_decode_shared_kv_splitk(
    device const bfloat* Q          [[buffer(0)]],
    device const uchar* k_cache     [[buffer(1)]],
    device const uchar* v_cache     [[buffer(2)]],
    device const half2* k_scales    [[buffer(3)]],
    device const half2* v_scales    [[buffer(4)]],
    device float* partial_o         [[buffer(5)]],
    device float2* partial_ml       [[buffer(6)]],
    constant BenchFlashDecodeP& p   [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x, kh = tgid.y;
    if (sp >= p.num_splits || kh >= p.HK) return;
    uint gqa = p.HQ / p.HK;
    uint B_cnt = min(p.B, 12u);
    uint p_start = (p.is_sliding != 0u && (p.pos_offset + 1u) > p.window_size) ? (p.pos_offset + 1u - p.window_size) : 0u;
    uint p_end = p.pos_offset + B_cnt;
    uint total_len = p_end - p_start;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup bfloat sm_k[64][64];
    threadgroup bfloat sm_v[64][64];

    uint qh = kh * gqa + sg;
    bool active_q = (sg < gqa);
    float q0[12], q1[12], m_i[12], l_i[12], o0[12], o1[12];
    for (uint b = 0u; b < B_cnt; ++b) {
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 64ull;
            q0[b] = (float)Q[q_off + lane] * p.attn_scale;
            q1[b] = (float)Q[q_off + lane + 32u] * p.attn_scale;
        } else {
            q0[b] = 0.0f; q1[b] = 0.0f;
        }
        m_i[b] = -INFINITY; l_i[b] = 0.0f; o0[b] = 0.0f; o1[b] = 0.0f;
    }

    uint r64 = tid >> 2;
    uint c16 = (tid & 3u) << 4;

    for (uint kp = sp_start; kp < sp_end; kp += 64u) {
        uint tile_cnt = min(64u, sp_end - kp);
        if (r64 < tile_cnt) {
            uint pos_t = kp + r64;
            uint slot = (p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t;
            uint64_t hs = (uint64_t)kh * p.kv_capacity + slot;
            device const bfloat* kp_ptr = (device const bfloat*)k_cache + hs * 64ull + c16;
            device const bfloat* vp_ptr = (device const bfloat*)v_cache + hs * 64ull + c16;
            *(threadgroup ulong2*)&sm_k[r64][c16]      = *(device const ulong2*)(kp_ptr);
            *(threadgroup ulong2*)&sm_k[r64][c16 + 8u] = *(device const ulong2*)(kp_ptr + 8u);
            *(threadgroup ulong2*)&sm_v[r64][c16]      = *(device const ulong2*)(vp_ptr);
            *(threadgroup ulong2*)&sm_v[r64][c16 + 8u] = *(device const ulong2*)(vp_ptr + 8u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            for (uint t = 0u; t < tile_cnt; ++t) {
                uint pos_t = kp + t;
                float k0 = (float)sm_k[t][lane];
                float k1 = (float)sm_k[t][lane + 32u];
                float v0 = (float)sm_v[t][lane];
                float v1 = (float)sm_v[t][lane + 32u];
                for (uint b = 0u; b < B_cnt; ++b) {
                    uint q_pos = p.pos_offset + b;
                    if (pos_t <= q_pos && (p.is_sliding == 0u || q_pos < pos_t + p.window_size)) {
                        float dot_v = simd_sum(q0[b] * k0 + q1[b] * k1);
                        float m_new = max(m_i[b], dot_v);
                        float alpha = (m_i[b] > -INFINITY) ? exp(m_i[b] - m_new) : 0.0f;
                        float pw = exp(dot_v - m_new);
                        l_i[b] = l_i[b] * alpha + pw;
                        o0[b] = o0[b] * alpha + pw * v0;
                        o1[b] = o1[b] * alpha + pw * v1;
                        m_i[b] = m_new;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_q) {
        for (uint b = 0u; b < B_cnt; ++b) {
            uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
            float inv_l = (l_i[b] > 0.0f) ? (1.0f / l_i[b]) : 0.0f;
            partial_o[idx * 64ull + lane]       = o0[b] * inv_l;
            partial_o[idx * 64ull + lane + 32u] = o1[b] * inv_l;
            if (lane == 0u) partial_ml[idx] = float2(m_i[b], l_i[b]);
        }
    }
}


// ============================================================================
// Phase 7 Solo Microbench Round 2 (Silicon-guided follow-up: LUT + Fused + SplitK)
// ============================================================================

// R2-1: moe_gu_nvfp4_v2 layout (tg=128, 1R/SG, uint4 32-elem burst, FP4_LUT) + FUSED [gate;up] + uchar2 scales
kernel void p7_r2_moe_gu_tg128_1r_fused_lut(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* inds        [[buffer(1)]],
    device const uchar* gate_up_w      [[buffer(2)]],
    device const uchar2* gate_up_sc    [[buffer(3)]],
    device const float2* gate_up_sc2   [[buffer(4)]],
    device bfloat* mid                 [[buffer(5)]],
    constant BenchMoeParams& p         [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint row = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    if (row >= p.N) return;
    uint route = tgid.y;
    if (route >= p.M * p.top_k) return;
    uint tok = route / p.top_k;
    uint e = inds[route];
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    device const uchar* gw = gate_up_w + (uint64_t)e * 2ull * exp_half + (uint64_t)row * kb;
    device const uchar* uw = gw + exp_half;
    device const uchar2* sc = gate_up_sc + ((uint64_t)e * p.N + row) * kg;
    device const bfloat* x_tok = X + (uint64_t)tok * p.K;
    float g_acc = 0.0f, u_acc = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        uint g0 = k >> 4;
        uint4 gw4 = *(device const uint4*)(gw + (k >> 1));
        uint4 uw4 = *(device const uint4*)(uw + (k >> 1));
        uchar2 s0 = sc[g0];
        uchar2 s1 = sc[g0 + 1u];
        ulong2 xr0 = *(device const ulong2*)(x_tok + k);
        ulong2 xr1 = *(device const ulong2*)(x_tok + k + 8u);
        float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
        float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
        g_acc = fma(nvfp4_dot8_f4_lut(gw4.x, x0, x1) + nvfp4_dot8_f4_lut(gw4.y, x2, x3), fp8_e4m3_to_float(s0.x), g_acc);
        u_acc = fma(nvfp4_dot8_f4_lut(uw4.x, x0, x1) + nvfp4_dot8_f4_lut(uw4.y, x2, x3), fp8_e4m3_to_float(s0.y), u_acc);
        ulong2 xr2 = *(device const ulong2*)(x_tok + k + 16u);
        ulong2 xr3 = *(device const ulong2*)(x_tok + k + 24u);
        float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
        float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
        g_acc = fma(nvfp4_dot8_f4_lut(gw4.z, x4, x5) + nvfp4_dot8_f4_lut(gw4.w, x6, x7), fp8_e4m3_to_float(s1.x), g_acc);
        u_acc = fma(nvfp4_dot8_f4_lut(uw4.z, x4, x5) + nvfp4_dot8_f4_lut(uw4.w, x6, x7), fp8_e4m3_to_float(s1.y), u_acc);
    }
    float2 sc2 = gate_up_sc2[e];
    float gv = simd_sum(g_acc) * sc2.x;
    float uv = simd_sum(u_acc) * sc2.y;
    if (lane == 0u) {
        mid[(uint64_t)route * p.N + row] = (bfloat)(silu_f32((float)(bfloat)gv) * (float)(bfloat)uv);
    }
}

// R2-2: Verify GU tg=64 2R x 4T with FP4_LUT + FUSED [gate;up] + uchar2 scales (uint4 32-elem burst!)
kernel void p7_r2_moe_verify_gu_2r4t_lut_fused(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* offsets     [[buffer(1)]],
    device const uint32_t* sorted_r    [[buffer(2)]],
    device const uchar* gate_up_w      [[buffer(3)]],
    device const uchar2* gate_up_sc    [[buffer(4)]],
    device const float2* gate_up_sc2   [[buffer(5)]],
    device bfloat* mid                 [[buffer(6)]],
    constant BenchMoePrefillP& p       [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    uint64_t exp_w = (uint64_t)e * 2ull * exp_half;
    device const uchar* gw0p = gate_up_w + exp_w + (uint64_t)r0 * kb;
    device const uchar* uw0p = gw0p + exp_half;
    device const uchar* gw1p = gate_up_w + exp_w + (uint64_t)r1 * kb;
    device const uchar* uw1p = gw1p + exp_half;
    device const uchar2* sc0p = gate_up_sc + ((uint64_t)e * p.N + r0) * kg;
    device const uchar2* sc1p = gate_up_sc + ((uint64_t)e * p.N + r1) * kg;
    float2 sc2 = gate_up_sc2[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4], toks[4];
        float g0[4] = {0,0,0,0}, u0[4] = {0,0,0,0}, g1[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) { routes[i] = sorted_r[base + i]; toks[i] = routes[i] / p.top_k; }

        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 gw0 = *(device const uint2*)(gw0p + off);
            uint2 uw0 = *(device const uint2*)(uw0p + off);
            uint2 gw1 = *(device const uint2*)(gw1p + off);
            uint2 uw1 = *(device const uint2*)(uw1p + off);
            uchar2 s0 = sc0p[g], s1 = sc1p[g];
            float gsc0 = fp8_e4m3_to_float(s0.x), usc0 = fp8_e4m3_to_float(s0.y);
            float gsc1 = fp8_e4m3_to_float(s1.x), usc1 = fp8_e4m3_to_float(s1.y);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* xp = X + (uint64_t)toks[i] * p.K + k;
                ulong2 xr0 = *(device const ulong2*)(xp);
                ulong2 xr1 = *(device const ulong2*)(xp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g0[i] = fma(nvfp4_dot8_f4_lut(gw0.x, x0, x1) + nvfp4_dot8_f4_lut(gw0.y, x2, x3), gsc0, g0[i]);
                u0[i] = fma(nvfp4_dot8_f4_lut(uw0.x, x0, x1) + nvfp4_dot8_f4_lut(uw0.y, x2, x3), usc0, u0[i]);
                g1[i] = fma(nvfp4_dot8_f4_lut(gw1.x, x0, x1) + nvfp4_dot8_f4_lut(gw1.y, x2, x3), gsc1, g1[i]);
                u1[i] = fma(nvfp4_dot8_f4_lut(uw1.x, x0, x1) + nvfp4_dot8_f4_lut(uw1.y, x2, x3), usc1, u1[i]);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float gv0 = simd_sum(g0[i]) * sc2.x, uv0 = simd_sum(u0[i]) * sc2.y;
            float gv1 = simd_sum(g1[i]) * sc2.x, uv1 = simd_sum(u1[i]) * sc2.y;
            if (lane == 0u) {
                mid[(uint64_t)routes[i] * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv0) * (float)(bfloat)uv0);
                if (rb + 1u < p.N) mid[(uint64_t)routes[i] * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv1) * (float)(bfloat)uv1);
            }
        }
    }
}

// R2-3: Verify GU tg=64 2R x 2T with FP4_LUT + FUSED + uint4 32-elem burst!
kernel void p7_r2_moe_verify_gu_2r2t_lut_fused_u4(
    device const bfloat* X             [[buffer(0)]],
    device const uint32_t* offsets     [[buffer(1)]],
    device const uint32_t* sorted_r    [[buffer(2)]],
    device const uchar* gate_up_w      [[buffer(3)]],
    device const uchar2* gate_up_sc    [[buffer(4)]],
    device const float2* gate_up_sc2   [[buffer(5)]],
    device bfloat* mid                 [[buffer(6)]],
    constant BenchMoePrefillP& p       [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint rb = tgid.x * 4u + sg * 2u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    uint64_t exp_half = (uint64_t)p.N * kb;
    uint64_t exp_w = (uint64_t)e * 2ull * exp_half;
    device const uchar* gw0p = gate_up_w + exp_w + (uint64_t)r0 * kb;
    device const uchar* uw0p = gw0p + exp_half;
    device const uchar* gw1p = gate_up_w + exp_w + (uint64_t)r1 * kb;
    device const uchar* uw1p = gw1p + exp_half;
    device const uchar2* sc0p = gate_up_sc + ((uint64_t)e * p.N + r0) * kg;
    device const uchar2* sc1p = gate_up_sc + ((uint64_t)e * p.N + r1) * kg;
    float2 sc2 = gate_up_sc2[e];

    for (uint base = start; base < end; base += 2u) {
        uint cnt = min(2u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        device const bfloat* x0p = X + (uint64_t)(rt0 / p.top_k) * p.K;
        device const bfloat* x1p = X + (uint64_t)(rt1 / p.top_k) * p.K;
        float g00 = 0, u00 = 0, g10 = 0, u10 = 0;
        float g01 = 0, u01 = 0, g11 = 0, u11 = 0;

        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint g = k >> 4, off = k >> 1;
            uint4 gw0 = *(device const uint4*)(gw0p + off);
            uint4 uw0 = *(device const uint4*)(uw0p + off);
            uint4 gw1 = *(device const uint4*)(gw1p + off);
            uint4 uw1 = *(device const uint4*)(uw1p + off);
            uchar2 s0a = sc0p[g], s0b = sc0p[g + 1u];
            uchar2 s1a = sc1p[g], s1b = sc1p[g + 1u];
            float gs0a = fp8_e4m3_to_float(s0a.x), us0a = fp8_e4m3_to_float(s0a.y);
            float gs0b = fp8_e4m3_to_float(s0b.x), us0b = fp8_e4m3_to_float(s0b.y);
            float gs1a = fp8_e4m3_to_float(s1a.x), us1a = fp8_e4m3_to_float(s1a.y);
            float gs1b = fp8_e4m3_to_float(s1b.x), us1b = fp8_e4m3_to_float(s1b.y);
            {
                ulong2 xr0 = *(device const ulong2*)(x0p + k);
                ulong2 xr1 = *(device const ulong2*)(x0p + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g00 = fma(nvfp4_dot8_f4_lut(gw0.x, x0, x1) + nvfp4_dot8_f4_lut(gw0.y, x2, x3), gs0a, g00);
                u00 = fma(nvfp4_dot8_f4_lut(uw0.x, x0, x1) + nvfp4_dot8_f4_lut(uw0.y, x2, x3), us0a, u00);
                g10 = fma(nvfp4_dot8_f4_lut(gw1.x, x0, x1) + nvfp4_dot8_f4_lut(gw1.y, x2, x3), gs1a, g10);
                u10 = fma(nvfp4_dot8_f4_lut(uw1.x, x0, x1) + nvfp4_dot8_f4_lut(uw1.y, x2, x3), us1a, u10);
                ulong2 xr2 = *(device const ulong2*)(x0p + k + 16u);
                ulong2 xr3 = *(device const ulong2*)(x0p + k + 24u);
                float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
                float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
                g00 = fma(nvfp4_dot8_f4_lut(gw0.z, x4, x5) + nvfp4_dot8_f4_lut(gw0.w, x6, x7), gs0b, g00);
                u00 = fma(nvfp4_dot8_f4_lut(uw0.z, x4, x5) + nvfp4_dot8_f4_lut(uw0.w, x6, x7), us0b, u00);
                g10 = fma(nvfp4_dot8_f4_lut(gw1.z, x4, x5) + nvfp4_dot8_f4_lut(gw1.w, x6, x7), gs1b, g10);
                u10 = fma(nvfp4_dot8_f4_lut(uw1.z, x4, x5) + nvfp4_dot8_f4_lut(uw1.w, x6, x7), us1b, u10);
            }
            if (cnt > 1u) {
                ulong2 xr0 = *(device const ulong2*)(x1p + k);
                ulong2 xr1 = *(device const ulong2*)(x1p + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                g01 = fma(nvfp4_dot8_f4_lut(gw0.x, x0, x1) + nvfp4_dot8_f4_lut(gw0.y, x2, x3), gs0a, g01);
                u01 = fma(nvfp4_dot8_f4_lut(uw0.x, x0, x1) + nvfp4_dot8_f4_lut(uw0.y, x2, x3), us0a, u01);
                g11 = fma(nvfp4_dot8_f4_lut(gw1.x, x0, x1) + nvfp4_dot8_f4_lut(gw1.y, x2, x3), gs1a, g11);
                u11 = fma(nvfp4_dot8_f4_lut(uw1.x, x0, x1) + nvfp4_dot8_f4_lut(uw1.y, x2, x3), us1a, u11);
                ulong2 xr2 = *(device const ulong2*)(x1p + k + 16u);
                ulong2 xr3 = *(device const ulong2*)(x1p + k + 24u);
                float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
                float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
                g01 = fma(nvfp4_dot8_f4_lut(gw0.z, x4, x5) + nvfp4_dot8_f4_lut(gw0.w, x6, x7), gs0b, g01);
                u01 = fma(nvfp4_dot8_f4_lut(uw0.z, x4, x5) + nvfp4_dot8_f4_lut(uw0.w, x6, x7), us0b, u01);
                g11 = fma(nvfp4_dot8_f4_lut(gw1.z, x4, x5) + nvfp4_dot8_f4_lut(gw1.w, x6, x7), gs1b, g11);
                u11 = fma(nvfp4_dot8_f4_lut(uw1.z, x4, x5) + nvfp4_dot8_f4_lut(uw1.w, x6, x7), us1b, u11);
            }
        }
        float gv00 = simd_sum(g00) * sc2.x, uv00 = simd_sum(u00) * sc2.y;
        float gv10 = simd_sum(g10) * sc2.x, uv10 = simd_sum(u10) * sc2.y;
        if (lane == 0u) {
            mid[(uint64_t)rt0 * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv00) * (float)(bfloat)uv00);
            if (rb + 1u < p.N) mid[(uint64_t)rt0 * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv10) * (float)(bfloat)uv10);
        }
        if (cnt > 1u) {
            float gv01 = simd_sum(g01) * sc2.x, uv01 = simd_sum(u01) * sc2.y;
            float gv11 = simd_sum(g11) * sc2.x, uv11 = simd_sum(u11) * sc2.y;
            if (lane == 0u) {
                mid[(uint64_t)rt1 * p.N + r0] = (bfloat)(silu_f32((float)(bfloat)gv01) * (float)(bfloat)uv01);
                if (rb + 1u < p.N) mid[(uint64_t)rt1 * p.N + r1] = (bfloat)(silu_f32((float)(bfloat)gv11) * (float)(bfloat)uv11);
            }
        }
    }
}

// R2-4: Verify DN tg=64 4R x 2T with FP4_LUT + uint2 16-elem step
kernel void p7_r2_moe_verify_dn_4r2t_lut(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const uchar* down_w      [[buffer(3)]],
    device const uchar* down_scales [[buffer(4)]],
    device const float* down_scale2 [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant BenchMoePrefillP& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint rb = tgid.x * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* s0 = down_scales + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_scales + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* s2 = down_scales + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* s3 = down_scales + ((uint64_t)e * p.N + r3) * kg;
    float ds2 = down_scale2[e];

    for (uint base = start; base < end; base += 2u) {
        uint cnt = min(2u, end - base);
        uint rt0 = sorted_r[base];
        uint rt1 = (cnt > 1u) ? sorted_r[base + 1u] : rt0;
        device const bfloat* m0 = mid + (uint64_t)rt0 * p.K;
        device const bfloat* m1 = mid + (uint64_t)rt1 * p.K;
        float a00 = 0, a10 = 0, a20 = 0, a30 = 0;
        float a01 = 0, a11 = 0, a21 = 0, a31 = 0;
        for (uint k = lane * 16u; k < p.K; k += 512u) {
            uint g = k >> 4, off = k >> 1;
            uint2 v0 = *(device const uint2*)(d0 + off);
            uint2 v1 = *(device const uint2*)(d1 + off);
            uint2 v2 = *(device const uint2*)(d2 + off);
            uint2 v3 = *(device const uint2*)(d3 + off);
            float sc0 = fp8_e4m3_to_float(s0[g]), sc1 = fp8_e4m3_to_float(s1[g]);
            float sc2 = fp8_e4m3_to_float(s2[g]), sc3 = fp8_e4m3_to_float(s3[g]);
            {
                ulong2 xr0 = *(device const ulong2*)(m0 + k);
                ulong2 xr1 = *(device const ulong2*)(m0 + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a00 = fma(nvfp4_dot8_f4_lut(v0.x, x0, x1) + nvfp4_dot8_f4_lut(v0.y, x2, x3), sc0, a00);
                a10 = fma(nvfp4_dot8_f4_lut(v1.x, x0, x1) + nvfp4_dot8_f4_lut(v1.y, x2, x3), sc1, a10);
                a20 = fma(nvfp4_dot8_f4_lut(v2.x, x0, x1) + nvfp4_dot8_f4_lut(v2.y, x2, x3), sc2, a20);
                a30 = fma(nvfp4_dot8_f4_lut(v3.x, x0, x1) + nvfp4_dot8_f4_lut(v3.y, x2, x3), sc3, a30);
            }
            if (cnt > 1u) {
                ulong2 xr0 = *(device const ulong2*)(m1 + k);
                ulong2 xr1 = *(device const ulong2*)(m1 + k + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a01 = fma(nvfp4_dot8_f4_lut(v0.x, x0, x1) + nvfp4_dot8_f4_lut(v0.y, x2, x3), sc0, a01);
                a11 = fma(nvfp4_dot8_f4_lut(v1.x, x0, x1) + nvfp4_dot8_f4_lut(v1.y, x2, x3), sc1, a11);
                a21 = fma(nvfp4_dot8_f4_lut(v2.x, x0, x1) + nvfp4_dot8_f4_lut(v2.y, x2, x3), sc2, a21);
                a31 = fma(nvfp4_dot8_f4_lut(v3.x, x0, x1) + nvfp4_dot8_f4_lut(v3.y, x2, x3), sc3, a31);
            }
        }
        float o00 = simd_sum(a00) * ds2, o10 = simd_sum(a10) * ds2, o20 = simd_sum(a20) * ds2, o30 = simd_sum(a30) * ds2;
        if (lane == 0u) {
            uint64_t b0 = (uint64_t)rt0 * p.N;
            out[b0 + r0] = (bfloat)o00;
            if (rb + 1u < p.N) out[b0 + r1] = (bfloat)o10;
            if (rb + 2u < p.N) out[b0 + r2] = (bfloat)o20;
            if (rb + 3u < p.N) out[b0 + r3] = (bfloat)o30;
        }
        if (cnt > 1u) {
            float o01 = simd_sum(a01) * ds2, o11 = simd_sum(a11) * ds2, o21 = simd_sum(a21) * ds2, o31 = simd_sum(a31) * ds2;
            if (lane == 0u) {
                uint64_t b1 = (uint64_t)rt1 * p.N;
                out[b1 + r0] = (bfloat)o01;
                if (rb + 1u < p.N) out[b1 + r1] = (bfloat)o11;
                if (rb + 2u < p.N) out[b1 + r2] = (bfloat)o21;
                if (rb + 3u < p.N) out[b1 + r3] = (bfloat)o31;
            }
        }
    }
}

// R2-5: Verify DN tg=64 4R x 4T with FP4_LUT + uint4 32-elem burst!
kernel void p7_r2_moe_verify_dn_4r4t_lut_u4(
    device const bfloat* mid        [[buffer(0)]],
    device const uint32_t* offsets  [[buffer(1)]],
    device const uint32_t* sorted_r [[buffer(2)]],
    device const uchar* down_w      [[buffer(3)]],
    device const uchar* down_scales [[buffer(4)]],
    device const float* down_scale2 [[buffer(5)]],
    device bfloat* out              [[buffer(6)]],
    constant BenchMoePrefillP& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint e = tgid.y;
    if (e >= p.num_experts) return;
    uint start = offsets[e], end = offsets[e + 1u];
    if (start >= end) return;
    uint rb = tgid.x * 8u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint64_t kb = p.K >> 1, kg = p.K >> 4;
    device const uchar* d0 = down_w + ((uint64_t)e * p.N + r0) * kb;
    device const uchar* d1 = down_w + ((uint64_t)e * p.N + r1) * kb;
    device const uchar* d2 = down_w + ((uint64_t)e * p.N + r2) * kb;
    device const uchar* d3 = down_w + ((uint64_t)e * p.N + r3) * kb;
    device const uchar* s0 = down_scales + ((uint64_t)e * p.N + r0) * kg;
    device const uchar* s1 = down_scales + ((uint64_t)e * p.N + r1) * kg;
    device const uchar* s2 = down_scales + ((uint64_t)e * p.N + r2) * kg;
    device const uchar* s3 = down_scales + ((uint64_t)e * p.N + r3) * kg;
    float ds2 = down_scale2[e];

    for (uint base = start; base < end; base += 4u) {
        uint cnt = min(4u, end - base);
        uint routes[4];
        float a0[4] = {0,0,0,0}, a1[4] = {0,0,0,0}, a2[4] = {0,0,0,0}, a3[4] = {0,0,0,0};
        for (uint i = 0u; i < cnt; ++i) routes[i] = sorted_r[base + i];
        for (uint k = lane * 32u; k < p.K; k += 1024u) {
            uint g = k >> 4, off = k >> 1;
            uint4 v0 = *(device const uint4*)(d0 + off);
            uint4 v1 = *(device const uint4*)(d1 + off);
            uint4 v2 = *(device const uint4*)(d2 + off);
            uint4 v3 = *(device const uint4*)(d3 + off);
            float sc0a = fp8_e4m3_to_float(s0[g]), sc0b = fp8_e4m3_to_float(s0[g + 1u]);
            float sc1a = fp8_e4m3_to_float(s1[g]), sc1b = fp8_e4m3_to_float(s1[g + 1u]);
            float sc2a = fp8_e4m3_to_float(s2[g]), sc2b = fp8_e4m3_to_float(s2[g + 1u]);
            float sc3a = fp8_e4m3_to_float(s3[g]), sc3b = fp8_e4m3_to_float(s3[g + 1u]);
            for (uint i = 0u; i < cnt; ++i) {
                device const bfloat* mp = mid + (uint64_t)routes[i] * p.K + k;
                ulong2 xr0 = *(device const ulong2*)(mp);
                ulong2 xr1 = *(device const ulong2*)(mp + 8u);
                float4 x0 = float4(as_type<bfloat4>(xr0.x)), x1 = float4(as_type<bfloat4>(xr0.y));
                float4 x2 = float4(as_type<bfloat4>(xr1.x)), x3 = float4(as_type<bfloat4>(xr1.y));
                a0[i] = fma(nvfp4_dot8_f4_lut(v0.x, x0, x1) + nvfp4_dot8_f4_lut(v0.y, x2, x3), sc0a, a0[i]);
                a1[i] = fma(nvfp4_dot8_f4_lut(v1.x, x0, x1) + nvfp4_dot8_f4_lut(v1.y, x2, x3), sc1a, a1[i]);
                a2[i] = fma(nvfp4_dot8_f4_lut(v2.x, x0, x1) + nvfp4_dot8_f4_lut(v2.y, x2, x3), sc2a, a2[i]);
                a3[i] = fma(nvfp4_dot8_f4_lut(v3.x, x0, x1) + nvfp4_dot8_f4_lut(v3.y, x2, x3), sc3a, a3[i]);
                ulong2 xr2 = *(device const ulong2*)(mp + 16u);
                ulong2 xr3 = *(device const ulong2*)(mp + 24u);
                float4 x4 = float4(as_type<bfloat4>(xr2.x)), x5 = float4(as_type<bfloat4>(xr2.y));
                float4 x6 = float4(as_type<bfloat4>(xr3.x)), x7 = float4(as_type<bfloat4>(xr3.y));
                a0[i] = fma(nvfp4_dot8_f4_lut(v0.z, x4, x5) + nvfp4_dot8_f4_lut(v0.w, x6, x7), sc0b, a0[i]);
                a1[i] = fma(nvfp4_dot8_f4_lut(v1.z, x4, x5) + nvfp4_dot8_f4_lut(v1.w, x6, x7), sc1b, a1[i]);
                a2[i] = fma(nvfp4_dot8_f4_lut(v2.z, x4, x5) + nvfp4_dot8_f4_lut(v2.w, x6, x7), sc2b, a2[i]);
                a3[i] = fma(nvfp4_dot8_f4_lut(v3.z, x4, x5) + nvfp4_dot8_f4_lut(v3.w, x6, x7), sc3b, a3[i]);
            }
        }
        for (uint i = 0u; i < cnt; ++i) {
            float o0 = simd_sum(a0[i]) * ds2, o1 = simd_sum(a1[i]) * ds2;
            float o2 = simd_sum(a2[i]) * ds2, o3 = simd_sum(a3[i]) * ds2;
            if (lane == 0u) {
                uint64_t b0 = (uint64_t)routes[i] * p.N;
                out[b0 + r0] = (bfloat)o0;
                if (rb + 1u < p.N) out[b0 + r1] = (bfloat)o1;
                if (rb + 2u < p.N) out[b0 + r2] = (bfloat)o2;
                if (rb + 3u < p.N) out[b0 + r3] = (bfloat)o3;
            }
        }
    }
}
