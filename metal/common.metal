#ifndef MUSE_SPARK_COMMON_METAL
#define MUSE_SPARK_COMMON_METAL
#include <metal_stdlib>

using namespace metal;

// ============================================================================
// common.metal — Shared FP4/FP8 math, reductions, activations & striping
// ============================================================================

// Exact FP4 E2M1 lookup table (nibbles 0..15; sign in bit 3, exp in [2:1], mant in [0])
constant constexpr float FP4_LUT[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Phase 16 Lever P16-L1a: 256-entry packed byte -> half2(lo_nibble, hi_nibble) LUT (1 KiB in L0 constant cache).
// Mathematically 100% bit-exact: every FP4_E2M1 (<=2 sig bits) x FP8_E4M3FN (<=4 sig bits) product has <=6 sig bits
// in [2^-10, 2688], strictly inside IEEE FP16 normal range ([2^-14, 65504], 11 sig bits) and BF16 (8 sig bits)!
#define FP4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 0.5h, H), half2( 1.0h, H), half2( 1.5h, H), \
    half2( 2.0h, H), half2( 3.0h, H), half2( 4.0h, H), half2( 6.0h, H), \
    half2(-0.0h, H), half2(-0.5h, H), half2(-1.0h, H), half2(-1.5h, H), \
    half2(-2.0h, H), half2(-3.0h, H), half2(-4.0h, H), half2(-6.0h, H)

constant constexpr half2 FP4_PAIR_H[256] = {
    FP4_PAIR_ROW( 0.0h), FP4_PAIR_ROW( 0.5h), FP4_PAIR_ROW( 1.0h), FP4_PAIR_ROW( 1.5h),
    FP4_PAIR_ROW( 2.0h), FP4_PAIR_ROW( 3.0h), FP4_PAIR_ROW( 4.0h), FP4_PAIR_ROW( 6.0h),
    FP4_PAIR_ROW(-0.0h), FP4_PAIR_ROW(-0.5h), FP4_PAIR_ROW(-1.0h), FP4_PAIR_ROW(-1.5h),
    FP4_PAIR_ROW(-2.0h), FP4_PAIR_ROW(-3.0h), FP4_PAIR_ROW(-4.0h), FP4_PAIR_ROW(-6.0h)
};

// Exact FP8 E4M3FN -> IEEE FP16 decode (all 254 finite E4M3 values are normal FP16 in [2^-9, 448], zero FTZ!)
inline half fp8_e4m3_to_half(uchar b) {
    ushort s = (ushort)(b & 0x80u) << 8;
    ushort mag = (ushort)(b & 0x7Fu);
    ushort e = mag >> 3;
    ushort m = mag & 0x7u;
    half normal = as_type<half>((ushort)(s | ((e + 8u) << 10) | (m << 7)));
    half sub = as_type<half>((ushort)(s | as_type<ushort>((half)m * half(1.0f / 512.0f))));
    return (e == 0u) ? sub : normal;
}

inline float nvfp4_dot8_f4_pair(uint p32, float4 x0, float4 x1) {
    uchar4 b = as_type<uchar4>(p32);
    float4 w0 = float4(half4(FP4_PAIR_H[b.x], FP4_PAIR_H[b.y]));
    float4 w1 = float4(half4(FP4_PAIR_H[b.z], FP4_PAIR_H[b.w]));
    return dot(w0, x0) + dot(w1, x1);
}

inline float fp4_e2m1_to_float(uint nibble) {
    return FP4_LUT[nibble & 0xFu];
}

// Exact FP8 E4M3FN decode (immune to FP16 FTZ under -ffast-math):
//   exp == 0: (-1)^s * m * 2^-9
//   exp >  0: (-1)^s * (1 + m/8) * 2^(exp - 7)
inline float fp8_e4m3_to_float(uchar b) {
    uint s = (uint)(b & 0x80u) << 24;
    uint mag = (uint)(b & 0x7Fu);
    uint e = mag >> 3;
    uint m = mag & 0x7u;
    float normal = as_type<float>(s | ((e + 120u) << 23) | (m << 20));
    float sub = as_type<float>(s | as_type<uint>((float)m * (1.0f / 512.0f)));
    return (e == 0u) ? sub : normal;
}

// Exact FP8 E4M3FN encode (clamps to +/-448.0, never emits E4M3FN NaN 0x7F/0xFF)
inline uchar float_to_fp8_e4m3(float x) {
    uint bits = as_type<uint>(x);
    uchar sign = (uchar)((bits >> 24) & 0x80u);
    float ax = fabs(x);
    if (ax >= 448.0f) {
        return (uchar)(sign | 0x7Eu);
    }
    if (ax < (1.0f / 64.0f)) {
        uint q = (uint)rint(ax * 512.0f);
        // q == 8 becomes e=1, m=0 -> 0x08 naturally
        return (uchar)(sign | (uchar)q);
    }
    uint fb = as_type<uint>(ax);
    int exp = (int)((fb >> 23) & 0xFFu) - 127;
    uint mant23 = fb & 0x7FFFFFu;
    uint mant3 = (mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u)) >> 20;
    if (mant3 == 8u) {
        mant3 = 0u;
        exp += 1;
    }
    int e4 = exp + 7;
    if (e4 > 15 || (e4 == 15 && mant3 > 6u)) {
        e4 = 15;
        mant3 = 6u;
    }
    return (uchar)(sign | (uchar)((e4 << 3) | (int)mant3));
}

// Dot product of 8 FP32 activations with 4 packed NVFP4 bytes (low nibble = even col)
inline float nvfp4_dot8_u32(uint packed32, const thread float* x) {
    float s = 0.0f;
    s = fma(FP4_LUT[ packed32        & 0xFu], x[0], s);
    s = fma(FP4_LUT[(packed32 >>  4) & 0xFu], x[1], s);
    s = fma(FP4_LUT[(packed32 >>  8) & 0xFu], x[2], s);
    s = fma(FP4_LUT[(packed32 >> 12) & 0xFu], x[3], s);
    s = fma(FP4_LUT[(packed32 >> 16) & 0xFu], x[4], s);
    s = fma(FP4_LUT[(packed32 >> 20) & 0xFu], x[5], s);
    s = fma(FP4_LUT[(packed32 >> 24) & 0xFu], x[6], s);
    s = fma(FP4_LUT[(packed32 >> 28) & 0xFu], x[7], s);
    return s;
}

// Low-register streaming dot product of 8 packed BF16 (ulong2) with 8 NVFP4 nibbles (uint)
inline float nvfp4_dot8_bf16(uint packed32, ulong2 xraw) {
    float4 x0 = float4(as_type<bfloat4>(xraw.x));
    float4 x1 = float4(as_type<bfloat4>(xraw.y));
    float4 w0 = float4(
        FP4_LUT[ packed32        & 0xFu],
        FP4_LUT[(packed32 >>  4) & 0xFu],
        FP4_LUT[(packed32 >>  8) & 0xFu],
        FP4_LUT[(packed32 >> 12) & 0xFu]
    );
    float4 w1 = float4(
        FP4_LUT[(packed32 >> 16) & 0xFu],
        FP4_LUT[(packed32 >> 20) & 0xFu],
        FP4_LUT[(packed32 >> 24) & 0xFu],
        FP4_LUT[(packed32 >> 28) & 0xFu]
    );
    return dot(w0, x0) + dot(w1, x1);
}

// Unpack 8 BF16 elements from a 16-byte ulong2 load into float[8]
inline void unpack_bf16x8(ulong2 raw, thread float* out) {
    bfloat4 lo = as_type<bfloat4>(raw.x);
    bfloat4 hi = as_type<bfloat4>(raw.y);
    out[0] = (float)lo.x;
    out[1] = (float)lo.y;
    out[2] = (float)lo.z;
    out[3] = (float)lo.w;
    out[4] = (float)hi.x;
    out[5] = (float)hi.y;
    out[6] = (float)hi.z;
    out[7] = (float)hi.w;
}

// Unpack 4 BF16 elements from an 8-byte ushort4 load into float4
inline float4 unpack_bf16x4(ushort4 raw) {
    bfloat4 v = as_type<bfloat4>(raw);
    return float4((float)v.x, (float)v.y, (float)v.z, (float)v.w);
}

// Activations (precise exp to preserve parity under -ffast-math)
inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float stable_sigmoid_f32(float x) {
    float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float softcap_f32(float v, float cap) {
    if (cap <= 0.0f) return v;
    float x = clamp(v / cap, -20.0f, 20.0f);
    return metal::precise::tanh(x) * cap;
}

// Threadgroup reduction sum (exact port of mlx_vlm/kernels/_common.py)
template <int TG>
inline float block_sum(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

template <int TG>
inline float block_sum_once(float v, threadgroup float* buf, uint lane, uint sg) {
    v = simd_sum(v);
    if (TG > 32) {
        if (lane == 0u) {
            buf[sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = simd_sum(lane < (uint)(TG / 32) ? buf[lane] : 0.0f);
    }
    return v;
}

// M5 Ultra multi-die UltraFusion memory-controller striping bijection.
// Spreads consecutive threadgroups across 32 strided row bands of [0, num_tiles)
// so both memory dies stay saturated while every SIMD group preserves 100% coalesced K bursts.
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    constexpr uint S = 32u;
    if (num_tiles <= S) return tgid;
    uint q = num_tiles / S;
    uint r = num_tiles - q * S;
    uint col = tgid % S;
    uint row = tgid / S;
    return col * q + min(col, r) + row;
}

// KV cache quantization modes
enum : uint {
    KV_MODE_BF16 = 0u,
    KV_MODE_FP8  = 1u,
    KV_MODE_Q4   = 2u
};

// Helper: load one KV head vector (D=64) across 32 SIMD lanes (2 dims/lane: lane & lane+32)
inline void load_kv_head_d64(
    device const uchar* kv_buf,
    device const half2* kv_scales,
    uint64_t head_slot_idx,
    uint kv_mode,
    uint lane,
    thread float& v0,
    thread float& v1
) {
    if (kv_mode == KV_MODE_BF16) {
        device const bfloat* ptr = (device const bfloat*)kv_buf + head_slot_idx * 64ull;
        v0 = (float)ptr[lane];
        v1 = (float)ptr[lane + 32u];
    } else if (kv_mode == KV_MODE_FP8) {
        device const uchar* ptr = kv_buf + head_slot_idx * 64ull;
        v0 = fp8_e4m3_to_float(ptr[lane]);
        v1 = fp8_e4m3_to_float(ptr[lane + 32u]);
    } else {
        // KV_MODE_Q4: 32 packed bytes per head, byte[lane] = q(lane) | (q(lane+32) << 4)
        device const uchar* ptr = kv_buf + head_slot_idx * 32ull;
        uchar p = ptr[lane];
        half2 sc = kv_scales[head_slot_idx];
        float s = (float)sc.x;
        float b = (float)sc.y;
        v0 = fma(s, (float)(p & 0xFu), b);
        v1 = fma(s, (float)(p >> 4), b);
    }
}

// Helper: store one KV head vector (D=64) across 32 SIMD lanes (2 dims/lane: lane & lane+32)
inline void store_kv_head_d64(
    device uchar* kv_buf,
    device half2* kv_scales,
    uint64_t head_slot_idx,
    uint kv_mode,
    uint lane,
    float v0,
    float v1
) {
    if (kv_mode == KV_MODE_BF16) {
        device bfloat* ptr = (device bfloat*)kv_buf + head_slot_idx * 64ull;
        ptr[lane] = (bfloat)v0;
        ptr[lane + 32u] = (bfloat)v1;
    } else if (kv_mode == KV_MODE_FP8) {
        device uchar* ptr = kv_buf + head_slot_idx * 64ull;
        ptr[lane] = float_to_fp8_e4m3(v0);
        ptr[lane + 32u] = float_to_fp8_e4m3(v1);
    } else {
        float mn = simd_min(min(v0, v1));
        float mx = simd_max(max(v0, v1));
        float range = mx - mn;
        float scale = range * (1.0f / 15.0f);
        float inv_scale = (range > 1e-12f) ? (15.0f / range) : 0.0f;
        uint q0 = (uint)clamp(rint((v0 - mn) * inv_scale), 0.0f, 15.0f);
        uint q1 = (uint)clamp(rint((v1 - mn) * inv_scale), 0.0f, 15.0f);
        device uchar* ptr = kv_buf + head_slot_idx * 32ull;
        ptr[lane] = (uchar)(q0 | (q1 << 4));
        if (lane == 0u) {
            kv_scales[head_slot_idx] = half2((half)scale, (half)mn);
        }
    }
}

// Phase 6B-1 Lever P6-L9/P6-L10a: Unified paged global (64-tok page) & per-slot SWA KV head_slot index.
// - is_sliding == 0 (full NoPE layers): [phys_page, HK, 64, D] via page_table[slot_id * max_pages_per_seq + (pos >> 6)]
// - is_sliding != 0 (SWA-2048 layers):  [slot_id, HK, kv_capacity, D] with ring modulo pos % kv_capacity
inline uint64_t paged_kv_head_slot(
    device const uint32_t* page_table,
    uint slot_id,
    uint pos,
    uint kh,
    uint HK,
    uint kv_capacity,
    uint is_sliding,
    uint max_pages_per_seq
) {
    if (is_sliding != 0u) {
        uint ring_pos = pos % kv_capacity;
        return ((uint64_t)slot_id * (uint64_t)HK + (uint64_t)kh) * (uint64_t)kv_capacity + (uint64_t)ring_pos;
    } else {
        uint phys_page = page_table[(uint64_t)slot_id * (uint64_t)max_pages_per_seq + (uint64_t)(pos >> 6)];
        return ((uint64_t)phys_page * (uint64_t)HK + (uint64_t)kh) * 64ull + (uint64_t)(pos & 63u);
    }
}

#endif // MUSE_SPARK_COMMON_METAL
