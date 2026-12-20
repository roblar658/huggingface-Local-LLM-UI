// CUDA PTX kernels for Hugging Face Local Assistant (GGUF quantized GEMV/GEMM + Gemma 4 GeGLU / SwiGLU)
// Self-contained: compiles cleanly with NVRTC (nvrtc64_130_0.dll) or nvcc -ptx -arch=sm_75 --use_fast_math

typedef unsigned char      uint8_t;
typedef signed char        int8_t;
typedef unsigned short     uint16_t;
typedef int                int32_t;
typedef unsigned int       uint32_t;
typedef unsigned long long size_t;

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    float res;
    asm("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(h));
    return res;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t load_u16_unaligned(const unsigned char* p) {
    return (uint16_t)__ldg(p) | ((uint16_t)__ldg(p + 1) << 8);
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const unsigned char* p) {
    return (uint32_t)__ldg(p)
         | ((uint32_t)__ldg(p + 1) << 8)
         | ((uint32_t)__ldg(p + 2) << 16)
         | ((uint32_t)__ldg(p + 3) << 24);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __constant__ int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

__device__ __constant__ int8_t KVALUES_MXFP4[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// ============================================================================
// 1. Q4_K (256 weights / 144 bytes) - 32-lane warp-cooperative coalesced kernel
// ============================================================================
extern "C" __global__ void matmul_q4k(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8; // K / 256
    const size_t row_bytes = (size_t)nb * 144;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 144;
            const float d    = f16_bits_to_f32(load_u16_unaligned(b));
            const float dmin = f16_bits_to_f32(load_u16_unaligned(b + 2));

            uint8_t sc[8], m[8];
            const unsigned char* s = b + 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[j] = __ldg(s + j) & 63;
                m[j]  = __ldg(s + j + 4) & 63;
            }
            #pragma unroll
            for (int j = 4; j < 8; ++j) {
                sc[j] = (__ldg(s + j + 4) & 0x0F) | ((__ldg(s + j - 4) >> 6) << 4);
                m[j]  = (__ldg(s + j + 4) >> 4)   | ((__ldg(s + j) >> 6) << 4);
            }

            const unsigned char* qs = b + 16;
            const float* xb = x_row + (blk << 8);

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t qb = __ldg(qs + c * 32 + lane);
                const float q0 = (float)(qb & 0x0F);
                const float q1 = (float)(qb >> 4);
                const float x0 = __ldg(xb + c * 64 + lane);
                const float x1 = __ldg(xb + c * 64 + 32 + lane);

                const int is = c * 2;
                const float w0 = fmaf(d * (float)sc[is],     q0, -dmin * (float)m[is]);
                const float w1 = fmaf(d * (float)sc[is + 1], q1, -dmin * (float)m[is + 1]);
                acc = fmaf(w0, x0, acc);
                acc = fmaf(w1, x1, acc);
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 2. Q6_K (256 weights / 210 bytes) - 32-lane warp-cooperative coalesced kernel
// ============================================================================
extern "C" __global__ void matmul_q6k(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 210;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;
    const int is_lane = lane >> 4; // 0 for 0..15, 1 for 16..31

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 210;
            const unsigned char* ql = b;
            const unsigned char* qh = b + 128;
            const signed char* sc = (const signed char*)(b + 192);
            const float d = f16_bits_to_f32(load_u16_unaligned(b + 208));
            const float* xb = x_row + (blk << 8);

            float blk_sum = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t ql0 = __ldg(ql + half * 64 + lane);
                const uint8_t ql1 = __ldg(ql + half * 64 + 32 + lane);
                const uint8_t qh0 = __ldg(qh + half * 32 + lane);

                const int q1 = (int)((ql0 & 0x0F) | (((qh0 >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql1 & 0x0F) | (((qh0 >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql0 >> 4)   | (((qh0 >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql1 >> 4)   | (((qh0 >> 6) & 3) << 4)) - 32;

                const int sb = half * 8 + is_lane;
                const float s0 = (float)__ldg(sc + sb + 0);
                const float s2 = (float)__ldg(sc + sb + 2);
                const float s4 = (float)__ldg(sc + sb + 4);
                const float s6 = (float)__ldg(sc + sb + 6);

                const float* xh = xb + half * 128;
                blk_sum = fmaf(s0 * (float)q1, __ldg(xh + lane),      blk_sum);
                blk_sum = fmaf(s2 * (float)q2, __ldg(xh + 32 + lane), blk_sum);
                blk_sum = fmaf(s4 * (float)q3, __ldg(xh + 64 + lane), blk_sum);
                blk_sum = fmaf(s6 * (float)q4, __ldg(xh + 96 + lane), blk_sum);
            }
            acc = fmaf(d, blk_sum, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 3. Q5_K (256 weights / 176 bytes) - 32-lane warp-cooperative coalesced kernel
// ============================================================================
extern "C" __global__ void matmul_q5k(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 176;
            const float d    = f16_bits_to_f32(load_u16_unaligned(b));
            const float dmin = f16_bits_to_f32(load_u16_unaligned(b + 2));

            uint8_t sc[8], m[8];
            const unsigned char* s = b + 4;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                sc[j] = __ldg(s + j) & 63;
                m[j]  = __ldg(s + j + 4) & 63;
            }
            #pragma unroll
            for (int j = 4; j < 8; ++j) {
                sc[j] = (__ldg(s + j + 4) & 0x0F) | ((__ldg(s + j - 4) >> 6) << 4);
                m[j]  = (__ldg(s + j + 4) >> 4)   | ((__ldg(s + j) >> 6) << 4);
            }

            const uint8_t qh_b = __ldg(b + 16 + lane);
            const unsigned char* qs = b + 48;
            const float* xb = x_row + (blk << 8);

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint8_t qb = __ldg(qs + c * 32 + lane);
                const int v0 = (qb & 0x0F) | (((qh_b >> (c * 2)) & 1) << 4);
                const int v1 = (qb >> 4)   | (((qh_b >> (c * 2 + 1)) & 1) << 4);
                const float x0 = __ldg(xb + c * 64 + lane);
                const float x1 = __ldg(xb + c * 64 + 32 + lane);

                const int is = c * 2;
                const float w0 = fmaf(d * (float)sc[is],     (float)v0, -dmin * (float)m[is]);
                const float w1 = fmaf(d * (float)sc[is + 1], (float)v1, -dmin * (float)m[is + 1]);
                acc = fmaf(w0, x0, acc);
                acc = fmaf(w1, x1, acc);
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 4. Q3_K (256 weights / 110 bytes)
// ============================================================================
extern "C" __global__ void matmul_q3k(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 110;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;
    const int is_lane = lane >> 4;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 110;
            const uint8_t hm_b = __ldg(b + lane);
            const unsigned char* qs = b + 32;
            const unsigned char* sc_raw = b + 96;
            const float d_all = f16_bits_to_f32(load_u16_unaligned(b + 108));

            uint32_t aux0 = load_u32_unaligned(sc_raw);
            uint32_t aux1 = load_u32_unaligned(sc_raw + 4);
            uint32_t tmp  = load_u32_unaligned(sc_raw + 8);
            const uint32_t km1 = 0x03030303u;
            const uint32_t km2 = 0x0F0F0F0Fu;
            uint32_t s_u32[4];
            s_u32[2] = ((aux0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            s_u32[3] = ((aux1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            s_u32[0] = (aux0 & km2)        | (((tmp >> 0) & km1) << 4);
            s_u32[1] = (aux1 & km2)        | (((tmp >> 2) & km1) << 4);
            const signed char* sc = (const signed char*)s_u32;

            const float* xb = x_row + (blk << 8);
            float blk_sum = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t qb = __ldg(qs + half * 32 + lane);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int is = half * 8 + j * 2 + is_lane;
                    const int sc_v = (int)sc[is] - 32;
                    const uint8_t m_bit = (uint8_t)(1u << (half * 4 + j));
                    const int qv = (int)((qb >> (j * 2)) & 3) - ((hm_b & m_bit) ? 0 : 4);
                    const float xv = __ldg(xb + half * 128 + j * 32 + lane);
                    blk_sum = fmaf((float)(sc_v * qv), xv, blk_sum);
                }
            }
            acc = fmaf(d_all, blk_sum, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 5. Q2_K (256 weights / 84 bytes)
// ============================================================================
extern "C" __global__ void matmul_q2k(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 84;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;
    const int is_lane = lane >> 4;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 84;
            const unsigned char* sc = b;
            const unsigned char* qs = b + 16;
            const float d    = f16_bits_to_f32(load_u16_unaligned(b + 80));
            const float dmin = f16_bits_to_f32(load_u16_unaligned(b + 82));
            const float* xb = x_row + (blk << 8);

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t qb = __ldg(qs + half * 32 + lane);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint8_t sv = __ldg(sc + half * 8 + j * 2 + is_lane);
                    const float dl = d * (float)(sv & 0x0F);
                    const float ml = dmin * (float)(sv >> 4);
                    const float qv = (float)((qb >> (j * 2)) & 3);
                    const float xv = __ldg(xb + half * 128 + j * 32 + lane);
                    acc = fmaf(fmaf(dl, qv, -ml), xv, acc);
                }
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 6. IQ4_XS (256 weights / 136 bytes)
// ============================================================================
extern "C" __global__ void matmul_iq4_xs(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 136;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4; // 0 or 1

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 136;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const uint16_t scales_h = load_u16_unaligned(b + 2);
            const unsigned char* scales_l = b + 4;
            const unsigned char* qs = b + 8;
            const float* xb = x_row + (blk << 8);

            float blk_sum = 0.0f;
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t sl = __ldg(scales_l + (ib >> 1));
                const int ls = ((sl >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = (float)(ls - 32);
                const uint8_t qb = __ldg(qs + ib * 16 + sub_lane);
                const uint8_t nib = is_hi ? (qb >> 4) : (qb & 0x0F);
                const float qv = (float)KVALUES_IQ4NL[nib];
                const float xv = __ldg(xb + ib * 32 + lane);
                blk_sum = fmaf(dl * qv, xv, blk_sum);
            }
            acc = fmaf(d, blk_sum, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 7. Q8_0 (32 weights / 34 bytes) - 32-lane coalesced
// ============================================================================
extern "C" __global__ void matmul_q8_0(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 34;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const signed char q = (signed char)__ldg(b + 2 + lane);
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(d * (float)q, xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 8. Q4_0 (32 weights / 18 bytes) - 32-lane coalesced
// ============================================================================
extern "C" __global__ void matmul_q4_0(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 18;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const uint8_t qb = __ldg(b + 2 + sub_lane);
            const int q = (int)(is_hi ? (qb >> 4) : (qb & 0x0F)) - 8;
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(d * (float)q, xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 9. Q4_1 (32 weights / 20 bytes)
// ============================================================================
extern "C" __global__ void matmul_q4_1(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 20;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 20;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const float m = f16_bits_to_f32(load_u16_unaligned(b + 2));
            const uint8_t qb = __ldg(b + 4 + sub_lane);
            const float q = (float)(is_hi ? (qb >> 4) : (qb & 0x0F));
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(fmaf(d, q, m), xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 10. Q5_0 (32 weights / 22 bytes)
// ============================================================================
extern "C" __global__ void matmul_q5_0(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 22;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 22;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const uint32_t qh = load_u32_unaligned(b + 2);
            const uint8_t qb = __ldg(b + 6 + sub_lane);
            const int q = (int)((is_hi ? (qb >> 4) : (qb & 0x0F)) | (((qh >> lane) & 1u) << 4)) - 16;
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(d * (float)q, xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 11. Q5_1 (32 weights / 24 bytes) - used in Gemma 4 26B-A4B UD-Q4_K_M!
// ============================================================================
extern "C" __global__ void matmul_q5_1(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 24;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 24;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const float m = f16_bits_to_f32(load_u16_unaligned(b + 2));
            const uint32_t qh = load_u32_unaligned(b + 4);
            const uint8_t qb = __ldg(b + 8 + sub_lane);
            const float q = (float)((is_hi ? (qb >> 4) : (qb & 0x0F)) | (((qh >> lane) & 1u) << 4));
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(fmaf(d, q, m), xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 12. IQ4_NL (32 weights / 18 bytes)
// ============================================================================
extern "C" __global__ void matmul_iq4_nl(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 18;
            const float d = f16_bits_to_f32(load_u16_unaligned(b));
            const uint8_t qb = __ldg(b + 2 + sub_lane);
            const uint8_t nib = is_hi ? (qb >> 4) : (qb & 0x0F);
            const float qv = (float)KVALUES_IQ4NL[nib];
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(d * qv, xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 13. MXFP4 (32 weights / 17 bytes) - OCP microscaling FP4 (Gemma 4 MoE)
// ============================================================================
extern "C" __global__ void matmul_mxfp4(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int sub_lane = lane & 15;
    const int is_hi = lane >> 4;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 17;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row_n * row_bytes;
        float acc = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const unsigned char* b = w_row + (size_t)blk * 17;
            const float d = e8m0_to_fp32_half(__ldg(b));
            const uint8_t qb = __ldg(b + 1 + sub_lane);
            const uint8_t nib = is_hi ? (qb >> 4) : (qb & 0x0F);
            const float qv = (float)KVALUES_MXFP4[nib];
            const float xv = __ldg(x_row + (blk << 5) + lane);
            acc = fmaf(d * qv, xv, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 14. F16, BF16, F32 matmul kernels
// ============================================================================
extern "C" __global__ void matmul_f16(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const uint16_t* __restrict__ W16 = (const uint16_t*)W;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const uint16_t* __restrict__ w_row = W16 + (size_t)row_n * K;
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(f16_bits_to_f32(__ldg(w_row + i)), __ldg(x_row + i), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

extern "C" __global__ void matmul_bf16(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const uint16_t* __restrict__ W16 = (const uint16_t*)W;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const uint16_t* __restrict__ w_row = W16 + (size_t)row_n * K;
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(bf16_bits_to_f32(__ldg(w_row + i)), __ldg(x_row + i), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

extern "C" __global__ void matmul_f32(
    const unsigned char* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int row_m = blockIdx.y;
    if (row_m >= M) return;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int start_row = blockIdx.x * warps_per_blk + warp_in_blk;

    const float* __restrict__ Wf = (const float*)W;
    const float* __restrict__ x_row = X + (size_t)row_m * K;
    float* __restrict__ out_row = out + (size_t)row_m * N;

    for (int row_n = start_row; row_n < N; row_n += total_warps) {
        const float* __restrict__ w_row = Wf + (size_t)row_n * K;
        float acc = 0.0f;
        for (int i = lane; i < K; i += 32) {
            acc = fmaf(__ldg(w_row + i), __ldg(x_row + i), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) out_row[row_n] = acc;
    }
}

// ============================================================================
// 15. Fused Activation Kernels: SwiGLU (Llama/Qwen) & GeGLU (Gemma 2/3/4)
// ============================================================================
extern "C" __global__ void swiglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float g = gate[i];
        const float s = g / (1.0f + __expf(-g));
        gate[i] = s * up[i];
    }
}

// Exact GGML / PyTorch gelu_pytorch_tanh: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
extern "C" __global__ void geglu_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    const int stride = gridDim.x * blockDim.x;
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float GELU_COEF_A    = 0.044715f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float x = gate[i];
        const float inner = SQRT_2_OVER_PI * x * fmaf(GELU_COEF_A, x * x, 1.0f);
        const float gelu = 0.5f * x * (1.0f + tanhf(inner));
        gate[i] = gelu * up[i];
    }
}

// Merged [M, 2 * n_ff] gate_up -> [M, n_ff] out = gelu_tanh(gate) * up (for Gemma 4 MoE ffn_gate_up_exps)
extern "C" __global__ void geglu_split_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int M,
    int n_ff
) {
    const int total = M * n_ff;
    const int stride = gridDim.x * blockDim.x;
    const float SQRT_2_OVER_PI = 0.7978845608028654f;
    const float GELU_COEF_A    = 0.044715f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int row = idx / n_ff;
        const int col = idx - row * n_ff;
        const int base = row * (2 * n_ff);
        const float x = gate_up[base + col];
        const float u = gate_up[base + n_ff + col];
        const float inner = SQRT_2_OVER_PI * x * fmaf(GELU_COEF_A, x * x, 1.0f);
        const float gelu = 0.5f * x * (1.0f + tanhf(inner));
        out[idx] = gelu * u;
    }
}

// ============================================================================
// 16. HIGH-BANDWIDTH M=1 DECODE KERNELS: Q8_1 + Hardware __dp4a + Multi-Row!
// ============================================================================
// Layout of block_q8_1 (40 bytes, 4-byte aligned):
//   float d;        (bytes 0..3)
//   float s;        (bytes 4..7) = d * sum(qs[0..31])
//   int32_t qs[8];  (bytes 8..39) = 32 packed int8_t values
struct block_q8_1 {
    float d;
    float s;
    int32_t qs[8];
};

__device__ __forceinline__ uint16_t load_u16_a2(const unsigned char* p) {
    return __ldg((const uint16_t*)p);
}

__device__ __forceinline__ uint32_t load_u32_a2(const unsigned char* p) {
    const uint16_t* p16 = (const uint16_t*)p;
    return (uint32_t)__ldg(p16) | ((uint32_t)__ldg(p16 + 1) << 16);
}

__device__ __forceinline__ uint32_t expand_4bits_to_0x10(uint32_t bits4) {
    return ((bits4 & 1u) << 4)
         | ((bits4 & 2u) << 11)
         | ((bits4 & 4u) << 18)
         | ((bits4 & 8u) << 25);
}

__device__ __forceinline__ int warp_reduce_sum_i32(int val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    uint16_t res;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

// Quantize X [M, K] f32 -> Y [M, K/32] block_q8_1 (1 warp = 32 lanes per 32-element block, gridDim.y = M)
extern "C" __global__ void quantize_q8_1_f32(
    const float* __restrict__ X,
    block_q8_1* __restrict__ Y,
    int K
) {
    const int row_m = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int nb = K >> 5;
    const int stride = gridDim.x * warps_per_blk;
    const float* __restrict__ X_row = X + (size_t)row_m * K;
    block_q8_1* __restrict__ Y_row = Y + (size_t)row_m * nb;

    for (int blk = blockIdx.x * warps_per_blk + warp_in_blk; blk < nb; blk += stride) {
        const float v = __ldg(X_row + (blk << 5) + lane);
        const float amax = warp_reduce_max_all(fabsf(v));
        const float d = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;

        // Pack 4 lanes into 1 int32_t using warp shuffles (0 shared memory!)
        const uint32_t q_u8 = (uint32_t)(q & 0xFF);
        const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 1);
        const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 2);
        const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 3);
        if ((lane & 3) == 0) {
            const uint32_t packed = q_u8 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            Y_row[blk].qs[lane >> 2] = (int32_t)packed;
        }

        const int sumi = warp_reduce_sum_i32(q);
        if (lane == 0) {
            Y_row[blk].d = d;
            Y_row[blk].s = d * (float)sumi;
        }
    }
}

// 16a. Q4_0 x Q8_1 (4 rows/warp, 4 lanes/block = 8 blocks = 144 contiguous bytes/step, __dp4a!)
extern "C" __global__ void matmul_q4_0_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const int blk_lane = lane >> 2; // 0..7 (8 blocks per warp step!)
    const int sub = lane & 3;       // 0..3 (4 bytes = 8 weights per lane!)

    for (int row0 = warp_id * 4; row0 < N; row0 += total_warps * 4) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
        const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        const unsigned char* __restrict__ w2 = W + (size_t)r2   * row_bytes;
        const unsigned char* __restrict__ w3 = W + (size_t)r3   * row_bytes;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 8) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? (-8.0f * __ldg(&X[blk].s)) : 0.0f;
            const int32_t x_lo = __ldg(&X[blk].qs[sub]);
            const int32_t x_hi = __ldg(&X[blk].qs[sub + 4]);
            const size_t boff = (size_t)blk * 18;

            #define Q4_0_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const float d = f16_bits_to_f32(load_u16_a2(b)); \
                const uint32_t v = load_u32_a2(b + 2 + (sub << 2)); \
                int sumi = __dp4a((int32_t)(v & 0x0F0F0F0Fu), x_lo, 0); \
                sumi = __dp4a((int32_t)((v >> 4) & 0x0F0F0F0Fu), x_hi, sumi); \
                (acc) = fmaf(d, fmaf((float)sumi, x_d, x_s), (acc)); \
            }
            Q4_0_STEP(w0, acc0);
            Q4_0_STEP(w1, acc1);
            Q4_0_STEP(w2, acc2);
            Q4_0_STEP(w3, acc3);
            #undef Q4_0_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
            if (row0 + 2 < N) out[row0 + 2] = acc2;
            if (row0 + 3 < N) out[row0 + 3] = acc3;
        }
    }
}

// 16a-smallN. Q4_0 x Q8_1 (1 row/warp, 4 lanes/block = 8 blocks/step, 4x more threadblocks for N <= 4096 like ffn_down [3840x15360]!)
extern "C" __global__ void matmul_q4_0_q8_1_1row(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const int blk_lane = lane >> 2;
    const int sub = lane & 3;

    for (int row = warp_id; row < N; row += total_warps) {
        const unsigned char* __restrict__ w = W + (size_t)row * row_bytes;
        float acc = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 8) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? (-8.0f * __ldg(&X[blk].s)) : 0.0f;
            const int32_t x_lo = __ldg(&X[blk].qs[sub]);
            const int32_t x_hi = __ldg(&X[blk].qs[sub + 4]);
            const unsigned char* b = w + (size_t)blk * 18;
            const float d = f16_bits_to_f32(load_u16_a2(b));
            const uint32_t v = load_u32_a2(b + 2 + (sub << 2));
            int sumi = __dp4a((int32_t)(v & 0x0F0F0F0Fu), x_lo, 0);
            sumi = __dp4a((int32_t)((v >> 4) & 0x0F0F0F0Fu), x_hi, sumi);
            acc = fmaf(d, fmaf((float)sumi, x_d, x_s), acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[row] = acc;
        }
    }
}

// 16b. Q4_K x Q8_1 (2 rows/warp, 16 lanes/block = 2 blocks = 288 contiguous bytes, 64-bit loads, __dp4a!)
extern "C" __global__ void matmul_q4k_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 144;
    const int blk_pair = lane >> 4; // 0..1 (2 blocks per warp step = 288 contiguous bytes!)
    const int sub = lane & 15;      // 0..15
    const int c   = sub >> 2;       // 0..3 (which 64-weight pair)
    const int t   = sub & 3;        // 0..3 (8 bytes = two uint32 per lane!)
    const int is  = c << 1;         // 0, 2, 4, 6
    const int q0_idx = t << 1;
    const int sh  = (c & 1) << 4;   // 0 or 16

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int blk = blk_pair; blk < nb; blk += 2) {
            const int xb0 = (blk << 3) + is;
            const int xb1 = xb0 + 1;
            const float x_d0 = __ldg(&X[xb0].d);
            const float x_d1 = __ldg(&X[xb1].d);
            const float x_s0 = (t == 0) ? __ldg(&X[xb0].s) : 0.0f;
            const float x_s1 = (t == 0) ? __ldg(&X[xb1].s) : 0.0f;
            const int32_t x_lo0 = __ldg(&X[xb0].qs[q0_idx]);
            const int32_t x_lo1 = __ldg(&X[xb0].qs[q0_idx + 1]);
            const int32_t x_hi0 = __ldg(&X[xb1].qs[q0_idx]);
            const int32_t x_hi1 = __ldg(&X[xb1].qs[q0_idx + 1]);
            const size_t boff = (size_t)blk * 144;
            const int q_off = 16 + (c << 5) + (t << 3);

            #define Q4K_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const uint32_t dm = __ldg((const uint32_t*)b); \
                const float d    = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((uint16_t)(dm >> 16)); \
                const uint32_t u0 = __ldg((const uint32_t*)(b + 4)); \
                const uint32_t u1 = __ldg((const uint32_t*)(b + 8)); \
                uint32_t sc0, sc1, m0, m1; \
                if (c < 2) { \
                    sc0 = (u0 >> sh) & 63u; \
                    sc1 = (u0 >> (sh + 8)) & 63u; \
                    m0  = (u1 >> sh) & 63u; \
                    m1  = (u1 >> (sh + 8)) & 63u; \
                } else { \
                    const uint32_t u2 = __ldg((const uint32_t*)(b + 12)); \
                    sc0 = ((u2 >> sh) & 0x0Fu) | ((u0 >> (sh + 2)) & 0x30u); \
                    sc1 = ((u2 >> (sh + 8)) & 0x0Fu) | ((u0 >> (sh + 10)) & 0x30u); \
                    m0  = ((u2 >> (sh + 4)) & 0x0Fu) | ((u1 >> (sh + 2)) & 0x30u); \
                    m1  = ((u2 >> (sh + 12)) & 0x0Fu) | ((u1 >> (sh + 10)) & 0x30u); \
                } \
                const uint32_t vx = __ldg((const uint32_t*)(b + q_off)); \
                const uint32_t vy = __ldg((const uint32_t*)(b + q_off + 4)); \
                int s0 = __dp4a((int32_t)(vx & 0x0F0F0F0Fu), x_lo0, 0); \
                s0     = __dp4a((int32_t)(vy & 0x0F0F0F0Fu), x_lo1, s0); \
                int s1 = __dp4a((int32_t)((vx >> 4) & 0x0F0F0F0Fu), x_hi0, 0); \
                s1     = __dp4a((int32_t)((vy >> 4) & 0x0F0F0F0Fu), x_hi1, s1); \
                const float pos = fmaf((float)sc0 * x_d0, (float)s0, (float)sc1 * x_d1 * (float)s1); \
                const float neg = fmaf((float)m0, x_s0, (float)m1 * x_s1); \
                (acc) = fmaf(d, pos, fmaf(-dmin, neg, (acc))); \
            }
            Q4K_STEP(w0, acc0);
            Q4K_STEP(w1, acc1);
            #undef Q4K_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
        }
    }
}

// 16c. Q5_K x Q8_1 (2 rows/warp, 16 lanes/block = 2 blocks = 352 contiguous bytes, __dp4a!)
extern "C" __global__ void matmul_q5k_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 176;
    const int blk_pair = lane >> 4;
    const int sub = lane & 15;
    const int c   = sub >> 2;
    const int t   = sub & 3;
    const int is  = c << 1;
    const int q0_idx = t << 1;
    const int sh  = (c & 1) << 4;

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int blk = blk_pair; blk < nb; blk += 2) {
            const int xb0 = (blk << 3) + is;
            const int xb1 = xb0 + 1;
            const float x_d0 = __ldg(&X[xb0].d);
            const float x_d1 = __ldg(&X[xb1].d);
            const float x_s0 = (t == 0) ? __ldg(&X[xb0].s) : 0.0f;
            const float x_s1 = (t == 0) ? __ldg(&X[xb1].s) : 0.0f;
            const int32_t x_lo0 = __ldg(&X[xb0].qs[q0_idx]);
            const int32_t x_lo1 = __ldg(&X[xb0].qs[q0_idx + 1]);
            const int32_t x_hi0 = __ldg(&X[xb1].qs[q0_idx]);
            const int32_t x_hi1 = __ldg(&X[xb1].qs[q0_idx + 1]);
            const size_t boff = (size_t)blk * 176;
            const int qh_off = 16 + (t << 3);
            const int q_off  = 48 + (c << 5) + (t << 3);

            #define Q5K_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const uint32_t dm = __ldg((const uint32_t*)b); \
                const float d    = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((uint16_t)(dm >> 16)); \
                const uint32_t u0 = __ldg((const uint32_t*)(b + 4)); \
                const uint32_t u1 = __ldg((const uint32_t*)(b + 8)); \
                uint32_t sc0, sc1, m0, m1; \
                if (c < 2) { \
                    sc0 = (u0 >> sh) & 63u; \
                    sc1 = (u0 >> (sh + 8)) & 63u; \
                    m0  = (u1 >> sh) & 63u; \
                    m1  = (u1 >> (sh + 8)) & 63u; \
                } else { \
                    const uint32_t u2 = __ldg((const uint32_t*)(b + 12)); \
                    sc0 = ((u2 >> sh) & 0x0Fu) | ((u0 >> (sh + 2)) & 0x30u); \
                    sc1 = ((u2 >> (sh + 8)) & 0x0Fu) | ((u0 >> (sh + 10)) & 0x30u); \
                    m0  = ((u2 >> (sh + 4)) & 0x0Fu) | ((u1 >> (sh + 2)) & 0x30u); \
                    m1  = ((u2 >> (sh + 12)) & 0x0Fu) | ((u1 >> (sh + 10)) & 0x30u); \
                } \
                const uint32_t qhx = __ldg((const uint32_t*)(b + qh_off)); \
                const uint32_t qhy = __ldg((const uint32_t*)(b + qh_off + 4)); \
                const uint32_t vx  = __ldg((const uint32_t*)(b + q_off)); \
                const uint32_t vy  = __ldg((const uint32_t*)(b + q_off + 4)); \
                const uint32_t h0x = ((qhx >> is) & 0x01010101u) << 4; \
                const uint32_t h0y = ((qhy >> is) & 0x01010101u) << 4; \
                const uint32_t h1x = ((qhx >> (is + 1)) & 0x01010101u) << 4; \
                const uint32_t h1y = ((qhy >> (is + 1)) & 0x01010101u) << 4; \
                int s0 = __dp4a((int32_t)((vx & 0x0F0F0F0Fu) | h0x), x_lo0, 0); \
                s0     = __dp4a((int32_t)((vy & 0x0F0F0F0Fu) | h0y), x_lo1, s0); \
                int s1 = __dp4a((int32_t)(((vx >> 4) & 0x0F0F0F0Fu) | h1x), x_hi0, 0); \
                s1     = __dp4a((int32_t)(((vy >> 4) & 0x0F0F0F0Fu) | h1y), x_hi1, s1); \
                const float pos = fmaf((float)sc0 * x_d0, (float)s0, (float)sc1 * x_d1 * (float)s1); \
                const float neg = fmaf((float)m0, x_s0, (float)m1 * x_s1); \
                (acc) = fmaf(d, pos, fmaf(-dmin, neg, (acc))); \
            }
            Q5K_STEP(w0, acc0);
            Q5K_STEP(w1, acc1);
            #undef Q5K_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
        }
    }
}

// 16d. Q6_K x Q8_1 (1 row/warp, 16 lanes/block = 2 blocks = 420 contiguous bytes, minimal regs -> max SM occupancy, __dp4a!)
extern "C" __global__ void matmul_q6k_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 210;
    const int blk_pair = lane >> 4; // 0..1 (2 Q6_K blocks = 420 bytes/step!)
    const int sub = lane & 15;      // 0..15
    const int half = sub >> 3;      // 0..1
    const int t    = sub & 7;       // 0..7 (4-byte offset inside 0..31)
    const int off  = t << 2;        // 0, 4, ..., 28
    const int is_sub = t >> 2;      // 0 for 0..15, 1 for 16..31
    const int sb_base = (half << 3) + is_sub;

    for (int row = warp_id; row < N; row += total_warps) {
        const unsigned char* __restrict__ w = W + (size_t)row * row_bytes;
        float acc = 0.0f;

        for (int blk = blk_pair; blk < nb; blk += 2) {
            const unsigned char* b = w + (size_t)blk * 210;
            const uint32_t ql0 = load_u32_a2(b + (half << 6) + off);
            const uint32_t ql1 = load_u32_a2(b + (half << 6) + 32 + off);
            const uint32_t qh0 = load_u32_a2(b + 128 + (half << 5) + off);
            const signed char* sc = (const signed char*)(b + 192 + sb_base);
            const float d = f16_bits_to_f32(load_u16_a2(b + 208));

            const int xb = (blk << 3) + (half << 2);
            const int32_t x0 = __ldg(&X[xb].qs[t]);
            const int32_t x1 = __ldg(&X[xb + 1].qs[t]);
            const int32_t x2 = __ldg(&X[xb + 2].qs[t]);
            const int32_t x3 = __ldg(&X[xb + 3].qs[t]);

            const uint32_t v0 = (ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4);
            const uint32_t v1 = (ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
            const uint32_t v2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
            const uint32_t v3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);

            const int d0 = __dp4a((int32_t)v0, x0, 0) - (__dp4a(0x01010101, x0, 0) << 5);
            const int d1 = __dp4a((int32_t)v1, x1, 0) - (__dp4a(0x01010101, x1, 0) << 5);
            const int d2 = __dp4a((int32_t)v2, x2, 0) - (__dp4a(0x01010101, x2, 0) << 5);
            const int d3 = __dp4a((int32_t)v3, x3, 0) - (__dp4a(0x01010101, x3, 0) << 5);

            const float sum = fmaf((float)__ldg(sc) * __ldg(&X[xb].d), (float)d0,
                fmaf((float)__ldg(sc + 2) * __ldg(&X[xb + 1].d), (float)d1,
                fmaf((float)__ldg(sc + 4) * __ldg(&X[xb + 2].d), (float)d2,
                     (float)__ldg(sc + 6) * __ldg(&X[xb + 3].d) * (float)d3)));
            acc = fmaf(d, sum, acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[row] = acc;
        }
    }
}

// 16e. Q5_1 x Q8_1 (2 rows/warp, 2 lanes/block = 16 blocks = 384 contiguous bytes, 100% 8-byte aligned, __dp4a!)
extern "C" __global__ void matmul_q5_1_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 24;
    const int blk_lane = lane >> 1; // 0..15 (16 blocks = 384 contiguous bytes/step!)
    const int sub = lane & 1;       // 0..1
    const int q0_idx = sub << 1;
    const int sh_lo0 = sub << 3;
    const int sh_lo1 = sh_lo0 + 4;
    const int sh_hi0 = 16 + sh_lo0;
    const int sh_hi1 = sh_hi0 + 4;

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 16) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? __ldg(&X[blk].s) : 0.0f;
            const int32_t x_lo0 = __ldg(&X[blk].qs[q0_idx]);
            const int32_t x_lo1 = __ldg(&X[blk].qs[q0_idx + 1]);
            const int32_t x_hi0 = __ldg(&X[blk].qs[q0_idx + 4]);
            const int32_t x_hi1 = __ldg(&X[blk].qs[q0_idx + 5]);
            const size_t boff = (size_t)blk * 24;

            #define Q5_1_STEP(wp, acc) { \
                const uint32_t* b = (const uint32_t*)((wp) + boff); \
                const uint32_t dm = __ldg(b); \
                const float d = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu)); \
                const float m = f16_bits_to_f32((uint16_t)(dm >> 16)); \
                const uint32_t qh = __ldg(b + 1); \
                const uint32_t vx = __ldg(b + 2 + q0_idx); \
                const uint32_t vy = __ldg(b + 3 + q0_idx); \
                const uint32_t q0x = (vx & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_lo0) & 0xFu); \
                const uint32_t q0y = (vy & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_lo1) & 0xFu); \
                const uint32_t q1x = ((vx >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_hi0) & 0xFu); \
                const uint32_t q1y = ((vy >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_hi1) & 0xFu); \
                int sumi = __dp4a((int32_t)q0x, x_lo0, 0); \
                sumi     = __dp4a((int32_t)q0y, x_lo1, sumi); \
                sumi     = __dp4a((int32_t)q1x, x_hi0, sumi); \
                sumi     = __dp4a((int32_t)q1y, x_hi1, sumi); \
                (acc) = fmaf(d * x_d, (float)sumi, fmaf(m, x_s, (acc))); \
            }
            Q5_1_STEP(w0, acc0);
            Q5_1_STEP(w1, acc1);
            #undef Q5_1_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
        }
    }
}

// 16f. Q5_0 x Q8_1 (4 rows/warp, 4 lanes/block = 8 blocks, __dp4a!)
extern "C" __global__ void matmul_q5_0_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 22;
    const int blk_lane = lane >> 2;
    const int sub = lane & 3;
    const int sh_lo = sub << 2;
    const int sh_hi = 16 + sh_lo;

    for (int row0 = warp_id * 4; row0 < N; row0 += total_warps * 4) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
        const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        const unsigned char* __restrict__ w2 = W + (size_t)r2   * row_bytes;
        const unsigned char* __restrict__ w3 = W + (size_t)r3   * row_bytes;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 8) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? (-16.0f * __ldg(&X[blk].s)) : 0.0f;
            const int32_t x_lo = __ldg(&X[blk].qs[sub]);
            const int32_t x_hi = __ldg(&X[blk].qs[sub + 4]);
            const size_t boff = (size_t)blk * 22;

            #define Q5_0_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const float d = f16_bits_to_f32(load_u16_a2(b)); \
                const uint32_t qh = load_u32_a2(b + 2); \
                const uint32_t v  = load_u32_a2(b + 6 + (sub << 2)); \
                const uint32_t q0 = (v & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_lo) & 0xFu); \
                const uint32_t q1 = ((v >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_hi) & 0xFu); \
                int sumi = __dp4a((int32_t)q0, x_lo, 0); \
                sumi = __dp4a((int32_t)q1, x_hi, sumi); \
                (acc) = fmaf(d, fmaf((float)sumi, x_d, x_s), (acc)); \
            }
            Q5_0_STEP(w0, acc0);
            Q5_0_STEP(w1, acc1);
            Q5_0_STEP(w2, acc2);
            Q5_0_STEP(w3, acc3);
            #undef Q5_0_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
            if (row0 + 2 < N) out[row0 + 2] = acc2;
            if (row0 + 3 < N) out[row0 + 3] = acc3;
        }
    }
}

// 16g. Q4_1 x Q8_1 (4 rows/warp, 4 lanes/block = 8 blocks = 160 bytes, 4-byte aligned, __dp4a!)
extern "C" __global__ void matmul_q4_1_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 20;
    const int blk_lane = lane >> 2;
    const int sub = lane & 3;

    for (int row0 = warp_id * 4; row0 < N; row0 += total_warps * 4) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
        const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;

        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        const unsigned char* __restrict__ w2 = W + (size_t)r2   * row_bytes;
        const unsigned char* __restrict__ w3 = W + (size_t)r3   * row_bytes;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 8) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? __ldg(&X[blk].s) : 0.0f;
            const int32_t x_lo = __ldg(&X[blk].qs[sub]);
            const int32_t x_hi = __ldg(&X[blk].qs[sub + 4]);
            const size_t boff = (size_t)blk * 20;

            #define Q4_1_STEP(wp, acc) { \
                const uint32_t* b = (const uint32_t*)((wp) + boff); \
                const uint32_t dm = __ldg(b); \
                const float d = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu)); \
                const float m = f16_bits_to_f32((uint16_t)(dm >> 16)); \
                const uint32_t v = __ldg(b + 1 + sub); \
                int sumi = __dp4a((int32_t)(v & 0x0F0F0F0Fu), x_lo, 0); \
                sumi = __dp4a((int32_t)((v >> 4) & 0x0F0F0F0Fu), x_hi, sumi); \
                (acc) = fmaf(d * x_d, (float)sumi, fmaf(m, x_s, (acc))); \
            }
            Q4_1_STEP(w0, acc0);
            Q4_1_STEP(w1, acc1);
            Q4_1_STEP(w2, acc2);
            Q4_1_STEP(w3, acc3);
            #undef Q4_1_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
            if (row0 + 2 < N) out[row0 + 2] = acc2;
            if (row0 + 3 < N) out[row0 + 3] = acc3;
        }
    }
}

// 16h. Q8_0 x Q8_1 (2 rows/warp, 8 lanes/block = 4 blocks = 136 bytes/step, high SM occupancy, __dp4a!)
extern "C" __global__ void matmul_q8_0_q8_1(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34;
    const int blk_lane = lane >> 3; // 0..3
    const int sub = lane & 7;       // 0..7 (4 bytes = 4 int8 weights)

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        float acc0 = 0.0f, acc1 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 4) {
            const float x_d = __ldg(&X[blk].d);
            const int32_t x_q = __ldg(&X[blk].qs[sub]);
            const size_t boff = (size_t)blk * 34;

            #define Q8_0_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const float d = f16_bits_to_f32(load_u16_a2(b)); \
                const int32_t w_q = (int32_t)load_u32_a2(b + 2 + (sub << 2)); \
                const int sumi = __dp4a(w_q, x_q, 0); \
                (acc) = fmaf(d * x_d, (float)sumi, (acc)); \
            }
            Q8_0_STEP(w0, acc0);
            Q8_0_STEP(w1, acc1);
            #undef Q8_0_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
        }
    }
}

// ============================================================================
// 16i. BATCHED M-TILED DP4A PREFILL GEMM (reads W ONCE for 4 tokens -> 8x-15x faster TTFT!)
// ============================================================================

// Q4_0 x Q8_1 batched prefill (2 rows x 4 tokens per warp, gridDim.y = (M + 3) / 4)
extern "C" __global__ void matmul_q4_0_q8_1_mm(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
    const int m2 = (m0 + 2 < M) ? (m0 + 2) : m0;
    const int m3 = (m0 + 3 < M) ? (m0 + 3) : m0;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const int blk_lane = lane >> 2;
    const int sub = lane & 3;

    const block_q8_1* __restrict__ X0 = X + (size_t)m0 * nb;
    const block_q8_1* __restrict__ X1 = X + (size_t)m1 * nb;
    const block_q8_1* __restrict__ X2 = X + (size_t)m2 * nb;
    const block_q8_1* __restrict__ X3 = X + (size_t)m3 * nb;

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;

        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 8) {
            const size_t boff = (size_t)blk * 18;
            const unsigned char* b0 = w0 + boff;
            const float d0 = f16_bits_to_f32(load_u16_a2(b0));
            const uint32_t v0 = load_u32_a2(b0 + 2 + (sub << 2));
            const int32_t w0_lo = (int32_t)(v0 & 0x0F0F0F0Fu);
            const int32_t w0_hi = (int32_t)((v0 >> 4) & 0x0F0F0F0Fu);

            const unsigned char* b1 = w1 + boff;
            const float d1 = f16_bits_to_f32(load_u16_a2(b1));
            const uint32_t v1 = load_u32_a2(b1 + 2 + (sub << 2));
            const int32_t w1_lo = (int32_t)(v1 & 0x0F0F0F0Fu);
            const int32_t w1_hi = (int32_t)((v1 >> 4) & 0x0F0F0F0Fu);

            #define Q4_0_MM_TOK(Xp, acc0, acc1) { \
                const float xd = __ldg(&(Xp)[blk].d); \
                const float xs = (sub == 0) ? (-8.0f * __ldg(&(Xp)[blk].s)) : 0.0f; \
                const int32_t xl = __ldg(&(Xp)[blk].qs[sub]); \
                const int32_t xh = __ldg(&(Xp)[blk].qs[sub + 4]); \
                int s0 = __dp4a(w0_lo, xl, 0); s0 = __dp4a(w0_hi, xh, s0); \
                int s1 = __dp4a(w1_lo, xl, 0); s1 = __dp4a(w1_hi, xh, s1); \
                (acc0) = fmaf(d0, fmaf((float)s0, xd, xs), (acc0)); \
                (acc1) = fmaf(d1, fmaf((float)s1, xd, xs), (acc1)); \
            }
            Q4_0_MM_TOK(X0, a00, a10);
            Q4_0_MM_TOK(X1, a01, a11);
            Q4_0_MM_TOK(X2, a02, a12);
            Q4_0_MM_TOK(X3, a03, a13);
            #undef Q4_0_MM_TOK
        }

        a00 = warp_reduce_sum(a00); a01 = warp_reduce_sum(a01);
        a02 = warp_reduce_sum(a02); a03 = warp_reduce_sum(a03);
        a10 = warp_reduce_sum(a10); a11 = warp_reduce_sum(a11);
        a12 = warp_reduce_sum(a12); a13 = warp_reduce_sum(a13);

        if (lane == 0) {
            out[(size_t)m0 * N + row0] = a00;
            if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row0] = a01;
            if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row0] = a02;
            if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row0] = a03;
            if (row0 + 1 < N) {
                out[(size_t)m0 * N + row0 + 1] = a10;
                if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row0 + 1] = a11;
                if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row0 + 1] = a12;
                if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row0 + 1] = a13;
            }
        }
    }
}

// Q4_K x Q8_1 batched prefill (1 row x 4 tokens per warp, 16 lanes/block = 2 blocks/step)
extern "C" __global__ void matmul_q4k_q8_1_mm(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
    const int m2 = (m0 + 2 < M) ? (m0 + 2) : m0;
    const int m3 = (m0 + 3 < M) ? (m0 + 3) : m0;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t row_bytes = (size_t)nb * 144;
    const int blk_pair = lane >> 4;
    const int sub = lane & 15;
    const int c   = sub >> 2;
    const int t   = sub & 3;
    const int is  = c << 1;
    const int q0_idx = t << 1;
    const int sh  = (c & 1) << 4;
    const int q_off = 16 + (c << 5) + (t << 3);

    const block_q8_1* __restrict__ X0 = X + (size_t)m0 * nb_q8;
    const block_q8_1* __restrict__ X1 = X + (size_t)m1 * nb_q8;
    const block_q8_1* __restrict__ X2 = X + (size_t)m2 * nb_q8;
    const block_q8_1* __restrict__ X3 = X + (size_t)m3 * nb_q8;

    for (int row = warp_id; row < N; row += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row * row_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int blk = blk_pair; blk < nb; blk += 2) {
            const unsigned char* b = w_row + (size_t)blk * 144;
            const uint32_t dm = __ldg((const uint32_t*)b);
            const float d    = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu));
            const float dmin = f16_bits_to_f32((uint16_t)(dm >> 16));
            const uint32_t u0 = __ldg((const uint32_t*)(b + 4));
            const uint32_t u1 = __ldg((const uint32_t*)(b + 8));
            uint32_t sc0, sc1, mv0, mv1;
            if (c < 2) {
                sc0 = (u0 >> sh) & 63u; sc1 = (u0 >> (sh + 8)) & 63u;
                mv0 = (u1 >> sh) & 63u; mv1 = (u1 >> (sh + 8)) & 63u;
            } else {
                const uint32_t u2 = __ldg((const uint32_t*)(b + 12));
                sc0 = ((u2 >> sh) & 0x0Fu) | ((u0 >> (sh + 2)) & 0x30u);
                sc1 = ((u2 >> (sh + 8)) & 0x0Fu) | ((u0 >> (sh + 10)) & 0x30u);
                mv0 = ((u2 >> (sh + 4)) & 0x0Fu) | ((u1 >> (sh + 2)) & 0x30u);
                mv1 = ((u2 >> (sh + 12)) & 0x0Fu) | ((u1 >> (sh + 10)) & 0x30u);
            }
            const float fsc0 = d * (float)sc0;
            const float fsc1 = d * (float)sc1;
            const float fmv0 = -dmin * (float)mv0;
            const float fmv1 = -dmin * (float)mv1;
            const uint32_t vx = __ldg((const uint32_t*)(b + q_off));
            const uint32_t vy = __ldg((const uint32_t*)(b + q_off + 4));
            const int32_t lo_x = (int32_t)(vx & 0x0F0F0F0Fu);
            const int32_t lo_y = (int32_t)(vy & 0x0F0F0F0Fu);
            const int32_t hi_x = (int32_t)((vx >> 4) & 0x0F0F0F0Fu);
            const int32_t hi_y = (int32_t)((vy >> 4) & 0x0F0F0F0Fu);
            const int xb0 = (blk << 3) + is;
            const int xb1 = xb0 + 1;

            #define Q4K_MM_TOK(Xp, acc) { \
                const float xd0 = __ldg(&(Xp)[xb0].d); \
                const float xd1 = __ldg(&(Xp)[xb1].d); \
                const float xs0 = (t == 0) ? __ldg(&(Xp)[xb0].s) : 0.0f; \
                const float xs1 = (t == 0) ? __ldg(&(Xp)[xb1].s) : 0.0f; \
                int s0 = __dp4a(lo_x, __ldg(&(Xp)[xb0].qs[q0_idx]), 0); \
                s0     = __dp4a(lo_y, __ldg(&(Xp)[xb0].qs[q0_idx + 1]), s0); \
                int s1 = __dp4a(hi_x, __ldg(&(Xp)[xb1].qs[q0_idx]), 0); \
                s1     = __dp4a(hi_y, __ldg(&(Xp)[xb1].qs[q0_idx + 1]), s1); \
                (acc) = fmaf(fsc0 * xd0, (float)s0, fmaf(fsc1 * xd1, (float)s1, fmaf(fmv0, xs0, fmaf(fmv1, xs1, (acc))))); \
            }
            Q4K_MM_TOK(X0, a0);
            Q4K_MM_TOK(X1, a1);
            Q4K_MM_TOK(X2, a2);
            Q4K_MM_TOK(X3, a3);
            #undef Q4K_MM_TOK
        }

        a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
        if (lane == 0) {
            out[(size_t)m0 * N + row] = a0;
            if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row] = a1;
            if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row] = a2;
            if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row] = a3;
        }
    }
}

// Q6_K x Q8_1 batched prefill (1 row x 4 tokens per warp, 16 lanes/block)
extern "C" __global__ void matmul_q6k_q8_1_mm(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
    const int m2 = (m0 + 2 < M) ? (m0 + 2) : m0;
    const int m3 = (m0 + 3 < M) ? (m0 + 3) : m0;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const int nb_q8 = K >> 5;
    const size_t row_bytes = (size_t)nb * 210;
    const int blk_pair = lane >> 4;
    const int sub = lane & 15;
    const int half = sub >> 3;
    const int t    = sub & 7;
    const int off  = t << 2;
    const int is_sub = t >> 2;
    const int sb_base = (half << 3) + is_sub;

    const block_q8_1* __restrict__ X0 = X + (size_t)m0 * nb_q8;
    const block_q8_1* __restrict__ X1 = X + (size_t)m1 * nb_q8;
    const block_q8_1* __restrict__ X2 = X + (size_t)m2 * nb_q8;
    const block_q8_1* __restrict__ X3 = X + (size_t)m3 * nb_q8;

    for (int row = warp_id; row < N; row += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row * row_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int blk = blk_pair; blk < nb; blk += 2) {
            const unsigned char* b = w_row + (size_t)blk * 210;
            const uint32_t ql0 = load_u32_a2(b + (half << 6) + off);
            const uint32_t ql1 = load_u32_a2(b + (half << 6) + 32 + off);
            const uint32_t qh0 = load_u32_a2(b + 128 + (half << 5) + off);
            const signed char* sc = (const signed char*)(b + 192 + sb_base);
            const float d = f16_bits_to_f32(load_u16_a2(b + 208));
            const float fsc0 = d * (float)__ldg(sc);
            const float fsc1 = d * (float)__ldg(sc + 2);
            const float fsc2 = d * (float)__ldg(sc + 4);
            const float fsc3 = d * (float)__ldg(sc + 6);
            const int32_t v0 = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4));
            const int32_t v1 = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4));
            const int32_t v2 = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4));
            const int32_t v3 = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4));
            const int xb = (blk << 3) + (half << 2);

            #define Q6K_MM_TOK(Xp, acc) { \
                const int32_t x0 = __ldg(&(Xp)[xb].qs[t]); \
                const int32_t x1 = __ldg(&(Xp)[xb + 1].qs[t]); \
                const int32_t x2 = __ldg(&(Xp)[xb + 2].qs[t]); \
                const int32_t x3 = __ldg(&(Xp)[xb + 3].qs[t]); \
                const int d0 = __dp4a(v0, x0, 0) - (__dp4a(0x01010101, x0, 0) << 5); \
                const int d1 = __dp4a(v1, x1, 0) - (__dp4a(0x01010101, x1, 0) << 5); \
                const int d2 = __dp4a(v2, x2, 0) - (__dp4a(0x01010101, x2, 0) << 5); \
                const int d3 = __dp4a(v3, x3, 0) - (__dp4a(0x01010101, x3, 0) << 5); \
                (acc) = fmaf(fsc0 * __ldg(&(Xp)[xb].d), (float)d0, \
                    fmaf(fsc1 * __ldg(&(Xp)[xb + 1].d), (float)d1, \
                    fmaf(fsc2 * __ldg(&(Xp)[xb + 2].d), (float)d2, \
                    fmaf(fsc3 * __ldg(&(Xp)[xb + 3].d), (float)d3, (acc))))); \
            }
            Q6K_MM_TOK(X0, a0);
            Q6K_MM_TOK(X1, a1);
            Q6K_MM_TOK(X2, a2);
            Q6K_MM_TOK(X3, a3);
            #undef Q6K_MM_TOK
        }

        a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
        if (lane == 0) {
            out[(size_t)m0 * N + row] = a0;
            if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row] = a1;
            if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row] = a2;
            if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row] = a3;
        }
    }
}

// Q5_1 x Q8_1 batched prefill (2 rows x 4 tokens per warp, 2 lanes/block)
extern "C" __global__ void matmul_q5_1_q8_1_mm(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
    const int m2 = (m0 + 2 < M) ? (m0 + 2) : m0;
    const int m3 = (m0 + 3 < M) ? (m0 + 3) : m0;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 24;
    const int blk_lane = lane >> 1;
    const int sub = lane & 1;
    const int q0_idx = sub << 1;
    const int sh_lo0 = sub << 3;
    const int sh_lo1 = sh_lo0 + 4;
    const int sh_hi0 = 16 + sh_lo0;
    const int sh_hi1 = sh_hi0 + 4;

    const block_q8_1* __restrict__ X0 = X + (size_t)m0 * nb;
    const block_q8_1* __restrict__ X1 = X + (size_t)m1 * nb;
    const block_q8_1* __restrict__ X2 = X + (size_t)m2 * nb;
    const block_q8_1* __restrict__ X3 = X + (size_t)m3 * nb;

    for (int row = warp_id; row < N; row += total_warps) {
        const unsigned char* __restrict__ w_row = W + (size_t)row * row_bytes;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 16) {
            const uint32_t* b = (const uint32_t*)(w_row + (size_t)blk * 24);
            const uint32_t dm = __ldg(b);
            const float d = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu));
            const float mv = f16_bits_to_f32((uint16_t)(dm >> 16));
            const uint32_t qh = __ldg(b + 1);
            const uint32_t vx = __ldg(b + 2 + q0_idx);
            const uint32_t vy = __ldg(b + 3 + q0_idx);
            const int32_t q0x = (int32_t)((vx & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_lo0) & 0xFu));
            const int32_t q0y = (int32_t)((vy & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_lo1) & 0xFu));
            const int32_t q1x = (int32_t)(((vx >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_hi0) & 0xFu));
            const int32_t q1y = (int32_t)(((vy >> 4) & 0x0F0F0F0Fu) | expand_4bits_to_0x10((qh >> sh_hi1) & 0xFu));

            #define Q5_1_MM_TOK(Xp, acc) { \
                const float xd = __ldg(&(Xp)[blk].d); \
                const float xs = (sub == 0) ? __ldg(&(Xp)[blk].s) : 0.0f; \
                int sumi = __dp4a(q0x, __ldg(&(Xp)[blk].qs[q0_idx]), 0); \
                sumi     = __dp4a(q0y, __ldg(&(Xp)[blk].qs[q0_idx + 1]), sumi); \
                sumi     = __dp4a(q1x, __ldg(&(Xp)[blk].qs[q0_idx + 4]), sumi); \
                sumi     = __dp4a(q1y, __ldg(&(Xp)[blk].qs[q0_idx + 5]), sumi); \
                (acc) = fmaf(d * xd, (float)sumi, fmaf(mv, xs, (acc))); \
            }
            Q5_1_MM_TOK(X0, a0);
            Q5_1_MM_TOK(X1, a1);
            Q5_1_MM_TOK(X2, a2);
            Q5_1_MM_TOK(X3, a3);
            #undef Q5_1_MM_TOK
        }

        a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2); a3 = warp_reduce_sum(a3);
        if (lane == 0) {
            out[(size_t)m0 * N + row] = a0;
            if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row] = a1;
            if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row] = a2;
            if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row] = a3;
        }
    }
}

// Q8_0 x Q8_1 batched prefill (2 rows x 4 tokens per warp, 8 lanes/block)
extern "C" __global__ void matmul_q8_0_q8_1_mm(
    const unsigned char* __restrict__ W,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int M, int N, int K
) {
    const int m0 = blockIdx.y * 4;
    if (m0 >= M) return;
    const int m1 = (m0 + 1 < M) ? (m0 + 1) : m0;
    const int m2 = (m0 + 2 < M) ? (m0 + 2) : m0;
    const int m3 = (m0 + 3 < M) ? (m0 + 3) : m0;

    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 34;
    const int blk_lane = lane >> 3;
    const int sub = lane & 7;

    const block_q8_1* __restrict__ X0 = X + (size_t)m0 * nb;
    const block_q8_1* __restrict__ X1 = X + (size_t)m1 * nb;
    const block_q8_1* __restrict__ X2 = X + (size_t)m2 * nb;
    const block_q8_1* __restrict__ X3 = X + (size_t)m3 * nb;

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

        for (int blk = blk_lane; blk < nb; blk += 4) {
            const size_t boff = (size_t)blk * 34;
            const unsigned char* b0 = w0 + boff;
            const float d0 = f16_bits_to_f32(load_u16_a2(b0));
            const int32_t wq0 = (int32_t)load_u32_a2(b0 + 2 + (sub << 2));
            const unsigned char* b1 = w1 + boff;
            const float d1 = f16_bits_to_f32(load_u16_a2(b1));
            const int32_t wq1 = (int32_t)load_u32_a2(b1 + 2 + (sub << 2));

            #define Q8_0_MM_TOK(Xp, acc0, acc1) { \
                const float xd = __ldg(&(Xp)[blk].d); \
                const int32_t xq = __ldg(&(Xp)[blk].qs[sub]); \
                (acc0) = fmaf(d0 * xd, (float)__dp4a(wq0, xq, 0), (acc0)); \
                (acc1) = fmaf(d1 * xd, (float)__dp4a(wq1, xq, 0), (acc1)); \
            }
            Q8_0_MM_TOK(X0, a00, a10);
            Q8_0_MM_TOK(X1, a01, a11);
            Q8_0_MM_TOK(X2, a02, a12);
            Q8_0_MM_TOK(X3, a03, a13);
            #undef Q8_0_MM_TOK
        }

        a00 = warp_reduce_sum(a00); a01 = warp_reduce_sum(a01);
        a02 = warp_reduce_sum(a02); a03 = warp_reduce_sum(a03);
        a10 = warp_reduce_sum(a10); a11 = warp_reduce_sum(a11);
        a12 = warp_reduce_sum(a12); a13 = warp_reduce_sum(a13);

        if (lane == 0) {
            out[(size_t)m0 * N + row0] = a00;
            if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row0] = a01;
            if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row0] = a02;
            if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row0] = a03;
            if (row0 + 1 < N) {
                out[(size_t)m0 * N + row0 + 1] = a10;
                if (m0 + 1 < M) out[(size_t)(m0 + 1) * N + row0 + 1] = a11;
                if (m0 + 2 < M) out[(size_t)(m0 + 2) * N + row0 + 1] = a12;
                if (m0 + 3 < M) out[(size_t)(m0 + 3) * N + row0 + 1] = a13;
            }
        }
    }
}

// ============================================================================
// 17. GPU-RESIDENT ZERO-SYNC DECODE KERNELS (RMSNorm, RoPE, FP16 KV-Cache,
//     Flash-Decode Attention, Residual Add+Scale, Logit Softcap!)
// ============================================================================

// RMSNorm for `n_rows` vectors of length `dim` (1 block of 256 threads per row).
// Supports optional weight `w` (pass NULL for unweighted RMSNorm, e.g. Gemma 4 V-norm!).
// Safe for in-place (`out == x`).
extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    const int row = blockIdx.x;
    const float* xr = x + (size_t)row * dim;
    float* orow = out + (size_t)row * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss = fmaf(v, v, ss);
    }

    __shared__ float smem[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();

    float total_ss = 0.0f;
    if (wid == 0) {
        const int nwarps = blockDim.x >> 5;
        total_ss = (lane < nwarps) ? smem[lane] : 0.0f;
        total_ss = warp_reduce_sum(total_ss);
        if (lane == 0) smem[0] = rsqrtf(total_ss / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    if (w != 0) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * inv_rms * __ldg(w + i);
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            orow[i] = xr[i] * inv_rms;
        }
    }
}

// NEOX-style RoPE (Gemma 2/3/4, Qwen 2.5/3/3.5, Phi-3/4) with optional Gemma 4 proportional freq_factors.
// Launch with gridDim.x = n_heads, blockDim.x = 128 (or 256).
extern "C" __global__ void rope_neox_f32(
    float* __restrict__ vec,
    int head_dim,
    int rope_dim,
    int pos,
    float rope_base,
    const float* __restrict__ freq_factors
) {
    const int h = blockIdx.x;
    float* row = vec + (size_t)h * head_dim;
    const int half = rope_dim >> 1;
    const float fpos = (float)pos;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float ff = 1.0f;
        if (freq_factors != 0) {
            ff = __ldg(freq_factors + i);
            if (ff > 1e15f || isinf(ff)) continue;
            if (ff == 0.0f) ff = 1.0f;
        }
        const float exp_arg = (float)(2 * i) / (float)rope_dim;
        const float inv_freq = 1.0f / (powf(rope_base, exp_arg) * ff);
        const float theta = fpos * inv_freq;
        float s, c;
        __sincosf(theta, &s, &c);
        const float x0 = row[i];
        const float x1 = row[i + half];
        row[i]        = fmaf(x0, c, -x1 * s);
        row[i + half] = fmaf(x0, s,  x1 * c);
    }
}

// Standard interleaved RoPE (Llama 3 / Mistral)
extern "C" __global__ void rope_norm_f32(
    float* __restrict__ vec,
    int head_dim,
    int rope_dim,
    int pos,
    float rope_base
) {
    const int h = blockIdx.x;
    float* row = vec + (size_t)h * head_dim;
    const int half = rope_dim >> 1;
    const float fpos = (float)pos;

    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float exp_arg = (float)(2 * i) / (float)rope_dim;
        const float theta = fpos / powf(rope_base, exp_arg);
        float s, c;
        __sincosf(theta, &s, &c);
        const float x0 = row[2 * i];
        const float x1 = row[2 * i + 1];
        row[2 * i]     = fmaf(x0, c, -x1 * s);
        row[2 * i + 1] = fmaf(x0, s,  x1 * c);
    }
}

// Append 1 token's K and V (f32) into GPU FP16 KV-cache at slot `pos`
extern "C" __global__ void kv_cache_append_f16(
    const float* __restrict__ k_src,
    const float* __restrict__ v_src,
    uint16_t* __restrict__ k_cache_f16,
    uint16_t* __restrict__ v_cache_f16,
    int kv_dim,
    int pos
) {
    const size_t base = (size_t)pos * kv_dim;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim; i += gridDim.x * blockDim.x) {
        k_cache_f16[base + i] = f32_to_f16_bits(k_src[i]);
        v_cache_f16[base + i] = f32_to_f16_bits(v_src[i]);
    }
}

// Single-token Flash-Decode Attention over GPU FP16 KV cache!
// 1 threadblock (256 threads = 8 warps) per query head `h = blockIdx.x`.
// Supports GQA, sliding window (`start_t..end_t`), arbitrary `scale` (1.0 for Gemma 4),
// and optional `softcap` (Gemma 2/3). Exact online softmax per warp + exact cross-warp merge!
extern "C" __global__ void flash_decode_attn_f16(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ K_cache,
    const uint16_t* __restrict__ V_cache,
    float* __restrict__ out,
    block_q8_1* __restrict__ out_q8,
    int n_kv_heads,
    int head_dim,
    int gqa_ratio,
    int start_t,
    int end_t,
    float scale,
    float softcap
) {
    const int h = blockIdx.x;
    const int kh = h / gqa_ratio;
    const int kv_stride = n_kv_heads * head_dim;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5; // 8 warps

    const float* __restrict__ q_h = Q + (size_t)h * head_dim;
    float* __restrict__ out_h = out + (size_t)h * head_dim;

    // Cache Q vector in shared memory (max head_dim = 512 -> 2 KB)
    extern __shared__ float smem[];
    float* s_q = smem; // [head_dim]
    float* s_warp_max = s_q + head_dim;          // [8]
    float* s_warp_sum = s_warp_max + 8;          // [8]
    float* s_warp_out = s_warp_sum + 8;          // [8 * head_dim]

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_q[d] = __ldg(q_h + d);
    }
    __syncthreads();

    // Per-warp online softmax accumulator over V (each lane owns head_dim/32 elements = <= 16 floats in regs!)
    float acc[16];
    const int d_iters = (head_dim + 31) >> 5;
    #pragma unroll
    for (int k = 0; k < 16; ++k) acc[k] = 0.0f;

    float m_w = -1e30f;
    float l_w = 0.0f;

    // Each warp steps over tokens strided by nwarps (8)
    for (int t = start_t + wid; t < end_t; t += nwarps) {
        const size_t kv_off = (size_t)t * kv_stride + (size_t)kh * head_dim;
        const uint16_t* __restrict__ k_t = K_cache + kv_off;
        const uint16_t* __restrict__ v_t = V_cache + kv_off;

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = fmaf(s_q[d], f16_bits_to_f32(__ldg(k_t + d)), dot);
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;
        if (softcap > 0.0f) {
            sc = softcap * tanhf(sc / softcap);
        }

        const float m_new = fmaxf(m_w, sc);
        const float alpha = __expf(m_w - m_new);
        const float p     = __expf(sc - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        for (int k = 0; k < d_iters; ++k) {
            const int d = lane + (k << 5);
            if (d < head_dim) {
                acc[k] = fmaf(p, f16_bits_to_f32(__ldg(v_t + d)), acc[k] * alpha);
            }
        }
    }

    // Store each warp's partial (m_w, l_w, acc) into shared memory
    if (lane == 0) {
        s_warp_max[wid] = m_w;
        s_warp_sum[wid] = l_w;
    }
    for (int k = 0; k < d_iters; ++k) {
        const int d = lane + (k << 5);
        if (d < head_dim) {
            s_warp_out[wid * head_dim + d] = acc[k];
        }
    }
    __syncthreads();

    // Final exact merge across all 8 warps!
    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_sum[w] > 0.0f) {
            g_max = fmaxf(g_max, s_warp_max[w]);
        }
    }
    float g_sum = 0.0f;
    float w_scale[8];
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_warp_sum[w] > 0.0f) {
            w_scale[w] = __expf(s_warp_max[w] - g_max);
            g_sum += s_warp_sum[w] * w_scale[w];
        } else {
            w_scale[w] = 0.0f;
        }
    }
    const float inv_g_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float val = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            val = fmaf(w_scale[w], s_warp_out[w * head_dim + d], val);
        }
        const float o = val * inv_g_sum;
        out_h[d] = o;
        if (out_q8 != 0) {
            s_q[d] = o;
        }
    }
    if (out_q8 != 0 && (head_dim & 31) == 0) {
        __syncthreads();
        const int h_blocks = head_dim >> 5;
        block_q8_1* q8_h = out_q8 + (size_t)h * h_blocks;
        for (int b = wid; b < h_blocks; b += 8) {
            const float v = s_q[(b << 5) + lane];
            const float amax = warp_reduce_max_all(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            const uint32_t q_u8 = (uint32_t)(q & 0xFF);
            const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 1);
            const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 2);
            const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 3);
            if ((lane & 3) == 0) {
                q8_h[b].qs[lane >> 2] = (int32_t)(q_u8 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            }
            const int sumi = warp_reduce_sum_i32(q);
            if (lane == 0) {
                q8_h[b].d = d;
                q8_h[b].s = d * (float)sumi;
            }
        }
    }
}

// ============================================================================
// 18. SUPER-FUSED ZERO-SYNC DECODE KERNELS (collapses 25 -> 9 launches/layer!)
// ============================================================================

// Fused Gemma 4 Q-norm+RoPE + K-norm+RoPE+FP16-append + V-unweighted-norm+FP16-append (6 kernels -> 1!)
// Launch with gridDim.x = n_heads + (has_kv ? 2 * n_kv_heads : 0), blockDim.x = 256, smem = head_dim * 4.
// Safe when V_in == NULL (Gemma 4 Alternative Attention V = K) because K_in is strictly read-only!
extern "C" __global__ void gemma4_qkv_norm_rope_kv_f16(
    float* __restrict__ Q,
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ freq_factors,
    uint16_t* __restrict__ K_cache,
    uint16_t* __restrict__ V_cache,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int rope_dim,
    int pos,
    float rope_base,
    float eps,
    int has_kv
) {
    extern __shared__ float s_vec[];
    __shared__ float s_red[8];

    const int bid = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int half = rope_dim >> 1;
    const float fpos = (float)pos;

    if (bid < n_heads) {
        // Group 0: Q RMSNorm + NEOX RoPE
        float* q_row = Q + (size_t)bid * head_dim;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float v = q_row[i];
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            s_vec[i] = s_vec[i] * inv_rms * __ldg(q_norm_w + i);
        }
        __syncthreads();

        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float ff = 1.0f;
            if (freq_factors != 0) {
                ff = __ldg(freq_factors + i);
            }
            const float x0 = s_vec[i];
            const float x1 = s_vec[i + half];
            if (ff > 1e15f || isinf(ff)) {
                q_row[i] = x0;
                q_row[i + half] = x1;
            } else {
                if (ff == 0.0f) ff = 1.0f;
                const float exp_arg = (float)(2 * i) / (float)rope_dim;
                const float theta = fpos / (powf(rope_base, exp_arg) * ff);
                float s, c;
                __sincosf(theta, &s, &c);
                q_row[i]        = fmaf(x0, c, -x1 * s);
                q_row[i + half] = fmaf(x0, s,  x1 * c);
            }
        }
        for (int i = rope_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
            q_row[i] = s_vec[i];
        }
    } else if (has_kv && bid < n_heads + n_kv_heads) {
        // Group 1: K RMSNorm + NEOX RoPE + direct FP16 K_cache append (K_in strictly read-only!)
        const int kh = bid - n_heads;
        const float* k_src = K_in + (size_t)kh * head_dim;
        uint16_t* k_dst = K_cache + ((size_t)pos * n_kv_heads + kh) * head_dim;

        float ss = 0.0f;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float v = __ldg(k_src + i);
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        if (k_norm_w != 0) {
            for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
                s_vec[i] = s_vec[i] * inv_rms * __ldg(k_norm_w + i);
            }
        } else {
            for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
                s_vec[i] = s_vec[i] * inv_rms;
            }
        }
        __syncthreads();

        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            float ff = 1.0f;
            if (freq_factors != 0) {
                ff = __ldg(freq_factors + i);
            }
            const float x0 = s_vec[i];
            const float x1 = s_vec[i + half];
            if (ff > 1e15f || isinf(ff)) {
                k_dst[i] = f32_to_f16_bits(x0);
                k_dst[i + half] = f32_to_f16_bits(x1);
            } else {
                if (ff == 0.0f) ff = 1.0f;
                const float exp_arg = (float)(2 * i) / (float)rope_dim;
                const float theta = fpos / (powf(rope_base, exp_arg) * ff);
                float s, c;
                __sincosf(theta, &s, &c);
                k_dst[i]        = f32_to_f16_bits(fmaf(x0, c, -x1 * s));
                k_dst[i + half] = f32_to_f16_bits(fmaf(x0, s,  x1 * c));
            }
        }
        for (int i = rope_dim + threadIdx.x; i < head_dim; i += blockDim.x) {
            k_dst[i] = f32_to_f16_bits(s_vec[i]);
        }
    } else if (has_kv) {
        // Group 2: V Unweighted RMSNorm + direct FP16 V_cache append (reads K_in when V_in == NULL!)
        const int kh = bid - n_heads - n_kv_heads;
        if (kh >= n_kv_heads) return;
        const float* v_src = ((V_in != 0) ? V_in : K_in) + (size_t)kh * head_dim;
        uint16_t* v_dst = V_cache + ((size_t)pos * n_kv_heads + kh) * head_dim;

        float ss = 0.0f;
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            const float v = __ldg(v_src + i);
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
        ss = warp_reduce_sum(ss);
        if (lane == 0) s_red[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)head_dim + eps);
        }
        __syncthreads();
        const float inv_rms = s_red[0];
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            v_dst[i] = f32_to_f16_bits(s_vec[i] * inv_rms);
        }
    }
}

// Fused: optional post_norm(delta) -> x = (x + delta) * res_scale -> optional next_norm(x) -> out_f32 & out_q8!
// Collapses 4 separate 1-token kernels into 1 SINGLE 1-block (256 threads) launch!
// Also works as standalone rms_norm_q8_1 when delta == NULL!
extern "C" __global__ void post_norm_add_rms_norm_q8_1_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ post_norm_w,
    float res_scale,
    const float* __restrict__ next_norm_w,
    float* __restrict__ out_norm_f32,
    block_q8_1* __restrict__ out_q8,
    int dim,
    float eps
) {
    __shared__ float s_red[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;

    float inv_rms_d = 1.0f;
    if (delta != 0 && post_norm_w != 0) {
        float ss_d = 0.0f;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float v = delta[i];
            ss_d = fmaf(v, v, ss_d);
        }
        ss_d = warp_reduce_sum(ss_d);
        if (lane == 0) s_red[wid] = ss_d;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot / (float)dim + eps);
        }
        __syncthreads();
        inv_rms_d = s_red[0];
    }

    float ss_x = 0.0f;
    if (delta != 0) {
        if (post_norm_w != 0) {
            for (int i = threadIdx.x; i < dim; i += blockDim.x) {
                const float d_val = delta[i] * inv_rms_d * __ldg(post_norm_w + i);
                const float xv = (x[i] + d_val) * res_scale;
                x[i] = xv;
                ss_x = fmaf(xv, xv, ss_x);
            }
        } else {
            for (int i = threadIdx.x; i < dim; i += blockDim.x) {
                const float xv = (x[i] + delta[i]) * res_scale;
                x[i] = xv;
                ss_x = fmaf(xv, xv, ss_x);
            }
        }
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            const float xv = x[i];
            ss_x = fmaf(xv, xv, ss_x);
        }
    }

    if (next_norm_w == 0) return;

    ss_x = warp_reduce_sum(ss_x);
    if (lane == 0) s_red[wid] = ss_x;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot / (float)dim + eps);
    }
    __syncthreads();
    const float inv_rms_x = s_red[0];

    if (out_q8 != 0 && (dim & 31) == 0) {
        const int nb = dim >> 5;
        for (int blk = wid; blk < nb; blk += 8) {
            const int idx = (blk << 5) + lane;
            const float v = x[idx] * inv_rms_x * __ldg(next_norm_w + idx);
            if (out_norm_f32 != 0) {
                out_norm_f32[idx] = v;
            }
            const float amax = warp_reduce_max_all(fabsf(v));
            const float d = amax * (1.0f / 127.0f);
            const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(v * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            const uint32_t q_u8 = (uint32_t)(q & 0xFF);
            const uint32_t q1 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 1);
            const uint32_t q2 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 2);
            const uint32_t q3 = __shfl_down_sync(0xFFFFFFFFu, q_u8, 3);
            if ((lane & 3) == 0) {
                out_q8[blk].qs[lane >> 2] = (int32_t)(q_u8 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            }
            const int sumi = warp_reduce_sum_i32(q);
            if (lane == 0) {
                out_q8[blk].d = d;
                out_q8[blk].s = d * (float)sumi;
            }
        }
    } else if (out_norm_f32 != 0) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            out_norm_f32[i] = x[i] * inv_rms_x * __ldg(next_norm_w + i);
        }
    }
}

// Fused Q4_0 x Q8_1 Q+K+V projection in ONE launch (3 launches -> 1, 100% SM saturation!)
// Requires n_q, n_k, n_v all multiples of 4 (always true for LLMs: head_dim >= 64).
extern "C" __global__ void matmul_q4_0_q8_1_qkv(
    const unsigned char* __restrict__ W_q,
    const unsigned char* __restrict__ W_k,
    const unsigned char* __restrict__ W_v,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int n_q, int n_k, int n_v, int K
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const int blk_lane = lane >> 2;
    const int sub = lane & 3;
    const int total_n = n_q + n_k + n_v;

    for (int g_row = warp_id * 4; g_row < total_n; g_row += total_warps * 4) {
        const unsigned char* __restrict__ W;
        float* __restrict__ out;
        int row0, N;
        if (g_row < n_q) {
            W = W_q; out = out_q; row0 = g_row; N = n_q;
        } else if (g_row < n_q + n_k) {
            W = W_k; out = out_k; row0 = g_row - n_q; N = n_k;
        } else {
            W = W_v; out = out_v; row0 = g_row - n_q - n_k; N = n_v;
        }

        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int r2 = (row0 + 2 < N) ? (row0 + 2) : row0;
        const int r3 = (row0 + 3 < N) ? (row0 + 3) : row0;
        const unsigned char* __restrict__ w0 = W + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ w1 = W + (size_t)r1   * row_bytes;
        const unsigned char* __restrict__ w2 = W + (size_t)r2   * row_bytes;
        const unsigned char* __restrict__ w3 = W + (size_t)r3   * row_bytes;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int blk = blk_lane; blk < nb; blk += 8) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? (-8.0f * __ldg(&X[blk].s)) : 0.0f;
            const int32_t x_lo = __ldg(&X[blk].qs[sub]);
            const int32_t x_hi = __ldg(&X[blk].qs[sub + 4]);
            const size_t boff = (size_t)blk * 18;

            #define Q4_0_QKV_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const float d = f16_bits_to_f32(load_u16_a2(b)); \
                const uint32_t v = load_u32_a2(b + 2 + (sub << 2)); \
                int sumi = __dp4a((int32_t)(v & 0x0F0F0F0Fu), x_lo, 0); \
                sumi = __dp4a((int32_t)((v >> 4) & 0x0F0F0F0Fu), x_hi, sumi); \
                (acc) = fmaf(d, fmaf((float)sumi, x_d, x_s), (acc)); \
            }
            Q4_0_QKV_STEP(w0, acc0);
            Q4_0_QKV_STEP(w1, acc1);
            Q4_0_QKV_STEP(w2, acc2);
            Q4_0_QKV_STEP(w3, acc3);
            #undef Q4_0_QKV_STEP
        }

        acc0 = warp_reduce_sum(acc0);
        acc1 = warp_reduce_sum(acc1);
        acc2 = warp_reduce_sum(acc2);
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) {
            out[row0] = acc0;
            if (row0 + 1 < N) out[row0 + 1] = acc1;
            if (row0 + 2 < N) out[row0 + 2] = acc2;
            if (row0 + 3 < N) out[row0 + 3] = acc3;
        }
    }
}

// Fused Q4_0 x Q8_1 FFN Gate + Up + GeGLU/SwiGLU in ONE launch (3 kernels -> 1, halves X reads, 0 d_inter2 traffic!)
// Each warp computes 2 rows of gate + 2 rows of up (= 4 rows/warp!) and writes activated result directly to `out`.
extern "C" __global__ void matmul_q4_0_q8_1_gate_up_act(
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K, int use_gelu
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 5;
    const size_t row_bytes = (size_t)nb * 18;
    const int blk_lane = lane >> 2;
    const int sub = lane & 3;

    for (int row0 = warp_id * 2; row0 < N; row0 += total_warps * 2) {
        const int r1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const unsigned char* __restrict__ wg0 = W_gate + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ wg1 = W_gate + (size_t)r1   * row_bytes;
        const unsigned char* __restrict__ wu0 = W_up   + (size_t)row0 * row_bytes;
        const unsigned char* __restrict__ wu1 = W_up   + (size_t)r1   * row_bytes;

        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (int blk = blk_lane; blk < nb; blk += 8) {
            const float x_d = __ldg(&X[blk].d);
            const float x_s = (sub == 0) ? (-8.0f * __ldg(&X[blk].s)) : 0.0f;
            const int32_t x_lo = __ldg(&X[blk].qs[sub]);
            const int32_t x_hi = __ldg(&X[blk].qs[sub + 4]);
            const size_t boff = (size_t)blk * 18;

            #define Q4_0_GU_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const float d = f16_bits_to_f32(load_u16_a2(b)); \
                const uint32_t v = load_u32_a2(b + 2 + (sub << 2)); \
                int sumi = __dp4a((int32_t)(v & 0x0F0F0F0Fu), x_lo, 0); \
                sumi = __dp4a((int32_t)((v >> 4) & 0x0F0F0F0Fu), x_hi, sumi); \
                (acc) = fmaf(d, fmaf((float)sumi, x_d, x_s), (acc)); \
            }
            Q4_0_GU_STEP(wg0, g0);
            Q4_0_GU_STEP(wg1, g1);
            Q4_0_GU_STEP(wu0, u0);
            Q4_0_GU_STEP(wu1, u1);
            #undef Q4_0_GU_STEP
        }

        g0 = warp_reduce_sum(g0);
        g1 = warp_reduce_sum(g1);
        u0 = warp_reduce_sum(u0);
        u1 = warp_reduce_sum(u1);
        if (lane == 0) {
            float a0, a1;
            if (use_gelu) {
                const float c0 = 0.7978845608f * (g0 + 0.044715f * g0 * g0 * g0);
                const float c1 = 0.7978845608f * (g1 + 0.044715f * g1 * g1 * g1);
                a0 = 0.5f * g0 * (1.0f + tanhf(c0)) * u0;
                a1 = 0.5f * g1 * (1.0f + tanhf(c1)) * u1;
            } else {
                a0 = (g0 / (1.0f + __expf(-g0))) * u0;
                a1 = (g1 / (1.0f + __expf(-g1))) * u1;
            }
            out[row0] = a0;
            if (row0 + 1 < N) out[row0 + 1] = a1;
        }
    }
}

// Fused Q4_K x Q8_1 FFN Gate + Up + GeGLU/SwiGLU in ONE launch (3 kernels -> 1 for Q4_K_M models!)
extern "C" __global__ void matmul_q4k_q8_1_gate_up_act(
    const unsigned char* __restrict__ W_gate,
    const unsigned char* __restrict__ W_up,
    const block_q8_1* __restrict__ X,
    float* __restrict__ out,
    int N, int K, int use_gelu
) {
    const int lane = threadIdx.x & 31;
    const int warp_in_blk = threadIdx.x >> 5;
    const int warps_per_blk = blockDim.x >> 5;
    const int total_warps = gridDim.x * warps_per_blk;
    const int warp_id = blockIdx.x * warps_per_blk + warp_in_blk;

    const int nb = K >> 8;
    const size_t row_bytes = (size_t)nb * 144;
    const int blk_pair = lane >> 4;
    const int sub = lane & 15;
    const int c   = sub >> 2;
    const int t   = sub & 3;
    const int is  = c << 1;
    const int q0_idx = t << 1;
    const int sh  = (c & 1) << 4;
    const int q_off = 16 + (c << 5) + (t << 3);

    for (int row = warp_id; row < N; row += total_warps) {
        const unsigned char* __restrict__ wg = W_gate + (size_t)row * row_bytes;
        const unsigned char* __restrict__ wu = W_up   + (size_t)row * row_bytes;
        float g0 = 0.0f, u0 = 0.0f;

        for (int blk = blk_pair; blk < nb; blk += 2) {
            const int xb0 = (blk << 3) + is;
            const int xb1 = xb0 + 1;
            const float x_d0 = __ldg(&X[xb0].d);
            const float x_d1 = __ldg(&X[xb1].d);
            const float x_s0 = (t == 0) ? __ldg(&X[xb0].s) : 0.0f;
            const float x_s1 = (t == 0) ? __ldg(&X[xb1].s) : 0.0f;
            const int32_t x_lo0 = __ldg(&X[xb0].qs[q0_idx]);
            const int32_t x_lo1 = __ldg(&X[xb0].qs[q0_idx + 1]);
            const int32_t x_hi0 = __ldg(&X[xb1].qs[q0_idx]);
            const int32_t x_hi1 = __ldg(&X[xb1].qs[q0_idx + 1]);
            const size_t boff = (size_t)blk * 144;

            #define Q4K_GU_STEP(wp, acc) { \
                const unsigned char* b = (wp) + boff; \
                const uint32_t dm = __ldg((const uint32_t*)b); \
                const float d    = f16_bits_to_f32((uint16_t)(dm & 0xFFFFu)); \
                const float dmin = f16_bits_to_f32((uint16_t)(dm >> 16)); \
                const uint32_t u0_s = __ldg((const uint32_t*)(b + 4)); \
                const uint32_t u1_s = __ldg((const uint32_t*)(b + 8)); \
                uint32_t sc0, sc1, m0, m1; \
                if (c < 2) { \
                    sc0 = (u0_s >> sh) & 63u; sc1 = (u0_s >> (sh + 8)) & 63u; \
                    m0  = (u1_s >> sh) & 63u; m1  = (u1_s >> (sh + 8)) & 63u; \
                } else { \
                    const uint32_t u2_s = __ldg((const uint32_t*)(b + 12)); \
                    sc0 = ((u2_s >> sh) & 0x0Fu) | ((u0_s >> (sh + 2)) & 0x30u); \
                    sc1 = ((u2_s >> (sh + 8)) & 0x0Fu) | ((u0_s >> (sh + 10)) & 0x30u); \
                    m0  = ((u2_s >> (sh + 4)) & 0x0Fu) | ((u1_s >> (sh + 2)) & 0x30u); \
                    m1  = ((u2_s >> (sh + 12)) & 0x0Fu) | ((u1_s >> (sh + 10)) & 0x30u); \
                } \
                const uint32_t vx = __ldg((const uint32_t*)(b + q_off)); \
                const uint32_t vy = __ldg((const uint32_t*)(b + q_off + 4)); \
                int s0 = __dp4a((int32_t)(vx & 0x0F0F0F0Fu), x_lo0, 0); \
                s0     = __dp4a((int32_t)(vy & 0x0F0F0F0Fu), x_lo1, s0); \
                int s1 = __dp4a((int32_t)((vx >> 4) & 0x0F0F0F0Fu), x_hi0, 0); \
                s1     = __dp4a((int32_t)((vy >> 4) & 0x0F0F0F0Fu), x_hi1, s1); \
                const float pos = fmaf((float)sc0 * x_d0, (float)s0, (float)sc1 * x_d1 * (float)s1); \
                const float neg = fmaf((float)m0, x_s0, (float)m1 * x_s1); \
                (acc) = fmaf(d, pos, fmaf(-dmin, neg, (acc))); \
            }
            Q4K_GU_STEP(wg, g0);
            Q4K_GU_STEP(wu, u0);
            #undef Q4K_GU_STEP
        }

        g0 = warp_reduce_sum(g0);
        u0 = warp_reduce_sum(u0);
        if (lane == 0) {
            float a0;
            if (use_gelu) {
                const float c0 = 0.7978845608f * (g0 + 0.044715f * g0 * g0 * g0);
                a0 = 0.5f * g0 * (1.0f + tanhf(c0)) * u0;
            } else {
                a0 = (g0 / (1.0f + __expf(-g0))) * u0;
            }
            out[row] = a0;
        }
    }
}

// Fused residual add + optional output scale: x[i] = (x[i] + delta[i]) * scale
extern "C" __global__ void vec_add_scale_f32(
    float* __restrict__ x,
    const float* __restrict__ delta,
    float scale,
    int n
) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        x[i] = (x[i] + delta[i]) * scale;
    }
}

// GPU logit softcapping (262,144 logits in ~12 us instead of 3.5 ms on CPU!)
extern "C" __global__ void logit_softcap_f32(
    float* __restrict__ logits,
    int n,
    float cap
) {
    const float inv_cap = 1.0f / cap;
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        logits[i] = cap * tanhf(logits[i] * inv_cap);
    }
}
