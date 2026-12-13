// CUDA PTX kernels for Hugging Face Local Assistant (GGUF quantized GEMV/GEMM + Gemma 4 GeGLU / SwiGLU)
// Self-contained: compiles cleanly with NVRTC (nvrtc64_130_0.dll) or nvcc -ptx -arch=sm_75 --use_fast_math

typedef unsigned char      uint8_t;
typedef signed char        int8_t;
typedef unsigned short     uint16_t;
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
