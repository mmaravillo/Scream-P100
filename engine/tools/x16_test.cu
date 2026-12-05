// x16_test: the FNX_DENSE_F16ACT dense GEMV kernel (src/dense.cuh's k_q8s_x16) and its q8_1 twin of a kernel,
// at small synthetic shapes, against an fp64 reference. A few MiB of GPU: runs beside a serving engine.
//   bin/split_x16_test            built-in shapes, prints max relative errors
#include "kernels.hpp"
#include "model.hpp"
using namespace fnx;   // dense.cuh is included inside the engine's namespace there; the constants it wants live in fnx

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

// dense.cuh's q8s kernels take their dot-product form through this helper (kernels.cu owns the real one);
// __dp4a is the F=0 form and every form gives the same sums (dense.cuh's own comment)
template <int F> __device__ __forceinline__ int dp4a_x(int a, int b, int c) { return __dp4a(a, b, c); }
// the handful of kernels.cu's device helpers dense.cuh's other kernels lean on (only q8s_block* run here)
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float silu_(float x) { return x / (1.0f + __expf(-x)); }

#include "dense.cuh"

#define CK(x)                                                                                                            \
    do {                                                                                                                 \
        cudaError_t e_ = (x);                                                                                            \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("cuda: ") + cudaGetErrorName(e_) + " @ " + #x);     \
    } while (0)

// one shape: rows x cols weights (split Q8_0: int8 codes, f16 scale per 32), T activation rows; compares
// k_q8s (q8_1 activations, twin form) and k_q8s_x16 (FP16 activations) with the fp64 sums of their own inputs
static void one(int rows, int cols, int T, int R, std::mt19937& rng) {
    const int nb = cols / 32;
    std::vector<int8_t> wq((size_t) rows * cols);
    std::vector<uint16_t> wd((size_t) rows * nb);
    std::uniform_int_distribution<int> wq_d(-127, 127);
    std::uniform_real_distribution<float> sc_d(0.002f, 0.5f), x_d(-1.5f, 1.5f);
    for (size_t i = 0; i < wq.size(); ++i) wq[i] = (int8_t) wq_d(rng);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nb; ++b) wd[(size_t) r * nb + b] = __half_as_ushort(__float2half_rn(sc_d(rng)));
    std::vector<float> x((size_t) T * cols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x_d(rng);
    // the q8_1 rows of x and their twin, and x as FP16 rows
    std::vector<block_q8_1> yq((size_t) T * nb);
    std::vector<int8_t> tq((size_t) T * cols);
    std::vector<float> td((size_t) T * nb);
    std::vector<uint16_t> xh((size_t) T * cols);
    for (int t = 0; t < T; ++t)
        for (int b = 0; b < nb; ++b) {
            float amax = 0.f;
            for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[(size_t) t * cols + b * 32 + j]));
            const float d = amax == 0.f ? 0.f : amax / 127.0f;
            block_q8_1& y = yq[(size_t) t * nb + b];
            for (int j = 0; j < 32; ++j) {
                const int8_t qv = d == 0.f ? 0 : (int8_t) std::lround(x[(size_t) t * cols + b * 32 + j] / d);
                y.qs[j] = qv;
                tq[(size_t) t * cols + b * 32 + j] = qv;
            }
            *reinterpret_cast<__half*>(&y.ds) = __float2half(d);
            td[(size_t) t * nb + b] = __half2float(__float2half(d));
        }
    for (size_t i = 0; i < x.size(); ++i) xh[i] = __half_as_ushort(__float2half_rn(x[i]));

    int8_t* dq;
    uint16_t* dd;
    block_q8_1* dy;
    int8_t* dtq;
    float* dtd;
    uint16_t* dxh;
    float* dout8;
    float* dout16;
    CK(cudaMalloc(&dq, wq.size()));
    CK(cudaMalloc(&dd, wd.size() * 2));
    CK(cudaMalloc(&dy, yq.size() * sizeof(block_q8_1)));
    CK(cudaMalloc(&dtq, tq.size()));
    CK(cudaMalloc(&dtd, td.size() * 4));
    CK(cudaMalloc(&dxh, xh.size() * 2));
    CK(cudaMalloc(&dout8, (size_t) T * rows * 4));
    CK(cudaMalloc(&dout16, (size_t) T * rows * 4));
    CK(cudaMemcpy(dq, wq.data(), wq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dy, yq.data(), yq.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtq, tq.data(), tq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtd, td.data(), td.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dxh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));

    Q8Segs g{};
    g.q[0] = dq;
    g.d[0] = dd;
    g.out[0] = dout8;
    g.stride[0] = rows;
    g.end[0] = rows;
    const int grid = (rows + 256 / 32 * R - 1) / (256 / 32 * R);
    float* o16;
    switch (T) {
        case 1:
            k_q8s<1, 2, true, false><<<grid, 256>>>(g, rows, cols, dy, dtq, dtd);
            o16 = dout16;
            {
                Q8Segs h = g;
                h.out[0] = dout16;
                if (R == 1) k_q8s_x16<1, 1, false><<<grid, 256>>>(h, rows, cols, dxh);
                else if (R == 2) k_q8s_x16<1, 2, false><<<grid, 256>>>(h, rows, cols, dxh);
                else k_q8s_x16<1, 4, false><<<grid, 256>>>(h, rows, cols, dxh);
            }
            break;
        case 2:
            k_q8s<2, 2, true, false><<<grid, 256>>>(g, rows, cols, dy, dtq, dtd);
            o16 = dout16;
            {
                Q8Segs h = g;
                h.out[0] = dout16;
                if (R == 1) k_q8s_x16<2, 1, false><<<grid, 256>>>(h, rows, cols, dxh);
                else if (R == 2) k_q8s_x16<2, 2, false><<<grid, 256>>>(h, rows, cols, dxh);
                else k_q8s_x16<2, 4, false><<<grid, 256>>>(h, rows, cols, dxh);
            }
            break;
        case 16:
            k_q8s<16, 2, true, false><<<grid, 256>>>(g, rows, cols, dy, dtq, dtd);
            o16 = dout16;
            {
                Q8Segs h = g;
                h.out[0] = dout16;
                if (R == 1) k_q8s_x16<16, 1, false><<<grid, 256>>>(h, rows, cols, dxh);
                else if (R == 2) k_q8s_x16<16, 2, false><<<grid, 256>>>(h, rows, cols, dxh);
                else k_q8s_x16<16, 4, false><<<grid, 256>>>(h, rows, cols, dxh);
            }
            break;
        default: throw std::runtime_error("T");
    }
    CK(cudaDeviceSynchronize());

    std::vector<float> o8((size_t) T * rows), o16h((size_t) T * rows);
    CK(cudaMemcpy(o8.data(), dout8, o8.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o16h.data(), o16, o16h.size() * 4, cudaMemcpyDeviceToHost));
    double w8 = 0, w16 = 0, mag = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < rows; ++r) {
            double s8 = 0, s16 = 0;
            for (int b = 0; b < nb; ++b) {
                const double d = __half2float(__ushort_as_half(wd[(size_t) r * nb + b]));
                long si = 0;
                double sd = 0;
                for (int j = 0; j < 32; ++j) {
                    const int qw = wq[(size_t) r * cols + b * 32 + j];
                    si += qw * (int) tq[(size_t) t * cols + b * 32 + j];
                    sd += qw * __half2float(((__half*) xh.data())[(size_t) t * cols + b * 32 + j]);
                }
            s8 += d * (double) td[(size_t) t * nb + b] * (double) si;
                s16 += d * sd;
            }
            w8 = std::max(w8, std::fabs(o8[(size_t) t * rows + r] - s8) / std::max(std::fabs(s8), 1.0));
            w16 = std::max(w16, std::fabs(o16h[(size_t) t * rows + r] - s16) / std::max(std::fabs(s16), 1.0));
            mag = std::max(mag, std::fabs(s8));
        }
    std::printf("rows %5d cols %5d T %2d R %d: max rel err  q8s %.2e   x16 %.2e   (ref magnitude %.1f)\n", rows, cols, T,
                R, w8, w16, mag);
    CK(cudaFree(dq));
    CK(cudaFree(dd));
    CK(cudaFree(dy));
    CK(cudaFree(dtq));
    CK(cudaFree(dtd));
    CK(cudaFree(dxh));
    CK(cudaFree(dout8));
    CK(cudaFree(dout16));
}

int main() {
    std::mt19937 rng(760u);
    one(64, 2048, 1, 2, rng);
    one(2048, 2048, 1, 2, rng);
    one(2048, 2048, 2, 2, rng);
    one(2048, 2048, 16, 2, rng);   // the ssm_out shape at the wide window
    one(6144, 2048, 16, 2, rng);   // the qkvz shape
    one(256, 256, 16, 1, rng);     // the shared down shape
    one(2048, 256, 2, 1, rng);
    std::printf("done\n");
    return 0;
}
