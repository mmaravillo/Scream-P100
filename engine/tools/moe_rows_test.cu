// The decode window's routed-expert row kernel (src/p100_moe_rows.cuh) at the real shapes, on the file's real weights, against fp64.
// moe_tile_test checked the prompt tiles' fetch; this one checks the arithmetic of the kernel that answers every decode step:
// for each listed expert it builds the engine's own matrices (gate|up rows stacked as model.cpp's expert_rows2, the down expert
// slice), feeds synthetic FP16 token rows, and runs the resident job form (w = 0, phase 0) and the slot form a streamed expert
// takes (w = ~expert, the ep table pointing at a device copy, phase 2). tests should compare the outputs with a dequantized fp64
// product and each other (see the chat harness rows_check.py).
//   bin/moe_rows_test MODEL.gguf OUTDIR [expert ...]        writes OUTDIR/<tensor>.e<expert>.T<t>.p<phase>.f32 and x.T<t>.f16
#include "kernels.hpp"
#include "p100_over.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include "p100_iq_gemm.cuh"
#include "gguf.hpp"

#include "p100_moe_rows.cuh"

namespace fnx {
namespace {
NocMode noc_rows_test_env() {
    NocMode m;
    if (const char* e = std::getenv("FNX_ROWS_G2")) m.g2 = std::atoi(e);
    if (m.g2 != 0 && m.g2 != 4 && m.g2 != 8 && m.g2 != 9) throw std::runtime_error("FNX_ROWS_G2: 0, 4 or 8 lanes a row, 9 by the window");
    return m;
}
NocMode& noc_rows_test_store() {
    static NocMode m = noc_rows_test_env();
    return m;
}
}  // namespace
const NocMode& noc_mode() { return noc_rows_test_store(); }
}  // namespace fnx

using namespace fnx;

namespace {

// the gate/up/down triple of the first layer that carries routed experts
struct Triple {
    const Tensor* gate;
    const Tensor* up;
    const Tensor* down;
};

Triple find_triple(Gguf& g) {
    int best = 1 << 30;
    for (const auto& kv : g.tensors())
        if (kv.first.find("ffn_gate_exps.weight") != std::string::npos) {
            const int l = std::atoi(kv.first.c_str() + 4);   // blk.<l>.
            best = std::min(best, l);
        }
    if (best == (1 << 30)) throw std::runtime_error("no ffn_gate_exps.weight in the file");
    const std::string p = "blk." + std::to_string(best) + ".";
    return {&g.t(p + "ffn_gate_exps.weight"), &g.t(p + "ffn_up_exps.weight"), &g.t(p + "ffn_down_exps.weight")};
}

struct Rng {
    unsigned s;
    int range(int lo, int hi) {
        s = s * 1664525u + 1013904223u;
        return lo + int(s >> 8) % (hi - lo);
    }
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// one matrix (gu or down bytes of one expert) x T tokens: phase 0 resident and phase 2 slot, outputs written as f32
void run_matrix(const char* tag, const void* bytes, size_t bytes_n, uint32_t type, int n_in, int n_out, size_t row_bytes, int T,
                const uint16_t* xh, const char* outdir, int expert) {
    const size_t sa = size_t(n_out) * row_bytes;
    DW A{};
    A.type = type;
    A.n_in = n_in;
    A.n_out = n_out;
    A.row_bytes = row_bytes;

    char* d_w;
    char* d_slot;
    const char** d_ep;
    uint16_t* d_x;
    float* d_y0;
    float* d_y2;
    Job* d_jobs;
    int* d_njobs;
    ck(cudaMalloc(&d_w, bytes_n), "cudaMalloc weights");
    ck(cudaMemcpy(d_w, bytes, bytes_n, cudaMemcpyHostToDevice), "upload weights");
    ck(cudaMalloc(&d_x, size_t(T) * n_in * 2), "cudaMalloc x");
    ck(cudaMemcpy(d_x, xh, size_t(T) * n_in * 2, cudaMemcpyHostToDevice), "upload x");
    ck(cudaMalloc(&d_y0, size_t(T) * n_out * 4), "cudaMalloc y");
    ck(cudaMalloc(&d_y2, size_t(T) * n_out * 4), "cudaMalloc y2");
    ck(cudaMalloc(&d_jobs, sizeof(Job)), "cudaMalloc jobs");
    ck(cudaMalloc(&d_njobs, sizeof(int)), "cudaMalloc njobs");

    Job j{};
    j.w = 0;
    j.n = T;
    for (int k = 0; k < T; ++k) j.y[k] = k, j.out[k] = k;
    ck(cudaMemcpy(d_jobs, &j, sizeof(Job), cudaMemcpyHostToDevice), "upload job");
    const int one = 1;
    ck(cudaMemcpy(d_njobs, &one, sizeof(int), cudaMemcpyHostToDevice), "upload njobs");

    A.p = d_w;
    p100_moe_rows(A, sa, d_jobs, d_njobs, 1, T, d_x, d_y0, nullptr);
    ck(cudaDeviceSynchronize(), "phase 0");

    // the slot form: a device copy at the expert's bytes, ep[0] the matrix's place, the job marked w = ~0, phase 2
    ck(cudaMalloc(&d_slot, bytes_n), "cudaMalloc slot");
    ck(cudaMemcpy(d_slot, bytes, bytes_n, cudaMemcpyHostToDevice), "upload slot");
    ck(cudaMalloc(&d_ep, sizeof(char*)), "cudaMalloc ep");
    const char* ep0 = d_slot;
    ck(cudaMemcpy(d_ep, &ep0, sizeof(char*), cudaMemcpyHostToDevice), "upload ep");
    Job js = j;
    js.w = ~0;
    ck(cudaMemcpy(d_jobs, &js, sizeof(Job), cudaMemcpyHostToDevice), "upload marked job");
    DW B = A;
    B.ep = reinterpret_cast<const char* const*>(d_ep);
    p100_moe_rows_phase(B, sa, d_jobs, d_njobs, 1, T, d_x, d_y2, 2, nullptr);
    ck(cudaDeviceSynchronize(), "phase 2");

    for (int ph = 0; ph < 2; ++ph) {
        std::vector<float> h(size_t(T) * n_out);
        ck(cudaMemcpy(h.data(), ph ? d_y2 : d_y0, h.size() * 4, cudaMemcpyDeviceToHost), "download");
        const std::string path = std::string(outdir) + "/" + tag + ".e" + std::to_string(expert) + ".T" + std::to_string(T) + ".p" +
                                 std::to_string(ph) + ".f32";
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) throw std::runtime_error("cannot write " + path);
        std::fwrite(h.data(), 4, h.size(), fp);
        std::fclose(fp);
    }
    cudaFree(d_slot);
    cudaFree(d_ep);
    cudaFree(d_y2);
    cudaFree(d_y0);
    cudaFree(d_jobs);
    cudaFree(d_njobs);
    cudaFree(d_x);
    cudaFree(d_w);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: moe_rows_test MODEL.gguf OUTDIR [expert ...]\n");
        return 2;
    }
    try {
        Gguf g(argv[1]);
        Triple w = find_triple(g);
        std::vector<int> experts;
        for (int i = 3; i < argc; ++i) experts.push_back(std::atoi(argv[i]));
        if (experts.empty()) experts = {0, 128};

        const Tensor& gate = *w.gate;
        const Tensor& up = *w.up;
        const Tensor& down = *w.down;
        if (gate.type != up.type) throw std::runtime_error("gate and up differ in type");
        std::fprintf(stderr, "moe_rows_test: gate %u [%ld %ld %ld], down %u [%ld %ld %ld]\n", gate.type, (long) gate.ne[0],
                     (long) gate.ne[1], (long) gate.ne[2], down.type, (long) down.ne[0], (long) down.ne[1], (long) down.ne[2]);

        for (int T : {5, 16}) {
            // the same synthetic token rows for every matrix of this window size
            std::vector<uint16_t> xh(size_t(T) * gate.ne[0]);
            Rng rng{77u + unsigned(T)};
            for (auto& v : xh) {
                const float f = float(rng.range(-512, 512)) / 128.f;   // [-4, 4)
                v = __half_as_ushort(__float2half_rn(f));
            }
            const std::string xp = std::string(argv[2]) + "/x.T" + std::to_string(T) + ".f16";
            FILE* fp = std::fopen(xp.c_str(), "wb");
            if (!fp) throw std::runtime_error("cannot write " + xp);
            std::fwrite(xh.data(), 2, xh.size(), fp);
            std::fclose(fp);
            // a short x of the down's width (its n_in is the ff columns this card owns)
            std::vector<uint16_t> hd(size_t(T) * down.ne[0]);
            Rng rng2{91u + unsigned(T)};
            for (auto& v : hd) {
                const float f = float(rng2.range(-512, 512)) / 128.f;
                v = __half_as_ushort(__float2half_rn(f));
            }
            const std::string hp = std::string(argv[2]) + "/h.T" + std::to_string(T) + ".f16";
            fp = std::fopen(hp.c_str(), "wb");
            if (!fp) throw std::runtime_error("cannot write " + hp);
            std::fwrite(hd.data(), 2, hd.size(), fp);
            std::fclose(fp);

            for (int e : experts) {
                if (e >= gate.ne[2]) continue;
                // the gate|up matrix: gate's expert rows, then up's, exactly the bytes expert_rows2 copies
                const size_t g_per = size_t(gate.ne[1]) * gate.row_bytes();
                std::vector<char> gu(2 * g_per);
                const char* gs = (const char*) gate.data + size_t(e) * g_per;
                const char* us = (const char*) up.data + size_t(e) * g_per;
                std::memcpy(gu.data(), gs, g_per);
                std::memcpy(gu.data() + g_per, us, g_per);
                run_matrix("gate_up", gu.data(), gu.size(), gate.type, int(gate.ne[0]), 2 * int(gate.ne[1]), gate.row_bytes(), T,
                           xh.data(), argv[2], e);

                const size_t d_per = size_t(down.ne[1]) * down.row_bytes();
                const char* ds = (const char*) down.data + size_t(e) * d_per;
                run_matrix("down", ds, d_per, down.type, int(down.ne[0]), int(down.ne[1]), down.row_bytes(), T, hd.data(), argv[2], e);
            }
        }
        std::printf("moe_rows_test: done\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moe_rows_test: %s\n", e.what());
        return 1;
    }
    return 0;
}
