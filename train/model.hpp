#pragma once
// train/model.hpp — logjson-24m v2.3: 24.45M Switch-MoE Pointer-Generator with explicit AVX-512F 4-way kernels.
// Exact parameter count: 24,454,401 (24.45M). Weight format LJ25 (100% compatible with v2 checkpoints).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "platform.hpp"

#ifndef LJ_RESTRICT
#if defined(_MSC_VER)
#define LJ_RESTRICT LJ_RESTRICT
#elif defined(__GNUC__) || defined(__clang__)
#define LJ_RESTRICT LJ_RESTRICT__
#else
#define LJ_RESTRICT
#endif
#endif

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace logjson {

constexpr int VOCAB_SIZE = 2048;
constexpr int D_MODEL = 128;
constexpr int N_LAYERS = 4;
constexpr int N_HEADS = 4;
constexpr int HEAD_DIM = D_MODEL / N_HEADS;
constexpr int N_EXPERTS = 80;
constexpr int H_FFN = 192;
constexpr int TOP_K = 1;
constexpr int MAX_SEQ = 512;

constexpr uint16_t TOK_PAD = 256;
constexpr uint16_t TOK_BOS = 257;
constexpr uint16_t TOK_SEP = 258;
constexpr uint16_t TOK_EOS = 259;

constexpr size_t EXPERT_PARAMS = (size_t)3 * D_MODEL * H_FFN;
constexpr size_t LAYER_PARAMS =
    D_MODEL +
    4 * D_MODEL * D_MODEL +
    D_MODEL +
    N_EXPERTS * D_MODEL +
    N_EXPERTS * EXPERT_PARAMS;

constexpr size_t PTR_PARAMS =
    (size_t)D_MODEL * D_MODEL +
    (size_t)D_MODEL * D_MODEL +
    D_MODEL +
    1;

constexpr size_t TOTAL_PARAMS =
    (size_t)VOCAB_SIZE * D_MODEL +
    (size_t)N_LAYERS * LAYER_PARAMS +
    D_MODEL +
    (size_t)VOCAB_SIZE * D_MODEL +
    PTR_PARAMS;

static_assert(TOTAL_PARAMS == 24454401ULL, "Parameter count must be exactly 24,454,401 (24.45M)");

struct Tokenizer {
    uint32_t vocab_size = 0;
    uint32_t num_merges = 0;
    struct Merge { uint16_t a, b, id; };
    std::vector<Merge> merges;
    std::vector<std::string> vocab;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        f.read(reinterpret_cast<char*>(&vocab_size), 4);
        f.read(reinterpret_cast<char*>(&num_merges), 4);
        merges.resize(num_merges);
        for (uint32_t i = 0; i < num_merges; i++) {
            f.read(reinterpret_cast<char*>(&merges[i].a), 2);
            f.read(reinterpret_cast<char*>(&merges[i].b), 2);
            f.read(reinterpret_cast<char*>(&merges[i].id), 2);
        }
        vocab.resize(vocab_size);
        for (uint32_t i = 0; i < vocab_size; i++) {
            uint16_t len = 0;
            f.read(reinterpret_cast<char*>(&len), 2);
            vocab[i].resize(len);
            if (len > 0) f.read(&vocab[i][0], len);
        }
        return static_cast<bool>(f);
    }

    std::string decode(const std::vector<uint16_t>& toks) const {
        std::string out;
        for (uint16_t t : toks) {
            if (t < vocab_size && t != TOK_PAD && t != TOK_BOS && t != TOK_SEP && t != TOK_EOS) {
                out += vocab[t];
            }
        }
        return out;
    }
};

struct Dataset {
    struct Sample {
        uint16_t sep_pos;
        std::vector<uint16_t> toks;
    };
    std::vector<Sample> samples;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 4);
        samples.resize(n);
        for (uint32_t i = 0; i < n; i++) {
            uint16_t len = 0, sep = 0;
            f.read(reinterpret_cast<char*>(&len), 2);
            f.read(reinterpret_cast<char*>(&sep), 2);
            samples[i].sep_pos = sep;
            samples[i].toks.resize(len);
            f.read(reinterpret_cast<char*>(samples[i].toks.data()), len * 2);
        }
        return static_cast<bool>(f);
    }
};

struct RNG {
    uint64_t state;
    explicit RNG(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float next_uniform() {
        return (next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    float next_normal(float std_dev) {
        float u1 = std::max(1e-7f, next_uniform());
        float u2 = next_uniform();
        return std_dev * std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

struct LayerPtrs {
    float* rms_att;
    float* Wq;
    float* Wk;
    float* Wv;
    float* Wo;
    float* rms_ffn;
    float* W_router;
    float* W_gate;
    float* W_up;
    float* W_down;
};

struct ModelWeights {
    std::vector<float> data;
    float* tok_emb = nullptr;
    LayerPtrs layers[N_LAYERS];
    float* rms_final = nullptr;
    float* lm_head = nullptr;
    float* W_ptr_q = nullptr;
    float* W_ptr_k = nullptr;
    float* w_gen = nullptr;
    float* b_gen = nullptr;

    ModelWeights() : data(TOTAL_PARAMS, 0.0f) { bind(); }

    void bind() {
        float* p = data.data();
        tok_emb = p; p += (size_t)VOCAB_SIZE * D_MODEL;
        for (int l = 0; l < N_LAYERS; l++) {
            layers[l].rms_att = p;  p += D_MODEL;
            layers[l].Wq = p;       p += D_MODEL * D_MODEL;
            layers[l].Wk = p;       p += D_MODEL * D_MODEL;
            layers[l].Wv = p;       p += D_MODEL * D_MODEL;
            layers[l].Wo = p;       p += D_MODEL * D_MODEL;
            layers[l].rms_ffn = p;  p += D_MODEL;
            layers[l].W_router = p; p += N_EXPERTS * D_MODEL;
            layers[l].W_gate = p;   p += (size_t)N_EXPERTS * H_FFN * D_MODEL;
            layers[l].W_up = p;     p += (size_t)N_EXPERTS * H_FFN * D_MODEL;
            layers[l].W_down = p;   p += (size_t)N_EXPERTS * D_MODEL * H_FFN;
        }
        rms_final = p; p += D_MODEL;
        lm_head = p;   p += (size_t)VOCAB_SIZE * D_MODEL;
        W_ptr_q = p;   p += (size_t)D_MODEL * D_MODEL;
        W_ptr_k = p;   p += (size_t)D_MODEL * D_MODEL;
        w_gen = p;     p += D_MODEL;
        b_gen = p;     p += 1;
    }

    void init_random(uint64_t seed) {
        RNG rng(seed);
        float std_emb = 0.02f;
        float std_lin = 1.0f / std::sqrt((float)D_MODEL);
        float std_out = std_lin / std::sqrt(2.0f * N_LAYERS);

        for (size_t i = 0; i < (size_t)VOCAB_SIZE * D_MODEL; i++) tok_emb[i] = rng.next_normal(std_emb);
        for (size_t i = 0; i < (size_t)VOCAB_SIZE * D_MODEL; i++) lm_head[i] = rng.next_normal(std_emb);
        for (int i = 0; i < D_MODEL; i++) rms_final[i] = 1.0f;

        for (int i = 0; i < D_MODEL * D_MODEL; i++) {
            W_ptr_q[i] = rng.next_normal(std_lin);
            W_ptr_k[i] = rng.next_normal(std_lin);
        }
        for (int i = 0; i < D_MODEL; i++) w_gen[i] = rng.next_normal(0.02f);
        b_gen[0] = 0.0f;

        for (int l = 0; l < N_LAYERS; l++) {
            auto& L = layers[l];
            for (int i = 0; i < D_MODEL; i++) { L.rms_att[i] = 1.0f; L.rms_ffn[i] = 1.0f; }
            for (int i = 0; i < D_MODEL * D_MODEL; i++) {
                L.Wq[i] = rng.next_normal(std_lin);
                L.Wk[i] = rng.next_normal(std_lin);
                L.Wv[i] = rng.next_normal(std_lin);
                L.Wo[i] = rng.next_normal(std_out);
            }
            for (int i = 0; i < N_EXPERTS * D_MODEL; i++) L.W_router[i] = rng.next_normal(0.02f);
            for (size_t i = 0; i < (size_t)N_EXPERTS * H_FFN * D_MODEL; i++) {
                L.W_gate[i] = rng.next_normal(std_lin);
                L.W_up[i] = rng.next_normal(std_lin);
            }
            for (size_t i = 0; i < (size_t)N_EXPERTS * D_MODEL * H_FFN; i++) {
                L.W_down[i] = rng.next_normal(std_out);
            }
        }
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0x4C4A3235;
        uint64_t nparams = TOTAL_PARAMS;
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&nparams), 8);
        f.write(reinterpret_cast<const char*>(data.data()), TOTAL_PARAMS * sizeof(float));
        return static_cast<bool>(f);
    }

    static bool read_qmat_dequant(std::ifstream& f, float* dst, int expected_out, int expected_in) {
        int32_t out_d = 0, in_d = 0;
        f.read(reinterpret_cast<char*>(&out_d), 4);
        f.read(reinterpret_cast<char*>(&in_d), 4);
        if (!f || out_d != expected_out || in_d != expected_in) return false;
        size_t n = (size_t)out_d * in_d;
        std::vector<int8_t> q(n);
        std::vector<float> sc(out_d);
        f.read(reinterpret_cast<char*>(q.data()), n);
        f.read(reinterpret_cast<char*>(sc.data()), (size_t)out_d * 4);
        if (!f) return false;
        for (int i = 0; i < out_d; i++) {
            float s = sc[i];
            const int8_t* qr = q.data() + (size_t)i * in_d;
            float* dr = dst + (size_t)i * in_d;
            for (int j = 0; j < in_d; j++) dr[j] = (float)qr[j] * s;
        }
        return true;
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        if (magic == 0x4C4A3235) { // LJ25 FP32
            uint64_t nparams = 0;
            f.read(reinterpret_cast<char*>(&nparams), 8);
            if (nparams != TOTAL_PARAMS) return false;
            f.read(reinterpret_cast<char*>(data.data()), TOTAL_PARAMS * sizeof(float));
            bind();
            return static_cast<bool>(f);
        }
        if (magic == 0x4C513235) { // LQ25 INT8 -> dequantize to FP32 for training/eval
            bind();
            f.read(reinterpret_cast<char*>(tok_emb), (size_t)VOCAB_SIZE * D_MODEL * 4);
            f.read(reinterpret_cast<char*>(rms_final), D_MODEL * 4);
            f.read(reinterpret_cast<char*>(w_gen), D_MODEL * 4);
            f.read(reinterpret_cast<char*>(b_gen), 4);
            for (int l = 0; l < N_LAYERS; l++) {
                auto& L = layers[l];
                f.read(reinterpret_cast<char*>(L.rms_att), D_MODEL * 4);
                f.read(reinterpret_cast<char*>(L.rms_ffn), D_MODEL * 4);
                if (!read_qmat_dequant(f, L.Wq, D_MODEL, D_MODEL)) return false;
                if (!read_qmat_dequant(f, L.Wk, D_MODEL, D_MODEL)) return false;
                if (!read_qmat_dequant(f, L.Wv, D_MODEL, D_MODEL)) return false;
                if (!read_qmat_dequant(f, L.Wo, D_MODEL, D_MODEL)) return false;
                if (!read_qmat_dequant(f, L.W_router, N_EXPERTS, D_MODEL)) return false;
                for (int e = 0; e < N_EXPERTS; e++) {
                    if (!read_qmat_dequant(f, L.W_gate + (size_t)e * H_FFN * D_MODEL, H_FFN, D_MODEL)) return false;
                    if (!read_qmat_dequant(f, L.W_up   + (size_t)e * H_FFN * D_MODEL, H_FFN, D_MODEL)) return false;
                    if (!read_qmat_dequant(f, L.W_down + (size_t)e * D_MODEL * H_FFN, D_MODEL, H_FFN)) return false;
                }
            }
            if (!read_qmat_dequant(f, lm_head, VOCAB_SIZE, D_MODEL)) return false;
            if (!read_qmat_dequant(f, W_ptr_q, D_MODEL, D_MODEL)) return false;
            if (!read_qmat_dequant(f, W_ptr_k, D_MODEL, D_MODEL)) return false;
            return static_cast<bool>(f);
        }
        return false;
    }
};

struct RoPETable {
    float cos_t[MAX_SEQ][HEAD_DIM / 2];
    float sin_t[MAX_SEQ][HEAD_DIM / 2];

    RoPETable() {
        for (int pos = 0; pos < MAX_SEQ; pos++) {
            for (int i = 0; i < HEAD_DIM / 2; i++) {
                float freq = 1.0f / std::pow(10000.0f, (2.0f * i) / (float)HEAD_DIM);
                float angle = pos * freq;
                cos_t[pos][i] = std::cos(angle);
                sin_t[pos][i] = std::sin(angle);
            }
        }
    }
};

// Runtime-dispatched SIMD FP32 kernels (AVX-512F -> AVX2+FMA -> ARM64 NEON -> Scalar)
inline void matvec(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x, int out_dim, int in_dim) {
    fp32_matvec_dispatch(y, W, x, out_dim, in_dim, false, 1.0f);
}

inline void matvec_add(float* LJ_RESTRICT y, const float* LJ_RESTRICT W, const float* LJ_RESTRICT x, int out_dim, int in_dim, float scale) {
    fp32_matvec_dispatch(y, W, x, out_dim, in_dim, true, scale);
}

inline void matvec_t_add(float* LJ_RESTRICT dx, const float* LJ_RESTRICT W, const float* LJ_RESTRICT dy, int out_dim, int in_dim) {
    fp32_matvec_t_add_dispatch(dx, W, dy, out_dim, in_dim);
}

inline void outer_add(float* LJ_RESTRICT dW, const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x, int out_dim, int in_dim) {
    fp32_outer_add_dispatch(dW, dy, x, out_dim, in_dim);
}

inline float rmsnorm_fwd(float* LJ_RESTRICT y, const float* LJ_RESTRICT x, const float* LJ_RESTRICT w, int d) {
    float ss = 0.0f;
    for (int i = 0; i < d; i++) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / (float)d + 1e-5f);
    for (int i = 0; i < d; i++) y[i] = x[i] * inv * w[i];
    return inv;
}

inline void rmsnorm_bwd(float* LJ_RESTRICT dx, float* LJ_RESTRICT dw,
                        const float* LJ_RESTRICT dy, const float* LJ_RESTRICT x,
                        const float* LJ_RESTRICT w, float inv, int d) {
    float dot = 0.0f;
    for (int i = 0; i < d; i++) {
        float xhat = x[i] * inv;
        dw[i] += dy[i] * xhat;
        dot += dy[i] * w[i] * x[i];
    }
    float coeff = (dot * inv * inv * inv) / (float)d;
    for (int i = 0; i < d; i++) {
        dx[i] += dy[i] * w[i] * inv - x[i] * coeff;
    }
}

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline void apply_rope(float* qk, int pos, const RoPETable& rope) {
    for (int h = 0; h < N_HEADS; h++) {
        float* v = qk + h * HEAD_DIM;
        for (int i = 0; i < HEAD_DIM / 2; i++) {
            float c = rope.cos_t[pos][i];
            float s = rope.sin_t[pos][i];
            float x0 = v[2 * i];
            float x1 = v[2 * i + 1];
            v[2 * i] = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

inline void apply_rope_bwd(float* dqk, int pos, const RoPETable& rope) {
    for (int h = 0; h < N_HEADS; h++) {
        float* v = dqk + h * HEAD_DIM;
        for (int i = 0; i < HEAD_DIM / 2; i++) {
            float c = rope.cos_t[pos][i];
            float s = rope.sin_t[pos][i];
            float g0 = v[2 * i];
            float g1 = v[2 * i + 1];
            v[2 * i] = g0 * c + g1 * s;
            v[2 * i + 1] = -g0 * s + g1 * c;
        }
    }
}

} // namespace logjson
