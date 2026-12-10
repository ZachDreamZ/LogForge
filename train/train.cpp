// train/train.cpp — Pure C++ AVX-512 + OpenMP trainer for logjson-24m v2 (24.45M Switch-MoE Pointer-Generator).

#include "model.hpp"
#include <chrono>

using namespace logjson;

struct SeqActs {
    int T = 0;
    float x_in[N_LAYERS][MAX_SEQ][D_MODEL];
    float x_norm1[N_LAYERS][MAX_SEQ][D_MODEL];
    float inv_rms1[N_LAYERS][MAX_SEQ];
    float Q[N_LAYERS][MAX_SEQ][D_MODEL];
    float K[N_LAYERS][MAX_SEQ][D_MODEL];
    float V[N_LAYERS][MAX_SEQ][D_MODEL];
    float att_probs[N_LAYERS][N_HEADS][MAX_SEQ][MAX_SEQ];
    float att_out[N_LAYERS][MAX_SEQ][D_MODEL];
    float x_mid[N_LAYERS][MAX_SEQ][D_MODEL];
    float x_norm2[N_LAYERS][MAX_SEQ][D_MODEL];
    float inv_rms2[N_LAYERS][MAX_SEQ];
    float router_probs[N_LAYERS][MAX_SEQ][N_EXPERTS];
    int top_e[N_LAYERS][MAX_SEQ];
    float top_w[N_LAYERS][MAX_SEQ];
    float gate_pre[N_LAYERS][MAX_SEQ][H_FFN];
    float up_val[N_LAYERS][MAX_SEQ][H_FFN];
    float swiglu[N_LAYERS][MAX_SEQ][H_FFN];
    float x_pre_final[MAX_SEQ][D_MODEL];
    float x_final[MAX_SEQ][D_MODEL];
    float inv_rms_final[MAX_SEQ];
    // Pointer-Generator prefix keys
    float ptr_k[MAX_SEQ][D_MODEL];
};

float forward_backward_one(const ModelWeights& W, ModelWeights& G,
                           SeqActs& A, const RoPETable& rope,
                           const Dataset::Sample& sample, bool do_backward,
                           int& out_loss_tokens) {
    int full_len = (int)sample.toks.size();
    int T = std::min(full_len - 1, MAX_SEQ);
    int sep_pos = (int)sample.sep_pos;
    if (T <= sep_pos || sep_pos < 2) {
        out_loss_tokens = 0;
        return 0.0f;
    }
    A.T = T;

    for (int t = 0; t < T; t++) {
        uint16_t tok = sample.toks[t];
        std::memcpy(A.x_in[0][t], W.tok_emb + (size_t)tok * D_MODEL, D_MODEL * sizeof(float));
    }

    const float scale = 1.0f / std::sqrt((float)HEAD_DIM);

    for (int l = 0; l < N_LAYERS; l++) {
        const auto& L = W.layers[l];
        for (int t = 0; t < T; t++) {
            A.inv_rms1[l][t] = rmsnorm_fwd(A.x_norm1[l][t], A.x_in[l][t], L.rms_att, D_MODEL);
            matvec(A.Q[l][t], L.Wq, A.x_norm1[l][t], D_MODEL, D_MODEL);
            matvec(A.K[l][t], L.Wk, A.x_norm1[l][t], D_MODEL, D_MODEL);
            matvec(A.V[l][t], L.Wv, A.x_norm1[l][t], D_MODEL, D_MODEL);
            apply_rope(A.Q[l][t], t, rope);
            apply_rope(A.K[l][t], t, rope);
        }

        for (int h = 0; h < N_HEADS; h++) {
            int h_off = h * HEAD_DIM;
            for (int t = 0; t < T; t++) {
                const float* qt = A.Q[l][t] + h_off;
                float* probs = A.att_probs[l][h][t];
                float max_s = -1e30f;
                for (int s = 0; s <= t; s++) {
                    const float* ks = A.K[l][s] + h_off;
                    float dot = 0.0f;
                    for (int d = 0; d < HEAD_DIM; d++) dot += qt[d] * ks[d];
                    float sc = dot * scale;
                    probs[s] = sc;
                    if (sc > max_s) max_s = sc;
                }
                float sum_e = 0.0f;
                for (int s = 0; s <= t; s++) {
                    probs[s] = std::exp(probs[s] - max_s);
                    sum_e += probs[s];
                }
                float inv_sum = 1.0f / sum_e;
                for (int s = 0; s <= t; s++) probs[s] *= inv_sum;

                float* out_h = A.att_out[l][t] + h_off;
                for (int d = 0; d < HEAD_DIM; d++) out_h[d] = 0.0f;
                for (int s = 0; s <= t; s++) {
                    float p = probs[s];
                    const float* vs = A.V[l][s] + h_off;
                    for (int d = 0; d < HEAD_DIM; d++) out_h[d] += p * vs[d];
                }
            }
        }

        for (int t = 0; t < T; t++) {
            float proj[D_MODEL];
            matvec(proj, L.Wo, A.att_out[l][t], D_MODEL, D_MODEL);
            for (int d = 0; d < D_MODEL; d++) A.x_mid[l][t][d] = A.x_in[l][t][d] + proj[d];
        }

        // Switch-style Top-1 Sparse MoE FFN
        float* x_next_base = (l + 1 < N_LAYERS) ? &A.x_in[l + 1][0][0] : &A.x_pre_final[0][0];
        for (int t = 0; t < T; t++) {
            A.inv_rms2[l][t] = rmsnorm_fwd(A.x_norm2[l][t], A.x_mid[l][t], L.rms_ffn, D_MODEL);

            float rlogits[N_EXPERTS];
            matvec(rlogits, L.W_router, A.x_norm2[l][t], N_EXPERTS, D_MODEL);
            float rmax = rlogits[0];
            for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
            float rsum = 0.0f;
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < N_EXPERTS; e++) {
                float ex = std::exp(rlogits[e] - rmax);
                A.router_probs[l][t][e] = ex;
                rsum += ex;
            }
            float rinv = 1.0f / rsum;
            for (int e = 0; e < N_EXPERTS; e++) {
                float p = A.router_probs[l][t][e] * rinv;
                A.router_probs[l][t][e] = p;
                if (p > best_p) { best_p = p; best_e = e; }
            }
            // Scale top-1 router weight by N_EXPERTS? No, Switch uses raw p (or 1.0 + straight-through).
            // Using raw p with residual connection is smooth and exact for backprop!
            A.top_e[l][t] = best_e;
            A.top_w[l][t] = best_p;

            float* x_next = x_next_base + (size_t)t * D_MODEL;
            std::memcpy(x_next, A.x_mid[l][t], D_MODEL * sizeof(float));

            const float* Wg = L.W_gate + (size_t)best_e * H_FFN * D_MODEL;
            const float* Wu = L.W_up   + (size_t)best_e * H_FFN * D_MODEL;
            const float* Wd = L.W_down + (size_t)best_e * D_MODEL * H_FFN;
            matvec(A.gate_pre[l][t], Wg, A.x_norm2[l][t], H_FFN, D_MODEL);
            matvec(A.up_val[l][t],   Wu, A.x_norm2[l][t], H_FFN, D_MODEL);
            for (int h = 0; h < H_FFN; h++) {
                A.swiglu[l][t][h] = silu(A.gate_pre[l][t][h]) * A.up_val[l][t][h];
            }
            matvec_add(x_next, Wd, A.swiglu[l][t], D_MODEL, H_FFN, best_p);
        }
    }

    // Final RMSNorm
    for (int t = 0; t < T; t++) {
        A.inv_rms_final[t] = rmsnorm_fwd(A.x_final[t], A.x_pre_final[t], W.rms_final, D_MODEL);
    }

    // Precompute pointer keys for raw log prefix tokens s in [1 .. sep_pos - 1] (skip BOS at 0)
    int ptr_start = 1;
    int ptr_len = sep_pos - ptr_start;
    for (int s = ptr_start; s < sep_pos; s++) {
        matvec(A.ptr_k[s], W.W_ptr_k, A.x_final[s], D_MODEL, D_MODEL);
    }

    float total_loss = 0.0f;
    float dx_fin_all[MAX_SEQ][D_MODEL];
    std::memset(dx_fin_all, 0, T * D_MODEL * sizeof(float));
    float dptr_k[MAX_SEQ][D_MODEL];
    std::memset(dptr_k, 0, sep_pos * D_MODEL * sizeof(float));

    int loss_cnt = T - sep_pos;
    out_loss_tokens = loss_cnt;
    float inv_loss_cnt = 1.0f / (float)loss_cnt;
    const float ptr_scale = 1.0f / std::sqrt((float)D_MODEL);

    // 8-token tiled lm_head + Pointer-Generator loss & backprop
    for (int t0 = sep_pos; t0 < T; t0 += 8) {
        int blk = std::min(8, T - t0);
        float logits_blk[8][VOCAB_SIZE];

        for (int v = 0; v < VOCAB_SIZE; v++) {
            const float* wrow = W.lm_head + (size_t)v * D_MODEL;
            for (int b = 0; b < blk; b++) {
                const float* xf = A.x_final[t0 + b];
                float acc = 0.0f;
                for (int d = 0; d < D_MODEL; d++) acc += wrow[d] * xf[d];
                logits_blk[b][v] = acc;
            }
        }

        for (int b = 0; b < blk; b++) {
            int t = t0 + b;
            float* lg = logits_blk[b];
            float max_l = lg[0];
            for (int v = 1; v < VOCAB_SIZE; v++) if (lg[v] > max_l) max_l = lg[v];
            float sum_e = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                lg[v] = std::exp(lg[v] - max_l);
                sum_e += lg[v];
            }
            float inv_s = 1.0f / sum_e;
            uint16_t tgt = sample.toks[t + 1];
            float p_vocab_y = lg[tgt] * inv_s;

            // Pointer query & attention over prefix [ptr_start .. sep_pos - 1]
            float q_ptr[D_MODEL];
            matvec(q_ptr, W.W_ptr_q, A.x_final[t], D_MODEL, D_MODEL);

            float p_scores[MAX_SEQ];
            float p_max = -1e30f;
            for (int s = ptr_start; s < sep_pos; s++) {
                float dot = 0.0f;
                for (int d = 0; d < D_MODEL; d++) dot += q_ptr[d] * A.ptr_k[s][d];
                float sc = dot * ptr_scale;
                p_scores[s] = sc;
                if (sc > p_max) p_max = sc;
            }
            float p_sum = 0.0f;
            for (int s = ptr_start; s < sep_pos; s++) {
                p_scores[s] = std::exp(p_scores[s] - p_max);
                p_sum += p_scores[s];
            }
            float p_inv = 1.0f / p_sum;
            float p_copy_y = 0.0f;
            for (int s = ptr_start; s < sep_pos; s++) {
                p_scores[s] *= p_inv;
                if (sample.toks[s] == tgt) p_copy_y += p_scores[s];
            }

            // Copy gate p_gen = sigmoid(w_gen . x_final[t] + b_gen)
            float gen_logit = W.b_gen[0];
            for (int d = 0; d < D_MODEL; d++) gen_logit += W.w_gen[d] * A.x_final[t][d];
            float p_gen = 1.0f / (1.0f + std::exp(-gen_logit));

            float P_y = std::max(1e-12f, p_gen * p_vocab_y + (1.0f - p_gen) * p_copy_y);
            total_loss -= std::log(P_y);

            if (do_backward) {
                float inv_Py = -inv_loss_cnt / P_y;
                float alpha_vocab = (p_gen * p_vocab_y) / P_y;

                // 1. Vocab logits gradient
                for (int v = 0; v < VOCAB_SIZE; v++) {
                    lg[v] = inv_loss_cnt * alpha_vocab * (lg[v] * inv_s - (v == tgt ? 1.0f : 0.0f));
                }

                // 2. Copy gate gradient
                float dgen_logit = inv_Py * (p_vocab_y - p_copy_y) * p_gen * (1.0f - p_gen);
                G.b_gen[0] += dgen_logit;
                for (int d = 0; d < D_MODEL; d++) {
                    G.w_gen[d] += dgen_logit * A.x_final[t][d];
                    dx_fin_all[t][d] += dgen_logit * W.w_gen[d];
                }

                // 3. Pointer attention gradient
                if (p_copy_y > 0.0f) {
                    float da_match = inv_Py * (1.0f - p_gen);
                    float dot_a = da_match * p_copy_y;
                    float dq_ptr[D_MODEL] = {0.0f};
                    for (int s = ptr_start; s < sep_pos; s++) {
                        float da_s = (sample.toks[s] == tgt) ? da_match : 0.0f;
                        float dsc = p_scores[s] * (da_s - dot_a) * ptr_scale;
                        for (int d = 0; d < D_MODEL; d++) {
                            dq_ptr[d] += dsc * A.ptr_k[s][d];
                            dptr_k[s][d] += dsc * q_ptr[d];
                        }
                    }
                    matvec_t_add(dx_fin_all[t], W.W_ptr_q, dq_ptr, D_MODEL, D_MODEL);
                    outer_add(G.W_ptr_q, dq_ptr, A.x_final[t], D_MODEL, D_MODEL);
                }
            }
        }

        if (do_backward) {
            for (int v = 0; v < VOCAB_SIZE; v++) {
                const float* wrow = W.lm_head + (size_t)v * D_MODEL;
                float* grow = G.lm_head + (size_t)v * D_MODEL;
                for (int b = 0; b < blk; b++) {
                    float dl = logits_blk[b][v];
                    const float* xf = A.x_final[t0 + b];
                    float* dxf = dx_fin_all[t0 + b];
                    for (int d = 0; d < D_MODEL; d++) {
                        dxf[d] += dl * wrow[d];
                        grow[d] += dl * xf[d];
                    }
                }
            }
        }
    }

    if (!do_backward) return total_loss;

    // Backprop pointer keys into prefix x_final[s] and W_ptr_k
    for (int s = ptr_start; s < sep_pos; s++) {
        matvec_t_add(dx_fin_all[s], W.W_ptr_k, dptr_k[s], D_MODEL, D_MODEL);
        outer_add(G.W_ptr_k, dptr_k[s], A.x_final[s], D_MODEL, D_MODEL);
    }

    // Backprop through final RMSNorm for all positions 0..T-1
    float dx_cur[MAX_SEQ][D_MODEL];
    std::memset(dx_cur, 0, T * D_MODEL * sizeof(float));
    for (int t = 0; t < T; t++) {
        rmsnorm_bwd(dx_cur[t], G.rms_final, dx_fin_all[t], A.x_pre_final[t], W.rms_final, A.inv_rms_final[t], D_MODEL);
    }

    // Backprop through Transformer layers
    float dx_mid[MAX_SEQ][D_MODEL];
    float dQ[MAX_SEQ][D_MODEL], dK[MAX_SEQ][D_MODEL], dV[MAX_SEQ][D_MODEL];
    float datt_out[MAX_SEQ][D_MODEL];

    for (int l = N_LAYERS - 1; l >= 0; l--) {
        const auto& L = W.layers[l];
        auto& GL = G.layers[l];
        std::memcpy(dx_mid, dx_cur, T * D_MODEL * sizeof(float));

        float expert_frac[N_EXPERTS] = {0.0f};
        for (int t = 0; t < T; t++) expert_frac[A.top_e[l][t]] += 1.0f / (float)T;

        for (int t = 0; t < T; t++) {
            float dx_n2[D_MODEL] = {0.0f};
            int e = A.top_e[l][t];
            float wk = A.top_w[l][t];

            const float* Wg = L.W_gate + (size_t)e * H_FFN * D_MODEL;
            const float* Wu = L.W_up   + (size_t)e * H_FFN * D_MODEL;
            const float* Wd = L.W_down + (size_t)e * D_MODEL * H_FFN;
            float* dWg = GL.W_gate + (size_t)e * H_FFN * D_MODEL;
            float* dWu = GL.W_up   + (size_t)e * H_FFN * D_MODEL;
            float* dWd = GL.W_down + (size_t)e * D_MODEL * H_FFN;

            float y_exp[D_MODEL];
            matvec(y_exp, Wd, A.swiglu[l][t], D_MODEL, H_FFN);
            float dtop_w = 0.0f;
            float dy_scaled[D_MODEL];
            for (int d = 0; d < D_MODEL; d++) {
                dtop_w += dx_cur[t][d] * y_exp[d];
                dy_scaled[d] = dx_cur[t][d] * wk;
            }

            float dswiglu[H_FFN] = {0.0f};
            matvec_t_add(dswiglu, Wd, dy_scaled, D_MODEL, H_FFN);
            outer_add(dWd, dy_scaled, A.swiglu[l][t], D_MODEL, H_FFN);

            float dgate[H_FFN], dup[H_FFN];
            for (int h = 0; h < H_FFN; h++) {
                float g = A.gate_pre[l][t][h];
                float sig = 1.0f / (1.0f + std::exp(-g));
                float sg = g * sig;
                float dsilu = sig * (1.0f + g * (1.0f - sig));
                dup[h] = dswiglu[h] * sg;
                dgate[h] = dswiglu[h] * A.up_val[l][t][h] * dsilu;
            }
            matvec_t_add(dx_n2, Wg, dgate, H_FFN, D_MODEL);
            matvec_t_add(dx_n2, Wu, dup,   H_FFN, D_MODEL);
            outer_add(dWg, dgate, A.x_norm2[l][t], H_FFN, D_MODEL);
            outer_add(dWu, dup,   A.x_norm2[l][t], H_FFN, D_MODEL);

            // Router softmax + load-balance gradient
            float dp[N_EXPERTS];
            float aux_coeff = 0.01f * (float)N_EXPERTS / (float)T;
            for (int ex = 0; ex < N_EXPERTS; ex++) dp[ex] = aux_coeff * expert_frac[ex];
            dp[e] += dtop_w;

            float dot_rp = 0.0f;
            for (int ex = 0; ex < N_EXPERTS; ex++) dot_rp += dp[ex] * A.router_probs[l][t][ex];
            float drlogits[N_EXPERTS];
            for (int ex = 0; ex < N_EXPERTS; ex++) drlogits[ex] = A.router_probs[l][t][ex] * (dp[ex] - dot_rp);

            matvec_t_add(dx_n2, L.W_router, drlogits, N_EXPERTS, D_MODEL);
            outer_add(GL.W_router, drlogits, A.x_norm2[l][t], N_EXPERTS, D_MODEL);
            rmsnorm_bwd(dx_mid[t], GL.rms_ffn, dx_n2, A.x_mid[l][t], L.rms_ffn, A.inv_rms2[l][t], D_MODEL);
        }

        std::memset(datt_out, 0, T * D_MODEL * sizeof(float));
        for (int t = 0; t < T; t++) {
            matvec_t_add(datt_out[t], L.Wo, dx_mid[t], D_MODEL, D_MODEL);
            outer_add(GL.Wo, dx_mid[t], A.att_out[l][t], D_MODEL, D_MODEL);
        }

        std::memset(dQ, 0, T * D_MODEL * sizeof(float));
        std::memset(dK, 0, T * D_MODEL * sizeof(float));
        std::memset(dV, 0, T * D_MODEL * sizeof(float));

        for (int h = 0; h < N_HEADS; h++) {
            int h_off = h * HEAD_DIM;
            for (int t = 0; t < T; t++) {
                const float* dout_h = datt_out[t] + h_off;
                const float* probs = A.att_probs[l][h][t];
                float dprobs[MAX_SEQ];
                float dot_p = 0.0f;
                for (int s = 0; s <= t; s++) {
                    const float* vs = A.V[l][s] + h_off;
                    float* dvs = dV[s] + h_off;
                    float p = probs[s];
                    float dp_s = 0.0f;
                    for (int d = 0; d < HEAD_DIM; d++) {
                        dp_s += dout_h[d] * vs[d];
                        dvs[d] += p * dout_h[d];
                    }
                    dprobs[s] = dp_s;
                    dot_p += p * dp_s;
                }
                float* dqt = dQ[t] + h_off;
                const float* qt = A.Q[l][t] + h_off;
                for (int s = 0; s <= t; s++) {
                    float ds = probs[s] * (dprobs[s] - dot_p) * scale;
                    const float* ks = A.K[l][s] + h_off;
                    float* dks = dK[s] + h_off;
                    for (int d = 0; d < HEAD_DIM; d++) {
                        dqt[d] += ds * ks[d];
                        dks[d] += ds * qt[d];
                    }
                }
            }
        }

        std::memcpy(dx_cur, dx_mid, T * D_MODEL * sizeof(float));
        for (int t = 0; t < T; t++) {
            apply_rope_bwd(dQ[t], t, rope);
            apply_rope_bwd(dK[t], t, rope);

            float dx_n1[D_MODEL] = {0.0f};
            matvec_t_add(dx_n1, L.Wq, dQ[t], D_MODEL, D_MODEL);
            matvec_t_add(dx_n1, L.Wk, dK[t], D_MODEL, D_MODEL);
            matvec_t_add(dx_n1, L.Wv, dV[t], D_MODEL, D_MODEL);

            outer_add(GL.Wq, dQ[t], A.x_norm1[l][t], D_MODEL, D_MODEL);
            outer_add(GL.Wk, dK[t], A.x_norm1[l][t], D_MODEL, D_MODEL);
            outer_add(GL.Wv, dV[t], A.x_norm1[l][t], D_MODEL, D_MODEL);

            rmsnorm_bwd(dx_cur[t], GL.rms_att, dx_n1, A.x_in[l][t], L.rms_att, A.inv_rms1[l][t], D_MODEL);
        }
    }

    for (int t = 0; t < T; t++) {
        uint16_t tok = sample.toks[t];
        float* ge = G.tok_emb + (size_t)tok * D_MODEL;
        for (int d = 0; d < D_MODEL; d++) ge[d] += dx_cur[t][d];
    }

    return total_loss;
}

int main(int argc, char** argv) {
    std::string train_path = "data/tokens_train.bin";
    std::string val_path = "data/tokens_val.bin";
    std::string out_path = "ckpt/ptr_seed42.bin";
    std::string resume_path = "";
    uint64_t seed = 42;
    int max_steps = 500;
    int batch_size = 32;
    float base_lr = 0.006f;
    float wd = 0.01f;
    int num_threads = default_num_threads();

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::printf("Usage: train [--train data/tokens_train.bin] [--val data/tokens_val.bin] [--out ckpt/out.bin] [--resume ckpt_or_q8.bin] [--steps 500] [--batch 32] [--lr 0.006] [--seed 42] [--threads N] [--simd auto|scalar|ssse3|avx2|avx512]\n");
            return 0;
        }
        else if (arg == "--train" && i + 1 < argc) train_path = argv[++i];
        else if (arg == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (arg == "--resume" && i + 1 < argc) resume_path = argv[++i];
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--steps" && i + 1 < argc) max_steps = std::stoi(argv[++i]);
        else if (arg == "--batch" && i + 1 < argc) batch_size = std::stoi(argv[++i]);
        else if (arg == "--lr" && i + 1 < argc) base_lr = std::stof(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
        else if (arg == "--simd" && i + 1 < argc) {
            std::string sb = argv[++i];
            if (sb == "scalar") active_simd_backend() = SimdBackend::SCALAR;
            else if (sb == "ssse3") active_simd_backend() = SimdBackend::SSSE3;
            else if (sb == "avx2") active_simd_backend() = SimdBackend::AVX2;
            else if (sb == "avx512") active_simd_backend() = SimdBackend::AVX512_VNNI;
            else active_simd_backend() = detect_simd_backend();
        }
    }

    init_platform_io();
    num_threads = std::max(1, num_threads);
    ThreadPool pool(num_threads);
    std::printf("logjson-24m Universal Trainer [simd=%s, threads=%d]\n", simd_backend_name(active_simd_backend()), num_threads);

    Dataset train_ds, val_ds;
    if (!train_ds.load(train_path) || !val_ds.load(val_path)) {
        std::cerr << "Failed to load binary token datasets\n";
        return 1;
    }

    ModelWeights W;
    if (!resume_path.empty()) {
        if (!W.load(resume_path)) {
            std::cerr << "Failed to resume from " << resume_path << "\n";
            return 1;
        }
        std::printf("Resumed weights from %s\n", resume_path.c_str());
    } else {
        W.init_random(seed);
    }

    std::printf("logjson-24m v2 (Switch-MoE + Pointer-Generator) | params=%zu (%.2fM) | seed=%llu steps=%d batch=%d lr=%.5f\n",
                TOTAL_PARAMS, TOTAL_PARAMS / 1e6, (unsigned long long)seed, max_steps, batch_size, base_lr);
    std::fflush(stdout);

    std::vector<float> M(TOTAL_PARAMS, 0.0f);
    std::vector<float> V(TOTAL_PARAMS, 0.0f);
    std::vector<ModelWeights> thread_G(num_threads);
    std::vector<SeqActs*> thread_A(num_threads);
    for (int t = 0; t < num_threads; t++) thread_A[t] = new SeqActs();

    RoPETable rope;
    RNG rng(seed ^ (resume_path.empty() ? 0xABCDEF123456789ULL : 0x55AA55AA12345678ULL));

    std::vector<size_t> perm(train_ds.samples.size());
    for (size_t i = 0; i < perm.size(); i++) perm[i] = i;
    auto reshuffle = [&]() {
        for (size_t i = perm.size() - 1; i > 0; i--) {
            size_t j = rng.next_u64() % (i + 1);
            std::swap(perm[i], perm[j]);
        }
    };
    reshuffle();
    size_t cursor = 0;

    auto t_start = std::chrono::steady_clock::now();
    size_t total_toks_seen = 0;
    float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    int warmup = std::max(15, max_steps / 20);

    for (int step = 1; step <= max_steps; step++) {
        std::vector<size_t> batch_idx(batch_size);
        for (int b = 0; b < batch_size; b++) {
            if (cursor >= perm.size()) { reshuffle(); cursor = 0; }
            batch_idx[b] = perm[cursor++];
        }

        double batch_loss = 0.0;
        int batch_loss_toks = 0;
        int batch_seq_toks = 0;

        std::vector<double> t_loss(num_threads, 0.0);
        std::vector<int> t_ltoks(num_threads, 0), t_stoks(num_threads, 0);
        pool.parallel_for(num_threads, 1, [&](int t, int /*tid*/) {
            std::memset(thread_G[t].data.data(), 0, TOTAL_PARAMS * sizeof(float));
        });
        pool.parallel_for(batch_size, 1, [&](int b, int tid) {
            int lt = 0;
            const auto& samp = train_ds.samples[batch_idx[b]];
            float l = forward_backward_one(W, thread_G[tid], *thread_A[tid], rope, samp, true, lt);
            t_loss[tid] += l;
            t_ltoks[tid] += lt;
            t_stoks[tid] += std::min((int)samp.toks.size(), MAX_SEQ);
        });
        for (int t = 0; t < num_threads; t++) {
            batch_loss += t_loss[t];
            batch_loss_toks += t_ltoks[t];
            batch_seq_toks += t_stoks[t];
        }

        float inv_b = 1.0f / (float)batch_size;
        float* G0 = thread_G[0].data.data();
        constexpr int CHUNKS = 64;
        std::vector<double> c_gnorm(CHUNKS, 0.0);
        size_t chunk_sz = (TOTAL_PARAMS + CHUNKS - 1) / CHUNKS;
        pool.parallel_for(CHUNKS, 1, [&](int c, int /*tid*/) {
            size_t i0 = (size_t)c * chunk_sz;
            size_t i1 = std::min(TOTAL_PARAMS, i0 + chunk_sz);
            double local_sq = 0.0;
            for (size_t i = i0; i < i1; i++) {
                float s = G0[i];
                for (int th = 1; th < num_threads; th++) s += thread_G[th].data[i];
                s *= inv_b;
                G0[i] = s;
                local_sq += (double)s * (double)s;
            }
            c_gnorm[c] = local_sq;
        });
        double gnorm_sq = 0.0;
        for (int c = 0; c < CHUNKS; c++) gnorm_sq += c_gnorm[c];
        float gnorm = (float)std::sqrt(gnorm_sq);
        float clip = (gnorm > 1.0f) ? (1.0f / gnorm) : 1.0f;

        float lr;
        if (step <= warmup) {
            lr = base_lr * ((float)step / (float)warmup);
        } else {
            float prog = (float)(step - warmup) / (float)std::max(1, max_steps - warmup);
            lr = base_lr * (0.05f + 0.95f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
        }

        float bc1 = 1.0f - std::pow(beta1, (float)step);
        float bc2 = 1.0f - std::pow(beta2, (float)step);
        float step_lr = lr / bc1;
        float inv_sqrt_bc2 = 1.0f / std::sqrt(bc2);

        float lr_wd = lr * wd;
        pool.parallel_for(CHUNKS, 1, [&](int c, int /*tid*/) {
            size_t i0 = (size_t)c * chunk_sz;
            size_t i1 = std::min(TOTAL_PARAMS, i0 + chunk_sz);
            if (i0 < i1) {
                adamw_chunk_dispatch(W.data.data() + i0, G0 + i0, M.data() + i0, V.data() + i0,
                                     i1 - i0, clip, beta1, beta2, lr_wd, step_lr, inv_sqrt_bc2, eps);
            }
        });

        total_toks_seen += batch_seq_toks;

        if (step == 1 || step % 50 == 0 || step == max_steps) {
            auto now = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - t_start).count();
            double tok_s = total_toks_seen / std::max(1e-6, elapsed);
            double avg_loss = batch_loss / std::max(1, batch_loss_toks);

            if (step % 150 == 0 || step == max_steps) {
                double val_loss = 0.0;
                int val_toks = 0;
                int n_eval = std::min(200, (int)val_ds.samples.size());
                for (int i = 0; i < n_eval; i++) {
                    int lt = 0;
                    val_loss += forward_backward_one(W, thread_G[0], *thread_A[0], rope, val_ds.samples[i], false, lt);
                    val_toks += lt;
                }
                std::printf("step %4d/%d | train_loss=%.4f | val_loss=%.4f | lr=%.5f | gnorm=%.2f | %.0f tok/s | %.1fs\n",
                            step, max_steps, avg_loss, val_loss / std::max(1, val_toks), lr, gnorm, tok_s, elapsed);
            } else {
                std::printf("step %4d/%d | train_loss=%.4f | lr=%.5f | gnorm=%.2f | %.0f tok/s | %.1fs\n",
                            step, max_steps, avg_loss, lr, gnorm, tok_s, elapsed);
            }
            std::fflush(stdout);
        }
    }

    if (!W.save(out_path)) {
        std::cerr << "Failed to save checkpoint to " << out_path << "\n";
        return 1;
    }
    std::printf("Saved 24.45M checkpoint to %s\n", out_path.c_str());

    for (auto* a : thread_A) delete a;
    return 0;
}
