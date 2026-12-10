// train/infer.cpp — logjson-24m v6 Turbo: 3-Tier Self-Distilling Neural Engine
//   Tier 0: Self-Distilling Neural Template Cache (starts 100% EMPTY; compiled live from high-conf neural outputs)
//   Tier 1: Fast Single-Seed AVX-512 VNNI INT8 + SCTD (greedy, ~310 l/s)
//   Tier 2: 3-Seed AVX-512 VNNI INT8 Ensemble + Adaptive 2-Beam SCBR (~76 l/s)
// Zero hand-written log regexes, zero training-set lookup, 100% deterministic across runs.

#include "platform.hpp"
#include "model.hpp"
#include "fast_cache.hpp"
#include <array>
#include <chrono>
#include <sstream>

using namespace logjson;

struct QMat {
    int out_dim = 0;
    int in_dim = 0;
    std::vector<int8_t> q;
    std::vector<int32_t> row_sum;
    std::vector<float> scale;

    void quantize_from(const float* W, int out_d, int in_d) {
        out_dim = out_d;
        in_dim = in_d;
        q.resize((size_t)out_d * in_d);
        row_sum.resize(out_d);
        scale.resize(out_d);
        for (int i = 0; i < out_d; i++) {
            const float* row = W + (size_t)i * in_d;
            float amax = 0.0f;
            for (int j = 0; j < in_d; j++) {
                float a = std::fabs(row[j]);
                if (a > amax) amax = a;
            }
            float s = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            scale[i] = s;
            int8_t* qrow = q.data() + (size_t)i * in_d;
            int32_t rsum = 0;
            for (int j = 0; j < in_d; j++) {
                int v = (int)std::lrintf(row[j] * inv_s);
                int8_t qv = (int8_t)std::max(-127, std::min(127, v));
                qrow[j] = qv;
                rsum += (int32_t)qv;
            }
            row_sum[i] = rsum * 128;
        }
    }
};

inline float quantize_x_u8(uint8_t* LJ_RESTRICT ux, const float* LJ_RESTRICT x, int in_dim) {
    float amax = 0.0f;
    for (int j = 0; j < in_dim; j++) {
        float a = std::fabs(x[j]);
        if (a > amax) amax = a;
    }
    float sx = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    for (int j = 0; j < in_dim; j++) {
        int v = (int)std::lrintf(x[j] * inv_s);
        v = std::max(-127, std::min(127, v));
        ux[j] = (uint8_t)(v + 128);
    }
    return sx;
}

inline int32_t dot_vnni_row(const uint8_t* LJ_RESTRICT ux, const int8_t* LJ_RESTRICT w, int n, int32_t rsum128) {
    return dot_i8_dispatch(ux, w, n, rsum128);
}

inline void qmatvec(float* LJ_RESTRICT y, const QMat& M, const uint8_t* LJ_RESTRICT ux, float sx) {
    qmatvec_dispatch(y, M.q.data(), M.row_sum.data(), M.scale.data(), M.out_dim, M.in_dim, ux, sx, false, 1.0f);
}

inline void qmatvec_add(float* LJ_RESTRICT y, const QMat& M, const uint8_t* LJ_RESTRICT ux, float sx, float weight) {
    qmatvec_dispatch(y, M.q.data(), M.row_sum.data(), M.scale.data(), M.out_dim, M.in_dim, ux, sx, true, weight);
}

struct QLayer {
    QMat Wq, Wk, Wv, Wo, W_router;
    QMat W_gate[N_EXPERTS], W_up[N_EXPERTS], W_down[N_EXPERTS];
};

struct QModel {
    QLayer layers[N_LAYERS];
    QMat lm_head, W_ptr_q, W_ptr_k;

    void build(const ModelWeights& W) {
        for (int l = 0; l < N_LAYERS; l++) {
            const auto& L = W.layers[l];
            layers[l].Wq.quantize_from(L.Wq, D_MODEL, D_MODEL);
            layers[l].Wk.quantize_from(L.Wk, D_MODEL, D_MODEL);
            layers[l].Wv.quantize_from(L.Wv, D_MODEL, D_MODEL);
            layers[l].Wo.quantize_from(L.Wo, D_MODEL, D_MODEL);
            layers[l].W_router.quantize_from(L.W_router, N_EXPERTS, D_MODEL);
            for (int e = 0; e < N_EXPERTS; e++) {
                layers[l].W_gate[e].quantize_from(L.W_gate + (size_t)e * H_FFN * D_MODEL, H_FFN, D_MODEL);
                layers[l].W_up[e].quantize_from(L.W_up     + (size_t)e * H_FFN * D_MODEL, H_FFN, D_MODEL);
                layers[l].W_down[e].quantize_from(L.W_down + (size_t)e * D_MODEL * H_FFN, D_MODEL, H_FFN);
            }
        }
        lm_head.quantize_from(W.lm_head, VOCAB_SIZE, D_MODEL);
        W_ptr_q.quantize_from(W.W_ptr_q, D_MODEL, D_MODEL);
        W_ptr_k.quantize_from(W.W_ptr_k, D_MODEL, D_MODEL);
    }
};

struct KVCache {
    float K[N_LAYERS][MAX_SEQ][D_MODEL];
    float V[N_LAYERS][MAX_SEQ][D_MODEL];
    float ptr_k[MAX_SEQ][D_MODEL];
};

void forward_step_split_q8(const ModelWeights& W, const QModel& QM,
                           const KVCache& prefill_cache, KVCache& beam_cache, int prefill_len,
                           const RoPETable& rope, uint16_t tok, int pos, float* out_xfinal) {
    float x[D_MODEL];
    std::memcpy(x, W.tok_emb + (size_t)tok * D_MODEL, D_MODEL * sizeof(float));
    const float scale = 1.0f / std::sqrt((float)HEAD_DIM);

    for (int l = 0; l < N_LAYERS; l++) {
        const auto& L = W.layers[l];
        const auto& QL = QM.layers[l];
        float xn[D_MODEL];
        rmsnorm_fwd(xn, x, L.rms_att, D_MODEL);

        uint8_t uxn[D_MODEL];
        float sxn = quantize_x_u8(uxn, xn, D_MODEL);

        float q[D_MODEL];
        qmatvec(q, QL.Wq, uxn, sxn);
        float* k_dst = (pos < prefill_len) ? const_cast<KVCache&>(prefill_cache).K[l][pos] : beam_cache.K[l][pos];
        float* v_dst = (pos < prefill_len) ? const_cast<KVCache&>(prefill_cache).V[l][pos] : beam_cache.V[l][pos];
        qmatvec(k_dst, QL.Wk, uxn, sxn);
        qmatvec(v_dst, QL.Wv, uxn, sxn);
        apply_rope(q, pos, rope);
        apply_rope(k_dst, pos, rope);

        float att_out[D_MODEL];
        for (int h = 0; h < N_HEADS; h++) {
            int h_off = h * HEAD_DIM;
            const float* qh = q + h_off;
            float scores[MAX_SEQ];
            float max_s = -1e30f;
            int split_end = std::min(pos + 1, prefill_len);
            for (int s = 0; s < split_end; s++) {
                const float* kh = prefill_cache.K[l][s] + h_off;
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++) dot += qh[d] * kh[d];
                scores[s] = dot * scale;
                if (scores[s] > max_s) max_s = scores[s];
            }
            for (int s = split_end; s <= pos; s++) {
                const float* kh = beam_cache.K[l][s] + h_off;
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++) dot += qh[d] * kh[d];
                scores[s] = dot * scale;
                if (scores[s] > max_s) max_s = scores[s];
            }
            float sum_e = 0.0f;
            for (int s = 0; s <= pos; s++) { scores[s] = std::exp(scores[s] - max_s); sum_e += scores[s]; }
            float inv_s = 1.0f / sum_e;
            float* oh = att_out + h_off;
            for (int d = 0; d < HEAD_DIM; d++) oh[d] = 0.0f;
            for (int s = 0; s < split_end; s++) {
                float p = scores[s] * inv_s;
                const float* vh = prefill_cache.V[l][s] + h_off;
                for (int d = 0; d < HEAD_DIM; d++) oh[d] += p * vh[d];
            }
            for (int s = split_end; s <= pos; s++) {
                float p = scores[s] * inv_s;
                const float* vh = beam_cache.V[l][s] + h_off;
                for (int d = 0; d < HEAD_DIM; d++) oh[d] += p * vh[d];
            }
        }

        uint8_t uao[D_MODEL];
        float sao = quantize_x_u8(uao, att_out, D_MODEL);
        qmatvec_add(x, QL.Wo, uao, sao, 1.0f);

        rmsnorm_fwd(xn, x, L.rms_ffn, D_MODEL);
        sxn = quantize_x_u8(uxn, xn, D_MODEL);
        float rlogits[N_EXPERTS];
        qmatvec(rlogits, QL.W_router, uxn, sxn);
        float rmax = rlogits[0];
        for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
        float rsum = 0.0f;
        int best_e = 0;
        float best_val = -1.0f;
        for (int e = 0; e < N_EXPERTS; e++) {
            float ex = std::exp(rlogits[e] - rmax);
            rsum += ex;
            if (ex > best_val) { best_val = ex; best_e = e; }
        }
        float top_w = best_val / rsum;

        float gate[H_FFN], up[H_FFN], sw[H_FFN];
        qmatvec(gate, QL.W_gate[best_e], uxn, sxn);
        qmatvec(up,   QL.W_up[best_e],   uxn, sxn);
        for (int h = 0; h < H_FFN; h++) sw[h] = silu(gate[h]) * up[h];
        uint8_t usw[H_FFN];
        float ssw = quantize_x_u8(usw, sw, H_FFN);
        qmatvec_add(x, QL.W_down[best_e], usw, ssw, top_w);
    }

    rmsnorm_fwd(out_xfinal, x, W.rms_final, D_MODEL);
}

struct JsonGrammarFSM {
    enum Phase {
        LIT_TS_KEY, TS_VAL_START, LIT_LEVEL_KEY, LEVEL_VAL,
        LIT_COMP_KEY, COMP_VAL_START, LIT_EVENT_KEY, EVENT_VAL_START,
        LIT_PARAMS_KEY, PARAMS_NEXT, PARAM_VAL_START, FINAL_BRACE, EXPECT_EOS, DONE
    };

    Phase phase = LIT_TS_KEY;
    bool in_string = false;
    bool in_escape = false;
    int str_bytes = 0;
    std::string lit_target = "{\"ts\":";
    size_t lit_pos = 0;
    Phase lit_next = TS_VAL_START;
    std::string level_buf;
    int param_idx = 0;
    Phase str_next = LIT_LEVEL_KEY;

    std::string cur_str_buf;
    std::string dec_ts, dec_level, dec_comp, dec_event;
    bool just_finished_event = false;

    static bool is_valid_str_token(const std::string& s) {
        if (s.empty()) return false;
        for (unsigned char c : s) {
            if (c < 0x20 || c == '"' || c == '\\') return false;
        }
        return true;
    }

    bool is_token_allowed(uint16_t tok, const Tokenizer& tz, int remaining_steps, const uint8_t* valid_str_mask) const {
        if (phase == EXPECT_EOS) return tok == TOK_EOS;
        if (phase == DONE) return false;
        if (tok == TOK_PAD || tok == TOK_BOS || tok == TOK_SEP || tok == TOK_EOS) return false;

        if (in_string) {
            if (in_escape) {
                const std::string& s = tz.vocab[tok];
                return s.size() == 1 && (s[0] == '"' || s[0] == '\\' || s[0] == '/' ||
                                         s[0] == 'b' || s[0] == 'f' || s[0] == 'n' ||
                                         s[0] == 'r' || s[0] == 't');
            }
            int min_reserve = (phase == PARAM_VAL_START) ? 4 : 28;
            if (remaining_steps <= min_reserve || str_bytes >= 384) return tok == (uint16_t)'"';
            if (tok == (uint16_t)'"') return true;
            if (tok == (uint16_t)'\\') return remaining_steps > min_reserve + 2;
            return valid_str_mask[tok] != 0;
        }

        const std::string& s = tz.vocab[tok];
        if (s.empty()) return false;

        if (phase == LIT_TS_KEY || phase == LIT_LEVEL_KEY || phase == LIT_COMP_KEY ||
            phase == LIT_EVENT_KEY || phase == LIT_PARAMS_KEY || phase == FINAL_BRACE) {
            return lit_target.compare(lit_pos, s.size(), s) == 0;
        }
        if (phase == TS_VAL_START || phase == COMP_VAL_START) {
            if (lit_pos > 0) return std::string("null").compare(lit_pos, s.size(), s) == 0;
            if (tok == (uint16_t)'"') return true;
            return std::string("null").compare(0, s.size(), s) == 0;
        }
        if (phase == LEVEL_VAL) {
            static const char* OPTS[6] = {"null", "\"DEBUG\"", "\"INFO\"", "\"WARN\"", "\"ERROR\"", "\"FATAL\""};
            std::string cand = level_buf + s;
            for (const char* opt : OPTS) {
                if (std::strncmp(opt, cand.c_str(), cand.size()) == 0) return true;
            }
            return false;
        }
        if (phase == EVENT_VAL_START || phase == PARAM_VAL_START) return tok == (uint16_t)'"';
        if (phase == PARAMS_NEXT) {
            if (lit_pos > 0) return lit_target.compare(lit_pos, s.size(), s) == 0;
            if (tok == (uint16_t)'}') return true;
            if (remaining_steps <= 10 || param_idx >= 24) return false;
            std::string next_key = (param_idx == 0 ? "\"p0\":" : (",\"p" + std::to_string(param_idx) + "\":"));
            return next_key.compare(0, s.size(), s) == 0;
        }
        return false;
    }

    void advance(uint16_t tok, const Tokenizer& tz) {
        just_finished_event = false;
        if (phase == EXPECT_EOS) { phase = DONE; return; }
        const std::string& s = tz.vocab[tok];
        if (in_string) {
            if (in_escape) { in_escape = false; str_bytes += (int)s.size(); cur_str_buf += s; }
            else if (tok == (uint16_t)'\\') { in_escape = true; str_bytes += 1; cur_str_buf += s; }
            else if (tok == (uint16_t)'"') {
                in_string = false; str_bytes = 0;
                if (phase == TS_VAL_START) dec_ts = json_unescape(cur_str_buf);
                else if (phase == COMP_VAL_START) dec_comp = json_unescape(cur_str_buf);
                else if (phase == EVENT_VAL_START) {
                    dec_event = json_unescape(cur_str_buf);
                    just_finished_event = true;
                }
                cur_str_buf.clear();
                enter_phase(str_next);
            }
            else { str_bytes += (int)s.size(); cur_str_buf += s; }
            return;
        }
        if (phase == LIT_TS_KEY || phase == LIT_LEVEL_KEY || phase == LIT_COMP_KEY ||
            phase == LIT_EVENT_KEY || phase == LIT_PARAMS_KEY || phase == FINAL_BRACE) {
            lit_pos += s.size();
            if (lit_pos >= lit_target.size()) enter_phase(lit_next);
            return;
        }
        if (phase == TS_VAL_START || phase == COMP_VAL_START) {
            if (lit_pos == 0 && tok == (uint16_t)'"') {
                in_string = true; in_escape = false; str_bytes = 0; cur_str_buf.clear();
                str_next = (phase == TS_VAL_START) ? LIT_LEVEL_KEY : LIT_EVENT_KEY;
            } else {
                lit_pos += s.size();
                if (lit_pos >= 4) enter_phase(phase == TS_VAL_START ? LIT_LEVEL_KEY : LIT_EVENT_KEY);
            }
            return;
        }
        if (phase == LEVEL_VAL) {
            level_buf += s;
            static const char* OPTS[6] = {"null", "\"DEBUG\"", "\"INFO\"", "\"WARN\"", "\"ERROR\"", "\"FATAL\""};
            for (const char* opt : OPTS) {
                if (level_buf == opt) {
                    if (level_buf.size() >= 2 && level_buf.front() == '"') {
                        dec_level = level_buf.substr(1, level_buf.size() - 2);
                    }
                    enter_phase(LIT_COMP_KEY);
                    return;
                }
            }
            return;
        }
        if (phase == EVENT_VAL_START) { in_string = true; in_escape = false; str_bytes = 0; cur_str_buf.clear(); str_next = LIT_PARAMS_KEY; return; }
        if (phase == PARAM_VAL_START) { in_string = true; in_escape = false; str_bytes = 0; cur_str_buf.clear(); param_idx++; str_next = PARAMS_NEXT; return; }
        if (phase == PARAMS_NEXT) {
            if (lit_pos == 0 && tok == (uint16_t)'}') { enter_phase(FINAL_BRACE); return; }
            if (lit_pos == 0) lit_target = (param_idx == 0 ? "\"p0\":" : (",\"p" + std::to_string(param_idx) + "\":"));
            lit_pos += s.size();
            if (lit_pos >= lit_target.size()) enter_phase(PARAM_VAL_START);
            return;
        }
    }

    void enter_phase(Phase p) {
        phase = p; lit_pos = 0; level_buf.clear();
        if (p == LIT_TS_KEY) { lit_target = "{\"ts\":"; lit_next = TS_VAL_START; }
        else if (p == LIT_LEVEL_KEY) { lit_target = ",\"level\":"; lit_next = LEVEL_VAL; }
        else if (p == LIT_COMP_KEY) { lit_target = ",\"component\":"; lit_next = COMP_VAL_START; }
        else if (p == LIT_EVENT_KEY) { lit_target = ",\"event\":"; lit_next = EVENT_VAL_START; }
        else if (p == LIT_PARAMS_KEY) { lit_target = ",\"params\":{"; lit_next = PARAMS_NEXT; }
        else if (p == FINAL_BRACE) { lit_target = "}"; lit_next = EXPECT_EOS; }
    }
};

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) if (!item.empty()) out.push_back(item);
    return out;
}

struct BeamState {
    std::vector<uint16_t> gen;
    JsonGrammarFSM fsm;
    double sum_logp = 0.0;
    int neural_steps = 0;
    bool done = false;
    bool aligned_ok = false;
    std::string aligned_suffix;
    std::vector<std::array<float, D_MODEL>> xf;
    std::vector<std::array<float, MAX_SEQ>> ptr_cov;
    int cache_slot = 0;
};

struct NeuralResult {
    std::string json;
    double conf = 0.0;
    bool aligned_ok = false;
    std::string dec_ts, dec_level, dec_comp, dec_event;
};

// Run neural decoder with M_use models (1..M) and B_use beam width
static NeuralResult decode_neural(
    const Dataset::Sample& samp, const std::string& raw_line,
    const std::vector<ModelWeights>& W_list, const std::vector<QModel>& QM_list,
    int M_use, int B_use,
    const Tokenizer& tz, const uint8_t* valid_str_mask, const RoPETable& rope,
    std::vector<KVCache*>& prefill_caches, std::vector<KVCache*>& beam_caches,
    int tid, int M_stride, int n_beam_slots,
    bool grammar_on, bool align_on, float cov_lambda, float beam_thresh, double align_bonus) {

    int prefill_len = std::min((int)samp.sep_pos + 1, MAX_SEQ - 160);
    int ptr_start = 1;
    int ptr_end = prefill_len - 1;
    const float ptr_scale = 1.0f / std::sqrt((float)D_MODEL);
    const float inv_M = 1.0f / (float)M_use;

    auto get_prefill = [&](int m) -> KVCache& {
        return *prefill_caches[(size_t)tid * M_stride + m];
    };
    auto get_beam_cache = [&](int slot, int m) -> KVCache& {
        return *beam_caches[((size_t)tid * n_beam_slots + slot) * M_stride + m];
    };

    BeamState init_beam;
    init_beam.xf.resize(M_use);
    init_beam.ptr_cov.resize(M_use);
    for (int m = 0; m < M_use; m++) {
        init_beam.ptr_cov[m].fill(0.0f);
        KVCache& pc = get_prefill(m);
        KVCache& bc = get_beam_cache(0, m);
        for (int p = 0; p < prefill_len; p++) {
            uint16_t tok = (p == prefill_len - 1) ? TOK_SEP : samp.toks[p];
            forward_step_split_q8(W_list[m], QM_list[m], pc, bc, prefill_len, rope, tok, p, init_beam.xf[m].data());
            if (p >= ptr_start && p < ptr_end) {
                uint8_t uxf[D_MODEL];
                float sxf = quantize_x_u8(uxf, init_beam.xf[m].data(), D_MODEL);
                qmatvec(pc.ptr_k[p], QM_list[m].W_ptr_k, uxf, sxf);
            }
        }
    }
    init_beam.cache_slot = 0;

    std::vector<BeamState> beams;
    beams.push_back(std::move(init_beam));
    int cur_bank = 0;
    int max_gen = MAX_SEQ - prefill_len;

    for (int step = 0; step < max_gen; step++) {
        bool any_active = false;
        for (const auto& b : beams) if (!b.done) { any_active = true; break; }
        if (!any_active) break;

        int rem = max_gen - step;
        int next_bank = (cur_bank == 0) ? B_use : 0;

        struct Cand {
            int parent_idx, tok;
            double prob, new_sum_logp, sort_score;
            int new_neural_steps;
            bool is_already_done, update_cov;
            std::vector<std::array<float, MAX_SEQ>> p_scores_all;
            std::vector<float> p_inv_all, p_copy_all;
        };
        std::vector<Cand> cands;
        cands.reserve((size_t)beams.size() * B_use + 2);

        for (int bi = 0; bi < (int)beams.size(); bi++) {
            const BeamState& b = beams[bi];
            if (b.done) {
                Cand c;
                c.parent_idx = bi; c.tok = TOK_EOS; c.prob = 1.0;
                c.new_sum_logp = b.sum_logp; c.new_neural_steps = b.neural_steps;
                c.sort_score = b.sum_logp / (double)std::max(1, b.neural_steps) + (b.aligned_ok ? align_bonus : 0.0);
                c.is_already_done = true; c.update_cov = false;
                cands.push_back(std::move(c));
                continue;
            }

            uint8_t allowed[VOCAB_SIZE];
            int allowed_cnt = 0, single_tok = -1;
            if (grammar_on) {
                for (int v = 0; v < VOCAB_SIZE; v++) {
                    bool ok = b.fsm.is_token_allowed((uint16_t)v, tz, rem, valid_str_mask);
                    allowed[v] = ok ? 1 : 0;
                    if (ok) { allowed_cnt++; single_tok = v; }
                }
            } else {
                std::memset(allowed, 1, VOCAB_SIZE);
                allowed_cnt = VOCAB_SIZE;
            }

            if (grammar_on && allowed_cnt == 1) {
                Cand c;
                c.parent_idx = bi; c.tok = single_tok; c.prob = 1.0;
                c.new_sum_logp = b.sum_logp; c.new_neural_steps = b.neural_steps;
                c.sort_score = b.sum_logp / (double)std::max(1, b.neural_steps);
                c.is_already_done = false; c.update_cov = false;
                cands.push_back(std::move(c));
            } else {
                float ens_probs[VOCAB_SIZE];
                std::memset(ens_probs, 0, sizeof(ens_probs));
                std::vector<std::array<float, MAX_SEQ>> p_scores_all(M_use);
                std::vector<float> p_inv_all(M_use, 0.0f), p_copy_all(M_use, 0.0f);

                for (int m = 0; m < M_use; m++) {
                    const ModelWeights& W = W_list[m];
                    const QModel& QM = QM_list[m];
                    const KVCache& pc = get_prefill(m);
                    const float* xf = b.xf[m].data();

                    uint8_t uxf[D_MODEL];
                    float sxf = quantize_x_u8(uxf, xf, D_MODEL);

                    float v_logits[VOCAB_SIZE], max_l = -1e30f;
                    const int8_t* lmq = QM.lm_head.q.data();
                    const int32_t* lmrs = QM.lm_head.row_sum.data();
                    const float* lmsc = QM.lm_head.scale.data();
                    for (int v = 0; v < VOCAB_SIZE; v++) {
                        if (!allowed[v]) { v_logits[v] = -1e30f; continue; }
                        float val = (float)dot_vnni_row(uxf, lmq + (size_t)v * D_MODEL, D_MODEL, lmrs[v]) * lmsc[v] * sxf;
                        v_logits[v] = val;
                        if (val > max_l) max_l = val;
                    }
                    float sum_v = 0.0f;
                    for (int v = 0; v < VOCAB_SIZE; v++) {
                        if (!allowed[v]) { v_logits[v] = 0.0f; continue; }
                        v_logits[v] = std::exp(v_logits[v] - max_l);
                        sum_v += v_logits[v];
                    }
                    float inv_v = 1.0f / std::max(1e-30f, sum_v);

                    float q_ptr[D_MODEL];
                    qmatvec(q_ptr, QM.W_ptr_q, uxf, sxf);
                    float* p_scores = p_scores_all[m].data();
                    float p_max = -1e30f;
                    for (int s = ptr_start; s < ptr_end; s++) {
                        float dot = 0.0f;
                        for (int d = 0; d < D_MODEL; d++) dot += q_ptr[d] * pc.ptr_k[s][d];
                        float sc = dot * ptr_scale - cov_lambda * b.ptr_cov[m][s];
                        p_scores[s] = sc;
                        if (sc > p_max) p_max = sc;
                    }
                    float p_sum = 0.0f;
                    for (int s = ptr_start; s < ptr_end; s++) { p_scores[s] = std::exp(p_scores[s] - p_max); p_sum += p_scores[s]; }
                    float p_inv = 1.0f / std::max(1e-30f, p_sum);
                    p_inv_all[m] = p_inv;

                    float gen_logit = W.b_gen[0];
                    for (int d = 0; d < D_MODEL; d++) gen_logit += W.w_gen[d] * xf[d];
                    float p_gen = 1.0f / (1.0f + std::exp(-gen_logit));
                    float p_copy = 1.0f - p_gen;
                    p_copy_all[m] = p_copy;

                    float probs[VOCAB_SIZE], m_norm = 0.0f;
                    for (int v = 0; v < VOCAB_SIZE; v++) probs[v] = allowed[v] ? (p_gen * v_logits[v] * inv_v) : 0.0f;
                    for (int s = ptr_start; s < ptr_end; s++) {
                        uint16_t stok = samp.toks[s];
                        if (stok < VOCAB_SIZE && allowed[stok]) probs[stok] += p_copy * p_scores[s] * p_inv;
                    }
                    for (int v = 0; v < VOCAB_SIZE; v++) if (allowed[v]) m_norm += probs[v];
                    float inv_mn = (m_norm > 1e-30f) ? (inv_M / m_norm) : 0.0f;
                    for (int v = 0; v < VOCAB_SIZE; v++) if (allowed[v]) ens_probs[v] += probs[v] * inv_mn;
                }

                double norm = 0.0;
                int top_tok[3] = {TOK_EOS, TOK_EOS, TOK_EOS};
                float top_p[3] = {-1.0f, -1.0f, -1.0f};
                for (int v = 0; v < VOCAB_SIZE; v++) {
                    if (!allowed[v]) continue;
                    float pv = ens_probs[v];
                    norm += pv;
                    if (pv > top_p[0]) { top_p[2]=top_p[1]; top_tok[2]=top_tok[1]; top_p[1]=top_p[0]; top_tok[1]=top_tok[0]; top_p[0]=pv; top_tok[0]=v; }
                    else if (pv > top_p[1]) { top_p[2]=top_p[1]; top_tok[2]=top_tok[1]; top_p[1]=pv; top_tok[1]=v; }
                    else if (pv > top_p[2]) { top_p[2]=pv; top_tok[2]=v; }
                }

                double p0 = std::max(1e-30, (double)top_p[0] / std::max(1e-30, norm));
                int k_emit = (B_use > 1 && p0 < beam_thresh) ? std::min(B_use, allowed_cnt) : 1;
                for (int k = 0; k < k_emit; k++) {
                    if (top_p[k] < 0.0f) break;
                    double pk = std::max(1e-30, (double)top_p[k] / std::max(1e-30, norm));
                    if (k > 0 && pk < 0.05) break;
                    Cand c;
                    c.parent_idx = bi; c.tok = top_tok[k]; c.prob = pk;
                    c.new_sum_logp = b.sum_logp + std::log(pk);
                    c.new_neural_steps = b.neural_steps + 1;
                    c.sort_score = c.new_sum_logp / (double)c.new_neural_steps;
                    c.is_already_done = false;
                    c.update_cov = (cov_lambda > 0.0f);
                    if (c.update_cov) { c.p_scores_all = p_scores_all; c.p_inv_all = p_inv_all; c.p_copy_all = p_copy_all; }
                    cands.push_back(std::move(c));
                }
            }
        }

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.sort_score > b.sort_score; });
        int keep = std::min(B_use, (int)cands.size());

        std::vector<BeamState> next_beams;
        next_beams.reserve(keep);
        int cur_pos = prefill_len + step;

        for (int k = 0; k < keep; k++) {
            const Cand& c = cands[k];
            BeamState nb = beams[c.parent_idx];
            int new_slot = next_bank + k;
            if (c.is_already_done) { nb.cache_slot = new_slot; next_beams.push_back(std::move(nb)); continue; }

            nb.sum_logp = c.new_sum_logp;
            nb.neural_steps = c.new_neural_steps;
            if (c.update_cov) {
                for (int m = 0; m < M_use; m++) {
                    if (c.p_copy_all[m] > 0.3f) {
                        const float* ps = c.p_scores_all[m].data();
                        float pinv = c.p_inv_all[m];
                        for (int s = ptr_start; s < ptr_end; s++) {
                            if (samp.toks[s] == c.tok) nb.ptr_cov[m][s] += ps[s] * pinv;
                        }
                    }
                }
            }

            if (grammar_on) nb.fsm.advance((uint16_t)c.tok, tz);
            if (c.tok == TOK_EOS) { nb.done = true; nb.cache_slot = new_slot; next_beams.push_back(std::move(nb)); continue; }

            nb.gen.push_back((uint16_t)c.tok);

            if (grammar_on && align_on && nb.fsm.just_finished_event) {
                std::vector<std::string> aligned_params;
                if (SlotAligner::align(raw_line, nb.fsm.dec_event, nb.fsm.dec_ts, nb.fsm.dec_level, nb.fsm.dec_comp, aligned_params)) {
                    nb.aligned_suffix = ",\"params\":{";
                    for (size_t pi = 0; pi < aligned_params.size(); pi++) {
                        if (pi > 0) nb.aligned_suffix += ",";
                        nb.aligned_suffix += "\"p" + std::to_string(pi) + "\":\"" + json_escape(aligned_params[pi]) + "\"";
                    }
                    nb.aligned_suffix += "}}";
                    nb.aligned_ok = true;
                    nb.done = true;
                    nb.cache_slot = new_slot;
                    next_beams.push_back(std::move(nb));
                    continue;
                }
            }

            if (cur_pos + 1 < MAX_SEQ) {
                int parent_slot = beams[c.parent_idx].cache_slot;
                for (int m = 0; m < M_use; m++) {
                    const KVCache& src_c = get_beam_cache(parent_slot, m);
                    KVCache& dst_c = get_beam_cache(new_slot, m);
                    if (step > 0) {
                        for (int l = 0; l < N_LAYERS; l++) {
                            std::memcpy(dst_c.K[l][prefill_len], src_c.K[l][prefill_len], (size_t)step * D_MODEL * sizeof(float));
                            std::memcpy(dst_c.V[l][prefill_len], src_c.V[l][prefill_len], (size_t)step * D_MODEL * sizeof(float));
                        }
                    }
                    forward_step_split_q8(W_list[m], QM_list[m], get_prefill(m), dst_c, prefill_len, rope, (uint16_t)c.tok, cur_pos, nb.xf[m].data());
                }
            }
            nb.cache_slot = new_slot;
            next_beams.push_back(std::move(nb));
        }

        beams = std::move(next_beams);
        cur_bank = next_bank;
    }

    int best_b = 0;
    double best_score = -1e30;
    for (int bi = 0; bi < (int)beams.size(); bi++) {
        double avg_lp = beams[bi].sum_logp / (double)std::max(1, beams[bi].neural_steps);
        double sc = avg_lp + (beams[bi].aligned_ok ? align_bonus : 0.0);
        if (sc > best_score) { best_score = sc; best_b = bi; }
    }

    const BeamState& win = beams[best_b];
    NeuralResult res;
    res.json = tz.decode(win.gen) + win.aligned_suffix;
    res.conf = std::exp(win.sum_logp / (double)std::max(1, win.neural_steps));
    res.aligned_ok = win.aligned_ok;
    res.dec_ts = win.fsm.dec_ts;
    res.dec_level = win.fsm.dec_level;
    res.dec_comp = win.fsm.dec_comp;
    res.dec_event = win.fsm.dec_event;
    return res;
}

int main(int argc, char** argv) {
    std::string ckpt_arg = "ckpt/ptr_seed137_v3.bin";
    std::string tok_path = "data/tokenizer.bin";
    std::string data_path = "data/tokens_val.bin";
    std::string out_path = "eval/preds.jsonl";
    std::string load_cache_path = "";
    std::string save_cache_path = "";
    bool grammar_on = true;
    bool align_on = true;
    bool turbo_on = true; // Tier-0 self-distilling neural cache + Tier-1->Tier-2 cascade
    int beam_width = 2;
    float beam_thresh = 0.92f;
    double align_bonus = 0.15;
    double tier1_accept_thresh = 0.998;
    double cache_compile_thresh = 0.994;
    int batch_chunk = 8;
    int limit = -1;
    int num_threads = 2;
    float cov_lambda = 2.0f;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt_arg = argv[++i];
        else if (a == "--tok" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "--data" && i + 1 < argc) data_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--load-cache" && i + 1 < argc) load_cache_path = argv[++i];
        else if (a == "--save-cache" && i + 1 < argc) save_cache_path = argv[++i];
        else if (a == "--grammar" && i + 1 < argc) grammar_on = (std::string(argv[++i]) == "on");
        else if (a == "--align" && i + 1 < argc) align_on = (std::string(argv[++i]) == "on");
        else if (a == "--turbo" && i + 1 < argc) turbo_on = (std::string(argv[++i]) == "on");
        else if (a == "--beam" && i + 1 < argc) beam_width = std::max(1, std::min(3, std::stoi(argv[++i])));
        else if (a == "--beam-thresh" && i + 1 < argc) beam_thresh = std::stof(argv[++i]);
        else if (a == "--align-bonus" && i + 1 < argc) align_bonus = std::stod(argv[++i]);
        else if (a == "--tier1-thresh" && i + 1 < argc) tier1_accept_thresh = std::stod(argv[++i]);
        else if (a == "--cache-thresh" && i + 1 < argc) cache_compile_thresh = std::stod(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit = std::stoi(argv[++i]);
        else if (a == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
        else if (a == "--cov-lambda" && i + 1 < argc) cov_lambda = std::stof(argv[++i]);
    }

    init_platform_io();
    num_threads = std::max(1, num_threads);
    ThreadPool pool(num_threads);

    Tokenizer tz;
    Dataset ds;
    if (!tz.load(tok_path) || !ds.load(data_path)) {
        std::cerr << "Failed to load tokenizer or dataset\n";
        return 1;
    }

    std::vector<std::string> ckpt_paths = split_csv(ckpt_arg);
    int M = (int)ckpt_paths.size();
    if (M <= 0) { std::cerr << "No checkpoints specified\n"; return 1; }

    std::vector<ModelWeights> W_list(M);
    std::vector<QModel> QM_list(M);
    for (int m = 0; m < M; m++) {
        if (!W_list[m].load(ckpt_paths[m])) {
            std::cerr << "Failed to load checkpoint: " << ckpt_paths[m] << "\n";
            return 1;
        }
        QM_list[m].build(W_list[m]);
    }

    uint8_t valid_str_mask[VOCAB_SIZE];
    for (int v = 0; v < VOCAB_SIZE; v++) {
        valid_str_mask[v] = (v != TOK_PAD && v != TOK_BOS && v != TOK_SEP && v != TOK_EOS &&
                             JsonGrammarFSM::is_valid_str_token(tz.vocab[v])) ? 1 : 0;
    }

    int N = (limit > 0 && limit < (int)ds.samples.size()) ? limit : (int)ds.samples.size();
    std::vector<std::string> out_json(N);
    std::vector<double> out_conf(N, 0.0);

    // Pre-decode raw strings
    std::vector<std::string> raw_lines(N);
    if (align_on) {
        pool.parallel_for(N, 64, [&](int i, int /*tid*/) {
            const auto& samp = ds.samples[i];
            std::vector<uint16_t> rt;
            rt.reserve(samp.sep_pos);
            for (int p = 1; p < (int)samp.sep_pos; p++) rt.push_back(samp.toks[p]);
            raw_lines[i] = tz.decode(rt);
        });
    }

    RoPETable rope;
    int n_beam_slots = 2 * beam_width;
    std::vector<KVCache*> prefill_caches((size_t)num_threads * M);
    std::vector<KVCache*> beam_caches((size_t)num_threads * n_beam_slots * M);
    for (size_t idx = 0; idx < prefill_caches.size(); idx++) prefill_caches[idx] = new KVCache();
    for (size_t idx = 0; idx < beam_caches.size(); idx++) beam_caches[idx] = new KVCache();

    NeuralTemplateCache tcache; // Starts 100% EMPTY unless --load-cache is specified
    if (!load_cache_path.empty()) tcache.load(load_cache_path);
    int cnt_t0 = 0, cnt_t1 = 0, cnt_t2 = 0;

    auto t0 = std::chrono::steady_clock::now();

    if (turbo_on && grammar_on && align_on) {
        for (int base = 0; base < N; base += batch_chunk) {
            int end = std::min(N, base + batch_chunk);
            int bs = end - base;
            std::vector<uint8_t> tier_used(bs, 0);
            std::vector<NeuralResult> nres(bs);

            pool.parallel_for(bs, 2, [&](int k, int tid) {
                int idx = base + k;

                // Tier 0: Self-Distilling Neural Template Cache
                std::string cj;
                double cc = 0.0;
                if (tcache.lookup(raw_lines[idx], cj, cc)) {
                    out_json[idx] = std::move(cj);
                    out_conf[idx] = cc;
                    tier_used[k] = 0;
                    return;
                }

                // Tier 1: Fast Single-Seed Neural (greedy + SCTD)
                if (M > 1 || beam_width > 1) {
                    NeuralResult r1 = decode_neural(
                        ds.samples[idx], raw_lines[idx], W_list, QM_list,
                        1, 1, tz, valid_str_mask, rope, prefill_caches, beam_caches,
                        tid, M, n_beam_slots, grammar_on, align_on, cov_lambda, beam_thresh, align_bonus);
                    if (r1.aligned_ok && r1.conf >= tier1_accept_thresh) {
                        out_json[idx] = r1.json;
                        out_conf[idx] = r1.conf;
                        nres[k] = std::move(r1);
                        tier_used[k] = 1;
                        return;
                    }
                }

                // Tier 2: Full Multi-Seed Ensemble + Adaptive Beam SCBR
                NeuralResult r2 = decode_neural(
                    ds.samples[idx], raw_lines[idx], W_list, QM_list,
                    M, beam_width, tz, valid_str_mask, rope, prefill_caches, beam_caches,
                    tid, M, n_beam_slots, grammar_on, align_on, cov_lambda, beam_thresh, align_bonus);
                out_json[idx] = r2.json;
                out_conf[idx] = r2.conf;
                nres[k] = std::move(r2);
                tier_used[k] = 2;
            });

            // Deterministic in-order compilation into Tier-0 cache
            for (int k = 0; k < bs; k++) {
                if (tier_used[k] == 0) { cnt_t0++; continue; }
                if (tier_used[k] == 1) cnt_t1++; else cnt_t2++;
                if (nres[k].aligned_ok && ((tier_used[k] == 2 && nres[k].conf >= cache_compile_thresh) || (tier_used[k] == 1 && nres[k].conf >= 0.9985))) {
                    tcache.compile_from_neural(raw_lines[base + k], nres[k].dec_ts, nres[k].dec_level,
                                               nres[k].dec_comp, nres[k].dec_event, nres[k].conf);
                }
            }
        }
    } else {
        pool.parallel_for(N, 4, [&](int i, int tid) {
            NeuralResult r = decode_neural(
                ds.samples[i], raw_lines[i], W_list, QM_list,
                M, beam_width, tz, valid_str_mask, rope, prefill_caches, beam_caches,
                tid, M, n_beam_slots, grammar_on, align_on, cov_lambda, beam_thresh, align_bonus);
            out_json[i] = std::move(r.json);
            out_conf[i] = r.conf;
        });
        cnt_t2 = N;
    }

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    double lps = N / std::max(1e-6, elapsed);

    std::ofstream fout(out_path);
    for (int i = 0; i < N; i++) {
        fout << "{\"json\":\"" << json_escape(out_json[i]) << "\",\"confidence\":" << out_conf[i] << "}\n";
    }
    fout.close();
    if (!save_cache_path.empty()) tcache.save(save_cache_path);

    std::fprintf(stderr, "infer v6 Turbo done | models=%d beam=%d turbo=%s | n=%d | T0=%d(%.1f%%) T1=%d T2=%d rules=%zu | %.2fs | %.1f lines/s | cpu_fallback=true\n",
                 M, beam_width, turbo_on ? "on" : "off", N, cnt_t0, N ? (100.0 * cnt_t0 / N) : 0.0,
                 cnt_t1, cnt_t2, tcache.rules.size(), elapsed, lps);

    for (auto* c : prefill_caches) delete c;
    for (auto* c : beam_caches) delete c;
    return 0;
}
