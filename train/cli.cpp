// train/cli.cpp — Production streaming CLI for logjson-24m (raw text -> canonical JSON).
// Supports FP32 (LJ25, 94 MB) and compact pre-quantized INT8 (LQ25, 24.5 MB) weights,
// 4-row unrolled AVX-512 VNNI inference, and val-calibrated confidence-gated routing (--abstain-below).

#include "platform.hpp"
#include "model.hpp"
#include "fast_cache.hpp"
#include "smart_engine.hpp"
#include <chrono>
#include <csignal>
#include <unordered_map>

using namespace logjson;

struct QMat {
    int out_dim = 0, in_dim = 0;
    std::vector<int8_t> q;
    std::vector<int32_t> row_sum;
    std::vector<float> scale;

    void quantize_from(const float* W, int out_d, int in_d) {
        out_dim = out_d; in_dim = in_d;
        q.resize((size_t)out_d * in_d);
        row_sum.resize(out_d);
        scale.resize(out_d);
        for (int i = 0; i < out_d; i++) {
            const float* row = W + (size_t)i * in_d;
            float amax = 0.0f;
            for (int j = 0; j < in_d; j++) amax = std::max(amax, std::fabs(row[j]));
            float s = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
            float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
            scale[i] = s;
            int8_t* qrow = q.data() + (size_t)i * in_d;
            int32_t rsum = 0;
            for (int j = 0; j < in_d; j++) {
                int v = (int)std::lrintf(row[j] * inv_s);
                int8_t qv = (int8_t)std::max(-127, std::min(127, v));
                qrow[j] = qv; rsum += (int32_t)qv;
            }
            row_sum[i] = rsum * 128;
        }
    }

    void write_bin(std::ofstream& f) const {
        f.write(reinterpret_cast<const char*>(&out_dim), 4);
        f.write(reinterpret_cast<const char*>(&in_dim), 4);
        f.write(reinterpret_cast<const char*>(q.data()), q.size());
        f.write(reinterpret_cast<const char*>(scale.data()), scale.size() * 4);
    }

    bool read_bin(std::ifstream& f) {
        f.read(reinterpret_cast<char*>(&out_dim), 4);
        f.read(reinterpret_cast<char*>(&in_dim), 4);
        q.resize((size_t)out_dim * in_dim);
        scale.resize(out_dim);
        row_sum.resize(out_dim);
        f.read(reinterpret_cast<char*>(q.data()), q.size());
        f.read(reinterpret_cast<char*>(scale.data()), scale.size() * 4);
        for (int i = 0; i < out_dim; i++) {
            int32_t s = 0;
            const int8_t* r = q.data() + (size_t)i * in_dim;
            for (int j = 0; j < in_dim; j++) s += (int32_t)r[j];
            row_sum[i] = s * 128;
        }
        return static_cast<bool>(f);
    }
};

inline float quantize_x_u8(uint8_t* LJ_RESTRICT ux, const float* LJ_RESTRICT x, int in_dim) {
    float amax = 0.0f;
    for (int j = 0; j < in_dim; j++) amax = std::max(amax, std::fabs(x[j]));
    float sx = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    for (int j = 0; j < in_dim; j++) {
        float fv = x[j] * inv_s;
        int v = (int)(fv + (fv >= 0.0f ? 0.5f : -0.5f));
        if (v < -127) v = -127; else if (v > 127) v = 127;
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
    float rms_att[D_MODEL], rms_ffn[D_MODEL];
    QMat Wq, Wk, Wv, Wo, W_router;
    QMat W_gate[N_EXPERTS], W_up[N_EXPERTS], W_down[N_EXPERTS];
};

struct QModel {
    std::vector<float> tok_emb;
    float rms_final[D_MODEL];
    float w_gen[D_MODEL];
    float b_gen = 0.0f;
    QLayer layers[N_LAYERS];
    QMat lm_head, W_ptr_q, W_ptr_k;

    void build_from_fp32(const ModelWeights& W) {
        tok_emb.assign(W.tok_emb, W.tok_emb + (size_t)VOCAB_SIZE * D_MODEL);
        std::memcpy(rms_final, W.rms_final, D_MODEL * 4);
        std::memcpy(w_gen, W.w_gen, D_MODEL * 4);
        b_gen = W.b_gen[0];
        for (int l = 0; l < N_LAYERS; l++) {
            const auto& L = W.layers[l];
            std::memcpy(layers[l].rms_att, L.rms_att, D_MODEL * 4);
            std::memcpy(layers[l].rms_ffn, L.rms_ffn, D_MODEL * 4);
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

    bool save_q8(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0x4C513235; // "LQ25"
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(tok_emb.data()), tok_emb.size() * 4);
        f.write(reinterpret_cast<const char*>(rms_final), D_MODEL * 4);
        f.write(reinterpret_cast<const char*>(w_gen), D_MODEL * 4);
        f.write(reinterpret_cast<const char*>(&b_gen), 4);
        for (int l = 0; l < N_LAYERS; l++) {
            f.write(reinterpret_cast<const char*>(layers[l].rms_att), D_MODEL * 4);
            f.write(reinterpret_cast<const char*>(layers[l].rms_ffn), D_MODEL * 4);
            layers[l].Wq.write_bin(f); layers[l].Wk.write_bin(f);
            layers[l].Wv.write_bin(f); layers[l].Wo.write_bin(f);
            layers[l].W_router.write_bin(f);
            for (int e = 0; e < N_EXPERTS; e++) {
                layers[l].W_gate[e].write_bin(f);
                layers[l].W_up[e].write_bin(f);
                layers[l].W_down[e].write_bin(f);
            }
        }
        lm_head.write_bin(f); W_ptr_q.write_bin(f); W_ptr_k.write_bin(f);
        return static_cast<bool>(f);
    }

    bool load_auto(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0;
        f.read(reinterpret_cast<char*>(&magic), 4);
        if (magic == 0x4C513235) { // LQ25 pre-quantized INT8
            tok_emb.resize((size_t)VOCAB_SIZE * D_MODEL);
            f.read(reinterpret_cast<char*>(tok_emb.data()), tok_emb.size() * 4);
            f.read(reinterpret_cast<char*>(rms_final), D_MODEL * 4);
            f.read(reinterpret_cast<char*>(w_gen), D_MODEL * 4);
            f.read(reinterpret_cast<char*>(&b_gen), 4);
            for (int l = 0; l < N_LAYERS; l++) {
                f.read(reinterpret_cast<char*>(layers[l].rms_att), D_MODEL * 4);
                f.read(reinterpret_cast<char*>(layers[l].rms_ffn), D_MODEL * 4);
                layers[l].Wq.read_bin(f); layers[l].Wk.read_bin(f);
                layers[l].Wv.read_bin(f); layers[l].Wo.read_bin(f);
                layers[l].W_router.read_bin(f);
                for (int e = 0; e < N_EXPERTS; e++) {
                    layers[l].W_gate[e].read_bin(f);
                    layers[l].W_up[e].read_bin(f);
                    layers[l].W_down[e].read_bin(f);
                }
            }
            lm_head.read_bin(f); W_ptr_q.read_bin(f); W_ptr_k.read_bin(f);
            return static_cast<bool>(f);
        }
        f.close();
        ModelWeights W;
        if (!W.load(path)) return false;
        build_from_fp32(W);
        return true;
    }
};

struct KVCache {
    float K[N_LAYERS][MAX_SEQ][D_MODEL];
    float V[N_LAYERS][MAX_SEQ][D_MODEL];
    float ptr_k[MAX_SEQ][D_MODEL];
};

struct BPEEncoder {
    std::unordered_map<uint32_t, std::pair<uint32_t, uint16_t>> merge_rank;
    bool forbidden[256] = {false};

    void init(const Tokenizer& tz) {
        for (uint32_t i = 0; i < tz.num_merges; i++) {
            merge_rank[((uint32_t)tz.merges[i].a << 16) | tz.merges[i].b] = {i, tz.merges[i].id};
        }
        for (unsigned char c : {'"', '{', '}', ':', ',', '\\', '\n', '\r'}) forbidden[c] = true;
    }

    void encode_chunk(const uint8_t* data, size_t len, std::vector<uint16_t>& out) const {
        if (len == 0) return;
        if (len == 1) { out.push_back(data[0]); return; }
        std::vector<uint16_t> toks(len);
        for (size_t i = 0; i < len; i++) toks[i] = data[i];
        while (toks.size() >= 2) {
            uint32_t best_rank = 0xFFFFFFFF; int best_idx = -1; uint16_t best_id = 0;
            for (size_t i = 0; i + 1 < toks.size(); i++) {
                auto it = merge_rank.find(((uint32_t)toks[i] << 16) | toks[i + 1]);
                if (it != merge_rank.end() && it->second.first < best_rank) { best_rank = it->second.first; best_idx = (int)i; best_id = it->second.second; }
            }
            if (best_idx == -1) break;
            uint16_t a = toks[best_idx], b = toks[best_idx + 1];
            std::vector<uint16_t> next; next.reserve(toks.size());
            for (size_t i = 0; i < toks.size(); i++) {
                if (i + 1 < toks.size() && toks[i] == a && toks[i + 1] == b) { next.push_back(best_id); i++; }
                else next.push_back(toks[i]);
            }
            toks.swap(next);
        }
        out.insert(out.end(), toks.begin(), toks.end());
    }

    void flush_sub(const uint8_t* data, size_t len, std::vector<uint16_t>& out) const {
        size_t ws = 0;
        for (size_t j = 1; j < len; j++) {
            if (data[j] == 32 && data[j - 1] != 32) { encode_chunk(data + ws, j - ws, out); ws = j; }
        }
        if (ws < len) encode_chunk(data + ws, len - ws, out);
    }

    std::vector<uint16_t> encode(const std::string& line) const {
        std::vector<uint16_t> out; out.reserve(line.size()); out.push_back(TOK_BOS);
        const uint8_t* buf = reinterpret_cast<const uint8_t*>(line.data());
        size_t n = line.size(), start = 0;
        for (size_t i = 0; i < n; i++) {
            if (forbidden[buf[i]]) { if (i > start) flush_sub(buf + start, i - start, out); out.push_back(buf[i]); start = i + 1; }
        }
        if (start < n) flush_sub(buf + start, n - start, out);
        out.push_back(TOK_SEP);
        return out;
    }
};

void forward_step_hidden_q8(const QModel& QM, KVCache& cache, const RoPETable& rope,
                            uint16_t tok, int pos, float* out_xfinal) {
    float x[D_MODEL];
    std::memcpy(x, QM.tok_emb.data() + (size_t)tok * D_MODEL, D_MODEL * sizeof(float));
    const float scale = 1.0f / std::sqrt((float)HEAD_DIM);

    for (int l = 0; l < N_LAYERS; l++) {
        const auto& QL = QM.layers[l];
        float xn[D_MODEL];
        rmsnorm_fwd(xn, x, QL.rms_att, D_MODEL);
        uint8_t uxn[D_MODEL];
        float sxn = quantize_x_u8(uxn, xn, D_MODEL);

        float q[D_MODEL];
        qmatvec(q, QL.Wq, uxn, sxn);
        qmatvec(cache.K[l][pos], QL.Wk, uxn, sxn);
        qmatvec(cache.V[l][pos], QL.Wv, uxn, sxn);
        apply_rope(q, pos, rope);
        apply_rope(cache.K[l][pos], pos, rope);

        float att_out[D_MODEL];
        float scores[MAX_SEQ];
        for (int h = 0; h < N_HEADS; h++) {
            int h_off = h * HEAD_DIM;
            attn_head_dispatch(q + h_off, &cache.K[l][0][h_off], &cache.V[l][0][h_off],
                               D_MODEL, pos, HEAD_DIM, scale, scores, att_out + h_off);
        }

        uint8_t uao[D_MODEL];
        float sao = quantize_x_u8(uao, att_out, D_MODEL);
        qmatvec_add(x, QL.Wo, uao, sao, 1.0f);

        rmsnorm_fwd(xn, x, QL.rms_ffn, D_MODEL);
        sxn = quantize_x_u8(uxn, xn, D_MODEL);
        float rlogits[N_EXPERTS];
        qmatvec(rlogits, QL.W_router, uxn, sxn);
        float rmax = rlogits[0];
        for (int e = 1; e < N_EXPERTS; e++) if (rlogits[e] > rmax) rmax = rlogits[e];
        float rsum = 0.0f; int best_e = 0; float best_val = -1.0f;
        for (int e = 0; e < N_EXPERTS; e++) {
            float ex = std::exp(rlogits[e] - rmax); rsum += ex;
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
    rmsnorm_fwd(out_xfinal, x, QM.rms_final, D_MODEL);
}



struct JsonGrammarFSM {
    enum Phase { LIT_TS_KEY, TS_VAL_START, LIT_LEVEL_KEY, LEVEL_VAL, LIT_COMP_KEY, COMP_VAL_START, LIT_EVENT_KEY, EVENT_VAL_START, LIT_PARAMS_KEY, PARAMS_NEXT, PARAM_VAL_START, FINAL_BRACE, EXPECT_EOS, DONE };
    Phase phase = LIT_TS_KEY;
    bool in_string = false, in_escape = false;
    int str_bytes = 0, param_idx = 0;
    std::string lit_target = "{\"ts\":", level_buf;
    size_t lit_pos = 0;
    Phase lit_next = TS_VAL_START, str_next = LIT_LEVEL_KEY;
    std::string cur_str_buf, dec_ts, dec_level, dec_comp, dec_event;
    bool just_finished_event = false;

    static bool is_valid_str_token(const std::string& s) {
        if (s.empty()) return false;
        for (unsigned char c : s) if (c < 0x20 || c == '"' || c == '\\') return false;
        return true;
    }
    bool is_token_allowed(uint16_t tok, const Tokenizer& tz, int rem, const uint8_t* vmask) const {
        if (phase == EXPECT_EOS) return tok == TOK_EOS;
        if (phase == DONE || tok == TOK_PAD || tok == TOK_BOS || tok == TOK_SEP || tok == TOK_EOS) return false;
        if (in_string) {
            if (in_escape) {
                const std::string& s = tz.vocab[tok];
                return s.size() == 1 && (s[0]=='"'||s[0]=='\\'||s[0]=='/'||s[0]=='b'||s[0]=='f'||s[0]=='n'||s[0]=='r'||s[0]=='t');
            }
            int min_r = (phase == PARAM_VAL_START) ? 4 : 28;
            if (rem <= min_r || str_bytes >= 384) return tok == (uint16_t)'"';
            if (tok == (uint16_t)'"') return true;
            if (tok == (uint16_t)'\\') return rem > min_r + 2;
            return vmask[tok] != 0;
        }
        const std::string& s = tz.vocab[tok];
        if (s.empty()) return false;
        if (phase==LIT_TS_KEY||phase==LIT_LEVEL_KEY||phase==LIT_COMP_KEY||phase==LIT_EVENT_KEY||phase==LIT_PARAMS_KEY||phase==FINAL_BRACE)
            return lit_target.compare(lit_pos, s.size(), s) == 0;
        if (phase==TS_VAL_START||phase==COMP_VAL_START) {
            static const char NULL_STR[] = "null";
            if (lit_pos > 0) return (lit_pos + s.size() <= 4) && std::memcmp(NULL_STR + lit_pos, s.data(), s.size()) == 0;
            return tok == (uint16_t)'"' || (s.size() <= 4 && std::memcmp(NULL_STR, s.data(), s.size()) == 0);
        }
        if (phase==LEVEL_VAL) {
            static const char* OPTS[6] = {"null", "\"DEBUG\"", "\"INFO\"", "\"WARN\"", "\"ERROR\"", "\"FATAL\""};
            static const size_t OLEN[6] = {4, 7, 6, 6, 7, 7};
            size_t lb = level_buf.size(), sl = s.size();
            for (int oi = 0; oi < 6; oi++) {
                if (lb + sl <= OLEN[oi] &&
                    std::memcmp(OPTS[oi], level_buf.data(), lb) == 0 &&
                    std::memcmp(OPTS[oi] + lb, s.data(), sl) == 0) return true;
            }
            return false;
        }
        if (phase==EVENT_VAL_START||phase==PARAM_VAL_START) return tok == (uint16_t)'"';
        if (phase==PARAMS_NEXT) {
            if (lit_pos > 0) return lit_target.compare(lit_pos, s.size(), s) == 0;
            if (tok == (uint16_t)'}') return true;
            if (rem <= 10 || param_idx >= 24) return false;
            char nk[16];
            int nlen = (param_idx == 0) ? std::snprintf(nk, sizeof(nk), "\"p0\":")
                                        : std::snprintf(nk, sizeof(nk), ",\"p%d\":", param_idx);
            return (int)s.size() <= nlen && std::memcmp(nk, s.data(), s.size()) == 0;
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
                else if (phase == EVENT_VAL_START) { dec_event = json_unescape(cur_str_buf); just_finished_event = true; }
                cur_str_buf.clear();
                enter_phase(str_next);
            }
            else { str_bytes += (int)s.size(); cur_str_buf += s; }
            return;
        }
        if (phase==LIT_TS_KEY||phase==LIT_LEVEL_KEY||phase==LIT_COMP_KEY||phase==LIT_EVENT_KEY||phase==LIT_PARAMS_KEY||phase==FINAL_BRACE) {
            lit_pos += s.size(); if (lit_pos >= lit_target.size()) enter_phase(lit_next); return;
        }
        if (phase==TS_VAL_START||phase==COMP_VAL_START) {
            if (lit_pos == 0 && tok == (uint16_t)'"') { in_string = true; in_escape = false; str_bytes = 0; cur_str_buf.clear(); str_next = (phase==TS_VAL_START)?LIT_LEVEL_KEY:LIT_EVENT_KEY; }
            else { lit_pos += s.size(); if (lit_pos >= 4) enter_phase(phase==TS_VAL_START?LIT_LEVEL_KEY:LIT_EVENT_KEY); }
            return;
        }
        if (phase==LEVEL_VAL) {
            level_buf += s;
            static const char* OPTS[6] = {"null", "\"DEBUG\"", "\"INFO\"", "\"WARN\"", "\"ERROR\"", "\"FATAL\""};
            for (const char* o : OPTS) if (level_buf == o) { if (level_buf.size()>=2 && level_buf.front()=='"') dec_level = level_buf.substr(1, level_buf.size()-2); enter_phase(LIT_COMP_KEY); return; }
            return;
        }
        if (phase==EVENT_VAL_START) { in_string = true; in_escape = false; str_bytes = 0; cur_str_buf.clear(); str_next = LIT_PARAMS_KEY; return; }
        if (phase==PARAM_VAL_START) { in_string = true; in_escape = false; str_bytes = 0; cur_str_buf.clear(); param_idx++; str_next = PARAMS_NEXT; return; }
        if (phase==PARAMS_NEXT) {
            if (lit_pos == 0 && tok == (uint16_t)'}') { enter_phase(FINAL_BRACE); return; }
            if (lit_pos == 0) lit_target = (param_idx == 0 ? "\"p0\":" : (",\"p" + std::to_string(param_idx) + "\":"));
            lit_pos += s.size(); if (lit_pos >= lit_target.size()) enter_phase(PARAM_VAL_START); return;
        }
    }
    void enter_phase(Phase p) {
        phase = p; lit_pos = 0; level_buf.clear();
        if (p==LIT_TS_KEY) { lit_target="{\"ts\":"; lit_next=TS_VAL_START; }
        else if (p==LIT_LEVEL_KEY) { lit_target=",\"level\":"; lit_next=LEVEL_VAL; }
        else if (p==LIT_COMP_KEY) { lit_target=",\"component\":"; lit_next=COMP_VAL_START; }
        else if (p==LIT_EVENT_KEY) { lit_target=",\"event\":"; lit_next=EVENT_VAL_START; }
        else if (p==LIT_PARAMS_KEY) { lit_target=",\"params\":{"; lit_next=PARAMS_NEXT; }
        else if (p==FINAL_BRACE) { lit_target="}"; lit_next=EXPECT_EOS; }
    }
};

// Helper: compute ensemble-averaged pointer-generator probabilities over allowed_ids
// Note: ptr_k is read-only after prefill, so we read ptr_k from prefill_caches (zero ptr_k copies in beam search!)
static void compute_step_probs_ensemble(
    const std::vector<QModel>& models,
    const std::vector<KVCache*>& prefill_caches,
    const std::vector<std::array<float, D_MODEL>>& xfs,
    const std::vector<uint16_t>& toks,
    int ptr_start, int ptr_end,
    const uint8_t* allowed, const uint16_t* allowed_ids, int allowed_cnt,
    const float* ptr_cov, float cov_lambda, float ptr_scale,
    float* out_probs, float* out_ptr_weights, float& out_p_copy, int active_m = -1)
{
    int M = (active_m > 0 && active_m <= (int)models.size()) ? active_m : (int)models.size();
    for (int ai = 0; ai < allowed_cnt; ai++) out_probs[allowed_ids[ai]] = 0.0f;
    for (int s = ptr_start; s < ptr_end; s++) out_ptr_weights[s] = 0.0f;
    out_p_copy = 0.0f;
    float inv_M = 1.0f / (float)M;

    for (int m = 0; m < M; m++) {
        const QModel& QM = models[m];
        const KVCache& pcache = *prefill_caches[m];
        const float* xf = xfs[m].data();

        uint8_t uxf[D_MODEL];
        float sxf = quantize_x_u8(uxf, xf, D_MODEL);
        float v_logits[VOCAB_SIZE];
        float max_l = -1e30f;
        if (allowed_cnt > 512) {
            qmatvec(v_logits, QM.lm_head, uxf, sxf);
            for (int ai = 0; ai < allowed_cnt; ai++) {
                int v = allowed_ids[ai];
                if (v_logits[v] > max_l) max_l = v_logits[v];
            }
        } else {
            const int8_t* lmq = QM.lm_head.q.data();
            const int32_t* lmrs = QM.lm_head.row_sum.data();
            const float* lmsc = QM.lm_head.scale.data();
            for (int ai = 0; ai < allowed_cnt; ai++) {
                int v = allowed_ids[ai];
                float val = (float)dot_vnni_row(uxf, lmq + (size_t)v * D_MODEL, D_MODEL, lmrs[v]) * lmsc[v] * sxf;
                v_logits[v] = val;
                if (val > max_l) max_l = val;
            }
        }
        float sum_v = 0.0f;
        for (int ai = 0; ai < allowed_cnt; ai++) {
            int v = allowed_ids[ai];
            float ev = std::exp(v_logits[v] - max_l);
            v_logits[v] = ev;
            sum_v += ev;
        }
        float inv_v = 1.0f / std::max(1e-30f, sum_v);

        float q_ptr[D_MODEL];
        qmatvec(q_ptr, QM.W_ptr_q, uxf, sxf);
        float p_scores[MAX_SEQ]; float p_max = -1e30f;
        int ptr_n = ptr_end - ptr_start;
        if (ptr_n > 0) {
            fp32_matvec_dispatch(p_scores + ptr_start, &pcache.ptr_k[ptr_start][0], q_ptr, ptr_n, D_MODEL, false, ptr_scale);
            for (int s = ptr_start; s < ptr_end; s++) {
                float sc = p_scores[s] - cov_lambda * ptr_cov[s];
                p_scores[s] = sc; if (sc > p_max) p_max = sc;
            }
        }
        float p_sum = 0.0f;
        for (int s = ptr_start; s < ptr_end; s++) { p_scores[s] = std::exp(p_scores[s] - p_max); p_sum += p_scores[s]; }
        float p_inv = 1.0f / std::max(1e-30f, p_sum);

        float gen_logit = QM.b_gen;
        for (int d = 0; d < D_MODEL; d++) gen_logit += QM.w_gen[d] * xf[d];
        float p_gen = 1.0f / (1.0f + std::exp(-gen_logit));
        float p_copy = 1.0f - p_gen;
        out_p_copy += p_copy * inv_M;

        float p_gen_inv = p_gen * inv_v * inv_M;
        for (int ai = 0; ai < allowed_cnt; ai++) {
            int v = allowed_ids[ai];
            out_probs[v] += p_gen_inv * v_logits[v];
        }
        float p_copy_inv = p_copy * p_inv * inv_M;
        for (int s = ptr_start; s < ptr_end; s++) {
            out_ptr_weights[s] += (p_scores[s] * p_inv) * inv_M;
            uint16_t stok = toks[s];
            if (stok < VOCAB_SIZE && allowed[stok]) out_probs[stok] += p_copy_inv * p_scores[s];
        }
    }
}

struct BeamHyp {
    std::vector<KVCache> caches; // allocated once per thread in ping-pong pool!
    std::vector<std::array<float, D_MODEL>> xfs;
    float ptr_cov[MAX_SEQ];
    std::vector<uint16_t> gen;
    JsonGrammarFSM fsm;
    double sum_logp = 0.0;
    int neural_steps = 0;
    bool done = false;
    std::string aligned_suffix;
};

struct BeamScratch {
    bool initialized = false;
    int cap_beams = 0;
    std::vector<BeamHyp> buf_a, buf_b;
    void ensure(int max_b, int n_models) {
        if (initialized && cap_beams >= max_b) return;
        cap_beams = max_b;
        buf_a.resize(max_b);
        buf_b.resize(max_b);
        for (int i = 0; i < max_b; i++) {
            buf_a[i].caches.resize(n_models);
            buf_b[i].caches.resize(n_models);
            buf_a[i].xfs.resize(n_models);
            buf_b[i].xfs.resize(n_models);
        }
        initialized = true;
    }
};

// Copy ONLY K and V for [start..end-1]; never copies ptr_k or read-only prefill prefix!
static inline void copy_kv_range(KVCache& dst, const KVCache& src, int start, int end) {
    if (end <= start) return;
    size_t bytes = (size_t)(end - start) * D_MODEL * sizeof(float);
    for (int l = 0; l < N_LAYERS; l++) {
        std::memcpy(&dst.K[l][start][0], &src.K[l][start][0], bytes);
        std::memcpy(&dst.V[l][start][0], &src.V[l][start][0], bytes);
    }
}

static inline bool is_multiline_continuation(const std::string& line) {
    if (line.empty()) return false;
    if (line[0] == ' ' || line[0] == '\t') return true;
    if (line.rfind("Caused by:", 0) == 0 || line.rfind("Traceback (", 0) == 0 || line.rfind("... ", 0) == 0) return true;
    return false;
}


static volatile std::sig_atomic_t g_stop_requested = 0;
static void handle_stop_signal(int) { g_stop_requested = 1; }

int main(int argc, char** argv) {
    init_platform_io();
    std::signal(SIGINT, handle_stop_signal);
    std::signal(SIGTERM, handle_stop_signal);

    std::vector<std::string> ckpt_raw_args;
    bool cascade_on = true;
    double cascade_below = 0.99;
    std::string tok_path = "data/tokenizer.bin";
    std::string input_path = "";
    std::string out_path = "";
    std::string dlq_path = "";
    std::string export_q8 = "";
    std::string stats_json_path = "";
    std::string metrics_prom_path = "";
    std::string filter_level = "";
    double abstain_below = 0.0;
    bool abstain_explicit = false;
    int num_threads = default_num_threads();
    bool print_json = true;
    bool align_on = true;
    bool turbo_on = true;
    bool verify_on = true;
    bool fallback_on = true;
    bool strict_mode = false;
    bool explain_on = false;
    bool redact_on = false;
    bool multiline_on = false;
    bool stream_mode = false;
    size_t max_line_bytes = 8192;
    std::string out_format = "tsv"; // tsv | jsonl | pretty | csv
    int stream_batch = 1;
    int rescue_beam = 3;
    float cov_lambda = 2.0f;
    std::string load_cache_path = "";
    std::string save_cache_path = "";

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--ckpt" && i + 1 < argc) ckpt_raw_args.push_back(argv[++i]);
        else if (a == "--cascade" && i + 1 < argc) cascade_on = (std::string(argv[++i]) == "on");
        else if (a == "--cascade-below" && i + 1 < argc) cascade_below = std::stod(argv[++i]);
        else if (a == "--tok" && i + 1 < argc) tok_path = argv[++i];
        else if (a == "--input" && i + 1 < argc) input_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--dlq" && i + 1 < argc) dlq_path = argv[++i];
        else if (a == "--export-q8" && i + 1 < argc) export_q8 = argv[++i];
        else if (a == "--stats-json" && i + 1 < argc) stats_json_path = argv[++i];
        else if (a == "--metrics-prom" && i + 1 < argc) metrics_prom_path = argv[++i];
        else if (a == "--filter-level" && i + 1 < argc) {
            filter_level = argv[++i];
            for (char& c : filter_level) c = (char)std::toupper((unsigned char)c);
        }
        else if (a == "--abstain-below" && i + 1 < argc) { abstain_below = std::stod(argv[++i]); abstain_explicit = true; }
        else if (a == "--max-line-bytes" && i + 1 < argc) max_line_bytes = (size_t)std::max(128, std::stoi(argv[++i]));
        else if (a == "--threads" && i + 1 < argc) num_threads = std::stoi(argv[++i]);
        else if (a == "--quiet") print_json = false;
        else if (a == "--stream") stream_mode = true;
        else if (a == "--strict") strict_mode = true;
        else if (a == "--explain") explain_on = true;
        else if (a == "--redact") redact_on = true;
        else if (a == "--multiline") multiline_on = true;
        else if (a == "--format" && i + 1 < argc) out_format = argv[++i];
        else if (a == "--batch" && i + 1 < argc) stream_batch = std::max(1, std::stoi(argv[++i]));
        else if (a == "--beam" && i + 1 < argc) rescue_beam = std::max(1, std::min(6, std::stoi(argv[++i])));
        else if (a == "--align" && i + 1 < argc) align_on = (std::string(argv[++i]) == "on");
        else if (a == "--verify" && i + 1 < argc) verify_on = (std::string(argv[++i]) == "on");
        else if (a == "--fallback" && i + 1 < argc) fallback_on = (std::string(argv[++i]) == "on");
        else if (a == "--cov-lambda" && i + 1 < argc) cov_lambda = std::stof(argv[++i]);
        else if (a == "--turbo" && i + 1 < argc) turbo_on = (std::string(argv[++i]) == "on");
        else if (a == "--load-cache" && i + 1 < argc) load_cache_path = argv[++i];
        else if (a == "--save-cache" && i + 1 < argc) save_cache_path = argv[++i];
        else if (a == "--simd" && i + 1 < argc) {
            std::string sb = argv[++i];
            if (sb == "scalar") active_simd_backend() = SimdBackend::SCALAR;
            else if (sb == "ssse3") active_simd_backend() = SimdBackend::SSSE3;
            else if (sb == "avx2") active_simd_backend() = SimdBackend::AVX2;
            else if (sb == "avx512") active_simd_backend() = SimdBackend::AVX512_VNNI;
            else active_simd_backend() = detect_simd_backend();
        }
        else if (a == "--help" || a == "-h") {
            std::printf("logjson-24m v15.0 Enterprise Engine CLI (simd=%s, cores=%d)\n"
                        "Usage: logjson_cli --ckpt weights.q8.bin[,m2.q8.bin] --tok data/tokenizer.bin [options]\n"
                        "  --ckpt <path>            INT8 (LQ25) or FP32 (LJ25) weights (repeat --ckpt or comma-separate for ensemble)\n  --cascade <on|off>       Multi-model cascade: run model 0 first, escalate to ensemble when needed (default: on)\n  --cascade-below <f>      Cascade escalation confidence threshold (default: 0.99)\n"
                        "  --tok <path>             BPE tokenizer (data/tokenizer.bin)\n"
                        "  --load-cache <path>      Preload NC07/NC06 Tier-0 cache\n"
                        "  --save-cache <path>      Save updated NC07 Tier-0 cache\n"
                        "  --input <file>           Input log file (default: stdin)\n"
                        "  --out <file>             Direct UTF-8 output file (default: stdout)\n"
                        "  --dlq <file>             Dead-Letter Queue JSONL file for ABSTAIN/unverified lines\n"
                        "  --strict                 Enterprise strict mode (verified-only ACCEPT + abstain-below 0.90)\n"
                        "  --abstain-below <f>      Confidence gate threshold (default: 0.0; 0.90 with --strict)\n"
                        "  --max-line-bytes <N>     OOM/DoS guard: max sanitized bytes per line (default: 8192)\n"
                        "  --threads <N>            Worker threads (default: %d)\n"
                        "  --turbo <on|off>         Tier-0 template cache (default: on)\n"
                        "  --align <on|off>         SlotAligner early exit (default: on)\n"
                        "  --verify <on|off>        5-invariant grounding verifier + zero-alloc beam rescue (default: on)\n"
                        "  --fallback <on|off>      Tier-3 universal parser: JSON/Logfmt/RFC5424/HTTP-CLF/OOD (default: on)\n"
                        "  --beam <N>               Adaptive rescue beam width 1..6 (default: 3)\n"
                        "  --redact                 Built-in PII & secret redaction (IPs, emails, JWTs, passwords)\n"
                        "  --filter-level <LVL>     Emit only logs >= DEBUG|INFO|WARN|ERROR|FATAL\n"
                        "  --multiline              Fold indented stack traces / continuation lines into parent log\n"
                        "  --stats-json <path>      Write structured JSON telemetry + Top-10 event templates report\n"
                        "  --metrics-prom <path>    Write Prometheus textfile metrics (.prom)\n"
                        "  --format <tsv|jsonl|pretty|csv>  Output format (default: tsv)\n"
                        "  --explain                Include tier, verified, and grounding score in JSONL output\n"
                        "  --stream                 Real-time streaming mode (constant RAM, SIGINT/SIGTERM safe)\n"
                        "  --batch <N>              Chunk size for --stream (default: 1 for live tail -f)\n"
                        "  --simd <auto|avx512|avx2|ssse3|scalar>  Override SIMD backend\n"
                        "  --quiet                  Suppress per-line output\n",
                        simd_backend_name(active_simd_backend()), default_num_threads(), default_num_threads());
            return 0;
        }
    }

    if (strict_mode && !abstain_explicit) abstain_below = 0.90;
    int min_sev = filter_level.empty() ? 0 : severity_rank(filter_level);

    if (ckpt_raw_args.empty()) ckpt_raw_args.push_back("weights.q8.bin");
    std::vector<std::string> ckpt_paths;
    for (const std::string& raw_a : ckpt_raw_args) {
        size_t st = 0;
        while (st <= raw_a.size()) {
            size_t c1 = raw_a.find(',', st);
            size_t c2 = raw_a.find(';', st);
            size_t c = std::min(c1, c2);
            std::string p = (c == std::string::npos) ? raw_a.substr(st) : raw_a.substr(st, c - st);
            while (!p.empty() && (p.front() == ' ' || p.front() == '\t' || p.front() == '"' || p.front() == '\'')) p.erase(p.begin());
            while (!p.empty() && (p.back() == ' ' || p.back() == '\t' || p.back() == '"' || p.back() == '\'')) p.pop_back();
            if (!p.empty()) ckpt_paths.push_back(p);
            if (c == std::string::npos) break;
            st = c + 1;
        }
    }

    num_threads = std::max(1, num_threads);
    ThreadPool pool(num_threads);

    auto t_load0 = std::chrono::steady_clock::now();
    Tokenizer tz;
    if (!tz.load(tok_path)) {
        std::cerr << "Failed to load tokenizer from " << tok_path << "\n";
        return 2;
    }
    std::vector<QModel> models(ckpt_paths.size());
    for (size_t m = 0; m < ckpt_paths.size(); m++) {
        if (!models[m].load_auto(ckpt_paths[m])) {
            std::cerr << "Failed to load weights from " << ckpt_paths[m] << "\n";
            return 2;
        }
    }
    int n_models = (int)models.size();
    BPEEncoder bpe; bpe.init(tz);
    auto t_load1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    if (!export_q8.empty()) {
        if (!models[0].save_q8(export_q8)) { std::cerr << "Failed to export " << export_q8 << "\n"; return 1; }
        std::fprintf(stderr, "Exported compact INT8 weights (LQ25) to %s (load+quant=%.0fms)\n", export_q8.c_str(), load_ms);
        return 0;
    }

    uint8_t vmask[VOCAB_SIZE];
    for (int v = 0; v < VOCAB_SIZE; v++) {
        vmask[v] = (v!=TOK_PAD&&v!=TOK_BOS&&v!=TOK_SEP&&v!=TOK_EOS&&JsonGrammarFSM::is_valid_str_token(tz.vocab[v])) ? 1 : 0;
    }

    std::ifstream fin;
    std::istream* in = &std::cin;
    if (!input_path.empty()) {
        fin.open(input_path, std::ios::binary);
        if (!fin) { std::cerr << "Cannot open " << input_path << "\n"; return 1; }
        in = &fin;
    }

    FILE* out_fp = stdout;
    if (!out_path.empty()) {
        out_fp = std::fopen(out_path.c_str(), "wb");
        if (!out_fp) { std::cerr << "Cannot open output file " << out_path << "\n"; return 1; }
    }
    FILE* dlq_fp = nullptr;
    if (!dlq_path.empty()) {
        dlq_fp = std::fopen(dlq_path.c_str(), "wb");
        if (!dlq_fp) { std::cerr << "Cannot open DLQ file " << dlq_path << "\n"; return 1; }
    }

    RoPETable rope;
    std::vector<std::vector<KVCache*>> thread_caches(num_threads);
    std::vector<BeamScratch> thread_scratch(num_threads);
    for (int t = 0; t < num_threads; t++) {
        thread_caches[t].resize(n_models);
        for (int m = 0; m < n_models; m++) thread_caches[t][m] = new KVCache();
    }
    const float ptr_scale = 1.0f / std::sqrt((float)D_MODEL);

    NeuralTemplateCache tcache;
    if (!load_cache_path.empty()) tcache.load(load_cache_path);
    int64_t total_lines = 0, emitted_lines = 0, cnt_t0 = 0, cnt_t2 = 0, cnt_beam = 0, cnt_cascade = 0, cnt_t3 = 0;
    int64_t cnt_verified = 0, accepted = 0, cnt_dlq = 0, cnt_truncated = 0;
    std::unordered_map<std::string, int64_t> level_counts, event_counts;
    std::vector<double> lat_samples;
    bool csv_header_printed = false;

    auto apply_repairs_and_verify = [&](const std::string& raw_line, std::string& json_str,
                                        ParsedLog& parsed, GroundingReport& rep) {
        parsed = parse_canonical_json(json_str);
        if (!parsed.valid) { rep = GroundingReport{}; return; }
        bool changed = false;
        if (snap_truncated_ts(raw_line, parsed)) changed = true;
        if (snap_truncated_component(raw_line, parsed)) changed = true;
        if (trim_event_whitespace(parsed)) changed = true;
        rep = verify_grounding(raw_line, parsed);
        if (align_on && (!rep.placeholder_ok || !rep.params_ok) && rep.event_ok) {
            std::vector<std::string> aligned_params;
            std::string ts_s = parsed.ts_null ? "" : parsed.ts;
            std::string lv_s = parsed.level_null ? "" : parsed.level;
            std::string cp_s = parsed.comp_null ? "" : parsed.component;
            if (SlotAligner::align(raw_line, parsed.event, ts_s, lv_s, cp_s, aligned_params)) {
                parsed.params.clear();
                for (size_t pi = 0; pi < aligned_params.size(); pi++) {
                    parsed.params.emplace_back("p" + std::to_string(pi), aligned_params[pi]);
                }
                changed = true;
                rep = verify_grounding(raw_line, parsed);
            }
        }
        if (changed) json_str = serialize_canonical_json(parsed);
    };

    auto process_chunk = [&](const std::vector<std::string>& chunk_lines, bool flush_now) {
        int bs = (int)chunk_lines.size();
        if (bs == 0) return;
        std::vector<std::string> chunk_json(bs), chunk_tier(bs), chunk_clean(bs);
        std::vector<ParsedLog> chunk_parsed(bs);
        std::vector<double> chunk_conf(bs, 0.0), chunk_lat(bs, 0.0);
        std::vector<float> chunk_gscore(bs, 1.0f);
        std::vector<uint8_t> chunk_ver(bs, 0), hit_t0(bs, 0), aligned_flags(bs, 0), used_beam(bs, 0), used_cascade(bs, 0), used_t3(bs, 0), was_trunc(bs, 0);
        std::vector<std::string> b_ts(bs), b_lv(bs), b_cp(bs), b_ev(bs);

        pool.parallel_for(bs, 4, [&](int k, int tid) {
            auto li0 = std::chrono::steady_clock::now();
            bool tr = false;
            chunk_clean[k] = sanitize_raw_line(chunk_lines[k], max_line_bytes, tr);
            was_trunc[k] = tr ? 1 : 0;
            const std::string& raw_line = chunk_clean[k];
            if (raw_line.empty()) {
                ParsedLog empty_p; empty_p.valid = true; empty_p.event = "";
                chunk_json[k] = serialize_canonical_json(empty_p);
                chunk_parsed[k] = std::move(empty_p);
                chunk_conf[k] = 0.0;
                chunk_tier[k] = "T3_EMPTY";
                chunk_ver[k] = 0;
                chunk_gscore[k] = 0.0f;
                auto li1 = std::chrono::steady_clock::now();
                chunk_lat[k] = std::chrono::duration<double, std::milli>(li1 - li0).count();
                return;
            }

            // Fast-Path 1: Structured formats (JSON-log, RFC 5424 Syslog, Logfmt, Apache/Nginx HTTP CLF) in < 40 us
            if (fallback_on) {
                ParsedLog sf;
                if (try_structured_fast_parse(raw_line, sf)) {
                    GroundingReport srep = verify_grounding(raw_line, sf);
                    if (srep.verified) {
                        if (redact_on) redact_pii(sf);
                        chunk_json[k] = serialize_canonical_json(sf);
                        chunk_parsed[k] = std::move(sf);
                        chunk_conf[k] = 0.9900;
                        chunk_tier[k] = "T3_UNIVERSAL";
                        chunk_ver[k] = 1;
                        chunk_gscore[k] = srep.score;
                        used_t3[k] = 1;
                        auto li1 = std::chrono::steady_clock::now();
                        chunk_lat[k] = std::chrono::duration<double, std::milli>(li1 - li0).count();
                        return;
                    }
                }
            }

            // Fast-Path 2: Tier-0 compiled template cache (1M+ lines/s)
            if (turbo_on && align_on) {
                std::string cj; double cc = 0.0;
                if (tcache.lookup(raw_line, cj, cc)) {
                    if (redact_on || min_sev > 0 || !stats_json_path.empty() || out_format == "csv" || out_format == "pretty") {
                        ParsedLog p = parse_canonical_json(cj);
                        if (redact_on) { redact_pii(p); cj = serialize_canonical_json(p); }
                        chunk_parsed[k] = std::move(p);
                    }
                    chunk_json[k] = std::move(cj);
                    chunk_conf[k] = cc;
                    chunk_tier[k] = "T0";
                    chunk_ver[k] = 1;
                    chunk_gscore[k] = 1.0f;
                    hit_t0[k] = 1;
                    auto li1 = std::chrono::steady_clock::now();
                    chunk_lat[k] = std::chrono::duration<double, std::milli>(li1 - li0).count();
                    return;
                }
            }

            std::vector<KVCache*>& caches = thread_caches[tid];
            std::vector<uint16_t> toks = bpe.encode(raw_line);
            int prefill_len = std::min((int)toks.size(), MAX_SEQ - 160);
            int ptr_start = 1, ptr_end = prefill_len - 1;

            std::vector<std::array<float, D_MODEL>> prefill_xfs(n_models);
            auto prefill_model = [&](int m) {
                const QModel& QM = models[m];
                KVCache& cache = *caches[m];
                for (int p = 0; p < prefill_len; p++) {
                    uint16_t tok = (p == prefill_len - 1) ? TOK_SEP : toks[p];
                    forward_step_hidden_q8(QM, cache, rope, tok, p, prefill_xfs[m].data());
                    if (p >= ptr_start && p < ptr_end) {
                        uint8_t uxf[D_MODEL];
                        float sxf = quantize_x_u8(uxf, prefill_xfs[m].data(), D_MODEL);
                        qmatvec(cache.ptr_k[p], QM.W_ptr_k, uxf, sxf);
                    }
                }
            };

            std::string best_json;
            double best_conf = 0.0;
            std::string tier = "T2";
            ParsedLog parsed;
            GroundingReport rep;
            std::string aligned_suffix;

            auto run_decode = [&](int active_m, bool allow_beam) {
                std::vector<std::array<float, D_MODEL>> xfs = prefill_xfs;
                std::vector<uint16_t> gen;
                float ptr_cov[MAX_SEQ] = {0.0f};
                JsonGrammarFSM fsm;
                double sum_logp = 0.0;
                int neural_steps = 0;
                int max_gen = MAX_SEQ - prefill_len;
                aligned_suffix.clear();

                for (int step = 0; step < max_gen; step++) {
                    int rem = max_gen - step;
                    uint8_t allowed[VOCAB_SIZE];
                    uint16_t allowed_ids[VOCAB_SIZE];
                    int allowed_cnt = 0, single_tok = -1;
                    if (fsm.phase == JsonGrammarFSM::EXPECT_EOS) {
                        allowed_cnt = 1; single_tok = TOK_EOS;
                    } else if (!fsm.in_string && (fsm.phase == JsonGrammarFSM::EVENT_VAL_START || fsm.phase == JsonGrammarFSM::PARAM_VAL_START)) {
                        allowed_cnt = 1; single_tok = (uint16_t)'"';
                    } else {
                        for (int v = 0; v < VOCAB_SIZE; v++) {
                            bool ok = fsm.is_token_allowed((uint16_t)v, tz, rem, vmask);
                            allowed[v] = ok ? 1 : 0;
                            if (ok) { allowed_ids[allowed_cnt++] = (uint16_t)v; single_tok = v; }
                        }
                    }
                    int best_tok = TOK_EOS;
                    double best_prob = 1.0;
                    if (allowed_cnt == 1) {
                        best_tok = single_tok;
                    } else {
                        float probs[VOCAB_SIZE];
                        float ptr_w[MAX_SEQ];
                        float p_copy_avg = 0.0f;
                        compute_step_probs_ensemble(models, caches, xfs, toks, ptr_start, ptr_end,
                                                    allowed, allowed_ids, allowed_cnt, ptr_cov, cov_lambda, ptr_scale,
                                                    probs, ptr_w, p_copy_avg, active_m);
                        double norm = 0.0; float best_p = -1.0f;
                        for (int ai = 0; ai < allowed_cnt; ai++) {
                            int v = allowed_ids[ai];
                            float pv = probs[v];
                            norm += pv;
                            if (pv > best_p) { best_p = pv; best_tok = v; }
                        }
                        best_prob = std::max(1e-30, (double)best_p / std::max(1e-30, norm));
                        neural_steps++;
                        sum_logp += std::log(best_prob);
                        if (cov_lambda > 0.0f && p_copy_avg > 0.3f) {
                            for (int s = ptr_start; s < ptr_end; s++) {
                                if (toks[s] == best_tok) ptr_cov[s] += ptr_w[s];
                            }
                        }
                    }
                    fsm.advance((uint16_t)best_tok, tz);
                    if (best_tok == TOK_EOS) break;
                    gen.push_back((uint16_t)best_tok);
                    if (align_on && fsm.just_finished_event) {
                        std::vector<std::string> aligned_params;
                        if (SlotAligner::align(raw_line, fsm.dec_event, fsm.dec_ts, fsm.dec_level, fsm.dec_comp, aligned_params)) {
                            aligned_suffix = ",\"params\":{";
                            for (size_t pk = 0; pk < aligned_params.size(); pk++) {
                                if (pk > 0) aligned_suffix += ",";
                                aligned_suffix += "\"p" + std::to_string(pk) + "\":\"" + json_escape(aligned_params[pk]) + "\"";
                            }
                            aligned_suffix += "}}";
                            break;
                        }
                    }
                    int cur_pos = prefill_len + step;
                    if (cur_pos + 1 < MAX_SEQ) {
                        for (int m = 0; m < active_m; m++) {
                            forward_step_hidden_q8(models[m], *caches[m], rope, (uint16_t)best_tok, cur_pos, xfs[m].data());
                        }
                    }
                }

                best_json = tz.decode(gen) + aligned_suffix;
                best_conf = std::exp(sum_logp / (double)std::max(1, neural_steps));
                tier = (active_m > 1 && cascade_on) ? "T2_CASCADE" : "T2";
                parsed = ParsedLog{};
                rep = GroundingReport{};

                if (verify_on) {
                    apply_repairs_and_verify(raw_line, best_json, parsed, rep);

                    if (allow_beam && rescue_beam > 1 && (!rep.verified || best_conf < 0.80)) {
                        used_beam[k] = 1;
                        BeamScratch& scr = thread_scratch[tid];
                        scr.ensure(rescue_beam, n_models);
                        std::vector<BeamHyp>* cur = &scr.buf_a;
                        std::vector<BeamHyp>* nxt = &scr.buf_b;

                        int n_active = 1;
                        for (int b = 0; b < rescue_beam; b++) {
                            for (int m = 0; m < active_m; m++) {
                                copy_kv_range(scr.buf_a[b].caches[m], *caches[m], 0, prefill_len);
                                copy_kv_range(scr.buf_b[b].caches[m], *caches[m], 0, prefill_len);
                            }
                        }
                        (*cur)[0].xfs = prefill_xfs;
                        std::memset((*cur)[0].ptr_cov, 0, sizeof((*cur)[0].ptr_cov));
                        (*cur)[0].gen.clear();
                        (*cur)[0].fsm = JsonGrammarFSM{};
                        (*cur)[0].sum_logp = 0.0;
                        (*cur)[0].neural_steps = 0;
                        (*cur)[0].done = false;
                        (*cur)[0].aligned_suffix.clear();

                        struct FinCand { std::string json; double conf; std::string aligned_suffix; };
                        std::vector<FinCand> finished;
                        finished.reserve(rescue_beam + 2);
                        bool found_verified_early = false;

                        for (int step = 0; step < max_gen && n_active > 0 && !found_verified_early; step++) {
                            struct Cand { int bi; int tok; double lp; float p_copy; float ptr_w[MAX_SEQ]; };
                            std::vector<Cand> cands;
                            cands.reserve(rescue_beam * rescue_beam);
                            int rem = max_gen - step;
                            for (int bi = 0; bi < n_active; bi++) {
                                BeamHyp& bh = (*cur)[bi];
                                uint8_t allowed[VOCAB_SIZE];
                                uint16_t allowed_ids[VOCAB_SIZE];
                                int allowed_cnt = 0, single_tok = -1;
                                if (bh.fsm.phase == JsonGrammarFSM::EXPECT_EOS) {
                                    allowed_cnt = 1; single_tok = TOK_EOS;
                                } else if (!bh.fsm.in_string && (bh.fsm.phase == JsonGrammarFSM::EVENT_VAL_START || bh.fsm.phase == JsonGrammarFSM::PARAM_VAL_START)) {
                                    allowed_cnt = 1; single_tok = (uint16_t)'"';
                                } else {
                                    for (int v = 0; v < VOCAB_SIZE; v++) {
                                        bool ok = bh.fsm.is_token_allowed((uint16_t)v, tz, rem, vmask);
                                        allowed[v] = ok ? 1 : 0;
                                        if (ok) { allowed_ids[allowed_cnt++] = (uint16_t)v; single_tok = v; }
                                    }
                                }
                                if (allowed_cnt == 1) {
                                    Cand c; c.bi = bi; c.tok = single_tok; c.lp = 0.0; c.p_copy = 0.0f;
                                    cands.push_back(c);
                                } else {
                                    float probs[VOCAB_SIZE];
                                    float ptr_w[MAX_SEQ];
                                    float p_copy_avg = 0.0f;
                                    compute_step_probs_ensemble(models, caches, bh.xfs, toks, ptr_start, ptr_end,
                                                                allowed, allowed_ids, allowed_cnt, bh.ptr_cov, cov_lambda, ptr_scale,
                                                                probs, ptr_w, p_copy_avg, active_m);
                                    double norm = 0.0;
                                    for (int ai = 0; ai < allowed_cnt; ai++) norm += probs[allowed_ids[ai]];
                                    double inv_norm = 1.0 / std::max(1e-30, norm);

                                    int topk = std::min(rescue_beam, allowed_cnt);
                                    int top_v[6]; float top_p[6];
                                    for (int j = 0; j < topk; j++) { top_v[j] = -1; top_p[j] = -1.0f; }
                                    for (int ai = 0; ai < allowed_cnt; ai++) {
                                        int v = allowed_ids[ai];
                                        float pv = probs[v];
                                        if (pv > top_p[topk - 1]) {
                                            int ins = topk - 1;
                                            while (ins > 0 && pv > top_p[ins - 1]) {
                                                top_p[ins] = top_p[ins - 1]; top_v[ins] = top_v[ins - 1]; ins--;
                                            }
                                            top_p[ins] = pv; top_v[ins] = v;
                                        }
                                    }
                                    for (int j = 0; j < topk; j++) {
                                        if (top_v[j] < 0) continue;
                                        Cand c; c.bi = bi; c.tok = top_v[j];
                                        c.lp = std::log(std::max(1e-30, (double)top_p[j] * inv_norm));
                                        c.p_copy = p_copy_avg;
                                        std::memcpy(c.ptr_w, ptr_w, (size_t)ptr_end * sizeof(float));
                                        cands.push_back(c);
                                    }
                                }
                            }
                            if (cands.empty()) break;
                            std::sort(cands.begin(), cands.end(), [&](const Cand& a, const Cand& b) {
                                double sa = ((*cur)[a.bi].sum_logp + a.lp) / (double)std::max(1, (*cur)[a.bi].neural_steps + (a.lp != 0.0 ? 1 : 0));
                                double sb = ((*cur)[b.bi].sum_logp + b.lp) / (double)std::max(1, (*cur)[b.bi].neural_steps + (b.lp != 0.0 ? 1 : 0));
                                return sa > sb;
                            });

                            int keep = std::min(rescue_beam, (int)cands.size());
                            int next_active = 0;
                            int cur_pos = prefill_len + step;

                            for (int ci = 0; ci < keep; ci++) {
                                const Cand& c = cands[ci];
                                const BeamHyp& parent = (*cur)[c.bi];
                                double new_logp = parent.sum_logp + c.lp;
                                int new_steps = parent.neural_steps + (c.lp != 0.0 ? 1 : 0);
                                JsonGrammarFSM nfsm = parent.fsm;
                                nfsm.advance((uint16_t)c.tok, tz);

                                if (c.tok == TOK_EOS) {
                                    std::string fjson = tz.decode(parent.gen);
                                    double fconf = std::exp(new_logp / (double)std::max(1, new_steps));
                                    finished.push_back({fjson, fconf, ""});
                                    ParsedLog fp; GroundingReport fr;
                                    apply_repairs_and_verify(raw_line, fjson, fp, fr);
                                    if (ci == 0 && fr.verified && fconf >= 0.85) found_verified_early = true;
                                    continue;
                                }

                                if (align_on && nfsm.just_finished_event) {
                                    std::vector<std::string> aligned_params;
                                    if (SlotAligner::align(raw_line, nfsm.dec_event, nfsm.dec_ts, nfsm.dec_level, nfsm.dec_comp, aligned_params)) {
                                        std::string suf = ",\"params\":{";
                                        for (size_t pk = 0; pk < aligned_params.size(); pk++) {
                                            if (pk > 0) suf += ",";
                                            suf += "\"p" + std::to_string(pk) + "\":\"" + json_escape(aligned_params[pk]) + "\"";
                                        }
                                        suf += "}}";
                                        std::vector<uint16_t> fgen = parent.gen;
                                        fgen.push_back((uint16_t)c.tok);
                                        std::string fjson = tz.decode(fgen) + suf;
                                        double fconf = std::exp(new_logp / (double)std::max(1, new_steps));
                                        finished.push_back({fjson, fconf, suf});
                                        ParsedLog fp; GroundingReport fr;
                                        apply_repairs_and_verify(raw_line, fjson, fp, fr);
                                        if (ci == 0 && fr.verified && fconf >= 0.85) found_verified_early = true;
                                        continue;
                                    }
                                }

                                BeamHyp& nh = (*nxt)[next_active++];
                                for (int m = 0; m < active_m; m++) copy_kv_range(nh.caches[m], parent.caches[m], prefill_len, cur_pos);
                                nh.xfs = parent.xfs;
                                std::memcpy(nh.ptr_cov, parent.ptr_cov, sizeof(nh.ptr_cov));
                                nh.gen = parent.gen;
                                nh.gen.push_back((uint16_t)c.tok);
                                nh.fsm = nfsm;
                                nh.sum_logp = new_logp;
                                nh.neural_steps = new_steps;
                                if (cov_lambda > 0.0f && c.p_copy > 0.3f) {
                                    for (int s = ptr_start; s < ptr_end; s++) {
                                        if (toks[s] == c.tok) nh.ptr_cov[s] += c.ptr_w[s];
                                    }
                                }
                                if (cur_pos + 1 < MAX_SEQ) {
                                    for (int m = 0; m < active_m; m++) {
                                        forward_step_hidden_q8(models[m], nh.caches[m], rope, (uint16_t)c.tok, cur_pos, nh.xfs[m].data());
                                    }
                                }
                            }
                            std::swap(cur, nxt);
                            n_active = next_active;
                            if ((int)finished.size() >= rescue_beam) break;
                        }
                        for (int bi = 0; bi < n_active; bi++) {
                            finished.push_back({tz.decode((*cur)[bi].gen), std::exp((*cur)[bi].sum_logp / (double)std::max(1, (*cur)[bi].neural_steps)), ""});
                        }

                        double best_rank = std::log(std::max(1e-30, best_conf)) + 1.5 * rep.score + (rep.verified ? 0.5 : 0.0);
                        for (auto& fh : finished) {
                            std::string cand_json = fh.json;
                            ParsedLog cp; GroundingReport cr;
                            apply_repairs_and_verify(raw_line, cand_json, cp, cr);
                            double rank = std::log(std::max(1e-30, fh.conf)) + 1.5 * cr.score + (cr.verified ? 0.5 : 0.0);
                            if (rank > best_rank) {
                                best_rank = rank;
                                best_json = std::move(cand_json);
                                best_conf = fh.conf;
                                parsed = std::move(cp);
                                rep = cr;
                                tier = "T2_BEAM";
                                if (!fh.aligned_suffix.empty()) aligned_suffix = fh.aligned_suffix;
                            }
                        }
                    }
                } else {
                    parsed = parse_canonical_json(best_json);
                    rep.verified = true;
                    rep.score = 1.0f;
                }
            };

            if (n_models > 1 && cascade_on) {
                prefill_model(0);
                run_decode(1, false);
                if (!rep.verified || best_conf < cascade_below) {
                    used_cascade[k] = 1;
                    for (int m = 1; m < n_models; m++) prefill_model(m);
                    run_decode(n_models, true);
                }
            } else {
                for (int m = 0; m < n_models; m++) prefill_model(m);
                run_decode(n_models, true);
            }

            if (verify_on) {
                if (fallback_on && !rep.verified) {
                    bool rescued = false;
                    if (rep.ts_ok && rep.comp_ok && !parsed.comp_null) {
                        ParsedLog h;
                        if (neural_header_hybrid_rescue(raw_line, parsed, h)) {
                            GroundingReport hrep = verify_grounding(raw_line, h);
                            if (hrep.verified) {
                                best_json = serialize_canonical_json(h);
                                best_conf = std::min(best_conf, 0.78);
                                parsed = std::move(h);
                                rep = hrep;
                                tier = "T2_HYBRID";
                                rescued = true;
                            }
                        }
                    }
                    if (!rescued) {
                        ParsedLog u = universal_zero_shot_parse(raw_line);
                        GroundingReport urep = verify_grounding(raw_line, u);
                        if (urep.score > rep.score + 0.10f) {
                            best_json = serialize_canonical_json(u);
                            best_conf = std::min(best_conf, 0.65);
                            parsed = std::move(u);
                            rep = urep;
                            tier = "T3_UNIVERSAL";
                            used_t3[k] = 1;
                        }
                    }
                }
                if (!rep.verified && tier != "T3_UNIVERSAL" && tier != "T2_HYBRID") {
                    best_conf = std::min(best_conf, 0.45);
                }
            }

            if (!aligned_suffix.empty() && rep.verified && !used_t3[k]) {
                aligned_flags[k] = 1;
                b_ts[k] = parsed.ts_null ? "" : parsed.ts;
                b_lv[k] = parsed.level_null ? "" : parsed.level;
                b_cp[k] = parsed.comp_null ? "" : parsed.component;
                b_ev[k] = parsed.event;
            }
            if (redact_on && parsed.valid) {
                redact_pii(parsed);
                best_json = serialize_canonical_json(parsed);
            }

            chunk_json[k] = std::move(best_json);
            chunk_parsed[k] = std::move(parsed);
            chunk_conf[k] = best_conf;
            chunk_tier[k] = std::move(tier);
            chunk_ver[k] = rep.verified ? 1 : 0;
            chunk_gscore[k] = rep.score;
            auto li1 = std::chrono::steady_clock::now();
            chunk_lat[k] = std::chrono::duration<double, std::milli>(li1 - li0).count();
        });

        for (int k = 0; k < bs; k++) {
            total_lines++;
            if (was_trunc[k]) cnt_truncated++;
            if (hit_t0[k]) cnt_t0++;
            else if (used_t3[k]) cnt_t3++;
            else {
                cnt_t2++;
                if (used_beam[k]) cnt_beam++;
                if (used_cascade[k]) cnt_cascade++;
                if (turbo_on && aligned_flags[k] && chunk_ver[k] && chunk_conf[k] >= 0.97) {
                    tcache.compile_from_neural(chunk_clean[k], b_ts[k], b_lv[k], b_cp[k], b_ev[k], chunk_conf[k]);
                }
            }
            if (chunk_ver[k]) cnt_verified++;
            bool ok = (chunk_conf[k] >= abstain_below) && (!strict_mode || chunk_ver[k] != 0);
            if (ok) accepted++;
            if (lat_samples.size() < 200000) lat_samples.push_back(chunk_lat[k]);

            if (!stats_json_path.empty() && chunk_parsed[k].valid) {
                level_counts[chunk_parsed[k].level_null ? "NULL" : chunk_parsed[k].level]++;
                event_counts[chunk_parsed[k].event]++;
            }

            // Route ABSTAIN/unverified lines to Dead-Letter Queue (--dlq) when enabled
            if (!ok && dlq_fp) {
                cnt_dlq++;
                const char* reason = (!chunk_ver[k]) ? "UNVERIFIED" : "LOW_CONFIDENCE";
                std::fprintf(dlq_fp, "{\"raw_line\":\"%s\",\"candidate\":%s,\"reason\":\"%s\",\"tier\":\"%s\",\"grounding\":%.3f,\"conf\":%.4f}\n",
                             smart_json_escape(chunk_clean[k]).c_str(), chunk_json[k].c_str(),
                             reason, chunk_tier[k].c_str(), chunk_gscore[k], chunk_conf[k]);
                continue;
            }

            if (min_sev > 0) {
                int r = (chunk_parsed[k].valid && !chunk_parsed[k].level_null) ? severity_rank(chunk_parsed[k].level) : 0;
                if (r < min_sev) continue;
            }
            emitted_lines++;

            if (print_json) {
                if (out_format == "csv") {
                    if (!csv_header_printed) {
                        std::fprintf(out_fp, "ts,level,component,event,params_json,status,tier,conf\n");
                        csv_header_printed = true;
                    }
                    std::fprintf(out_fp, "%s\n", serialize_csv_row(chunk_parsed[k], ok ? "ACCEPT" : "ABSTAIN", chunk_conf[k], chunk_tier[k]).c_str());
                } else if (out_format == "jsonl") {
                    if (explain_on) {
                        std::fprintf(out_fp, "{\"parsed\":%s,\"status\":\"%s\",\"tier\":\"%s\",\"verified\":%s,\"grounding\":%.3f,\"conf\":%.4f,\"lat_ms\":%.3f}\n",
                                     chunk_json[k].c_str(), ok ? "ACCEPT" : "ABSTAIN", chunk_tier[k].c_str(),
                                     chunk_ver[k] ? "true" : "false", chunk_gscore[k], chunk_conf[k], chunk_lat[k]);
                    } else {
                        std::fprintf(out_fp, "{\"parsed\":%s,\"status\":\"%s\",\"conf\":%.4f,\"lat_ms\":%.3f}\n",
                                     chunk_json[k].c_str(), ok ? "ACCEPT" : "ABSTAIN", chunk_conf[k], chunk_lat[k]);
                    }
                } else if (out_format == "pretty") {
                    std::string ps = serialize_pretty_json(chunk_parsed[k], ok ? "ACCEPT" : "ABSTAIN", chunk_conf[k], chunk_lat[k],
                                                           chunk_tier[k], chunk_ver[k] != 0, chunk_gscore[k]);
                    std::fprintf(out_fp, "%s\n", ps.c_str());
                } else {
                    std::fprintf(out_fp, "%s\tstatus=%s\tconf=%.4f\tlat=%.2fms\n",
                                 chunk_json[k].c_str(), ok ? "ACCEPT" : "ABSTAIN", chunk_conf[k], chunk_lat[k]);
                }
            }
        }
        if (flush_now) {
            if (print_json) std::fflush(out_fp);
            if (dlq_fp) std::fflush(dlq_fp);
        }
    };

    auto t0 = std::chrono::steady_clock::now();

    if (stream_mode) {
        std::vector<std::string> buf;
        buf.reserve(stream_batch);
        std::string line, pending;
        while (!g_stop_requested && std::getline(*in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (multiline_on) {
                if (is_multiline_continuation(line) && !pending.empty()) {
                    if (pending.size() < max_line_bytes) pending += " | " + line;
                    continue;
                }
                if (!pending.empty()) {
                    buf.push_back(std::move(pending));
                    if ((int)buf.size() >= stream_batch) { process_chunk(buf, true); buf.clear(); }
                }
                pending = std::move(line);
            } else {
                buf.push_back(std::move(line));
                if ((int)buf.size() >= stream_batch) { process_chunk(buf, true); buf.clear(); }
            }
        }
        if (multiline_on && !pending.empty()) buf.push_back(std::move(pending));
        if (!buf.empty()) process_chunk(buf, true);
    } else {
        std::vector<std::string> all_lines;
        std::string line;
        while (!g_stop_requested && std::getline(*in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (multiline_on && is_multiline_continuation(line) && !all_lines.empty()) {
                if (all_lines.back().size() < max_line_bytes) all_lines.back() += " | " + line;
            } else {
                all_lines.push_back(std::move(line));
            }
        }
        int N = (int)all_lines.size();
        for (int base = 0; base < N && !g_stop_requested; ) {
            int batch_chunk = (tcache.rules.size() > 0 && cnt_t0 >= 32) ? 256 : 32;
            int end = std::min(N, base + batch_chunk);
            std::vector<std::string> slice(all_lines.begin() + base, all_lines.begin() + end);
            process_chunk(slice, false);
            base = end;
        }
    }

    if (!save_cache_path.empty()) tcache.save(save_cache_path);
    if (out_fp != stdout) std::fclose(out_fp);
    if (dlq_fp) std::fclose(dlq_fp);

    auto t1 = std::chrono::steady_clock::now();
    double total_s = std::chrono::duration<double>(t1 - t0).count();
    double tput = total_lines / std::max(1e-6, total_s);

    std::sort(lat_samples.begin(), lat_samples.end());
    size_t ns = lat_samples.size();
    double p50 = ns ? lat_samples[ns * 50 / 100] : 0.0;
    double p95 = ns ? lat_samples[ns * 95 / 100] : 0.0;
    double p99 = ns ? lat_samples[ns * 99 / 100] : 0.0;

    if (!stats_json_path.empty()) {
        std::ofstream sf(stats_json_path);
        if (sf) {
            std::vector<std::pair<int64_t, std::string>> top_ev;
            for (const auto& kv : event_counts) top_ev.emplace_back(kv.second, kv.first);
            std::sort(top_ev.begin(), top_ev.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
            sf << "{\n"
               << "  \"version\": \"v12.0-enterprise\",\n"
               << "  \"simd\": \"" << simd_backend_name(active_simd_backend()) << "\",\n"
               << "  \"threads\": " << num_threads << ",\n"
               << "  \"models\": " << n_models << ",\n"
               << "  \"total_lines\": " << total_lines << ",\n"
               << "  \"emitted_lines\": " << emitted_lines << ",\n"
               << "  \"dlq_lines\": " << cnt_dlq << ",\n"
               << "  \"truncated_lines\": " << cnt_truncated << ",\n"
               << "  \"tiers\": {\"T0\": " << cnt_t0 << ", \"T2\": " << cnt_t2 << ", \"T2_BEAM\": " << cnt_beam << ", \"T3_UNIVERSAL\": " << cnt_t3 << "},\n"
               << "  \"verified_pct\": " << (total_lines ? (100.0 * cnt_verified / total_lines) : 0.0) << ",\n"
               << "  \"accept_pct\": " << (total_lines ? (100.0 * accepted / total_lines) : 0.0) << ",\n"
               << "  \"throughput_lps\": " << tput << ",\n"
               << "  \"latency_ms\": {\"p50\": " << p50 << ", \"p95\": " << p95 << ", \"p99\": " << p99 << "},\n"
               << "  \"levels\": {";
            bool first = true;
            for (const auto& kv : level_counts) {
                if (!first) sf << ", ";
                sf << "\"" << kv.first << "\": " << kv.second;
                first = false;
            }
            sf << "},\n  \"top_templates\": [\n";
            size_t lim = std::min((size_t)10, top_ev.size());
            for (size_t i = 0; i < lim; i++) {
                sf << "    {\"count\": " << top_ev[i].first << ", \"event\": \"" << smart_json_escape(top_ev[i].second) << "\"}"
                   << (i + 1 < lim ? "," : "") << "\n";
            }
            sf << "  ]\n}\n";
        }
    }

    if (!metrics_prom_path.empty()) {
        std::ofstream pf(metrics_prom_path);
        if (pf) {
            pf << "# HELP logjson_lines_total Total log lines processed\n"
               << "# TYPE logjson_lines_total counter\n"
               << "logjson_lines_total " << total_lines << "\n"
               << "logjson_accepted_total " << accepted << "\n"
               << "logjson_dlq_total " << cnt_dlq << "\n"
               << "logjson_truncated_total " << cnt_truncated << "\n"
               << "logjson_verified_ratio " << (total_lines ? ((double)cnt_verified / total_lines) : 1.0) << "\n"
               << "logjson_throughput_lps " << tput << "\n"
               << "logjson_latency_ms{quantile=\"0.5\"} " << p50 << "\n"
               << "logjson_latency_ms{quantile=\"0.95\"} " << p95 << "\n"
               << "logjson_latency_ms{quantile=\"0.99\"} " << p99 << "\n";
        }
    }

    std::fprintf(stderr,
        "logjson-24m v15.0 Enterprise CLI [%s, %dt, models=%d%s%s%s] | load=%.0fms | lines=%lld | T0=%lld(%.1f%%) T2=%lld(beam=%lld,cascade=%lld) T3=%lld | verified=%.1f%% | accept=%lld (%.1f%%) dlq=%lld | wall=%.2fs | throughput=%.1f lines/s | lat p50=%.3fms p95=%.2fms p99=%.2fms\n",
        simd_backend_name(active_simd_backend()), num_threads, n_models,
        (n_models > 1 && cascade_on) ? ", cascade" : "",
        stream_mode ? ", stream" : "", strict_mode ? ", strict" : "",
        load_ms, (long long)total_lines, (long long)cnt_t0, total_lines ? (100.0 * cnt_t0 / total_lines) : 0.0,
        (long long)cnt_t2, (long long)cnt_beam, (long long)cnt_cascade, (long long)cnt_t3,
        total_lines ? (100.0 * cnt_verified / total_lines) : 0.0,
        (long long)accepted, total_lines ? (100.0 * accepted / total_lines) : 0.0, (long long)cnt_dlq,
        total_s, tput, p50, p95, p99);

    for (auto& vec : thread_caches) for (auto* c : vec) delete c;
    return 0;
}
