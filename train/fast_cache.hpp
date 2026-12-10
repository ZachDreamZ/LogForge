#pragma once
// train/fast_cache.hpp — Pure C++ Self-Consistent Template Aligner (SCTD) and
// Self-Distilling Neural Template Cache (Tier-0 Fast-Path).
// Starts 100% EMPTY at runtime (zero hand-written log regexes, zero training-set lookup).
// Compiled strictly from high-confidence neural outputs on the live stream.

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace logjson {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
        else out.push_back((char)c);
    }
    return out;
}

inline std::string json_unescape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            char n = s[++i];
            if (n == '"') out.push_back('"');
            else if (n == '\\') out.push_back('\\');
            else if (n == '/') out.push_back('/');
            else if (n == 'b') out.push_back('\b');
            else if (n == 'f') out.push_back('\f');
            else if (n == 'n') out.push_back('\n');
            else if (n == 'r') out.push_back('\r');
            else if (n == 't') out.push_back('\t');
            else out.push_back(n);
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

struct SlotAligner {
    static bool match_recursive(const std::string& s, size_t pos,
                                const std::vector<std::string>& parts, size_t idx,
                                std::vector<std::string>& out_slots,
                                std::vector<uint8_t>& failed_memo, size_t stride) {
        size_t K = parts.size() - 1;
        if (idx == K - 1) {
            const std::string& last_lit = parts[K];
            if (last_lit.empty()) {
                out_slots[idx] = s.substr(pos);
                return true;
            }
            if (s.size() >= pos + last_lit.size() &&
                s.compare(s.size() - last_lit.size(), last_lit.size(), last_lit) == 0) {
                out_slots[idx] = s.substr(pos, s.size() - last_lit.size() - pos);
                return true;
            }
            return false;
        }
        size_t memo_key = idx * stride + pos;
        if (failed_memo[memo_key]) return false;

        const std::string& next_lit = parts[idx + 1];
        if (next_lit.empty()) {
            for (size_t cut = pos; cut <= s.size(); cut++) {
                out_slots[idx] = s.substr(pos, cut - pos);
                if (match_recursive(s, cut, parts, idx + 1, out_slots, failed_memo, stride)) return true;
            }
        } else {
            size_t find_pos = pos;
            while (find_pos <= s.size()) {
                size_t hit = s.find(next_lit, find_pos);
                if (hit == std::string::npos) break;
                out_slots[idx] = s.substr(pos, hit - pos);
                if (match_recursive(s, hit + next_lit.size(), parts, idx + 1, out_slots, failed_memo, stride)) {
                    return true;
                }
                find_pos = hit + 1;
            }
        }
        failed_memo[memo_key] = 1;
        return false;
    }

    static bool align(const std::string& raw_in, const std::string& ev,
                      const std::string& ts, const std::string& level, const std::string& comp,
                      std::vector<std::string>& out_params,
                      size_t* out_body_start = nullptr) {
        out_params.clear();
        if (ev.empty() || raw_in.empty()) return false;

        size_t raw_end = raw_in.size();
        while (raw_end > 0 && (raw_in[raw_end - 1] == ' ' || raw_in[raw_end - 1] == '\t' ||
                               raw_in[raw_end - 1] == '\r' || raw_in[raw_end - 1] == '\n')) {
            raw_end--;
        }
        std::string raw = raw_in.substr(0, raw_end);

        std::vector<std::string> parts;
        size_t p = 0;
        while (true) {
            size_t hit = ev.find("<*>", p);
            if (hit == std::string::npos) {
                parts.push_back(ev.substr(p));
                break;
            }
            parts.push_back(ev.substr(p, hit - p));
            p = hit + 3;
        }
        size_t K = parts.size() - 1;
        if (K > 24) return false;

        if (K == 0) {
            size_t ev_end = ev.size();
            while (ev_end > 0 && (ev[ev_end - 1] == ' ' || ev[ev_end - 1] == '\t')) ev_end--;
            size_t hit = raw.find(ev.substr(0, ev_end));
            if (hit == std::string::npos) return false;
            if (out_body_start) *out_body_start = hit;
            return true;
        }

        std::string first_lit;
        for (const auto& pt : parts) {
            if (!pt.empty()) { first_lit = pt; break; }
        }

        size_t search_start = 0;
        const std::string* hdrs[3] = {&ts, &comp, &level};
        for (int h = 0; h < 3; h++) {
            const std::string& hdr = *hdrs[h];
            if (hdr.empty()) continue;
            size_t idx = raw.find(hdr, search_start);
            if (idx == std::string::npos) idx = raw.find(hdr);
            if (idx != std::string::npos && idx + hdr.size() <= raw.size()) {
                size_t cand = idx + hdr.size();
                if (first_lit.empty() || raw.find(first_lit, cand) != std::string::npos) {
                    if (cand > search_start) search_start = cand;
                }
            }
        }

        auto is_delim = [](char c) {
            return c == ' ' || c == '\t' || c == ':' || c == '-' || c == ']' || c == ')';
        };
        while (search_start < raw.size()) {
            if (!parts[0].empty() && raw.compare(search_start, parts[0].size(), parts[0]) == 0) break;
            if (is_delim(raw[search_start])) {
                search_start++;
                continue;
            }
            if (parts[0].empty() && (raw[search_start] == '[' || raw[search_start] == '(')) {
                char close_c = (raw[search_start] == '[') ? ']' : ')';
                size_t close_pos = raw.find(close_c, search_start + 1);
                if (close_pos != std::string::npos && close_pos + 1 < raw.size()) {
                    char after = raw[close_pos + 1];
                    if (after == ':' || after == ' ' || after == '\t') {
                        size_t next_s = close_pos + 1;
                        if (first_lit.empty() || raw.find(first_lit, next_s) != std::string::npos) {
                            search_start = next_s;
                            continue;
                        }
                    }
                }
            }
            break;
        }

        auto try_match = [&](size_t start_offset) -> bool {
            std::string sub = raw.substr(start_offset);
            size_t body_pos = 0;
            size_t match_start = start_offset;
            if (!parts[0].empty()) {
                size_t hit = sub.find(parts[0]);
                if (hit == std::string::npos) return false;
                body_pos = hit + parts[0].size();
                match_start = start_offset + hit;
            }
            size_t stride = sub.size() + 1;
            std::vector<uint8_t> memo(K * stride, 0);
            out_params.assign(K, "");
            bool ok = match_recursive(sub, body_pos, parts, 0, out_params, memo, stride);
            if (ok && out_body_start) *out_body_start = match_start;
            return ok;
        };

        if (try_match(search_start)) return true;
        if (!parts[0].empty() && search_start > 0 && try_match(0)) return true;
        out_params.clear();
        return false;
    }
};

// Tokenized whitespace spans of a raw line
struct WSWord {
    size_t start;
    size_t end;
};

inline std::vector<WSWord> split_ws_spans(const std::string& s) {
    std::vector<WSWord> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '|')) i++;
        if (i >= n) break;
        size_t st = i;
        while (i < n && s[i] != ' ' && s[i] != '\t' && s[i] != '|') i++;
        out.push_back({st, i});
    }
    return out;
}

// Character-class skeleton for header verification (digits -> 'D', letters -> 'A', runs collapsed for letters)
inline std::string char_shape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c >= '0' && c <= '9') {
            if (out.empty() || out.back() != 'D') out.push_back('D');
        } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) {
            if (out.empty() || out.back() != 'A') out.push_back('A');
        } else if (c == ' ' || c == '\t') {
            if (out.empty() || out.back() != ' ') out.push_back(' ');
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

// Fast structural signature of the message body (for O(1) bucket indexing)
inline std::string body_anchor_key(const std::string& ev) {
    // Use first alphabetic/punctuation literal chunk of event (up to 16 chars)
    std::string key;
    key.reserve(24);
    size_t p = 0;
    while (p < ev.size() && key.size() < 20) {
        if (p + 2 < ev.size() && ev[p] == '<' && ev[p + 1] == '*' && ev[p + 2] == '>') {
            key.push_back('*');
            p += 3;
            continue;
        }
        key.push_back(ev[p++]);
    }
    return key;
}

struct CompiledRule {
    // Header layout inferred automatically from a high-confidence neural parse
    bool has_ts = false;
    int ts_tok_start = -1, ts_tok_end = -1;
    int ts_trim_l = 0, ts_trim_r = 0;
    std::string ts_shape;

    bool has_level = false;
    int level_tok = -1;
    int level_trim_l = 0, level_trim_r = 0;
    std::string level_raw_example;
    std::string level_canon;

    bool has_comp = false;
    int comp_tok_start = -1, comp_tok_end = -1;
    std::string pre_body_tok;
    int comp_trim_l = 0;
    char comp_stop_char = 0; // if non-zero, stop component at first occurrence of this char (e.g. '[', ':', '(')
    int comp_trim_r = 0;
    bool comp_is_const = false;
    std::string comp_example;

    int body_tok_start = 0; // whitespace token index where event body begins
    std::string event;
    std::vector<std::string> parts; // event split by "<*>"
    size_t literal_len = 0;
    uint32_t multi_word_mask = 0; // bit k = 1 iff slot k had spaces at compile time
    double conf = 0.995;
};

struct NeuralTemplateCache {
    // Indexed by (header_prefix_tok_count, first_literal_word) for O(1) lookup
    std::vector<CompiledRule> rules;
    std::unordered_map<std::string, std::vector<int>> index_by_word;
    std::vector<int> wildcard_start_rules; // rules whose event starts with "<*>"
    std::unordered_map<std::string, bool> dedup_sig;

    static std::string first_word_of(const std::string& s) {
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) i++;
        size_t st = i;
        while (i < s.size() && s[i] != ' ' && s[i] != '\t') i++;
        return s.substr(st, i - st);
    }

    static bool infer_span_in_toks(const std::string& raw, const std::vector<WSWord>& ws,
                                   const std::string& val, size_t max_byte,
                                   int& out_t0, int& out_t1, int& out_tl, int& out_tr) {
        if (val.empty()) return false;
        size_t pos = raw.find(val);
        if (pos == std::string::npos || pos >= max_byte) return false;
        size_t end = pos + val.size();
        int t0 = -1, t1 = -1;
        for (int j = 0; j < (int)ws.size(); j++) {
            if (ws[j].start <= pos && pos < ws[j].end) t0 = j;
            if (ws[j].start < end && end <= ws[j].end) t1 = j;
        }
        if (t0 < 0 || t1 < 0 || t1 < t0) return false;
        out_t0 = t0;
        out_t1 = t1;
        out_tl = (int)(pos - ws[t0].start);
        out_tr = (int)(ws[t1].end - end);
        return true;
    }

    static std::string normalize_level_tok(const std::string& raw_lvl, const CompiledRule& r) {
        if (raw_lvl == r.level_raw_example) return r.level_canon;
        std::string up = raw_lvl;
        for (char& c : up) c = (char)std::toupper((unsigned char)c);
        if (up == "D" || up == "DEBUG" || up == "TRACE") return "DEBUG";
        if (up == "I" || up == "INFO" || up == "NOTICE") return "INFO";
        if (up == "W" || up == "WARN" || up == "WARNING") return "WARN";
        if (up == "E" || up == "ERR" || up == "ERROR") return "ERROR";
        if (up == "F" || up == "FATAL" || up == "CRIT" || up == "CRITICAL" || up == "ALERT" || up == "EMERG") return "FATAL";
        return "";
    }

    // Compile a verified high-confidence neural output into a Tier-0 rule
    bool compile_from_neural(const std::string& raw_in,
                             const std::string& dec_ts, const std::string& dec_level,
                             const std::string& dec_comp, const std::string& dec_event,
                             double conf) {
        if (dec_event.empty() || raw_in.empty()) return false;

        size_t raw_end = raw_in.size();
        while (raw_end > 0 && (raw_in[raw_end - 1] == ' ' || raw_in[raw_end - 1] == '\t' ||
                               raw_in[raw_end - 1] == '\r' || raw_in[raw_end - 1] == '\n')) {
            raw_end--;
        }
        std::string raw = raw_in.substr(0, raw_end);

        std::vector<std::string> dummy_params;
        size_t body_start = 0;
        if (!SlotAligner::align(raw, dec_event, dec_ts, dec_level, dec_comp, dummy_params, &body_start)) {
            return false;
        }

        // Split event into literal parts
        std::vector<std::string> parts;
        size_t p = 0, lit_len = 0;
        while (true) {
            size_t hit = dec_event.find("<*>", p);
            if (hit == std::string::npos) {
                std::string tail = dec_event.substr(p);
                lit_len += tail.size();
                parts.push_back(tail);
                break;
            }
            std::string seg = dec_event.substr(p, hit - p);
            lit_len += seg.size();
            parts.push_back(seg);
            p = hit + 3;
        }
        // Require at least 4 literal chars so degenerate "<*>" templates never hijack unrelated lines
        if (lit_len < 4) return false;

        std::vector<WSWord> ws = split_ws_spans(raw);
        if (ws.empty()) return false;

        int body_tok = -1;
        for (int j = 0; j < (int)ws.size(); j++) {
            if (ws[j].start <= body_start && body_start < ws[j].end) { body_tok = j; break; }
            if (ws[j].start >= body_start) { body_tok = j; break; }
        }
        if (body_tok < 0) return false;

        CompiledRule r;
        r.body_tok_start = body_tok;
        r.event = dec_event;
        r.parts = std::move(parts);
        r.literal_len = lit_len;
        r.multi_word_mask = 0;
        for (size_t k = 0; k < dummy_params.size() && k < 32; k++) {
            if (dummy_params[k].find(' ') != std::string::npos) r.multi_word_mask |= (1u << k);
        }
        r.conf = conf;

        // Infer ts layout
        if (!dec_ts.empty()) {
            if (!infer_span_in_toks(raw, ws, dec_ts, body_start + 1, r.ts_tok_start, r.ts_tok_end, r.ts_trim_l, r.ts_trim_r)) {
                return false;
            }
            r.has_ts = true;
            r.ts_shape = char_shape(dec_ts);
        }

        // Infer level layout
        if (!dec_level.empty()) {
            // Find level token in header (either exact dec_level or single-char / lowercase equivalent)
            int lvl_t = -1, tl = 0, tr = 0;
            int t1_unused = -1;
            if (infer_span_in_toks(raw, ws, dec_level, body_start + 1, lvl_t, t1_unused, tl, tr) && lvl_t == t1_unused) {
                r.has_level = true;
                r.level_tok = lvl_t;
                r.level_trim_l = tl;
                r.level_trim_r = tr;
                r.level_raw_example = dec_level;
                r.level_canon = dec_level;
            } else {
                // Search header tokens before body_tok for a token that normalizes to dec_level
                bool found = false;
                for (int j = 0; j < body_tok; j++) {
                    if (r.has_ts && j >= r.ts_tok_start && j <= r.ts_tok_end) continue;
                    std::string tok = raw.substr(ws[j].start, ws[j].end - ws[j].start);
                    int lstrip = 0, rstrip = 0;
                    while (lstrip < (int)tok.size() && (tok[lstrip] == '[' || tok[lstrip] == '(' || tok[lstrip] == '<')) lstrip++;
                    while (rstrip < (int)tok.size() - lstrip && (tok[tok.size() - 1 - rstrip] == ']' || tok[tok.size() - 1 - rstrip] == ')' || tok[tok.size() - 1 - rstrip] == '>' || tok[tok.size() - 1 - rstrip] == ':')) rstrip++;
                    std::string core = tok.substr(lstrip, tok.size() - lstrip - rstrip);
                    r.level_raw_example = ""; r.level_canon = "";
                    if (normalize_level_tok(core, r) == dec_level) {
                        r.has_level = true;
                        r.level_tok = j;
                        r.level_trim_l = lstrip;
                        r.level_trim_r = rstrip;
                        r.level_raw_example = core;
                        r.level_canon = dec_level;
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
        }

        // Infer component layout
        if (!dec_comp.empty()) {
            int ct0 = -1, ct1 = -1, ctl = 0, ctr = 0;
            if (!infer_span_in_toks(raw, ws, dec_comp, body_start + 1, ct0, ct1, ctl, ctr) || (ct1 - ct0) > 2) {
                return false;
            }
            char stop_ch = 0;
            if (ctr > 0 && ct0 == ct1) {
                size_t after_pos = ws[ct0].end - ctr;
                if (after_pos < raw.size() && (raw[after_pos] == '[' || raw[after_pos] == '(' || raw[after_pos] == ':' || raw[after_pos] == '@')) {
                    stop_ch = raw[after_pos];
                }
            }
            if (ctl > 1) {
                // Support [prefix:comp@line] (e.g. Zookeeper): ctl = -1 means start right after first ':' in token
                if (ct0 == ct1 && stop_ch == '@' && ws[ct0].start + ctl - 1 < raw.size() && raw[ws[ct0].start + ctl - 1] == ':') {
                    size_t first_col = raw.find(':', ws[ct0].start);
                    if (first_col != std::string::npos && first_col + 1 == ws[ct0].start + (size_t)ctl) {
                        ctl = -1;
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
            }
            r.has_comp = true;
            r.comp_tok_start = ct0;
            r.comp_tok_end = ct1;
            r.comp_trim_l = ctl;
            r.comp_trim_r = ctr;
            r.comp_example = dec_comp;
            r.comp_stop_char = stop_ch;
        }
        if (r.body_tok_start > 0) {
            const auto& pw = ws[r.body_tok_start - 1];
            std::string pt = raw.substr(pw.start, pw.end - pw.start);
            // Store pre-body delimiter/anchor token shape (e.g. "-", "INFO", "A:")
            r.pre_body_tok = (pt == "-" || pt == ":" || pt == "|" || pt.back() == ':') ? pt.substr(pt.size() - 1) : char_shape(pt);
        }

        std::string sig = std::to_string(r.body_tok_start) + "|" + r.ts_shape + "|" +
                          std::to_string(r.comp_tok_start) + "_" + std::to_string(r.comp_tok_end) + "|" + r.event;
        if (dedup_sig.count(sig)) return false;
        dedup_sig[sig] = true;

        int rule_id = (int)rules.size();
        rules.push_back(std::move(r));
        const CompiledRule& ref = rules[rule_id];
        if (!ref.parts[0].empty()) {
            std::string fw = first_word_of(ref.parts[0]);
            index_by_word[fw].push_back(rule_id);
        } else {
            wildcard_start_rules.push_back(rule_id);
        }
        return true;
    }

    bool try_rule(const CompiledRule& r, const std::string& raw, const std::vector<WSWord>& ws,
                  std::string& out_json, double& out_conf) const {
        if ((int)ws.size() <= r.body_tok_start) return false;

        // 1. Extract & verify ts
        std::string ext_ts;
        if (r.has_ts) {
            if (r.ts_tok_end >= (int)ws.size()) return false;
            size_t st = ws[r.ts_tok_start].start + r.ts_trim_l;
            size_t en = ws[r.ts_tok_end].end - r.ts_trim_r;
            if (st >= en || en > raw.size()) return false;
            ext_ts = raw.substr(st, en - st);
            if (char_shape(ext_ts) != r.ts_shape) return false;
        }

        // 2. Extract & verify level
        std::string ext_lvl;
        if (r.has_level) {
            if (r.level_tok >= (int)ws.size()) return false;
            size_t st = ws[r.level_tok].start + r.level_trim_l;
            size_t en = ws[r.level_tok].end - r.level_trim_r;
            if (st >= en || en > raw.size()) return false;
            std::string raw_lvl = raw.substr(st, en - st);
            ext_lvl = normalize_level_tok(raw_lvl, r);
            if (ext_lvl.empty()) return false;
        }

        // 2b. Verify pre-body delimiter token shape for wildcard-start rules
        if (r.parts[0].empty() && r.body_tok_start > 0 && !r.pre_body_tok.empty()) {
            const auto& pw = ws[r.body_tok_start - 1];
            std::string pt = raw.substr(pw.start, pw.end - pw.start);
            std::string cur_pre = (pt == "-" || pt == ":" || pt == "|" || pt.back() == ':') ? pt.substr(pt.size() - 1) : char_shape(pt);
            if (cur_pre != r.pre_body_tok) return false;
        }

        // 3. Extract & verify component
        std::string ext_comp;
        if (r.has_comp) {
            if (r.comp_tok_end >= (int)ws.size()) return false;
            size_t tok_end = ws[r.comp_tok_end].end;
            size_t st = ws[r.comp_tok_start].start;
            if (r.comp_trim_l == -1) {
                size_t col = raw.find(':', st);
                if (col == std::string::npos || col + 1 >= tok_end) return false;
                st = col + 1;
            } else {
                st += r.comp_trim_l;
            }
            if (st >= tok_end) return false;
            if (r.comp_stop_char != 0 && r.comp_tok_start == r.comp_tok_end) {
                size_t stop_p = raw.find(r.comp_stop_char, st);
                if (stop_p == std::string::npos || stop_p > tok_end) return false;
                ext_comp = raw.substr(st, stop_p - st);
            } else {
                if (tok_end < (size_t)r.comp_trim_r || st >= tok_end - r.comp_trim_r) return false;
                ext_comp = raw.substr(st, (tok_end - r.comp_trim_r) - st);
            }
            if (ext_comp.empty()) return false;
        }

        // 4. Verify exact body alignment starting AT ws[r.body_tok_start].start!
        size_t body_byte = ws[r.body_tok_start].start;
        std::string body = raw.substr(body_byte);
        size_t K = r.parts.size() - 1;
        std::vector<std::string> params;

        if (K == 0) {
            size_t ev_end = r.event.size();
            while (ev_end > 0 && (r.event[ev_end - 1] == ' ' || r.event[ev_end - 1] == '\t')) ev_end--;
            if (body != r.event.substr(0, ev_end)) return false;
        } else {
            size_t body_pos = 0;
            if (!r.parts[0].empty()) {
                if (body.compare(0, r.parts[0].size(), r.parts[0]) != 0) return false;
                body_pos = r.parts[0].size();
            }
            size_t stride = body.size() + 1;
            std::vector<uint8_t> memo(K * stride, 0);
            params.assign(K, "");
            if (!SlotAligner::match_recursive(body, body_pos, r.parts, 0, params, memo, stride)) {
                return false;
            }
            for (size_t k = 0; k < params.size() && k < 32; k++) {
                if (((r.multi_word_mask >> k) & 1u) == 0 && params[k].find(' ') != std::string::npos) {
                    return false;
                }
            }
        }

        // Build exact canonical JSON
        out_json.clear();
        out_json.reserve(raw.size() + r.event.size() + 64);
        out_json += "{\"ts\":";
        if (r.has_ts) { out_json += "\""; out_json += json_escape(ext_ts); out_json += "\""; }
        else out_json += "null";
        out_json += ",\"level\":";
        if (r.has_level) { out_json += "\""; out_json += ext_lvl; out_json += "\""; }
        else out_json += "null";
        out_json += ",\"component\":";
        if (r.has_comp) { out_json += "\""; out_json += json_escape(ext_comp); out_json += "\""; }
        else out_json += "null";
        out_json += ",\"event\":\"";
        out_json += json_escape(r.event);
        out_json += "\",\"params\":{";
        for (size_t k = 0; k < params.size(); k++) {
            if (k > 0) out_json += ",";
            out_json += "\"p";
            out_json += std::to_string(k);
            out_json += "\":\"";
            out_json += json_escape(params[k]);
            out_json += "\"";
        }
        out_json += "}}";
        out_conf = r.conf;
        return true;
    }

    bool lookup(const std::string& raw_in, std::string& out_json, double& out_conf) const {
        if (rules.empty() || raw_in.empty()) return false;
        size_t raw_end = raw_in.size();
        while (raw_end > 0 && (raw_in[raw_end - 1] == ' ' || raw_in[raw_end - 1] == '\t' ||
                               raw_in[raw_end - 1] == '\r' || raw_in[raw_end - 1] == '\n')) {
            raw_end--;
        }
        std::string raw = raw_in.substr(0, raw_end);
        std::vector<WSWord> ws = split_ws_spans(raw);
        if (ws.empty()) return false;

        // Check indexed literal-start rules by scanning header-adjacent words (typically body_tok <= 10)
        int max_check = std::min((int)ws.size(), 12);
        int best_rid = -1;
        size_t best_lit_len = 0;
        std::string best_json;
        double best_conf = 0.0;

        for (int j = 0; j < max_check; j++) {
            std::string w = raw.substr(ws[j].start, ws[j].end - ws[j].start);
            auto it = index_by_word.find(w);
            if (it == index_by_word.end()) continue;
            for (int rid : it->second) {
                const CompiledRule& r = rules[rid];
                if (r.body_tok_start != j) continue;
                if (r.literal_len < best_lit_len) continue;
                std::string cand_j;
                double cand_c = 0.0;
                if (try_rule(r, raw, ws, cand_j, cand_c)) {
                    if (r.literal_len > best_lit_len || (r.literal_len == best_lit_len && cand_c > best_conf)) {
                        best_rid = rid;
                        best_lit_len = r.literal_len;
                        best_json = std::move(cand_j);
                        best_conf = cand_c;
                    }
                }
            }
        }
        if (best_rid >= 0) {
            out_json = std::move(best_json);
            out_conf = best_conf;
            return true;
        }

        // Check wildcard-start rules (e.g. "<*>:<*> Served block...") — pick longest literal match
        for (int rid : wildcard_start_rules) {
            const CompiledRule& r = rules[rid];
            if (r.literal_len < best_lit_len) continue;
            std::string cand_j;
            double cand_c = 0.0;
            if (try_rule(r, raw, ws, cand_j, cand_c)) {
                if (r.literal_len > best_lit_len || (r.literal_len == best_lit_len && cand_c > best_conf)) {
                    best_rid = rid;
                    best_lit_len = r.literal_len;
                    best_json = std::move(cand_j);
                    best_conf = cand_c;
                }
            }
        }
        if (best_rid >= 0) {
            out_json = std::move(best_json);
            out_conf = best_conf;
            return true;
        }
        return false;
    }

    static void write_str(std::ofstream& f, const std::string& s) {
        uint32_t n = (uint32_t)s.size();
        f.write(reinterpret_cast<const char*>(&n), 4);
        if (n) f.write(s.data(), n);
    }
    static bool read_str(std::ifstream& f, std::string& s) {
        uint32_t n = 0;
        if (!f.read(reinterpret_cast<char*>(&n), 4) || n > 65536) return false;
        s.resize(n);
        if (n && !f.read(&s[0], n)) return false;
        return true;
    }

    bool save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0x4E433037; // "NC07"
        uint32_t n = (uint32_t)rules.size();
        f.write(reinterpret_cast<const char*>(&magic), 4);
        f.write(reinterpret_cast<const char*>(&n), 4);
        for (const auto& r : rules) {
            uint8_t flags = (r.has_ts ? 1 : 0) | (r.has_level ? 2 : 0) | (r.has_comp ? 4 : 0);
            f.write(reinterpret_cast<const char*>(&flags), 1);
            f.write(reinterpret_cast<const char*>(&r.ts_tok_start), 4);
            f.write(reinterpret_cast<const char*>(&r.ts_tok_end), 4);
            f.write(reinterpret_cast<const char*>(&r.ts_trim_l), 4);
            f.write(reinterpret_cast<const char*>(&r.ts_trim_r), 4);
            write_str(f, r.ts_shape);
            f.write(reinterpret_cast<const char*>(&r.level_tok), 4);
            f.write(reinterpret_cast<const char*>(&r.level_trim_l), 4);
            f.write(reinterpret_cast<const char*>(&r.level_trim_r), 4);
            write_str(f, r.level_raw_example);
            write_str(f, r.level_canon);
            f.write(reinterpret_cast<const char*>(&r.comp_tok_start), 4);
            f.write(reinterpret_cast<const char*>(&r.comp_tok_end), 4);
            f.write(reinterpret_cast<const char*>(&r.comp_trim_l), 4);
            f.write(reinterpret_cast<const char*>(&r.comp_trim_r), 4);
            f.write(reinterpret_cast<const char*>(&r.comp_stop_char), 1);
            write_str(f, r.comp_example);
            write_str(f, r.pre_body_tok);
            f.write(reinterpret_cast<const char*>(&r.body_tok_start), 4);
            write_str(f, r.event);
            f.write(reinterpret_cast<const char*>(&r.multi_word_mask), 4);
            f.write(reinterpret_cast<const char*>(&r.conf), 8);
        }
        return static_cast<bool>(f);
    }

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t magic = 0, n = 0;
        if (!f.read(reinterpret_cast<char*>(&magic), 4) || (magic != 0x4E433036 && magic != 0x4E433037)) return false;
        bool has_mw_mask = (magic == 0x4E433037);
        if (!f.read(reinterpret_cast<char*>(&n), 4) || n > 100000) return false;
        rules.clear(); index_by_word.clear(); wildcard_start_rules.clear(); dedup_sig.clear();
        rules.reserve(n);
        for (uint32_t i = 0; i < n; i++) {
            CompiledRule r;
            uint8_t flags = 0;
            if (!f.read(reinterpret_cast<char*>(&flags), 1)) return false;
            r.has_ts = (flags & 1) != 0;
            r.has_level = (flags & 2) != 0;
            r.has_comp = (flags & 4) != 0;
            f.read(reinterpret_cast<char*>(&r.ts_tok_start), 4);
            f.read(reinterpret_cast<char*>(&r.ts_tok_end), 4);
            f.read(reinterpret_cast<char*>(&r.ts_trim_l), 4);
            f.read(reinterpret_cast<char*>(&r.ts_trim_r), 4);
            if (!read_str(f, r.ts_shape)) return false;
            f.read(reinterpret_cast<char*>(&r.level_tok), 4);
            f.read(reinterpret_cast<char*>(&r.level_trim_l), 4);
            f.read(reinterpret_cast<char*>(&r.level_trim_r), 4);
            if (!read_str(f, r.level_raw_example)) return false;
            if (!read_str(f, r.level_canon)) return false;
            f.read(reinterpret_cast<char*>(&r.comp_tok_start), 4);
            f.read(reinterpret_cast<char*>(&r.comp_tok_end), 4);
            f.read(reinterpret_cast<char*>(&r.comp_trim_l), 4);
            f.read(reinterpret_cast<char*>(&r.comp_trim_r), 4);
            f.read(reinterpret_cast<char*>(&r.comp_stop_char), 1);
            if (!read_str(f, r.comp_example)) return false;
            if (!read_str(f, r.pre_body_tok)) return false;
            f.read(reinterpret_cast<char*>(&r.body_tok_start), 4);
            if (!read_str(f, r.event)) return false;
            if (has_mw_mask) f.read(reinterpret_cast<char*>(&r.multi_word_mask), 4);
            else r.multi_word_mask = 0xFFFFFFFFu;
            f.read(reinterpret_cast<char*>(&r.conf), 8);

            size_t p = 0, lit_len = 0;
            while (true) {
                size_t hit = r.event.find("<*>", p);
                if (hit == std::string::npos) { std::string t = r.event.substr(p); lit_len += t.size(); r.parts.push_back(t); break; }
                std::string seg = r.event.substr(p, hit - p); lit_len += seg.size(); r.parts.push_back(seg); p = hit + 3;
            }
            r.literal_len = lit_len;
            std::string sig = std::to_string(r.body_tok_start) + "|" + r.ts_shape + "|" +
                              std::to_string(r.comp_tok_start) + "_" + std::to_string(r.comp_tok_end) + "|" + r.event;
            dedup_sig[sig] = true;
            int rid = (int)rules.size();
            rules.push_back(std::move(r));
            const CompiledRule& ref = rules[rid];
            if (!ref.parts[0].empty()) index_by_word[first_word_of(ref.parts[0])].push_back(rid);
            else wildcard_start_rules.push_back(rid);
        }
        return static_cast<bool>(f);
    }
};

} // namespace logjson
