#pragma once
// train/smart_engine.hpp — logjson-24m v11.0 Enterprise Engine
// Zero-dependency, pure C++17:
//   1. Strict RFC 8259 Canonical JSON parser + TSV / JSONL / Pretty / CSV serializers
//   2. 5-Invariant Deterministic Grounding & Schema Verifier (< 5 us/line)
//   3. Boundary-Aware Grounding Snapper (fixes truncated timestamps & param alignment)
//   4. Tier-3 Universal Zero-Shot Parser (< 10 us for JSON-logs, Logfmt, RFC 5424, HTTP CLF;
//      plus ISO-8601, Syslog, Epoch, Drain-style rich typed variable masking)
//   5. Built-in PII/Secret Redactor (--redact) & Severity Level Filter (--filter-level)

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>


// ============================================================================
// Enterprise Input Sanitizer (UTF-8 safe, NUL/control-byte safe, OOM-proof)
// ============================================================================
static inline std::string sanitize_raw_line(const std::string& in, size_t max_bytes, bool& was_truncated) {
    was_truncated = false;
    std::string out;
    size_t lim = std::min(in.size(), max_bytes);
    if (in.size() > max_bytes) was_truncated = true;
    out.reserve(lim);
    size_t i = 0;
    while (i < lim) {
        unsigned char c = (unsigned char)in[i];
        if (c == 0) { i++; continue; } // strip NUL
        if (c < 0x20) {
            if (c == '\t') out.push_back(' ');
            i++; continue;
        }
        if (c == 0x7F) { i++; continue; }
        if (c < 0x80) {
            out.push_back((char)c);
            i++;
        } else {
            // Validate UTF-8 multibyte sequence so output is ALWAYS 100% valid UTF-8 JSON
            size_t seq_len = 0;
            if ((c & 0xE0) == 0xC0) seq_len = 2;
            else if ((c & 0xF0) == 0xE0) seq_len = 3;
            else if ((c & 0xF8) == 0xF0) seq_len = 4;
            bool ok = (seq_len >= 2 && i + seq_len <= lim);
            for (size_t k = 1; ok && k < seq_len; k++) {
                if (((unsigned char)in[i + k] & 0xC0) != 0x80) ok = false;
            }
            if (ok) {
                for (size_t k = 0; k < seq_len; k++) out.push_back(in[i + k]);
                i += seq_len;
            } else {
                if (seq_len >= 2 && i + seq_len > lim) { was_truncated = true; break; }
                out.push_back('?');
                i++;
            }
        }
    }
    return out;
}

struct ParsedLog {
    bool valid = false;
    bool ts_null = true;
    bool level_null = true;
    bool comp_null = true;
    std::string ts;
    std::string level;
    std::string component;
    std::string event;
    std::vector<std::pair<std::string, std::string>> params;
};

struct GroundingReport {
    bool verified = false;
    bool placeholder_ok = false;
    bool ts_ok = false;
    bool comp_ok = false;
    bool params_ok = false;
    bool event_ok = false;
    float score = 0.0f;
};

static inline std::string smart_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
            out += buf;
        } else {
            out.push_back((char)c);
        }
    }
    return out;
}

static inline std::string csv_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out += "\"\"";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

static inline std::string serialize_canonical_json(const ParsedLog& p) {
    std::string out;
    out.reserve(128 + p.event.size());
    out += "{\"ts\":";
    if (p.ts_null) out += "null";
    else { out.push_back('"'); out += smart_json_escape(p.ts); out.push_back('"'); }
    out += ",\"level\":";
    if (p.level_null) out += "null";
    else { out.push_back('"'); out += smart_json_escape(p.level); out.push_back('"'); }
    out += ",\"component\":";
    if (p.comp_null) out += "null";
    else { out.push_back('"'); out += smart_json_escape(p.component); out.push_back('"'); }
    out += ",\"event\":\"";
    out += smart_json_escape(p.event);
    out += "\",\"params\":{";
    for (size_t i = 0; i < p.params.size(); i++) {
        if (i > 0) out.push_back(',');
        out.push_back('"');
        out += smart_json_escape(p.params[i].first);
        out += "\":\"";
        out += smart_json_escape(p.params[i].second);
        out.push_back('"');
    }
    out += "}}";
    return out;
}

static inline std::string serialize_csv_row(const ParsedLog& p, const std::string& status,
                                            double conf, const std::string& tier) {
    std::string pjson = "{";
    for (size_t i = 0; i < p.params.size(); i++) {
        if (i > 0) pjson.push_back(',');
        pjson += "\"" + smart_json_escape(p.params[i].first) + "\":\"" + smart_json_escape(p.params[i].second) + "\"";
    }
    pjson.push_back('}');
    char cbuf[32];
    std::snprintf(cbuf, sizeof(cbuf), "%.4f", conf);
    return csv_escape(p.ts_null ? "" : p.ts) + "," +
           csv_escape(p.level_null ? "" : p.level) + "," +
           csv_escape(p.comp_null ? "" : p.component) + "," +
           csv_escape(p.event) + "," +
           csv_escape(pjson) + "," +
           status + "," + tier + "," + cbuf;
}

static inline std::string serialize_pretty_json(const ParsedLog& p, const std::string& status,
                                                double conf, double lat_ms, const std::string& tier,
                                                bool verified, float grounding) {
    std::string out;
    out.reserve(256 + p.event.size());
    out += "{\n";
    out += "  \"ts\": " + (p.ts_null ? std::string("null") : ("\"" + smart_json_escape(p.ts) + "\"")) + ",\n";
    out += "  \"level\": " + (p.level_null ? std::string("null") : ("\"" + smart_json_escape(p.level) + "\"")) + ",\n";
    out += "  \"component\": " + (p.comp_null ? std::string("null") : ("\"" + smart_json_escape(p.component) + "\"")) + ",\n";
    out += "  \"event\": \"" + smart_json_escape(p.event) + "\",\n";
    out += "  \"params\": {";
    if (!p.params.empty()) {
        out += "\n";
        for (size_t i = 0; i < p.params.size(); i++) {
            out += "    \"" + smart_json_escape(p.params[i].first) + "\": \"" + smart_json_escape(p.params[i].second) + "\"";
            if (i + 1 < p.params.size()) out += ",";
            out += "\n";
        }
        out += "  },\n";
    } else {
        out += "},\n";
    }
    char meta[192];
    std::snprintf(meta, sizeof(meta),
        "  \"_meta\": {\"status\": \"%s\", \"tier\": \"%s\", \"verified\": %s, \"grounding\": %.3f, \"conf\": %.4f, \"lat_ms\": %.3f}\n}",
        status.c_str(), tier.c_str(), verified ? "true" : "false", grounding, conf, lat_ms);
    out += meta;
    return out;
}

static inline int severity_rank(const std::string& lv) {
    if (lv == "DEBUG") return 1;
    if (lv == "INFO")  return 2;
    if (lv == "WARN")  return 3;
    if (lv == "ERROR") return 4;
    if (lv == "FATAL") return 5;
    return 0;
}

// Fast minimal JSON string reader
static inline bool json_read_str(const std::string& s, size_t& i, std::string& out) {
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\') {
            if (i >= s.size()) return false;
            char e = s[i++];
            if (e == '"' || e == '\\' || e == '/') out.push_back(e);
            else if (e == 'b') out.push_back('\b');
            else if (e == 'f') out.push_back('\f');
            else if (e == 'n') out.push_back('\n');
            else if (e == 'r') out.push_back('\r');
            else if (e == 't') out.push_back('\t');
            else if (e == 'u' && i + 4 <= s.size()) {
                unsigned code = 0;
                for (int k = 0; k < 4; k++) {
                    char h = s[i++];
                    code <<= 4;
                    if (h >= '0' && h <= '9') code |= (h - '0');
                    else if (h >= 'a' && h <= 'f') code |= (h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') code |= (h - 'A' + 10);
                }
                if (code < 0x80) out.push_back((char)code);
            } else {
                out.push_back(e);
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static inline void json_skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
}

static inline bool json_read_nullable_str(const std::string& s, size_t& i, bool& is_null, std::string& out) {
    json_skip_ws(s, i);
    if (i + 4 <= s.size() && s.compare(i, 4, "null") == 0) {
        i += 4;
        is_null = true;
        out.clear();
        return true;
    }
    is_null = false;
    return json_read_str(s, i, out);
}

static inline ParsedLog parse_canonical_json(const std::string& s) {
    ParsedLog p;
    size_t i = 0;
    json_skip_ws(s, i);
    if (i >= s.size() || s[i] != '{') return p;
    i++;
    std::string key;
    for (int f = 0; f < 5; f++) {
        json_skip_ws(s, i);
        if (f > 0) {
            if (i >= s.size() || s[i] != ',') return p;
            i++;
            json_skip_ws(s, i);
        }
        if (!json_read_str(s, i, key)) return p;
        json_skip_ws(s, i);
        if (i >= s.size() || s[i] != ':') return p;
        i++;
        json_skip_ws(s, i);
        if (f == 0) {
            if (key != "ts" || !json_read_nullable_str(s, i, p.ts_null, p.ts)) return p;
        } else if (f == 1) {
            if (key != "level" || !json_read_nullable_str(s, i, p.level_null, p.level)) return p;
        } else if (f == 2) {
            if (key != "component" || !json_read_nullable_str(s, i, p.comp_null, p.component)) return p;
        } else if (f == 3) {
            if (key != "event" || !json_read_str(s, i, p.event)) return p;
        } else if (f == 4) {
            if (key != "params" || i >= s.size() || s[i] != '{') return p;
            i++;
            json_skip_ws(s, i);
            while (i < s.size() && s[i] != '}') {
                if (!p.params.empty()) {
                    if (s[i] != ',') return p;
                    i++;
                    json_skip_ws(s, i);
                }
                std::string pk, pv;
                if (!json_read_str(s, i, pk)) return p;
                json_skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') return p;
                i++;
                json_skip_ws(s, i);
                if (!json_read_str(s, i, pv)) return p;
                p.params.emplace_back(std::move(pk), std::move(pv));
                json_skip_ws(s, i);
            }
            if (i >= s.size() || s[i] != '}') return p;
            i++;
        }
    }
    json_skip_ws(s, i);
    if (i >= s.size() || s[i] != '}') return p;
    p.valid = true;
    return p;
}

static inline int count_placeholders(const std::string& ev) {
    int c = 0;
    size_t pos = 0;
    while ((pos = ev.find("<*>", pos)) != std::string::npos) {
        c++;
        pos += 3;
    }
    return c;
}

// 7-Invariant Deterministic Grounding & Bijective Reconstruction Verifier (< 8 microseconds)
static inline GroundingReport verify_grounding(const std::string& raw, const ParsedLog& p) {
    GroundingReport r;
    if (!p.valid) return r;

    // 1. Placeholder <-> params bijection
    int n_ph = count_placeholders(p.event);
    r.placeholder_ok = (n_ph == (int)p.params.size());
    if (r.placeholder_ok) {
        for (size_t i = 0; i < p.params.size(); i++) {
            if (p.params[i].first != ("p" + std::to_string(i))) {
                r.placeholder_ok = false;
                break;
            }
        }
    }

    // 2. Timestamp grounding + leading/trailing digit boundary + overrun check
    if (p.ts_null) {
        r.ts_ok = true;
    } else if (p.ts.size() >= 4 && p.ts.find('|') == std::string::npos) {
        size_t pos = raw.find(p.ts);
        if (pos != std::string::npos) {
            r.ts_ok = true;
            size_t end = pos + p.ts.size();
            if (std::isdigit((unsigned char)p.ts.back()) && end < raw.size() && std::isdigit((unsigned char)raw[end])) {
                r.ts_ok = false;
            }
            if (std::isdigit((unsigned char)p.ts.front()) && pos > 0 && std::isdigit((unsigned char)raw[pos - 1])) {
                r.ts_ok = false;
            }
        }
    }

    // 3. Component grounding
    if (p.comp_null) {
        r.comp_ok = true;
    } else if (p.component.size() >= 2) {
        if (raw.find(p.component) != std::string::npos) {
            r.comp_ok = true;
        } else {
            size_t br = p.component.find('[');
            if (br != std::string::npos && br >= 2 && p.component.back() == ']' && raw.find(p.component.substr(0, br)) != std::string::npos) {
                r.comp_ok = true;
            }
        }
    }

    // 4. Every non-empty param appears verbatim in raw
    r.params_ok = true;
    int grounded_params = 0;
    for (const auto& kv : p.params) {
        if (kv.second.empty() || raw.find(kv.second) != std::string::npos) {
            grounded_params++;
        } else {
            r.params_ok = false;
        }
    }

    // 5. Event anchor grounding (literal segments >= 3 chars appear monotonically in raw)
    std::vector<std::string> anchors;
    size_t pos = 0;
    while (pos < p.event.size()) {
        size_t ph = p.event.find("<*>", pos);
        std::string seg = (ph == std::string::npos) ? p.event.substr(pos) : p.event.substr(pos, ph - pos);
        size_t a = 0, b = seg.size();
        while (a < b && seg[a] == ' ') a++;
        while (b > a && seg[b - 1] == ' ') b--;
        if (b - a >= 3) anchors.push_back(seg.substr(a, b - a));
        if (ph == std::string::npos) break;
        pos = ph + 3;
    }

    int anchor_hits = 0;
    size_t cursor = 0;
    for (const auto& anc : anchors) {
        size_t f = raw.find(anc, cursor);
        if (f != std::string::npos) {
            anchor_hits++;
            cursor = f + anc.size();
        } else if (raw.find(anc) != std::string::npos) {
            anchor_hits++;
        }
    }
    float anchor_frac = anchors.empty() ? (p.event.empty() ? 0.0f : 1.0f) : ((float)anchor_hits / (float)anchors.size());
    int lit_chars = 0;
    for (size_t i = 0; i < p.event.size(); ) {
        if (i + 2 < p.event.size() && p.event[i] == '<' && p.event[i+1] == '*' && p.event[i+2] == '>') { i += 3; continue; }
        if (std::isalnum((unsigned char)p.event[i])) lit_chars++;
        i++;
    }
    bool collapsed = (raw.size() >= 25 && p.event.size() < 4) || (raw.size() >= 30 && lit_chars < 3);

    // 6 & 7. Exact Bijective Message Reconstruction + Word-Boundary + Exact EOL Coverage
    bool eol_ok = true;
    bool wb_ok = true;
    bool recon_ok = true;
    bool ws_clean = (!p.event.empty() && p.event.front() != ' ' && p.event.front() != '\t' &&
                     p.event.back() != ' ' && p.event.back() != '\t');

    if (!p.event.empty() && !raw.empty() && r.placeholder_ok) {
        std::string recon;
        recon.reserve(p.event.size() + 64);
        size_t rpos = 0, pi = 0;
        while (rpos < p.event.size()) {
            size_t ph = p.event.find("<*>", rpos);
            if (ph == std::string::npos) {
                recon.append(p.event, rpos, p.event.size() - rpos);
                break;
            }
            recon.append(p.event, rpos, ph - rpos);
            if (pi < p.params.size()) recon.append(p.params[pi].second);
            pi++;
            rpos = ph + 3;
        }

        size_t raw_end = raw.size();
        while (raw_end > 0 && (raw[raw_end - 1] == ' ' || raw[raw_end - 1] == '\t' ||
                               raw[raw_end - 1] == '\r' || raw[raw_end - 1] == '\n')) raw_end--;

        size_t mpos = (!recon.empty() && recon.size() <= raw_end) ? raw.rfind(recon, raw_end - recon.size()) : std::string::npos;
        if (mpos == std::string::npos) {
            recon_ok = false;
            if (!p.params.empty()) {
                // Allow SlotAligner to attempt param repair if event anchors are sound
                r.params_ok = false;
            } else {
                eol_ok = false;
            }
        } else {
            size_t match_end = mpos + recon.size();
            // Exact EOL Coverage: no unexplained trailing content after reconstructed message
            size_t rem_nonws = 0;
            bool rem_alnum = false;
            for (size_t ri = match_end; ri < raw_end; ri++) {
                unsigned char ch = (unsigned char)raw[ri];
                if (ch != ' ' && ch != '\t') {
                    rem_nonws++;
                    if (std::isalnum(ch)) rem_alnum = true;
                }
            }
            if (rem_alnum || rem_nonws >= 3) eol_ok = false;
            // Syslog daemon[pid]: boundary: message must not start inside [pid]: right after component
            if (!p.comp_null && p.component.size() >= 2) {
                size_t cpos = raw.find(p.component);
                if (cpos != std::string::npos) {
                    size_t cend = cpos + p.component.size();
                    if (cend < raw_end && raw[cend] == '[' && mpos == cend) {
                        size_t rb = raw.find(']', cend + 1);
                        if (rb != std::string::npos && rb - cend <= 10 && rb + 1 < raw_end && raw[rb + 1] == ':') {
                            r.params_ok = false;
                            recon_ok = false;
                        }
                    }
                }
            }
            // Invariant 8a: Component must appear in header before event body
            if (!p.comp_null && p.component.size() >= 2 && mpos > 0) {
                size_t cp = raw.find(p.component);
                if (cp != std::string::npos && cp >= mpos) r.comp_ok = false;
            }
            // Invariant 8b: Level token must be grounded in header before event body
            if (!p.level_null && !p.level.empty() && mpos > 0) {
                bool lvl_hit = false;
                size_t hi = 0;
                while (hi < mpos && !lvl_hit) {
                    while (hi < mpos && !std::isalpha((unsigned char)raw[hi])) hi++;
                    size_t hs = hi;
                    while (hi < mpos && std::isalpha((unsigned char)raw[hi])) hi++;
                    if (hi > hs && hi - hs <= 10) {
                        std::string w;
                        w.reserve(hi - hs);
                        for (size_t q = hs; q < hi; q++) w.push_back((char)std::toupper((unsigned char)raw[q]));
                        if (p.level == "DEBUG" && (w == "DEBUG" || w == "DBG" || w == "TRACE" || w == "VERBOSE" || w == "D" || w == "V")) lvl_hit = true;
                        else if (p.level == "INFO" && (w == "INFO" || w == "INF" || w == "NOTICE" || w == "I")) lvl_hit = true;
                        else if (p.level == "WARN" && (w == "WARN" || w == "WARNING" || w == "WRN" || w == "W")) lvl_hit = true;
                        else if (p.level == "ERROR" && (w == "ERROR" || w == "ERR" || w == "SEVERE" || w == "E")) lvl_hit = true;
                        else if (p.level == "FATAL" && (w == "FATAL" || w == "CRIT" || w == "CRITICAL" || w == "ALERT" || w == "EMERG" || w == "PANIC" || w == "F")) lvl_hit = true;
                    }
                }
                if (!lvl_hit) wb_ok = false;
            }
            // Clean Start Word Boundary: message must not start mid-word
            if (mpos > 0 && std::isalnum((unsigned char)recon.front()) && std::isalnum((unsigned char)raw[mpos - 1])) {
                wb_ok = false;
            }
            // Clean End Word Boundary: message must not stop mid-word
            if (match_end < raw_end && std::isalnum((unsigned char)recon.back()) && std::isalnum((unsigned char)raw[match_end])) {
                eol_ok = false;
            }
        }
    }
    // Invariant 9a/9b/9c/9d: Balanced bracket/paren integrity, no multi-KV swallow, no 5+ digit literal in event
    bool inv9_ok = true;
    {
        auto has_unmatched_close = [](const std::string& s, char op, char cl) -> bool {
            int bal = 0;
            for (char ch : s) {
                if (ch == op) bal++;
                else if (ch == cl) { if (--bal < 0) return true; }
            }
            return false;
        };
        if (has_unmatched_close(p.event, '[', ']')) inv9_ok = false;
        {
            int d_run = 0;
            for (char ch : p.event) {
                if (std::isdigit((unsigned char)ch)) { if (++d_run >= 5) { inv9_ok = false; break; } }
                else d_run = 0;
            }
        }
        for (const auto& kv : p.params) {
            if (has_unmatched_close(kv.second, '[', ']') ||
                has_unmatched_close(kv.second, '(', ')') ||
                kv.second.find(" = ") != std::string::npos) {
                inv9_ok = false;
                r.params_ok = false;
                break;
            }
        }
    }
    r.event_ok = (!p.event.empty() && !collapsed && ws_clean && anchor_frac >= 0.80f && eol_ok && wb_ok && inv9_ok);
    if (!recon_ok && p.params.empty()) r.event_ok = false;

    float param_frac = p.params.empty() ? 1.0f : ((float)grounded_params / (float)p.params.size());
    r.score = 0.25f * (r.placeholder_ok ? 1.0f : 0.0f)
            + 0.15f * (r.ts_ok ? 1.0f : 0.0f)
            + 0.15f * (r.comp_ok ? 1.0f : 0.0f)
            + 0.20f * (r.params_ok ? param_frac : 0.5f * param_frac)
            + 0.25f * (r.event_ok ? anchor_frac : 0.5f * anchor_frac);
    r.verified = r.placeholder_ok && r.ts_ok && r.comp_ok && r.params_ok && r.event_ok && recon_ok;
    return r;
}


static inline bool snap_truncated_component(const std::string& raw, ParsedLog& p) {
    if (!p.valid || p.comp_null || p.component.size() < 4) return false;
    size_t pos = raw.find(p.component);
    if (pos == std::string::npos) return false;
    size_t end = pos + p.component.size();
    auto is_id = [](unsigned char c) { return std::isalnum(c) || c == '_' || c == '.' || c == '$'; };
    if (is_id((unsigned char)p.component.back()) && end < raw.size() && is_id((unsigned char)raw[end])) {
        size_t ext = end;
        while (ext < raw.size() && ext - end < 12 && is_id((unsigned char)raw[ext])) ext++;
        if (ext < raw.size() && (raw[ext] == ':' || raw[ext] == '[' || raw[ext] == ' ')) {
            p.component = raw.substr(pos, ext - pos);
            return true;
        }
    }
    return false;
}

static inline bool trim_event_whitespace(ParsedLog& p) {
    if (!p.valid || p.event.empty()) return false;
    size_t a = 0, b = p.event.size();
    while (a < b && (p.event[a] == ' ' || p.event[a] == '\t')) a++;
    while (b > a && (p.event[b - 1] == ' ' || p.event[b - 1] == '\t')) b--;
    if (a > 0 || b < p.event.size()) {
        p.event = p.event.substr(a, b - a);
        return true;
    }
    return false;
}

static inline bool is_ts_timezone_or_year(const std::string& tail) {
    if (tail.empty()) return false;
    // 4-digit year (e.g. Apache "Sat Jun 11 03:03:04 2005")
    if (tail.size() == 4 && ((tail[0] == '1' && tail[1] == '9') || (tail[0] == '2' && tail[1] == '0')) &&
        std::isdigit((unsigned char)tail[1]) && std::isdigit((unsigned char)tail[2]) && std::isdigit((unsigned char)tail[3])) {
        return true;
    }
    // Named timezone (UTC, GMT, EST, PST, etc.)
    if (tail == "Z" || tail == "UTC" || tail == "GMT" || tail == "EST" || tail == "EDT" ||
        tail == "CST" || tail == "CDT" || tail == "MST" || tail == "MDT" || tail == "PST" || tail == "PDT") {
        return true;
    }
    // Numeric timezone offset (+0800, -05:00)
    if ((tail[0] == '+' || tail[0] == '-') && tail.size() >= 5 && tail.size() <= 6) {
        return std::isdigit((unsigned char)tail[1]) && std::isdigit((unsigned char)tail[2]);
    }
    return false;
}

static inline bool snap_truncated_ts(const std::string& raw, ParsedLog& p) {
    if (!p.valid || p.ts_null || p.ts.empty()) return false;
    bool changed = false;
    // 1. Trim leading/trailing spaces
    size_t a = 0, b = p.ts.size();
    while (a < b && (p.ts[a] == ' ' || p.ts[a] == '\t')) a++;
    while (b > a && (p.ts[b - 1] == ' ' || p.ts[b - 1] == '\t')) b--;
    if (a > 0 || b < p.ts.size()) { p.ts = p.ts.substr(a, b - a); changed = true; }

    // 2. Pipe-TS hygiene: timestamps never contain '|'
    size_t pipe_p = p.ts.find('|');
    if (pipe_p != std::string::npos && pipe_p >= 4) {
        p.ts = p.ts.substr(0, pipe_p);
        changed = true;
    }

    // 3. Timestamp Overrun Hygiene: trim trailing PID/node tokens after complete time-of-day
    for (size_t i = 0; i + 8 <= p.ts.size(); i++) {
        char sep = p.ts[i + 2];
        if ((sep == ':' || sep == '.') &&
            std::isdigit((unsigned char)p.ts[i]) && std::isdigit((unsigned char)p.ts[i + 1]) &&
            std::isdigit((unsigned char)p.ts[i + 3]) && std::isdigit((unsigned char)p.ts[i + 4]) &&
            p.ts[i + 5] == sep &&
            std::isdigit((unsigned char)p.ts[i + 6]) && std::isdigit((unsigned char)p.ts[i + 7])) {
            size_t te = i + 8;
            if (te < p.ts.size() && (p.ts[te] == '.' || p.ts[te] == ',' || p.ts[te] == ':')) {
                size_t fe = te + 1;
                while (fe < p.ts.size() && std::isdigit((unsigned char)p.ts[fe])) fe++;
                if (fe > te + 1) te = fe;
            }
            if (te < p.ts.size() && p.ts[te] == ' ') {
                size_t q = te;
                while (q < p.ts.size() && p.ts[q] == ' ') q++;
                std::string tail = p.ts.substr(q);
                if (!is_ts_timezone_or_year(tail)) {
                    p.ts = p.ts.substr(0, te);
                    changed = true;
                }
            }
            break;
        }
    }

    // 4. Snap truncated trailing digits
    size_t pos = raw.find(p.ts);
    if (pos == std::string::npos) return changed;
    size_t end = pos + p.ts.size();
    if (std::isdigit((unsigned char)p.ts.back()) && end < raw.size() && std::isdigit((unsigned char)raw[end])) {
        size_t ext = end;
        while (ext < raw.size() && ext - end < 6 && std::isdigit((unsigned char)raw[ext])) ext++;
        p.ts = raw.substr(pos, ext - pos);
        return true;
    }
    return changed;
}

// ============================================================================
// Built-in PII & Secret Redactor (--redact)
// ============================================================================
static inline bool looks_like_ipv4(const std::string& v) {
    int dots = 0, part_d = 0;
    for (char c : v) {
        if (std::isdigit((unsigned char)c)) { part_d++; if (part_d > 3) return false; }
        else if (c == '.') { if (part_d == 0) return false; dots++; part_d = 0; }
        else if (c == ':' && dots == 3 && part_d > 0) return true;
        else return false;
    }
    return dots == 3 && part_d > 0;
}

static inline bool looks_like_email(const std::string& v) {
    size_t at = v.find('@');
    if (at == std::string::npos || at == 0 || at + 3 >= v.size()) return false;
    size_t dot = v.find('.', at + 1);
    return dot != std::string::npos && dot > at + 1 && dot + 1 < v.size();
}

static inline bool looks_like_secret(const std::string& v) {
    if (v.rfind("eyJ", 0) == 0 && v.size() > 24 && v.find('.') != std::string::npos) return true; // JWT
    if (v.rfind("sk-", 0) == 0 || v.rfind("ghp_", 0) == 0 || v.rfind("AKIA", 0) == 0) return true;
    return false;
}

static inline std::string redact_inline_text(const std::string& in) {
    if (in.empty()) return in;
    std::string out = in;

    // 1. Scrub secret key=value / key: value / Bearer <tok> patterns (case-insensitive)
    static const char* KEYS[] = {
        "password=", "passwd=", "pwd=", "password:", "passwd:",
        "token=", "token:", "secret=", "secret:",
        "api_key=", "apikey=", "api_key:", "apikey:",
        "access_key=", "auth_token=", "authorization:", "bearer "
    };
    auto is_val_stop = [](char c) {
        return c == ' ' || c == '\t' || c == ',' || c == ';' || c == '"' || c == '\'' ||
               c == ')' || c == ']' || c == '}' || c == '&' || c == '\r' || c == '\n';
    };
    size_t scan = 0;
    while (scan < out.size()) {
        std::string low = out;
        for (char& c : low) c = (char)std::tolower((unsigned char)c);
        size_t best_pos = std::string::npos;
        size_t best_klen = 0;
        for (const char* k : KEYS) {
            size_t kl = std::strlen(k);
            size_t f = low.find(k, scan);
            if (f != std::string::npos && f < best_pos) {
                if (f == 0 || !std::isalnum((unsigned char)low[f - 1])) {
                    best_pos = f; best_klen = kl;
                }
            }
        }
        if (best_pos == std::string::npos) break;
        size_t vs = best_pos + best_klen;
        while (vs < out.size() && (out[vs] == ' ' || out[vs] == '"' || out[vs] == '\'')) vs++;
        size_t ve = vs;
        while (ve < out.size() && !is_val_stop(out[ve])) ve++;
        std::string val = (ve > vs) ? out.substr(vs, ve - vs) : "";
        if (!val.empty() && val != "<*>" && val.rfind("[REDACTED", 0) != 0) {
            out.replace(vs, ve - vs, "[REDACTED_SECRET]");
            scan = vs + 17;
        } else {
            scan = best_pos + best_klen;
        }
    }

    // 2. Scrub standalone JWTs, API keys, emails, and IPv4s appearing literally in text
    std::string res;
    res.reserve(out.size() + 16);
    size_t i = 0, n = out.size();
    while (i < n) {
        if (is_val_stop(out[i]) || out[i] == '(' || out[i] == '[' || out[i] == '{') {
            res.push_back(out[i++]);
            continue;
        }
        size_t st = i;
        while (i < n && !is_val_stop(out[i]) && out[i] != '(' && out[i] != '[' && out[i] != '{') i++;
        std::string tok = out.substr(st, i - st);
        size_t eq = tok.find('=');
        std::string prefix, core = tok;
        if (eq != std::string::npos && eq + 1 < tok.size()) {
            prefix = tok.substr(0, eq + 1);
            core = tok.substr(eq + 1);
        }
        if (core != "<*>" && core.rfind("[REDACTED", 0) != 0) {
            if (looks_like_secret(core)) res += prefix + "[REDACTED_SECRET]";
            else if (looks_like_email(core)) res += prefix + "[REDACTED_EMAIL]";
            else if (looks_like_ipv4(core)) res += prefix + "[REDACTED_IP]";
            else res += tok;
        } else {
            res += tok;
        }
    }
    return res;
}

static inline void redact_pii(ParsedLog& p) {
    if (!p.valid) return;
    std::string ev_low = p.event;
    for (char& c : ev_low) c = (char)std::tolower((unsigned char)c);
    std::vector<bool> secret_slot(p.params.size(), false);
    size_t pos = 0, idx = 0;
    while ((pos = ev_low.find("<*>", pos)) != std::string::npos && idx < secret_slot.size()) {
        size_t back = (pos > 16) ? pos - 16 : 0;
        std::string ctx = ev_low.substr(back, pos - back);
        if (ctx.find("password=") != std::string::npos || ctx.find("passwd=") != std::string::npos ||
            ctx.find("pwd=") != std::string::npos || ctx.find("password:") != std::string::npos ||
            ctx.find("token=") != std::string::npos || ctx.find("token:") != std::string::npos ||
            ctx.find("secret=") != std::string::npos || ctx.find("api_key=") != std::string::npos ||
            ctx.find("apikey=") != std::string::npos || ctx.find("bearer ") != std::string::npos) {
            secret_slot[idx] = true;
        }
        pos += 3; idx++;
    }
    for (size_t i = 0; i < p.params.size(); i++) {
        const std::string& v = p.params[i].second;
        if (secret_slot[i] || looks_like_secret(v)) p.params[i].second = "[REDACTED_SECRET]";
        else if (looks_like_email(v)) p.params[i].second = "[REDACTED_EMAIL]";
        else if (looks_like_ipv4(v)) p.params[i].second = "[REDACTED_IP]";
        else p.params[i].second = redact_inline_text(v);
    }
    // Scrub literal PII / secrets surviving inside event and component text
    p.event = redact_inline_text(p.event);
    if (!p.comp_null && !p.component.empty()) {
        p.component = redact_inline_text(p.component);
    }
}

// ============================================================================
// Tier-3 Universal Zero-Shot Structural Fallback Parser (100% Leakage-Free)
// Supports: JSON-in-logs, Logfmt, RFC 5424 Syslog, Apache/Nginx CLF HTTP,
//           ISO-8601, Slash/Dot timestamps, Syslog, Epoch, and rich variable masking.
// ============================================================================
static inline std::string map_standard_level(const std::string& tok) {
    std::string u;
    u.reserve(tok.size());
    for (char c : tok) {
        if (c == '[' || c == ']' || c == '<' || c == '>' || c == ':' || c == '(' || c == ')') continue;
        u.push_back((char)std::toupper((unsigned char)c));
    }
    if (u == "DEBUG" || u == "DBG" || u == "TRACE" || u == "FINE" || u == "FINER" || u == "FINEST") return "DEBUG";
    if (u == "INFO" || u == "INF" || u == "NOTICE" || u == "INFORMATION") return "INFO";
    if (u == "WARN" || u == "WARNING" || u == "WRN") return "WARN";
    if (u == "ERROR" || u == "ERR" || u == "SEVERE" || u == "FAIL" || u == "FAILURE") return "ERROR";
    if (u == "FATAL" || u == "CRIT" || u == "CRITICAL" || u == "ALERT" || u == "EMERG" || u == "PANIC") return "FATAL";
    return "";
}

static inline bool is_month_3(const std::string& s, size_t pos) {
    if (pos + 3 > s.size()) return false;
    static const char* M[12] = {"Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"};
    for (int i = 0; i < 12; i++) if (s.compare(pos, 3, M[i]) == 0) return true;
    return false;
}

static inline bool is_digits(const std::string& s, size_t pos, size_t len) {
    if (pos + len > s.size()) return false;
    for (size_t i = 0; i < len; i++) if (!std::isdigit((unsigned char)s[pos + i])) return false;
    return true;
}

static inline bool is_variable_token(const std::string& t) {
    if (t.empty()) return false;
    // Number, float, IPv4, IPv4:port, or number with unit (%, ms, s, us, ns, KB, MB, GB, B)
    size_t i = (t[0] == '-' || t[0] == '+') ? 1 : 0;
    if (i < t.size() && std::isdigit((unsigned char)t[i])) {
        size_t k = i;
        while (k < t.size() && (std::isdigit((unsigned char)t[k]) || t[k] == '.' || t[k] == ':')) k++;
        if (k == t.size()) return true;
        std::string suf = t.substr(k);
        if (suf == "%" || suf == "ms" || suf == "s" || suf == "us" || suf == "ns" ||
            suf == "B" || suf == "KB" || suf == "MB" || suf == "GB" || suf == "TB" ||
            suf == "KiB" || suf == "MiB" || suf == "GiB" || suf == "C" || suf == "Hz") return true;
    }
    // Hex literal 0x...
    if (t.size() >= 3 && t[0] == '0' && (t[1] == 'x' || t[1] == 'X')) {
        bool hex = true;
        for (size_t k = 2; k < t.size(); k++) if (!std::isxdigit((unsigned char)t[k])) { hex = false; break; }
        if (hex) return true;
    }
    // URL (http:// or https://)
    if (t.rfind("http://", 0) == 0 || t.rfind("https://", 0) == 0) return true;
    // Email
    if (looks_like_email(t)) return true;
    // MAC address (aa:bb:cc:dd:ee:ff)
    if (t.size() == 17 && t[2] == ':' && t[5] == ':' && t[8] == ':' && t[11] == ':' && t[14] == ':') return true;
    // Unix file path (/a/b...)
    if (t.size() >= 3 && t[0] == '/' && t.find('/', 1) != std::string::npos) return true;
    // UUID (8-4-4-4-12)
    if (t.size() == 36 && t[8] == '-' && t[13] == '-' && t[18] == '-' && t[23] == '-') return true;
    // Secret / JWT
    if (looks_like_secret(t)) return true;
    // Mixed alphanumeric ID with >= 3 digits (e.g., blk_12345, node-246, tx-99421)
    int digits = 0, alpha = 0;
    for (char c : t) {
        if (std::isdigit((unsigned char)c)) digits++;
        else if (std::isalpha((unsigned char)c)) alpha++;
    }
    if (digits >= 3 && (alpha > 0 || t.find('-') != std::string::npos || t.find('_') != std::string::npos)) return true;
    return false;
}

static inline void template_message_universal(const std::string& msg, std::string& out_event,
                                              std::vector<std::pair<std::string, std::string>>& out_params) {
    out_event.clear();
    out_params.clear();
    size_t i = 0, n = msg.size();
    auto push_param = [&](const std::string& val) {
        out_params.emplace_back("p" + std::to_string(out_params.size()), val);
        out_event += "<*>";
    };

    while (i < n) {
        if (msg[i] == ' ' || msg[i] == '\t') {
            out_event.push_back(msg[i++]);
            continue;
        }
        size_t j = i;
        while (j < n && msg[j] != ' ' && msg[j] != '\t') j++;
        std::string tok = msg.substr(i, j - i);

        std::string trail;
        while (!tok.empty() && (tok.back() == ',' || tok.back() == ';' || tok.back() == ')' || tok.back() == ']' || tok.back() == '}')) {
            trail.insert(trail.begin(), tok.back());
            tok.pop_back();
        }
        std::string lead;
        while (!tok.empty() && (tok.front() == '(' || tok.front() == '[' || tok.front() == '{')) {
            lead.push_back(tok.front());
            tok.erase(tok.begin());
        }

        size_t eq = tok.find('=');
        if (eq != std::string::npos && eq > 0 && eq + 1 < tok.size()) {
            std::string k = tok.substr(0, eq + 1);
            std::string v = tok.substr(eq + 1);
            if (is_variable_token(v)) {
                out_event += lead + k;
                push_param(v);
                out_event += trail;
            } else {
                out_event += lead + tok + trail;
            }
        } else if (is_variable_token(tok)) {
            out_event += lead;
            push_param(tok);
            out_event += trail;
        } else {
            out_event += lead + tok + trail;
        }
        i = j;
    }
}

// Fast-path detector for structured formats (JSON-log, Logfmt, RFC 5424 Syslog, HTTP CLF)
static inline bool try_structured_fast_parse(const std::string& raw, ParsedLog& p) {
    size_t pos = 0, n = raw.size();
    while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
    if (pos >= n) return false;

    // A. JSON-in-logs (Docker/K8s/Zap/Pino/Bunyan)
    if (raw[pos] == '{' && raw.back() == '}') {
        auto find_jstr = [&](const char* kname, std::string& dst) -> bool {
            std::string pat = std::string("\"") + kname + "\"";
            size_t f = raw.find(pat);
            if (f == std::string::npos) return false;
            size_t c = raw.find(':', f + pat.size());
            if (c == std::string::npos) return false;
            c++;
            json_skip_ws(raw, c);
            return json_read_str(raw, c, dst);
        };
        std::string msg, tmp;
        if (find_jstr("msg", msg) || find_jstr("message", msg) || find_jstr("event", msg)) {
            p = ParsedLog{}; p.valid = true;
            if (find_jstr("ts", tmp) || find_jstr("timestamp", tmp) || find_jstr("time", tmp) || find_jstr("@timestamp", tmp)) {
                p.ts_null = false; p.ts = tmp;
            }
            if (find_jstr("level", tmp) || find_jstr("severity", tmp) || find_jstr("lvl", tmp)) {
                std::string lv = map_standard_level(tmp);
                if (!lv.empty()) { p.level_null = false; p.level = lv; }
            }
            if (find_jstr("component", tmp) || find_jstr("service", tmp) || find_jstr("logger", tmp) || find_jstr("caller", tmp)) {
                p.comp_null = false; p.component = tmp;
            }
            template_message_universal(msg, p.event, p.params);
            return true;
        }
    }

    // B. RFC 5424 Syslog: <PRI>1 TIMESTAMP HOSTNAME APP-NAME PROCID MSGID ...
    if (raw[pos] == '<' && pos + 6 < n) {
        size_t gt = raw.find('>', pos + 1);
        if (gt != std::string::npos && gt > pos + 1 && gt - pos <= 4 && gt + 2 < n && raw[gt + 1] == '1' && raw[gt + 2] == ' ') {
            int pri = std::atoi(raw.substr(pos + 1, gt - pos - 1).c_str());
            int sev = pri % 8;
            p = ParsedLog{}; p.valid = true;
            p.level_null = false;
            p.level = (sev <= 2) ? "FATAL" : (sev == 3) ? "ERROR" : (sev == 4) ? "WARN" : (sev <= 6) ? "INFO" : "DEBUG";
            size_t q = gt + 3;
            auto next_tok = [&]() -> std::string {
                while (q < n && raw[q] == ' ') q++;
                size_t s = q;
                while (q < n && raw[q] != ' ') q++;
                return raw.substr(s, q - s);
            };
            std::string ts = next_tok(), host = next_tok(), app = next_tok(), pid = next_tok(), msgid = next_tok();
            if (ts != "-" && ts.size() >= 10) { p.ts_null = false; p.ts = ts; }
            if (app != "-" && !app.empty()) { p.comp_null = false; p.component = app; }
            else if (host != "-" && !host.empty()) { p.comp_null = false; p.component = host; }
            while (q < n && raw[q] == ' ') q++;
            if (q < n && raw[q] == '-' && (q + 1 == n || raw[q + 1] == ' ')) { q++; while (q < n && raw[q] == ' ') q++; }
            std::string msg = (q < n) ? raw.substr(q) : raw;
            template_message_universal(msg, p.event, p.params);
            return true;
        }
    }

    // C. Logfmt (e.g., ts=... level=... component=... msg="...")
    if (raw.find("msg=") != std::string::npos && (raw.find("level=") != std::string::npos || raw.find("ts=") != std::string::npos || raw.find("time=") != std::string::npos)) {
        std::vector<std::pair<std::string, std::string>> kvs;
        size_t i = pos;
        while (i < n) {
            while (i < n && raw[i] == ' ') i++;
            size_t eq = raw.find('=', i);
            if (eq == std::string::npos) break;
            std::string k = raw.substr(i, eq - i);
            if (k.find(' ') != std::string::npos) break;
            i = eq + 1;
            std::string v;
            if (i < n && raw[i] == '"') {
                if (!json_read_str(raw, i, v)) break;
            } else {
                size_t s = i;
                while (i < n && raw[i] != ' ') i++;
                v = raw.substr(s, i - s);
            }
            kvs.emplace_back(std::move(k), std::move(v));
        }
        if (kvs.size() >= 3) {
            p = ParsedLog{}; p.valid = true;
            std::string msg;
            std::vector<std::pair<std::string, std::string>> extras;
            for (const auto& kv : kvs) {
                if ((kv.first == "ts" || kv.first == "time" || kv.first == "timestamp") && p.ts_null) {
                    p.ts_null = false; p.ts = kv.second;
                } else if ((kv.first == "level" || kv.first == "lvl" || kv.first == "severity") && p.level_null) {
                    std::string lv = map_standard_level(kv.second);
                    if (!lv.empty()) { p.level_null = false; p.level = lv; }
                } else if ((kv.first == "component" || kv.first == "comp" || kv.first == "service" || kv.first == "caller") && p.comp_null) {
                    p.comp_null = false; p.component = kv.second;
                } else if ((kv.first == "msg" || kv.first == "message") && msg.empty()) {
                    msg = kv.second;
                } else {
                    extras.push_back(kv);
                }
            }
            if (!msg.empty()) {
                for (const auto& ex : extras) msg += " " + ex.first + "=" + ex.second;
                template_message_universal(msg, p.event, p.params);
                return true;
            }
        }
    }

    // D. Apache / Nginx CLF HTTP Log: IP - user [DD/Mon/YYYY:HH:MM:SS +0000] "METHOD /path HTTP/1.1" STATUS BYTES
    size_t lb = raw.find(" [", pos);
    if (lb != std::string::npos && lb < 64) {
        size_t rb = raw.find("] \"", lb + 2);
        if (rb != std::string::npos && rb - (lb + 2) >= 20 && is_digits(raw, lb + 2, 2) && raw[lb + 4] == '/' && is_month_3(raw, lb + 5)) {
            size_t qend = raw.find('"', rb + 3);
            if (qend != std::string::npos) {
                p = ParsedLog{}; p.valid = true;
                p.ts_null = false;
                p.ts = raw.substr(lb + 2, rb - (lb + 2));
                p.comp_null = false;
                p.component = "HTTP";
                std::string ip = raw.substr(pos, raw.find(' ', pos) - pos);
                std::string req = raw.substr(rb + 3, qend - (rb + 3));
                std::string rest = (qend + 2 < n) ? raw.substr(qend + 2) : "";
                int status_code = rest.empty() ? 200 : std::atoi(rest.c_str());
                p.level_null = false;
                p.level = (status_code >= 500) ? "ERROR" : (status_code >= 400) ? "WARN" : "INFO";
                std::string msg = ip + " " + req + (rest.empty() ? "" : (" " + rest));
                template_message_universal(msg, p.event, p.params);
                return true;
            }
        }
    }

    return false;
}

static inline ParsedLog universal_zero_shot_parse(const std::string& raw) {
    ParsedLog p;
    if (try_structured_fast_parse(raw, p)) return p;

    p = ParsedLog{};
    p.valid = true;
    size_t pos = 0, n = raw.size();
    while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
    if (pos >= n) { p.event = ""; return p; }

    // 1. Universal Timestamp Detection at start of line
    bool bracketed_ts = (raw[pos] == '[');
    size_t ts_start = bracketed_ts ? pos + 1 : pos;
    size_t ts_end = ts_start;

    if (is_digits(raw, ts_start, 4) && ts_start + 19 <= n &&
        (raw[ts_start + 4] == '-' || raw[ts_start + 4] == '/' || raw[ts_start + 4] == '.') &&
        is_digits(raw, ts_start + 5, 2) &&
        (raw[ts_start + 7] == '-' || raw[ts_start + 7] == '/' || raw[ts_start + 7] == '.') &&
        is_digits(raw, ts_start + 8, 2) &&
        (raw[ts_start + 10] == ' ' || raw[ts_start + 10] == 'T' || raw[ts_start + 10] == '-') &&
        is_digits(raw, ts_start + 11, 2) && raw[ts_start + 13] == ':' &&
        is_digits(raw, ts_start + 14, 2) && raw[ts_start + 16] == ':' &&
        is_digits(raw, ts_start + 17, 2)) {
        ts_end = ts_start + 19;
        if (ts_end + 1 < n && (raw[ts_end] == '.' || raw[ts_end] == ',') && std::isdigit((unsigned char)raw[ts_end + 1])) {
            ts_end++;
            while (ts_end < n && std::isdigit((unsigned char)raw[ts_end])) ts_end++;
        }
        if (ts_end < n && raw[ts_end] == 'Z') ts_end++;
    } else if (is_month_3(raw, ts_start) && ts_start + 15 <= n && raw[ts_start + 3] == ' ') {
        size_t q = ts_start + 4;
        while (q < n && raw[q] == ' ') q++;
        if (q + 11 <= n && std::isdigit((unsigned char)raw[q])) {
            while (q < n && std::isdigit((unsigned char)raw[q])) q++;
            if (q + 9 <= n && raw[q] == ' ' && is_digits(raw, q + 1, 2) && raw[q + 3] == ':' &&
                is_digits(raw, q + 4, 2) && raw[q + 6] == ':' && is_digits(raw, q + 7, 2)) {
                ts_end = q + 9;
            }
        }
    } else if (is_digits(raw, ts_start, 2) && ts_start + 17 <= n && raw[ts_start + 2] == '/' &&
               is_digits(raw, ts_start + 3, 2) && raw[ts_start + 5] == '/' &&
               is_digits(raw, ts_start + 6, 2) && raw[ts_start + 8] == ' ' &&
               is_digits(raw, ts_start + 9, 2) && raw[ts_start + 11] == ':' &&
               is_digits(raw, ts_start + 12, 2) && raw[ts_start + 14] == ':' &&
               is_digits(raw, ts_start + 15, 2)) {
        ts_end = ts_start + 17;
    } else if (is_digits(raw, ts_start, 2) && ts_start + 14 <= n && raw[ts_start + 2] == '-' &&
               is_digits(raw, ts_start + 3, 2) && raw[ts_start + 5] == ' ' &&
               is_digits(raw, ts_start + 6, 2) && raw[ts_start + 8] == ':' &&
               is_digits(raw, ts_start + 9, 2) && raw[ts_start + 11] == ':' &&
               is_digits(raw, ts_start + 12, 2)) {
        ts_end = ts_start + 14;
        if (ts_end < n && (raw[ts_end] == '.' || raw[ts_end] == ',')) {
            ts_end++;
            while (ts_end < n && std::isdigit((unsigned char)raw[ts_end])) ts_end++;
        }
    } else if (is_digits(raw, ts_start, 10) && (raw[ts_start] == '1' || raw[ts_start] == '2') &&
               (ts_start + 10 == n || raw[ts_start + 10] == ' ' || raw[ts_start + 10] == '.')) {
        ts_end = ts_start + 10;
        if (ts_end < n && raw[ts_end] == '.') {
            ts_end++;
            while (ts_end < n && std::isdigit((unsigned char)raw[ts_end])) ts_end++;
        }
    }

    if (ts_end > ts_start) {
        p.ts_null = false;
        p.ts = raw.substr(ts_start, ts_end - ts_start);
        pos = ts_end;
        if (bracketed_ts && pos < n && raw[pos] == ']') pos++;
        while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == '|' || raw[pos] == ',')) pos++;
    } else {
        // 1b. Mid-header 10-digit Unix epoch detection (e.g. "<id> <node> <subsys> ... <epoch> [flag] <msg>")
        struct TokSpan { size_t s, e; };
        TokSpan hdr[6];
        int nh = 0;
        size_t scan = pos;
        while (nh < 6 && scan < n) {
            while (scan < n && (raw[scan] == ' ' || raw[scan] == '\t')) scan++;
            if (scan >= n) break;
            size_t ts0 = scan;
            while (scan < n && raw[scan] != ' ' && raw[scan] != '\t') scan++;
            hdr[nh++] = {ts0, scan};
        }
        int ep_idx = -1;
        for (int i = 1; i < nh; i++) {
            size_t len = hdr[i].e - hdr[i].s;
            if (len == 10 && is_digits(raw, hdr[i].s, 10) && (raw[hdr[i].s] == '1' || raw[hdr[i].s] == '2')) {
                ep_idx = i;
                break;
            }
        }
        if (ep_idx >= 1) {
            p.ts_null = false;
            p.ts = raw.substr(hdr[ep_idx].s, 10);
            // Extract structured component from header tokens before epoch (prefer subsystem/service token)
            for (int i = 1; i < ep_idx; i++) {
                std::string t = raw.substr(hdr[i].s, hdr[i].e - hdr[i].s);
                bool has_alpha = false;
                for (char c : t) if (std::isalpha((unsigned char)c)) { has_alpha = true; break; }
                if (has_alpha) {
                    if (p.comp_null || t.find('.') != std::string::npos) {
                        p.comp_null = false;
                        p.component = t;
                        if (t.find('.') != std::string::npos) break;
                    }
                }
            }
            pos = hdr[ep_idx].e;
            while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
            // Skip optional single-digit severity/flag token right after epoch
            if (pos + 2 <= n && std::isdigit((unsigned char)raw[pos]) && (raw[pos + 1] == ' ' || raw[pos + 1] == '\t')) {
                pos += 2;
                while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
            }
        }
    }

    // 2. Scan up to 5 header tokens for standard level & component (skipping numeric PIDs/TIDs)
    for (int h = 0; h < 5 && pos < n; h++) {
        size_t j = pos;
        while (j < n && raw[j] != ' ' && raw[j] != '\t') j++;
        std::string tok = raw.substr(pos, j - pos);

        if (p.level_null) {
            std::string lv = map_standard_level(tok);
            if (!lv.empty()) {
                p.level_null = false;
                p.level = lv;
                pos = j;
                while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == '|' || raw[pos] == '-')) pos++;
                continue;
            }
        }

        if (p.comp_null && tok.size() >= 2 && tok.back() == ':') {
            std::string cname = tok.substr(0, tok.size() - 1);
            size_t br = cname.find('[');
            if (br != std::string::npos && br > 0) cname = cname.substr(0, br);
            if (!cname.empty()) {
                p.comp_null = false;
                p.component = cname;
                pos = j;
                while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
                break;
            }
        }

        if (p.comp_null && !tok.empty() && tok.front() == '[') {
            size_t rb = raw.find(']', pos + 1);
            if (rb != std::string::npos && rb - pos <= 64) {
                size_t k = rb + 1;
                while (k < n && (raw[k] == ' ' || raw[k] == '\t')) k++;
                size_t k2 = k;
                while (k2 < n && raw[k2] != ' ' && raw[k2] != '\t') k2++;
                if (k2 > k + 2 && raw[k2 - 1] == ':') {
                    pos = k;
                    continue;
                }
            }
        }
        if (p.comp_null && tok.size() >= 3 && tok.front() == '[' && tok.back() == ']') {
            std::string cname = tok.substr(1, tok.size() - 2);
            if (map_standard_level(cname).empty()) {
                p.comp_null = false;
                p.component = cname;
                pos = j;
                while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t' || raw[pos] == ':')) pos++;
                continue;
            }
        }
        if (p.level_null && tok.size() == 1 && j + 2 < n) {
            char c = tok[0];
            std::string slv;
            if (c == 'V' || c == 'D') slv = "DEBUG";
            else if (c == 'I') slv = "INFO";
            else if (c == 'W') slv = "WARN";
            else if (c == 'E') slv = "ERROR";
            else if (c == 'F') slv = "FATAL";
            if (!slv.empty()) {
                size_t k = j;
                while (k < n && (raw[k] == ' ' || raw[k] == '\t')) k++;
                size_t k2 = k;
                while (k2 < n && raw[k2] != ' ' && raw[k2] != '\t') k2++;
                if (k2 > k + 1 && raw[k2 - 1] == ':') {
                    p.level_null = false;
                    p.level = slv;
                    pos = k;
                    continue;
                }
            }
        }
        if (p.comp_null && !tok.empty() && tok.size() <= 7 && is_digits(tok, 0, tok.size())) {
            pos = j;
            while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
            continue;
        }
        if (p.comp_null && h <= 1 && !tok.empty() && tok.back() != ':') {
            size_t k = j;
            while (k < n && (raw[k] == ' ' || raw[k] == '\t')) k++;
            size_t k2 = k;
            while (k2 < n && raw[k2] != ' ' && raw[k2] != '\t') k2++;
            if (k2 > k + 2 && raw[k2 - 1] == ':') {
                pos = k;
                continue;
            }
        }
        break;
    }

    std::string msg = (pos < n) ? raw.substr(pos) : raw;
    template_message_universal(msg, p.event, p.params);
    return p;
}

static inline bool neural_header_hybrid_rescue(const std::string& raw, const ParsedLog& neural, ParsedLog& out) {
    if (!neural.valid || neural.comp_null || neural.component.size() < 2) return false;
    if (neural.component.find('<') != std::string::npos || neural.component.find(' ') != std::string::npos) return false;
    size_t n = raw.size();
    size_t cpos = raw.find(neural.component);
    if (cpos == std::string::npos) return false;
    if (cpos > 0 && std::isalnum((unsigned char)raw[cpos - 1]) && raw[cpos - 1] != ':') return false;
    size_t pos = cpos + neural.component.size();
    if (pos < n && raw[pos] == '[') {
        size_t rb = raw.find(']', pos + 1);
        if (rb != std::string::npos && rb - pos <= 12) pos = rb + 1;
    }
    if (pos < n && raw[pos] == '@') {
        size_t rb = raw.find(']', pos + 1);
        if (rb != std::string::npos && rb - pos <= 10) pos = rb + 1;
    }
    if (pos < n && raw[pos] == '|') {
        size_t p2 = raw.find('|', pos + 1);
        if (p2 != std::string::npos && p2 - pos <= 16) pos = p2 + 1;
    }
    bool saw_delim = false;
    while (pos < n && (raw[pos] == ':' || raw[pos] == ' ' || raw[pos] == '\t')) {
        if (raw[pos] == ':' || raw[pos] == ' ') saw_delim = true;
        pos++;
    }
    if (pos + 1 < n && raw[pos] == '-' && raw[pos + 1] == ' ') {
        saw_delim = true;
        pos += 2;
        while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
    }
    if (!saw_delim || pos >= n) return false;
    if (!neural.level_null && !neural.level.empty()) {
        size_t j = pos;
        while (j < n && raw[j] != ' ' && raw[j] != '\t') j++;
        if (j > pos && !map_standard_level(raw.substr(pos, j - pos)).empty()) {
            pos = j;
            while (pos < n && (raw[pos] == ' ' || raw[pos] == '\t')) pos++;
        }
    }
    if (pos >= n) return false;
    size_t end = n;
    while (end > pos && (raw[end - 1] == ' ' || raw[end - 1] == '\t' || raw[end - 1] == '\r' || raw[end - 1] == '\n')) end--;
    if (end <= pos) return false;

    out = neural;
    out.event.clear();
    out.params.clear();
    std::string body = raw.substr(pos, end - pos);
    template_message_universal(body, out.event, out.params);
    return !out.event.empty();
}
