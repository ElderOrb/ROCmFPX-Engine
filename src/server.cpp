#include "rocmfpx/server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rocmfpx {

namespace {

std::atomic<bool> g_stop_server{ false };

void handle_sig(int) {
    g_stop_server.store(true, std::memory_order_relaxed);
}

int64_t unix_now_s() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

// ============================================================================================================
// 1. Minimal Zero-Dependency RFC-8259 JSON Value, Parser & Serializer
// ============================================================================================================
struct Json {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<Json> arr;
    std::vector<std::string> keys;
    std::vector<Json> vals;

    static Json make_null();
    static Json make_bool(bool v);
    static Json make_num(double v);
    static Json make_str(std::string s);
    static Json make_arr();
    static Json make_obj();

    bool is_null() const { return type == J_NULL; }
    bool is_bool() const { return type == J_BOOL; }
    bool is_num()  const { return type == J_NUM; }
    bool is_str()  const { return type == J_STR; }
    bool is_arr()  const { return type == J_ARR; }
    bool is_obj()  const { return type == J_OBJ; }

    const Json * get(const std::string & k) const;
    void set(const std::string & k, Json v);
    std::string str_or(const std::string & k, const std::string & def = "") const;
    bool bool_or(const std::string & k, bool def = false) const;
    double num_or(const std::string & k, double def = 0.0) const;
    int64_t int_or(const std::string & k, int64_t def = 0) const;
};

inline Json Json::make_null() { return Json{}; }
inline Json Json::make_bool(bool v) { Json j; j.type = J_BOOL; j.bval = v; return j; }
inline Json Json::make_num(double v) { Json j; j.type = J_NUM; j.nval = v; return j; }
inline Json Json::make_str(std::string s) { Json j; j.type = J_STR; j.sval = std::move(s); return j; }
inline Json Json::make_arr() { Json j; j.type = J_ARR; return j; }
inline Json Json::make_obj() { Json j; j.type = J_OBJ; return j; }

inline const Json * Json::get(const std::string & k) const {
    if (type != J_OBJ) return nullptr;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) return &vals[i];
    }
    return nullptr;
}

inline void Json::set(const std::string & k, Json v) {
    if (type != J_OBJ) { type = J_OBJ; keys.clear(); vals.clear(); }
    for (size_t i = 0; i < keys.size(); ++i) {
        if (keys[i] == k) { vals[i] = std::move(v); return; }
    }
    keys.push_back(k);
    vals.push_back(std::move(v));
}

inline std::string Json::str_or(const std::string & k, const std::string & def) const {
    const Json * p = get(k);
    return (p && p->is_str()) ? p->sval : def;
}

inline bool Json::bool_or(const std::string & k, bool def) const {
    const Json * p = get(k);
    return (p && p->is_bool()) ? p->bval : def;
}

inline double Json::num_or(const std::string & k, double def) const {
    const Json * p = get(k);
    return (p && p->is_num()) ? p->nval : def;
}

inline int64_t Json::int_or(const std::string & k, int64_t def) const {
    const Json * p = get(k);
    return (p && p->is_num()) ? (int64_t) std::llround(p->nval) : def;
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back((char) cp);
    } else if (cp <= 0x7FFu) {
        out.push_back((char) (0xC0u | (cp >> 6)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back((char) (0xE0u | (cp >> 12)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back((char) (0xF0u | (cp >> 18)));
        out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    explicit JsonParser(std::string s) : s_(std::move(s)) {}

    bool parse(Json & out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return pos_ == s_.size();
    }

private:
    std::string s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool parse_value(Json & out) {
        skip_ws();
        if (pos_ >= s_.size()) return false;
        char c = s_[pos_];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') { out.type = Json::J_STR; return parse_str(out.sval); }
        if (c == 't' && s_.compare(pos_, 4, "true") == 0)  { pos_ += 4; out = Json::make_bool(true);  return true; }
        if (c == 'f' && s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out = Json::make_bool(false); return true; }
        if (c == 'n' && s_.compare(pos_, 4, "null") == 0)  { pos_ += 4; out = Json::make_null();      return true; }
        if (c == '-' || std::isdigit((unsigned char) c)) return parse_num(out);
        return false;
    }

    bool parse_hex4(uint32_t & val) {
        if (pos_ + 4 > s_.size()) return false;
        val = 0;
        for (int i = 0; i < 4; ++i) {
            char ch = s_[pos_++];
            val <<= 4;
            if (ch >= '0' && ch <= '9')      val |= (uint32_t) (ch - '0');
            else if (ch >= 'a' && ch <= 'f') val |= (uint32_t) (10 + ch - 'a');
            else if (ch >= 'A' && ch <= 'F') val |= (uint32_t) (10 + ch - 'A');
            else return false;
        }
        return true;
    }

    bool parse_str(std::string & out) {
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) return false;
                        if (u1 >= 0xD800u && u1 <= 0xDBFFu && pos_ + 2 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t u2 = 0;
                            if (!parse_hex4(u2)) return false;
                            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                                append_utf8(out, cp);
                            }
                        } else {
                            append_utf8(out, u1);
                        }
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(Json & out) {
        const char * start = s_.c_str() + pos_;
        char * end = nullptr;
        double v = std::strtod(start, &end);
        if (end == start) return false;
        pos_ = (size_t) (end - s_.c_str());
        out = Json::make_num(v);
        return true;
    }

    bool parse_arr(Json & out) {
        ++pos_; // '['
        out = Json::make_arr();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        for (;;) {
            Json elem;
            if (!parse_value(elem)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == ']') { ++pos_; return true; }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }

    bool parse_obj(Json & out) {
        ++pos_; // '{'
        out = Json::make_obj();
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return false;
            ++pos_;
            Json val;
            if (!parse_value(val)) return false;
            out.keys.push_back(std::move(key));
            out.vals.push_back(std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) return false;
            if (s_[pos_] == '}') { ++pos_; return true; }
            if (s_[pos_] != ',') return false;
            ++pos_;
        }
    }
};

std::string json_escape_inner(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    return out;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 18);
    out.push_back('"');
    out += json_escape_inner(s);
    out.push_back('"');
    return out;
}

std::string json_dump(const Json & j) {
    switch (j.type) {
        case Json::J_NULL: return "null";
        case Json::J_BOOL: return j.bval ? "true" : "false";
        case Json::J_NUM: {
            if (!std::isfinite(j.nval)) return "null";
            double iv = std::trunc(j.nval);
            if (j.nval == iv && std::abs(j.nval) < 9e15) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%lld", (long long) iv);
                return buf;
            }
            char buf[48];
            std::snprintf(buf, sizeof(buf), "%.10g", j.nval);
            return buf;
        }
        case Json::J_STR: return json_escape(j.sval);
        case Json::J_ARR: {
            std::string out = "[";
            for (size_t i = 0; i < j.arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_dump(j.arr[i]);
            }
            out.push_back(']');
            return out;
        }
        case Json::J_OBJ: {
            std::string out = "{";
            for (size_t i = 0; i < j.keys.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json_escape(j.keys[i]);
                out.push_back(':');
                out += json_dump(j.vals[i]);
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char) s[a])) ++a;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

// Parse strict JSON first; if that fails for a typed non-string parameter (e.g., MiniCPM5 Python-style
// single-quoted list/dict literals like "[{'id': '1', 'done': True}]"), normalize to strict JSON and re-parse.
bool parse_json_or_py_literal(const std::string & raw, Json & out) {
    const std::string s = trim_ws(raw);
    if (s.empty()) return false;
    {
        JsonParser jp(s);
        if (jp.parse(out)) return true;
    }
    auto is_ident = [](char c) -> bool {
        return std::isalnum((unsigned char) c) || c == '_';
    };
    std::string norm;
    norm.reserve(s.size() + 32);
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '"') {
            norm.push_back('"');
            ++i;
            while (i < s.size()) {
                const char sc = s[i++];
                norm.push_back(sc);
                if (sc == '\\' && i < s.size()) {
                    norm.push_back(s[i++]);
                } else if (sc == '"') {
                    break;
                }
            }
        } else if (c == '\'') {
            norm.push_back('"');
            ++i;
            while (i < s.size()) {
                const char sc = s[i++];
                if (sc == '\\' && i < s.size()) {
                    const char esc = s[i++];
                    if (esc == '\'') {
                        norm.push_back('\'');
                    } else if (esc == '"') {
                        norm += "\\\"";
                    } else {
                        norm.push_back('\\');
                        norm.push_back(esc);
                    }
                } else if (sc == '\'') {
                    break;
                } else if (sc == '"') {
                    norm += "\\\"";
                } else if (sc == '\n') {
                    norm += "\\n";
                } else if (sc == '\r') {
                    norm += "\\r";
                } else if (sc == '\t') {
                    norm += "\\t";
                } else {
                    norm.push_back(sc);
                }
            }
            norm.push_back('"');
        } else if (std::isalpha((unsigned char) c) && (i == 0 || !is_ident(s[i - 1]))) {
            if (s.compare(i, 4, "True") == 0 && (i + 4 == s.size() || !is_ident(s[i + 4]))) {
                norm += "true"; i += 4;
            } else if (s.compare(i, 5, "False") == 0 && (i + 5 == s.size() || !is_ident(s[i + 5]))) {
                norm += "false"; i += 5;
            } else if (s.compare(i, 4, "None") == 0 && (i + 4 == s.size() || !is_ident(s[i + 4]))) {
                norm += "null"; i += 4;
            } else {
                norm.push_back(c);
                ++i;
            }
        } else {
            norm.push_back(c);
            ++i;
        }
    }
    JsonParser jp2(std::move(norm));
    return jp2.parse(out);
}

// ============================================================================================================
// 2. Official Qwen4 Chat & Tool-Calling Formatter (exact match to GGUF tokenizer.chat_template!)
// ============================================================================================================
using ParamTypeMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

std::string render_content_field(const Json * content) {
    if (!content || content->is_null()) return "";
    if (content->is_str()) return content->sval;
    if (content->is_arr()) {
        std::string out;
        for (const auto & item : content->arr) {
            if (item.is_str()) {
                out += item.sval;
            } else if (item.is_obj()) {
                const std::string tp = item.str_or("type", "");
                if (tp == "text" || tp.empty()) {
                    out += item.str_or("text", "");
                }
            }
        }
        return out;
    }
    return json_dump(*content);
}

std::string render_tools_block(const Json * tools, ParamTypeMap & param_types, bool is_minicpm5 = false) {
    if (!tools || !tools->is_arr() || tools->arr.empty()) return "";
    std::string out = is_minicpm5
        ? "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        : "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto & tool : tools->arr) {
        if (!tool.is_obj()) continue;
        const Json * fn = tool.get("function");
        Json wrapped;
        if (tool.str_or("type") == "function" && fn && fn->is_obj()) {
            wrapped = tool;
        } else if (fn && fn->is_obj()) {
            wrapped = Json::make_obj();
            wrapped.set("type", Json::make_str("function"));
            wrapped.set("function", *fn);
        } else {
            wrapped = Json::make_obj();
            wrapped.set("type", Json::make_str("function"));
            wrapped.set("function", tool);
            fn = &tool;
        }
        out += json_dump(wrapped);
        out.push_back('\n');

        // Record parameter schema types for schema-exact XML -> JSON argument conversion!
        if (fn && fn->is_obj()) {
            const std::string fname = fn->str_or("name");
            const Json * params = fn->get("parameters");
            const Json * props  = (params && params->is_obj()) ? params->get("properties") : nullptr;
            if (!fname.empty() && props && props->is_obj()) {
                auto resolve_schema_type = [](const Json & spec) -> std::string {
                    if (!spec.is_obj()) return "string";
                    if (const Json * tp = spec.get("type")) {
                        if (tp->is_str() && !tp->sval.empty()) return tp->sval;
                        if (tp->is_arr()) {
                            for (const auto & e : tp->arr) {
                                if (e.is_str() && e.sval != "null" && !e.sval.empty()) return e.sval;
                            }
                        }
                    }
                    for (const char * k : { "anyOf", "oneOf" }) {
                        if (const Json * u = spec.get(k); u && u->is_arr()) {
                            for (const auto & opt : u->arr) {
                                if (opt.is_obj()) {
                                    const std::string t = opt.str_or("type", "");
                                    if (!t.empty() && t != "null") return t;
                                }
                            }
                        }
                    }
                    if (spec.get("items"))      return "array";
                    if (spec.get("properties")) return "object";
                    return "string";
                };
                for (size_t i = 0; i < props->keys.size(); ++i) {
                    if (props->vals[i].is_obj()) {
                        param_types[fname][props->keys[i]] = resolve_schema_type(props->vals[i]);
                    }
                }
            }
        }
    }
    if (is_minicpm5) {
        out += "</tools>\n\nTool usage guidelines:\n"
               "- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n"
               "- When calling a function, return an XML object within <function ... </function> using:\n"
               "<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n"
               "- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";
    } else {
        out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
               "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
               "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    return out;
}

struct PromptBuildResult {
    std::vector<int32_t> tokens;
    int                  prefix_ckpt_len = 0;
    bool                 thinking_active = false;
    ParamTypeMap         param_types;
};

PromptBuildResult build_chat_prompt(const SimpleTokenizer & tok,
                                    const ModelConfig & cfg,
                                    const Json & req) {
    PromptBuildResult res;
    const int32_t id_im_start  = tok.find_token_id("<|im_start|>");
    const int32_t id_im_end    = tok.find_token_id("<|im_end|>");
    const int32_t id_think_s   = tok.find_token_id("<think>");
    const int32_t id_think_e   = tok.find_token_id("</think>");
    const int32_t id_tc_s      = tok.find_token_id("<tool_call>");
    const int32_t id_tc_e      = tok.find_token_id("</tool_call>");

    auto push_text = [&](const std::string & s, bool allow_special = false) {
        if (s.empty()) return;
        auto ids = tok.encode(s, false, allow_special);
        res.tokens.insert(res.tokens.end(), ids.begin(), ids.end());
    };
    auto push_ctrl = [&](int32_t id, const char * fallback) {
        if (id >= 0) res.tokens.push_back(id);
        else push_text(fallback, true);
    };

    if (cfg.add_bos && cfg.bos_token_id >= 0) {
        res.tokens.push_back(cfg.bos_token_id);
    }

    // Resolve enable_thinking & reasoning_effort (checking both top-level and chat_template_kwargs).
    const Json * ctk = req.get("chat_template_kwargs");
    const Json * j_et = (ctk && ctk->is_obj() && ctk->get("enable_thinking")) ? ctk->get("enable_thinking")
                                                                              : req.get("enable_thinking");
    const Json * j_re = (ctk && ctk->is_obj() && ctk->get("reasoning_effort")) ? ctk->get("reasoning_effort")
                                                                               : req.get("reasoning_effort");
    bool preserve_thinking = true;
    if (ctk && ctk->is_obj() && ctk->get("preserve_thinking") && ctk->get("preserve_thinking")->is_bool()) {
        preserve_thinking = ctk->get("preserve_thinking")->bval;
    }

    std::string effort = "high";
    if (j_re && j_re->is_str() && !j_re->sval.empty()) {
        effort = j_re->sval;
        if (effort == "medium") effort = "high";
        if (effort == "none")   effort = "off";
    }
    if (j_et && j_et->is_bool()) {
        if (!j_et->bval) effort = "off";
        else if (effort == "off") effort = "high";
    }
    res.thinking_active = (effort != "off");

    const bool is_minicpm5 = (cfg.architecture == "minicpm5_moe");
    if (is_minicpm5) {
        // Official MiniCPM5-15B-A2.5B chat & XML tool-calling template (exact match to GGUF tokenizer.chat_template!)
        const std::string tools_str = render_tools_block(req.get("tools"), res.param_types, /*is_minicpm5=*/true);
        std::vector<const Json *> msgs;
        if (const Json * j_msgs = req.get("messages"); j_msgs && j_msgs->is_arr()) {
            for (const auto & m : j_msgs->arr) {
                if (m.is_obj()) msgs.push_back(&m);
            }
        }

        size_t start_idx = 0;
        const bool first_is_sys = !msgs.empty() && (msgs[0]->str_or("role") == "system" || msgs[0]->str_or("role") == "developer");
        if (!tools_str.empty() || first_is_sys) {
            push_ctrl(id_im_start, "<|im_start|>");
            push_text("system\n", false);
            if (first_is_sys) {
                std::string sc = render_content_field(msgs[0]->get("content"));
                if (!tools_str.empty()) {
                    const size_t sep = sc.find("<tool_def_sep>");
                    if (sep != std::string::npos) {
                        push_text(sc.substr(0, sep), false);
                        push_text(tools_str, true);
                        push_text(sc.substr(sep + 14), false);
                    } else {
                        push_text(sc + "\n\n", false);
                        push_text(tools_str, true);
                    }
                } else {
                    push_text(sc, false);
                }
                start_idx = 1;
            } else {
                push_text(tools_str, true);
            }
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        }
        res.prefix_ckpt_len = (int) res.tokens.size();

        const int32_t id_tr_s = tok.find_token_id("<tool_response>");
        const int32_t id_tr_e = tok.find_token_id("</tool_response>");
        const int32_t id_fn_s = tok.find_token_id("<function");
        const int32_t id_fn_e = tok.find_token_id("</function>");
        const int32_t id_pm_s = tok.find_token_id("<param");
        const int32_t id_pm_e = tok.find_token_id("</param>");

        bool in_leading_system = true;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const Json & m = *msgs[i];
            std::string role = m.str_or("role");
            if (role == "developer") role = "system";

            if (role == "user" || role == "system") {
                if (role != "system") in_leading_system = false;
                push_ctrl(id_im_start, "<|im_start|>");
                push_text(role + "\n", false);
                push_text(render_content_field(m.get("content")), false);
                push_ctrl(id_im_end, "<|im_end|>");
                push_text("\n", false);
                if (in_leading_system) res.prefix_ckpt_len = (int) res.tokens.size();
            } else if (role == "assistant") {
                in_leading_system = false;
                std::string reasoning;
                if (const Json * rc = m.get("reasoning_content")) reasoning = render_content_field(rc);
                else if (const Json * r = m.get("reasoning"))     reasoning = render_content_field(r);
                while (!reasoning.empty() && reasoning.front() == '\n') reasoning.erase(reasoning.begin());
                while (!reasoning.empty() && reasoning.back() == '\n')  reasoning.pop_back();
                std::string content = render_content_field(m.get("content"));
                while (!content.empty() && content.front() == '\n') content.erase(content.begin());

                push_ctrl(id_im_start, "<|im_start|>");
                push_text("assistant\n", false);
                push_ctrl(id_think_s, "<think>");
                if (!reasoning.empty()) {
                    push_text("\n" + reasoning + "\n", false);
                } else {
                    push_text("\n\n", false);
                }
                push_ctrl(id_think_e, "</think>");
                push_text("\n\n", false);
                if (!content.empty()) push_text(content, false);

                if (const Json * tcs = m.get("tool_calls"); tcs && tcs->is_arr()) {
                    for (size_t ti = 0; ti < tcs->arr.size(); ++ti) {
                        const Json & tc = tcs->arr[ti];
                        if (!tc.is_obj()) continue;
                        if ((ti == 0 && !content.empty()) || ti > 0) push_text("\n", false);
                        const Json * fn = tc.get("function");
                        const std::string name = (fn && fn->is_obj()) ? fn->str_or("name") : tc.str_or("name");
                        const Json * jargs = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");
                        Json parsed_args;
                        const Json * args_obj = nullptr;
                        if (jargs && jargs->is_obj()) {
                            args_obj = jargs;
                        } else if (jargs && jargs->is_str() && !trim_ws(jargs->sval).empty()) {
                            JsonParser jp(jargs->sval);
                            if (jp.parse(parsed_args) && parsed_args.is_obj()) args_obj = &parsed_args;
                        }
                        push_ctrl(id_fn_s, "<function");
                        push_text(" name=\"" + name + "\">", false);
                        if (args_obj) {
                            for (size_t k = 0; k < args_obj->keys.size(); ++k) {
                                const std::string val_str = args_obj->vals[k].is_str()
                                    ? args_obj->vals[k].sval : json_dump(args_obj->vals[k]);
                                push_ctrl(id_pm_s, "<param");
                                push_text(" name=\"" + args_obj->keys[k] + "\">", false);
                                if (val_str.find('<') != std::string::npos || val_str.find('&') != std::string::npos ||
                                    val_str.find('\n') != std::string::npos) {
                                    push_text("<![CDATA[" + val_str + "]]>", false);
                                } else {
                                    push_text(val_str, false);
                                }
                                push_ctrl(id_pm_e, "</param>");
                            }
                        }
                        push_ctrl(id_fn_e, "</function>");
                    }
                }
                push_ctrl(id_im_end, "<|im_end|>");
                push_text("\n", false);
            } else if (role == "tool") {
                in_leading_system = false;
                const bool first_in_run = (i == start_idx || msgs[i - 1]->str_or("role") != "tool");
                const bool last_in_run  = (i + 1 == msgs.size() || msgs[i + 1]->str_or("role") != "tool");
                if (first_in_run) {
                    push_ctrl(id_im_start, "<|im_start|>");
                    push_text("user", false);
                }
                push_text("\n", false);
                push_ctrl(id_tr_s, "<tool_response>");
                push_text("\n" + render_content_field(m.get("content")) + "\n", false);
                push_ctrl(id_tr_e, "</tool_response>");
                if (last_in_run) {
                    push_ctrl(id_im_end, "<|im_end|>");
                    push_text("\n", false);
                }
            }
        }

        push_ctrl(id_im_start, "<|im_start|>");
        push_text("assistant\n", false);
        push_ctrl(id_think_s, "<think>");
        if (res.thinking_active) {
            push_text("\n", false);
        } else {
            push_text("\n\n", false);
            push_ctrl(id_think_e, "</think>");
            push_text("\n\n", false);
        }
        return res;
    }

    // 1. Qwen4 System Preamble + Tools Block
    const std::string tools_str = render_tools_block(req.get("tools"), res.param_types);
    push_ctrl(id_im_start, "<|im_start|>");
    std::string sys_pre = "system\nReasoning effort is set to " + effort + ".";
    if (!tools_str.empty()) {
        sys_pre += "\n\n" + tools_str;
    }
    push_text(sys_pre, false);
    push_ctrl(id_im_end, "<|im_end|>");
    push_text("\n", false);

    // 2. Gather & sort contiguous tool responses by matching tool_call_id order from preceding assistant turn.
    std::vector<const Json *> ordered_msgs;
    const Json * j_msgs = req.get("messages");
    if (j_msgs && j_msgs->is_arr()) {
        std::vector<std::string> call_ids;
        struct PendingTool { int pos; const Json * msg; };
        std::vector<PendingTool> pending;
        bool unresolved = false;
        auto flush_pending = [&]() {
            if (pending.empty()) return;
            if (!unresolved) {
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const PendingTool & a, const PendingTool & b) { return a.pos < b.pos; });
            }
            for (const auto & p : pending) ordered_msgs.push_back(p.msg);
            pending.clear();
            unresolved = false;
        };
        for (const auto & m : j_msgs->arr) {
            if (!m.is_obj()) continue;
            const std::string role = m.str_or("role");
            if (role != "tool") {
                flush_pending();
                if (role == "assistant") {
                    call_ids.clear();
                    const Json * tcs = m.get("tool_calls");
                    if (tcs && tcs->is_arr()) {
                        for (const auto & c : tcs->arr) {
                            if (c.is_obj() && c.get("id") && c.get("id")->is_str()) {
                                call_ids.push_back(c.get("id")->sval);
                            }
                        }
                    }
                }
                ordered_msgs.push_back(&m);
            } else {
                const std::string cid = m.str_or("tool_call_id");
                int match_pos = -1;
                if (!cid.empty()) {
                    for (size_t i = 0; i < call_ids.size(); ++i) {
                        if (call_ids[i] == cid) { match_pos = (int) i; break; }
                    }
                }
                if (match_pos < 0) unresolved = true;
                pending.push_back({ match_pos, &m });
            }
        }
        flush_pending();
    }

    int last_user_idx = -1;
    if (!preserve_thinking) {
        for (int i = 0; i < (int) ordered_msgs.size(); ++i) {
            if (ordered_msgs[(size_t) i]->str_or("role") == "user") last_user_idx = i;
        }
    }

    // 3. Render every message (saving prefix_ckpt_len right after leading system/developer messages!)
    bool in_leading_system = true;
    res.prefix_ckpt_len = (int) res.tokens.size();

    for (int idx = 0; idx < (int) ordered_msgs.size(); ++idx) {
        const Json & m = *ordered_msgs[(size_t) idx];
        std::string role = m.str_or("role");
        if (role == "developer") role = "system";

        if (role == "system" || role == "user") {
            if (role != "system") in_leading_system = false;
            push_ctrl(id_im_start, "<|im_start|>");
            push_text(role + "\n", false);
            push_text(render_content_field(m.get("content")), false);
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
            if (in_leading_system) res.prefix_ckpt_len = (int) res.tokens.size();
        } else if (role == "assistant") {
            in_leading_system = false;
            std::string reasoning;
            if (preserve_thinking || idx >= last_user_idx) {
                if (const Json * rc = m.get("reasoning_content")) reasoning = trim_ws(render_content_field(rc));
                else if (const Json * r = m.get("reasoning"))     reasoning = trim_ws(render_content_field(r));
            }
            const std::string content = trim_ws(render_content_field(m.get("content")));
            push_ctrl(id_im_start, "<|im_start|>");
            push_text("assistant\n", false);
            push_ctrl(id_think_s, "<think>");
            push_text(reasoning, false);
            push_ctrl(id_think_e, "</think>");
            push_text(content, false);

            const Json * tcs = m.get("tool_calls");
            if (tcs && tcs->is_arr()) {
                for (const auto & tc : tcs->arr) {
                    if (!tc.is_obj()) continue;
                    const Json * fn = tc.get("function");
                    const std::string name = (fn && fn->is_obj()) ? fn->str_or("name") : tc.str_or("name");
                    const Json * jargs = (fn && fn->is_obj()) ? fn->get("arguments") : tc.get("arguments");
                    Json parsed_args;
                    const Json * args_obj = nullptr;
                    if (jargs && jargs->is_obj()) {
                        args_obj = jargs;
                    } else if (jargs && jargs->is_str() && !trim_ws(jargs->sval).empty()) {
                        JsonParser jp(jargs->sval);
                        if (jp.parse(parsed_args) && parsed_args.is_obj()) args_obj = &parsed_args;
                    }
                    push_ctrl(id_tc_s, "<tool_call>");
                    std::string body = "\n<function=" + name + ">\n";
                    if (args_obj) {
                        for (size_t i = 0; i < args_obj->keys.size(); ++i) {
                            body += "<parameter=" + args_obj->keys[i] + ">\n";
                            body += args_obj->vals[i].is_str() ? args_obj->vals[i].sval : json_dump(args_obj->vals[i]);
                            body += "\n</parameter>\n";
                        }
                    }
                    body += "</function>\n";
                    push_text(body, false);
                    push_ctrl(id_tc_e, "</tool_call>");
                }
            }
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        } else if (role == "tool") {
            in_leading_system = false;
            push_ctrl(id_im_start, "<|im_start|>");
            push_text("tool\n", false);
            push_text(render_content_field(m.get("content")) + "\n", false);
            push_ctrl(id_im_end, "<|im_end|>");
            push_text("\n", false);
        }
    }

    // 4. Generation prompt
    push_ctrl(id_im_start, "<|im_start|>");
    push_text("assistant\n", false);
    push_ctrl(id_think_s, "<think>");
    if (!res.thinking_active) {
        push_ctrl(id_think_e, "</think>");
    }
    return res;
}

// ============================================================================================================
// 3. Real-Time Streaming Parser (UTF-8 safe + <think> reasoning + Qwen4 XML & JSON <tool_call> parser!)
// ============================================================================================================
struct ParsedToolCall {
    int         index = 0;
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ToolCallDelta {
    int         index = 0;
    std::string id;        // populated when is_start == true
    std::string name;      // populated when is_start == true
    std::string arguments; // incremental JSON arguments fragment
    bool        is_start = false;
};

size_t utf8_complete_prefix_len(const std::string & s) {
    if (s.empty()) return 0;
    // Scan at most the last 3 bytes to see if an incomplete multibyte UTF-8 sequence trails at the end.
    size_t n = s.size();
    size_t check = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= check; ++back) {
        unsigned char c = (unsigned char) s[n - back];
        if ((c & 0x80u) == 0) return n; // ASCII at end -> complete
        if ((c & 0xC0u) == 0xC0u) {
            size_t need = 1;
            if ((c & 0xE0u) == 0xC0u) need = 2;
            else if ((c & 0xF0u) == 0xE0u) need = 3;
            else if ((c & 0xF8u) == 0xF0u) need = 4;
            return (back < need) ? (n - back) : n;
        }
    }
    return n;
}

// Returns length of longest suffix of `s` that is a proper prefix of `tag` (so tags never leak across deltas!).
size_t partial_tag_suffix(const std::string & s, const std::string & tag) {
    const size_t max_k = std::min(s.size(), tag.size() - 1);
    for (size_t k = max_k; k > 0; --k) {
        if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
    }
    return 0;
}

std::string next_tool_call_id(int call_index) {
    static std::atomic<uint64_t> seq{0};
    char id_buf[80];
    std::snprintf(id_buf, sizeof(id_buf), "call_rocmfpx_%lld_%llu_%d",
                  (long long) unix_now_s(), (unsigned long long) ++seq, call_index);
    return id_buf;
}

bool parse_tool_call_block(const std::string & raw,
                           const ParamTypeMap & param_types,
                           int call_index,
                           ParsedToolCall & out) {
    const std::string trimmed = trim_ws(raw);
    if (trimmed.empty()) return false;

    out.index = call_index;
    out.id    = next_tool_call_id(call_index);

    // Format 1: Official Qwen4 XML format:
    //   <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
    const std::string fn_tag = "<function=";
    size_t fpos = trimmed.find(fn_tag);
    if (fpos != std::string::npos) {
        size_t name_beg = fpos + fn_tag.size();
        size_t name_end = trimmed.find('>', name_beg);
        if (name_end == std::string::npos) return false;
        out.name = trim_ws(trimmed.substr(name_beg, name_end - name_beg));
        if (out.name.empty()) return false;

        size_t body_end = trimmed.rfind("</function>");
        if (body_end == std::string::npos || body_end < name_end) body_end = trimmed.size();
        const std::string body = trimmed.substr(name_end + 1, body_end - (name_end + 1));

        Json args = Json::make_obj();
        const std::string p_tag = "<parameter=";
        const std::string p_end_tag = "</parameter>";
        size_t cur = 0;
        while (true) {
            size_t pb = body.find(p_tag, cur);
            if (pb == std::string::npos) break;
            size_t k_beg = pb + p_tag.size();
            size_t k_end = body.find('>', k_beg);
            if (k_end == std::string::npos) break;
            const std::string key = trim_ws(body.substr(k_beg, k_end - k_beg));
            size_t v_beg = k_end + 1;
            size_t v_end = body.find(p_end_tag, v_beg);
            if (v_end == std::string::npos) v_end = body.size();
            std::string val = body.substr(v_beg, v_end - v_beg);
            // Strip exactly the single template newline after <parameter=...> and before </parameter>
            if (!val.empty() && val.front() == '\n') val.erase(val.begin());
            if (!val.empty() && val.back() == '\n')  val.pop_back();

            // Schema-aware JSON typing so string params stay strings and int/bool/object/array parse cleanly!
            std::string expected_type = "string";
            auto fit = param_types.find(out.name);
            if (fit != param_types.end()) {
                auto pit = fit->second.find(key);
                if (pit != fit->second.end()) expected_type = pit->second;
            }
            if (expected_type != "string") {
                Json parsed_v;
                if (parse_json_or_py_literal(val, parsed_v)) {
                    args.set(key, std::move(parsed_v));
                } else {
                    args.set(key, Json::make_str(val));
                }
            } else {
                args.set(key, Json::make_str(val));
            }
            cur = (v_end < body.size()) ? (v_end + p_end_tag.size()) : body.size();
        }
        out.arguments_json = json_dump(args);
        return true;
    }

    // Format 1b: Official MiniCPM5 XML format:
    //   <function name="NAME"><param name="KEY">VALUE</param></function> (optional <![CDATA[...]]>)
    const std::string mc_fn_tag = "<function name=\"";
    size_t mc_fpos = trimmed.find(mc_fn_tag);
    if (mc_fpos != std::string::npos) {
        size_t nb = mc_fpos + mc_fn_tag.size();
        size_t ne = trimmed.find('"', nb);
        if (ne == std::string::npos) return false;
        out.name = trim_ws(trimmed.substr(nb, ne - nb));
        if (out.name.empty()) return false;
        size_t gt = trimmed.find('>', ne);
        if (gt == std::string::npos) return false;
        size_t body_end = trimmed.rfind("</function>");
        if (body_end == std::string::npos || body_end < gt) body_end = trimmed.size();
        const std::string body = trimmed.substr(gt + 1, body_end - (gt + 1));

        Json args = Json::make_obj();
        const std::string pm_tag = "<param name=\"";
        const std::string pm_end = "</param>";
        size_t cur = 0;
        while (true) {
            size_t pb = body.find(pm_tag, cur);
            if (pb == std::string::npos) break;
            size_t kb = pb + pm_tag.size();
            size_t ke = body.find('"', kb);
            if (ke == std::string::npos) break;
            const std::string key = trim_ws(body.substr(kb, ke - kb));
            size_t pgt = body.find('>', ke);
            if (pgt == std::string::npos) break;
            size_t vb = pgt + 1;
            size_t ve = body.find(pm_end, vb);
            if (ve == std::string::npos) ve = body.size();
            std::string val = body.substr(vb, ve - vb);
            // Unwrap optional <![CDATA[...]]> block
            if (val.size() >= 12 && val.compare(0, 9, "<![CDATA[") == 0 && val.compare(val.size() - 3, 3, "]]>") == 0) {
                val = val.substr(9, val.size() - 12);
            }

            std::string expected_type = "string";
            auto fit = param_types.find(out.name);
            if (fit != param_types.end()) {
                auto pit = fit->second.find(key);
                if (pit != fit->second.end()) expected_type = pit->second;
            }
            if (expected_type != "string") {
                Json parsed_v;
                if (parse_json_or_py_literal(val, parsed_v)) args.set(key, std::move(parsed_v));
                else                                         args.set(key, Json::make_str(val));
            } else {
                args.set(key, Json::make_str(val));
            }
            cur = (ve < body.size()) ? (ve + pm_end.size()) : body.size();
        }
        out.arguments_json = json_dump(args);
        return true;
    }

    // Format 2: Fallback JSON format: {"name": "...", "arguments": {...}}
    Json j;
    JsonParser jp(trimmed);
    if (jp.parse(j) && j.is_obj()) {
        out.name = j.str_or("name");
        if (out.name.empty()) return false;
        const Json * a = j.get("arguments");
        if (!a) a = j.get("parameters");
        if (!a || a->is_null()) out.arguments_json = "{}";
        else if (a->is_str())   out.arguments_json = a->sval;
        else                    out.arguments_json = json_dump(*a);
        return true;
    }
    return false;
}

class Qwen4StreamParser {
public:
    enum State { ST_THINK, ST_CONTENT, ST_TOOL_CALL };
    enum ToolState { TS_DETECT, TS_AWAIT_PARAM, TS_PARAM_STR, TS_PARAM_TYPED, TS_CLOSED, TS_JSON_FALLBACK };

    Qwen4StreamParser(bool starts_in_think,
                      int32_t id_think_end, int32_t id_tc_start, int32_t id_tc_end,
                      const ParamTypeMap & param_types,
                      std::function<bool(const std::string &)> on_reasoning,
                      std::function<bool(const std::string &)> on_content,
                      std::function<bool(const ParsedToolCall &)> on_tool_call,
                      std::function<bool(const ToolCallDelta &)> on_tool_delta = nullptr,
                      bool is_minicpm5 = false)
        : state_(starts_in_think ? ST_THINK : ST_CONTENT),
          id_think_end_(id_think_end),
          id_tc_start_(id_tc_start),
          id_tc_end_(id_tc_end),
          is_minicpm5_(is_minicpm5),
          param_types_(param_types),
          on_reasoning_(std::move(on_reasoning)),
          on_content_(std::move(on_content)),
          on_tool_call_(std::move(on_tool_call)),
          on_tool_delta_(std::move(on_tool_delta)) {}

    bool feed(int32_t tok_id, const std::string & raw_piece) {
        // Handle exact special control tokens first (zero string ambiguity!)
        if (state_ == ST_THINK && id_think_end_ >= 0 && tok_id == id_think_end_) {
            if (!flush_utf8_pending(true)) return false;
            if (!pending_.empty()) {
                if (!emit_reasoning(pending_)) return false;
                pending_.clear();
            }
            state_ = ST_CONTENT;
            strip_lead_nl_ = true;
            return true;
        }
        if (state_ == ST_CONTENT && id_tc_start_ >= 0 && tok_id == id_tc_start_) {
            if (!flush_utf8_pending(true)) return false;
            if (!pending_.empty()) {
                if (!emit_content(pending_)) return false;
                pending_.clear();
            }
            enter_tool_call();
            if (is_minicpm5_) tool_buf_ = "<function";
            return true;
        }
        if (state_ == ST_TOOL_CALL && id_tc_end_ >= 0 && tok_id == id_tc_end_) {
            if (!flush_utf8_pending(true)) return false;
            if (is_minicpm5_) tool_buf_ += "</function>";
            return commit_tool_call();
        }

        utf8_buf_ += raw_piece;
        const size_t ok_len = utf8_complete_prefix_len(utf8_buf_);
        if (ok_len == 0) return true;
        std::string chunk = utf8_buf_.substr(0, ok_len);
        utf8_buf_.erase(0, ok_len);
        return process_text(chunk);
    }

    bool finish() {
        if (!utf8_buf_.empty()) {
            std::string rem = std::move(utf8_buf_);
            utf8_buf_.clear();
            if (!process_text(rem)) return false;
        }
        if (state_ == ST_THINK && !pending_.empty()) {
            if (!emit_reasoning(pending_)) return false;
            pending_.clear();
        } else if (state_ == ST_CONTENT && !pending_.empty()) {
            if (!emit_content(pending_)) return false;
            pending_.clear();
        } else if (state_ == ST_TOOL_CALL && (!tool_buf_.empty() || tool_streamed_)) {
            if (!commit_tool_call()) return false;
        }
        return true;
    }

    int tool_call_count() const { return tool_count_; }

private:
    void reset_tool_state() {
        tool_buf_.clear();
        tool_state_ = TS_DETECT;
        tool_streamed_ = false;
        tool_param_count_ = 0;
        param_lead_nl_pending_ = false;
        cur_tool_id_.clear();
        cur_tool_name_.clear();
        cur_param_key_.clear();
    }

    void enter_tool_call() {
        state_ = ST_TOOL_CALL;
        reset_tool_state();
    }

    bool emit_tool_args_delta(const std::string & frag) {
        if (frag.empty() || !on_tool_delta_) return true;
        ToolCallDelta d;
        d.index     = tool_count_;
        d.arguments = frag;
        d.is_start  = false;
        return on_tool_delta_(d);
    }

    bool emit_typed_param(const std::string & key, const std::string & val) {
        Json parsed_v;
        const std::string vjson = parse_json_or_py_literal(val, parsed_v) ? json_dump(parsed_v) : json_escape(val);
        std::string frag;
        if (tool_param_count_ > 0) frag.push_back(',');
        frag += json_escape(key);
        frag.push_back(':');
        frag += vjson;
        ++tool_param_count_;
        return emit_tool_args_delta(frag);
    }

    bool flush_utf8_pending(bool force) {
        if (!force || utf8_buf_.empty()) return true;
        std::string rem = std::move(utf8_buf_);
        utf8_buf_.clear();
        return process_text(rem);
    }

    bool emit_reasoning(const std::string & s) {
        if (s.empty()) return true;
        return on_reasoning_ ? on_reasoning_(s) : true;
    }

    bool emit_content(std::string s) {
        if (strip_lead_nl_) {
            size_t k = 0;
            while (k < s.size() && (s[k] == '\n' || s[k] == '\r')) ++k;
            if (k > 0) s.erase(0, k);
            if (!s.empty()) strip_lead_nl_ = false;
        }
        if (s.empty()) return true;
        return on_content_ ? on_content_(s) : true;
    }

    bool commit_tool_call() {
        if (tool_streamed_) {
            if (tool_state_ == TS_PARAM_STR) {
                std::string tail = tool_buf_;
                if (param_lead_nl_pending_ && !tail.empty() && tail.front() == '\n') tail.erase(0, 1);
                if (!tail.empty() && tail.back() == '\n') tail.pop_back();
                if (!emit_tool_args_delta(json_escape_inner(tail) + "\"")) return false;
            } else if (tool_state_ == TS_PARAM_TYPED) {
                std::string val = tool_buf_;
                if (!val.empty() && val.front() == '\n') val.erase(val.begin());
                if (!val.empty() && val.back() == '\n')  val.pop_back();
                if (!emit_typed_param(cur_param_key_, val)) return false;
            }
            if (!emit_tool_args_delta("}")) return false;
            ++tool_count_;
            reset_tool_state();
            state_ = ST_CONTENT;
            strip_lead_nl_ = true;
            return true;
        }

        ParsedToolCall tc;
        if (parse_tool_call_block(tool_buf_, param_types_, tool_count_, tc)) {
            ++tool_count_;
            reset_tool_state();
            state_ = ST_CONTENT;
            strip_lead_nl_ = true;
            if (on_tool_delta_) {
                ToolCallDelta d;
                d.index     = tc.index;
                d.id        = tc.id;
                d.name      = tc.name;
                d.arguments = tc.arguments_json;
                d.is_start  = true;
                return on_tool_delta_(d);
            }
            return on_tool_call_ ? on_tool_call_(tc) : true;
        }
        // If malformed, emit raw text so nothing is silently lost.
        const std::string fallback = is_minicpm5_ ? tool_buf_ : ("<tool_call>" + tool_buf_);
        reset_tool_state();
        state_ = ST_CONTENT;
        return emit_content(fallback);
    }

    bool process_tool_streaming() {
        static const std::string kFnTag      = "<function=";
        static const std::string kFnEndTag   = "</function>";
        static const std::string kParamTag   = "<parameter=";
        static const std::string kParamEnd   = "</parameter>";
        static const std::string kNlParamEnd = "\n</parameter>";
        static const std::string kTcEnd      = "</tool_call>";
        static const std::string kNlTcEnd    = "\n</tool_call>";

        while (!tool_buf_.empty()) {
            if (tool_state_ == TS_DETECT) {
                const size_t pos_tc = tool_buf_.find(kTcEnd);
                const size_t pos_fn = tool_buf_.find(kFnTag);
                if (pos_tc != std::string::npos && (pos_fn == std::string::npos || pos_tc < pos_fn)) {
                    std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                    tool_buf_.resize(pos_tc);
                    if (!commit_tool_call()) return false;
                    return process_text(rest);
                }
                if (pos_fn != std::string::npos) {
                    const size_t gt = tool_buf_.find('>', pos_fn + kFnTag.size());
                    if (gt == std::string::npos) return true;
                    cur_tool_name_ = trim_ws(tool_buf_.substr(pos_fn + kFnTag.size(), gt - (pos_fn + kFnTag.size())));
                    tool_buf_.erase(0, gt + 1);
                    if (cur_tool_name_.empty()) {
                        tool_state_ = TS_JSON_FALLBACK;
                        continue;
                    }
                    cur_tool_id_      = next_tool_call_id(tool_count_);
                    tool_streamed_    = true;
                    tool_param_count_ = 0;
                    tool_state_       = TS_AWAIT_PARAM;

                    ToolCallDelta start;
                    start.index     = tool_count_;
                    start.id        = cur_tool_id_;
                    start.name      = cur_tool_name_;
                    start.arguments = "{";
                    start.is_start  = true;
                    if (!on_tool_delta_(start)) return false;
                    continue;
                }
                // Check if non-whitespace starts with '{' -> JSON tool call fallback
                size_t first_nw = 0;
                while (first_nw < tool_buf_.size() &&
                       (tool_buf_[first_nw] == ' ' || tool_buf_[first_nw] == '\t' ||
                        tool_buf_[first_nw] == '\n' || tool_buf_[first_nw] == '\r')) {
                    ++first_nw;
                }
                if (first_nw < tool_buf_.size() && tool_buf_[first_nw] == '{') {
                    tool_state_ = TS_JSON_FALLBACK;
                    continue;
                }
                return true;
            }

            if (tool_state_ == TS_AWAIT_PARAM) {
                const size_t pos_p  = tool_buf_.find(kParamTag);
                const size_t pos_f  = tool_buf_.find(kFnEndTag);
                const size_t pos_tc = tool_buf_.find(kTcEnd);
                const size_t earliest = std::min(pos_p, std::min(pos_f, pos_tc));
                if (earliest == std::string::npos) return true;

                if (earliest == pos_tc) {
                    std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                    tool_buf_.clear();
                    if (!commit_tool_call()) return false;
                    return process_text(rest);
                }
                if (earliest == pos_f) {
                    tool_buf_.erase(0, pos_f + kFnEndTag.size());
                    tool_state_ = TS_CLOSED;
                    continue;
                }
                // earliest == pos_p
                const size_t gt = tool_buf_.find('>', pos_p + kParamTag.size());
                if (gt == std::string::npos) return true;
                cur_param_key_ = trim_ws(tool_buf_.substr(pos_p + kParamTag.size(), gt - (pos_p + kParamTag.size())));
                tool_buf_.erase(0, gt + 1);

                std::string expected_type = "string";
                auto fit = param_types_.find(cur_tool_name_);
                if (fit != param_types_.end()) {
                    auto pit = fit->second.find(cur_param_key_);
                    if (pit != fit->second.end()) expected_type = pit->second;
                }
                param_lead_nl_pending_ = true;
                if (expected_type == "string") {
                    std::string frag;
                    if (tool_param_count_ > 0) frag.push_back(',');
                    frag += json_escape(cur_param_key_);
                    frag += ":\"";
                    ++tool_param_count_;
                    tool_state_ = TS_PARAM_STR;
                    if (!emit_tool_args_delta(frag)) return false;
                } else {
                    tool_state_ = TS_PARAM_TYPED;
                }
                continue;
            }

            if (tool_state_ == TS_PARAM_STR) {
                if (param_lead_nl_pending_) {
                    if (tool_buf_.front() == '\n') tool_buf_.erase(0, 1);
                    param_lead_nl_pending_ = false;
                    if (tool_buf_.empty()) return true;
                }
                const size_t pos_end = tool_buf_.find(kParamEnd);
                if (pos_end != std::string::npos) {
                    std::string tail = tool_buf_.substr(0, pos_end);
                    if (!tail.empty() && tail.back() == '\n') tail.pop_back();
                    tool_buf_.erase(0, pos_end + kParamEnd.size());
                    tool_state_ = TS_AWAIT_PARAM;
                    if (!emit_tool_args_delta(json_escape_inner(tail) + "\"")) return false;
                    continue;
                }
                if (id_tc_end_ < 0) {
                    const size_t pos_tc = tool_buf_.find(kTcEnd);
                    if (pos_tc != std::string::npos) {
                        std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                        tool_buf_.resize(pos_tc);
                        if (!commit_tool_call()) return false;
                        return process_text(rest);
                    }
                }
                size_t hold = std::max(partial_tag_suffix(tool_buf_, kNlParamEnd),
                                       partial_tag_suffix(tool_buf_, kParamEnd));
                if (id_tc_end_ < 0) {
                    hold = std::max(hold, std::max(partial_tag_suffix(tool_buf_, kNlTcEnd),
                                                   partial_tag_suffix(tool_buf_, kTcEnd)));
                }
                if (tool_buf_.size() > hold) {
                    const size_t emit_n = tool_buf_.size() - hold;
                    const std::string chunk = tool_buf_.substr(0, emit_n);
                    tool_buf_.erase(0, emit_n);
                    if (!emit_tool_args_delta(json_escape_inner(chunk))) return false;
                }
                return true;
            }

            if (tool_state_ == TS_PARAM_TYPED) {
                const size_t pos_end = tool_buf_.find(kParamEnd);
                if (pos_end != std::string::npos) {
                    std::string val = tool_buf_.substr(0, pos_end);
                    if (!val.empty() && val.front() == '\n') val.erase(val.begin());
                    if (!val.empty() && val.back() == '\n')  val.pop_back();
                    tool_buf_.erase(0, pos_end + kParamEnd.size());
                    tool_state_ = TS_AWAIT_PARAM;
                    if (!emit_typed_param(cur_param_key_, val)) return false;
                    continue;
                }
                if (id_tc_end_ < 0) {
                    const size_t pos_tc = tool_buf_.find(kTcEnd);
                    if (pos_tc != std::string::npos) {
                        std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                        tool_buf_.resize(pos_tc);
                        if (!commit_tool_call()) return false;
                        return process_text(rest);
                    }
                }
                return true;
            }

            // TS_CLOSED or TS_JSON_FALLBACK: wait for </tool_call>
            const size_t pos_tc = tool_buf_.find(kTcEnd);
            if (pos_tc != std::string::npos) {
                std::string rest = tool_buf_.substr(pos_tc + kTcEnd.size());
                if (tool_state_ == TS_CLOSED) tool_buf_.clear();
                else                          tool_buf_.resize(pos_tc);
                if (!commit_tool_call()) return false;
                return process_text(rest);
            }
            return true;
        }
        return true;
    }

    bool process_text(const std::string & s) {
        if (s.empty()) return true;
        if (state_ == ST_THINK) {
            pending_ += s;
            const std::string tag = "</think>";
            size_t pos = pending_.find(tag);
            if (pos != std::string::npos) {
                if (!emit_reasoning(pending_.substr(0, pos))) return false;
                std::string rest = pending_.substr(pos + tag.size());
                pending_.clear();
                state_ = ST_CONTENT;
                strip_lead_nl_ = true;
                return process_text(rest);
            }
            const size_t hold = partial_tag_suffix(pending_, tag);
            if (pending_.size() > hold) {
                const size_t emit_n = pending_.size() - hold;
                if (!emit_reasoning(pending_.substr(0, emit_n))) return false;
                pending_.erase(0, emit_n);
            }
            return true;
        }
        if (state_ == ST_CONTENT) {
            pending_ += s;
            const std::string tag = is_minicpm5_ ? "<function name=\"" : "<tool_call>";
            size_t pos = pending_.find(tag);
            if (pos != std::string::npos) {
                if (!emit_content(pending_.substr(0, pos))) return false;
                std::string rest = pending_.substr(pos + tag.size());
                pending_.clear();
                enter_tool_call();
                if (is_minicpm5_) tool_buf_ = tag;
                return process_text(rest);
            }
            const size_t hold = partial_tag_suffix(pending_, tag);
            if (pending_.size() > hold) {
                const size_t emit_n = pending_.size() - hold;
                if (!emit_content(pending_.substr(0, emit_n))) return false;
                pending_.erase(0, emit_n);
            }
            return true;
        }
        // ST_TOOL_CALL
        tool_buf_ += s;
        if (on_tool_delta_ && !is_minicpm5_) {
            return process_tool_streaming();
        }
        const std::string tag = is_minicpm5_ ? "</function>" : "</tool_call>";
        size_t pos = tool_buf_.find(tag);
        if (pos != std::string::npos) {
            std::string rest = tool_buf_.substr(pos + tag.size());
            tool_buf_.resize(is_minicpm5_ ? (pos + tag.size()) : pos);
            if (!commit_tool_call()) return false;
            return process_text(rest);
        }
        return true;
    }

    State state_;
    int32_t id_think_end_ = -1;
    int32_t id_tc_start_  = -1;
    int32_t id_tc_end_    = -1;
    bool    is_minicpm5_  = false;
    const ParamTypeMap & param_types_;
    std::function<bool(const std::string &)> on_reasoning_;
    std::function<bool(const std::string &)> on_content_;
    std::function<bool(const ParsedToolCall &)> on_tool_call_;
    std::function<bool(const ToolCallDelta &)> on_tool_delta_;
    std::string utf8_buf_;
    std::string pending_;
    std::string tool_buf_;
    bool strip_lead_nl_ = false;
    int tool_count_ = 0;
    ToolState tool_state_ = TS_DETECT;
    bool tool_streamed_ = false;
    int tool_param_count_ = 0;
    bool param_lead_nl_pending_ = false;
    std::string cur_tool_id_;
    std::string cur_tool_name_;
    std::string cur_param_key_;
};

// ============================================================================================================
// 4. POSIX HTTP/1.1 + SSE Helpers
// ============================================================================================================
bool send_all(int fd, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) return false;
        sent += (size_t) n;
    }
    return true;
}

bool send_str(int fd, const std::string & s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(int fd, int status, const char * reason, const std::string & body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    (void) send_str(fd, oss.str());
}

bool send_sse_headers(int fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        "Connection: close\r\n\r\n";
    return send_str(fd, hdr);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers; // lowercased keys
    std::string body;
};

std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool read_http_request(int fd, HttpRequest & req) {
    constexpr size_t MAX_HDR_BYTES  = 64ull * 1024;
    constexpr size_t MAX_BODY_BYTES = 32ull * 1024 * 1024;
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];

    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t) n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > MAX_HDR_BYTES && hdr_end == std::string::npos) return false;
    }

    const std::string hdr_str = buf.substr(0, hdr_end);
    std::string rest = buf.substr(hdr_end + 4);

    // Parse request line
    size_t line_end = hdr_str.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr_str : hdr_str.substr(0, line_end);
    size_t sp1 = req_line.find(' ');
    size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    req.method = req_line.substr(0, sp1);
    req.path   = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    // Parse headers
    size_t pos = (line_end == std::string::npos) ? hdr_str.size() : (line_end + 2);
    while (pos < hdr_str.size()) {
        size_t eol = hdr_str.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdr_str.size();
        const std::string line = hdr_str.substr(pos, eol - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            req.headers[to_lower_ascii(trim_ws(line.substr(0, col)))] = trim_ws(line.substr(col + 1));
        }
        pos = eol + 2;
    }

    // Handle chunked transfer encoding OR Content-Length
    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        std::string raw = std::move(rest);
        req.body.clear();
        auto ensure_bytes = [&](size_t need) -> bool {
            while (raw.size() < need) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t) n);
                if (req.body.size() + raw.size() > MAX_BODY_BYTES) return false;
            }
            return true;
        };
        for (;;) {
            size_t crlf = std::string::npos;
            while ((crlf = raw.find("\r\n")) == std::string::npos) {
                ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
                if (n <= 0) return false;
                raw.append(tmp, (size_t) n);
                if (raw.size() > MAX_HDR_BYTES) return false;
            }
            size_t chunk_sz = (size_t) std::strtoull(raw.substr(0, crlf).c_str(), nullptr, 16);
            raw.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            if (req.body.size() + chunk_sz > MAX_BODY_BYTES) return false;
            if (!ensure_bytes(chunk_sz + 2)) return false;
            req.body.append(raw, 0, chunk_sz);
            raw.erase(0, chunk_sz + 2);
        }
        return true;
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        content_len = (size_t) std::strtoull(cl_it->second.c_str(), nullptr, 10);
        if (content_len > MAX_BODY_BYTES) return false;
    }
    req.body = std::move(rest);
    while (req.body.size() < content_len) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        req.body.append(tmp, (size_t) n);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

std::string make_sse_chunk(const std::string & id, int64_t created, const std::string & model,
                           const std::string & delta_json, const char * finish_reason,
                           const std::string * usage_json = nullptr) {
    std::string out = "data: {\"id\":";
    out += json_escape(id);
    out += ",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created);
    out += ",\"model\":" + json_escape(model);
    if (!delta_json.empty() || finish_reason != nullptr) {
        out += ",\"choices\":[{\"index\":0,\"delta\":";
        out += delta_json.empty() ? "{}" : delta_json;
        out += ",\"finish_reason\":";
        out += finish_reason ? json_escape(finish_reason) : "null";
        out += "}]";
    } else {
        out += ",\"choices\":[]";
    }
    if (usage_json && !usage_json->empty()) {
        out += ",\"usage\":" + *usage_json;
    }
    out += "}\n\n";
    return out;
}

} // namespace

bool run_openai_server(InferenceEngine & engine, const ServerOptions & opts) {
    ::signal(SIGPIPE, SIG_IGN);
    ::signal(SIGINT, handle_sig);
    ::signal(SIGTERM, handle_sig);
    g_stop_server.store(false, std::memory_order_relaxed);

    int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::fprintf(stderr, "rocmfpx-server: socket() failed\n");
        return false;
    }
    int one = 1;
    (void) ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t) opts.port);
    if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(listen_fd, (const sockaddr *) &addr, sizeof(addr)) < 0) {
        std::fprintf(stderr, "rocmfpx-server: bind(%s:%d) failed\n", opts.host.c_str(), opts.port);
        ::close(listen_fd);
        return false;
    }
    if (::listen(listen_fd, 64) < 0) {
        std::fprintf(stderr, "rocmfpx-server: listen() failed\n");
        ::close(listen_fd);
        return false;
    }

    // 1-second accept timeout so SIGINT/SIGTERM wakes cleanly.
    timeval tv{ 1, 0 };
    (void) ::setsockopt(listen_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::printf("ROCmFPX OpenAI Server listening on http://%s:%d/v1 (model='%s', ctx=%d, spec=%d)\n",
                opts.host.c_str(), opts.port, opts.model_alias.c_str(),
                engine.max_seq_len(), (int) engine.options().spec.mode);
    std::fflush(stdout);

    std::mutex gpu_mtx;
    std::atomic<uint64_t> req_seq{ 0 };

    auto handle_client = [&](int cfd) {
        int nd = 1;
        (void) ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
        HttpRequest req;
        if (!read_http_request(cfd, req)) {
            ::close(cfd);
            return;
        }

        if (req.method == "OPTIONS") {
            send_json_response(cfd, 200, "OK", "{}");
            ::close(cfd);
            return;
        }

        // Optional API key check
        if (!opts.api_key.empty() && req.path != "/health") {
            auto ait = req.headers.find("authorization");
            const std::string expected = "Bearer " + opts.api_key;
            if (ait == req.headers.end() || ait->second != expected) {
                send_json_response(cfd, 401, "Unauthorized", "{\"error\":{\"message\":\"Invalid API key\"}}");
                ::close(cfd);
                return;
            }
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            Json h = Json::make_obj();
            h.set("status", Json::make_str("ok"));
            h.set("model", Json::make_str(opts.model_alias));
            h.set("max_seq_len", Json::make_num((double) engine.max_seq_len()));
            send_json_response(cfd, 200, "OK", json_dump(h));
            ::close(cfd);
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            Json m = Json::make_obj();
            m.set("id", Json::make_str(opts.model_alias));
            m.set("object", Json::make_str("model"));
            m.set("created", Json::make_num((double) unix_now_s()));
            m.set("owned_by", Json::make_str("rocmfpx-engine"));
            Json data = Json::make_arr();
            data.arr.push_back(std::move(m));
            Json root = Json::make_obj();
            root.set("object", Json::make_str("list"));
            root.set("data", std::move(data));
            send_json_response(cfd, 200, "OK", json_dump(root));
            ::close(cfd);
            return;
        }

        if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
            Json body;
            JsonParser jp(req.body);
            if (!jp.parse(body) || !body.is_obj()) {
                send_json_response(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
                ::close(cfd);
                return;
            }

            const std::string req_model = body.str_or("model", opts.model_alias);
            const bool stream = body.bool_or("stream", false);
            bool include_usage = true;
            if (const Json * so = body.get("stream_options"); so && so->is_obj() && so->get("include_usage")) {
                include_usage = so->bool_or("include_usage", true);
            }

            int max_tokens = 4096;
            if (body.get("max_completion_tokens") && body.get("max_completion_tokens")->is_num()) {
                max_tokens = (int) body.int_or("max_completion_tokens", 4096);
            } else if (body.get("max_tokens") && body.get("max_tokens")->is_num()) {
                max_tokens = (int) body.int_or("max_tokens", 4096);
            }
            max_tokens = std::max(1, std::min(max_tokens, engine.max_seq_len() - 64));

            SamplingParams sp;
            const bool is_minicpm5 = (engine.config().architecture == "minicpm5_moe");
            const bool has_temp = (body.get("temperature") && body.get("temperature")->is_num());
            // Default to official coding/thinking sampling when client omits temperature; explicit temperature=0 runs exact greedy.
            sp.temperature        = (float) body.num_or("temperature", 0.6);
            sp.top_p              = (float) body.num_or("top_p", has_temp ? 1.0 : 0.95);
            sp.top_k              = (int)   body.int_or("top_k", has_temp ? 0   : 20);
            sp.min_p              = (float) body.num_or("min_p", 0.0);
            sp.repetition_penalty = (float) body.num_or("repetition_penalty", 1.0);
            sp.presence_penalty   = (float) body.num_or("presence_penalty", (has_temp || is_minicpm5) ? 0.0 : 1.5);
            sp.frequency_penalty  = (float) body.num_or("frequency_penalty", 0.0);
            sp.seed               = (uint64_t) std::max<int64_t>(0, body.int_or("seed", 0));
            sp.cache_prompt       = body.bool_or("cache_prompt", true);

            if (const Json * jstop = body.get("stop")) {
                if (jstop->is_str() && !jstop->sval.empty()) {
                    sp.stop_strings.push_back(jstop->sval);
                } else if (jstop->is_arr()) {
                    for (const auto & s : jstop->arr) {
                        if (s.is_str() && !s.sval.empty()) sp.stop_strings.push_back(s.sval);
                    }
                }
            }

            // Build exact Qwen4 chat + tool-call token prompt
            const SimpleTokenizer & tok = engine.tokenizer();
            PromptBuildResult pbr = build_chat_prompt(tok, engine.config(), body);
            if ((int) pbr.tokens.size() >= engine.max_seq_len() - 32) {
                send_json_response(cfd, 400, "Bad Request",
                                   "{\"error\":{\"message\":\"Prompt exceeds engine max_seq_len\"}}");
                ::close(cfd);
                return;
            }
            const int avail = std::max(1, engine.max_seq_len() - (int) pbr.tokens.size() - 32);
            max_tokens = std::min(max_tokens, avail);

            const int32_t id_im_end    = tok.find_token_id("<|im_end|>");
            const int32_t id_eot       = tok.find_token_id("<|endoftext|>");
            const int32_t id_think_end = tok.find_token_id("</think>");
            const int32_t id_tc_start  = is_minicpm5 ? tok.find_token_id("<function")   : tok.find_token_id("<tool_call>");
            const int32_t id_tc_end    = is_minicpm5 ? tok.find_token_id("</function>") : tok.find_token_id("</tool_call>");
            if (id_im_end >= 0) sp.stop_token_ids.push_back(id_im_end);
            if (id_eot >= 0)    sp.stop_token_ids.push_back(id_eot);
            if (engine.config().eos_token_id >= 0) sp.stop_token_ids.push_back(engine.config().eos_token_id);

            const int64_t created = unix_now_s();
            const uint64_t seq = ++req_seq;
            char cid_buf[64];
            std::snprintf(cid_buf, sizeof(cid_buf), "chatcmpl-rocmfpx-%lld-%llu",
                          (long long) created, (unsigned long long) seq);
            const std::string cmpl_id = cid_buf;

            std::lock_guard<std::mutex> lk(gpu_mtx);

            if (stream) {
                if (!send_sse_headers(cfd)) { ::close(cfd); return; }
                // Opening role delta (standard OpenAI SSE convention expected by pi / OpenAI SDKs)
                if (!send_str(cfd, make_sse_chunk(cmpl_id, created, req_model,
                                                  "{\"role\":\"assistant\",\"content\":\"\"}", nullptr))) {
                    ::close(cfd);
                    return;
                }

                bool sock_ok = true;
                Qwen4StreamParser parser(
                    pbr.thinking_active, id_think_end, id_tc_start, id_tc_end, pbr.param_types,
                    [&](const std::string & rtxt) -> bool {
                        if (!sock_ok) return false;
                        sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model,
                                                               "{\"reasoning_content\":" + json_escape(rtxt) + "}", nullptr));
                        return sock_ok;
                    },
                    [&](const std::string & ctxt) -> bool {
                        if (!sock_ok) return false;
                        sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model,
                                                               "{\"content\":" + json_escape(ctxt) + "}", nullptr));
                        return sock_ok;
                    },
                    nullptr,
                    [&](const ToolCallDelta & td) -> bool {
                        if (!sock_ok) return false;
                        Json fn = Json::make_obj();
                        if (td.is_start) {
                            fn.set("name", Json::make_str(td.name));
                        }
                        fn.set("arguments", Json::make_str(td.arguments));
                        Json item = Json::make_obj();
                        item.set("index", Json::make_num((double) td.index));
                        if (td.is_start) {
                            item.set("id", Json::make_str(td.id));
                            item.set("type", Json::make_str("function"));
                        }
                        item.set("function", std::move(fn));
                        Json tcs = Json::make_arr();
                        tcs.arr.push_back(std::move(item));
                        Json delta = Json::make_obj();
                        delta.set("tool_calls", std::move(tcs));
                        sock_ok = send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, json_dump(delta), nullptr));
                        return sock_ok;
                    },
                    is_minicpm5);

                RunMetrics m;
                const bool gen_ok = engine.generate_tokens(
                    pbr.tokens, max_tokens, sp, m,
                    [&](int32_t tid, const std::string & piece) -> bool {
                        return parser.feed(tid, piece);
                    },
                    pbr.prefix_ckpt_len);
                if (gen_ok && sock_ok) {
                    (void) parser.finish();
                    const std::string fr = (parser.tool_call_count() > 0) ? "tool_calls" : m.finish_reason;
                    (void) send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, "{}", fr.c_str()));
                    if (include_usage) {
                        Json ptd = Json::make_obj();
                        ptd.set("cached_tokens", Json::make_num((double) m.cached_prefix_tokens));
                        Json u = Json::make_obj();
                        u.set("prompt_tokens", Json::make_num((double) m.prompt_tokens));
                        u.set("completion_tokens", Json::make_num((double) m.generated_tokens));
                        u.set("total_tokens", Json::make_num((double) (m.prompt_tokens + m.generated_tokens)));
                        u.set("prompt_tokens_details", std::move(ptd));
                        const std::string uj = json_dump(u);
                        (void) send_str(cfd, make_sse_chunk(cmpl_id, created, req_model, "", nullptr, &uj));
                    }
                    (void) send_str(cfd, "data: [DONE]\n\n");
                    std::fprintf(stderr,
                                 "[HTTP] POST %s (SSE) | prompt=%d (cached=%d) | gen=%d | prefill=%.0f tok/s (%.1f ms) | decode=%.1f tok/s | tools=%d | finish=%s\n",
                                 req.path.c_str(), m.prompt_tokens, m.cached_prefix_tokens, m.generated_tokens,
                                 m.prefill_tok_s, m.prefill_ms, m.decode_tok_s, parser.tool_call_count(), fr.c_str());
                }
            } else {
                std::string full_reasoning;
                std::string full_content;
                std::vector<ParsedToolCall> full_tools;
                Qwen4StreamParser parser(
                    pbr.thinking_active, id_think_end, id_tc_start, id_tc_end, pbr.param_types,
                    [&](const std::string & rtxt) -> bool { full_reasoning += rtxt; return true; },
                    [&](const std::string & ctxt) -> bool { full_content   += ctxt; return true; },
                    [&](const ParsedToolCall & tc) -> bool { full_tools.push_back(tc); return true; },
                    nullptr,
                    is_minicpm5);

                RunMetrics m;
                const bool gen_ok = engine.generate_tokens(
                    pbr.tokens, max_tokens, sp, m,
                    [&](int32_t tid, const std::string & piece) -> bool {
                        return parser.feed(tid, piece);
                    },
                    pbr.prefix_ckpt_len);
                if (!gen_ok) {
                    send_json_response(cfd, 500, "Internal Server Error",
                                       "{\"error\":{\"message\":\"Inference failed\"}}");
                    ::close(cfd);
                    return;
                }
                (void) parser.finish();
                const std::string fr = (!full_tools.empty()) ? "tool_calls" : m.finish_reason;

                Json msg = Json::make_obj();
                msg.set("role", Json::make_str("assistant"));
                if (!full_content.empty() || full_tools.empty()) {
                    msg.set("content", Json::make_str(full_content));
                } else {
                    msg.set("content", Json::make_null());
                }
                if (!full_reasoning.empty()) {
                    msg.set("reasoning_content", Json::make_str(full_reasoning));
                }
                if (!full_tools.empty()) {
                    Json tcs = Json::make_arr();
                    for (const auto & tc : full_tools) {
                        Json fn = Json::make_obj();
                        fn.set("name", Json::make_str(tc.name));
                        fn.set("arguments", Json::make_str(tc.arguments_json));
                        Json item = Json::make_obj();
                        item.set("id", Json::make_str(tc.id));
                        item.set("type", Json::make_str("function"));
                        item.set("function", std::move(fn));
                        tcs.arr.push_back(std::move(item));
                    }
                    msg.set("tool_calls", std::move(tcs));
                }

                Json choice = Json::make_obj();
                choice.set("index", Json::make_num(0));
                choice.set("message", std::move(msg));
                choice.set("finish_reason", Json::make_str(fr));
                Json choices = Json::make_arr();
                choices.arr.push_back(std::move(choice));

                Json ptd = Json::make_obj();
                ptd.set("cached_tokens", Json::make_num((double) m.cached_prefix_tokens));
                Json usage = Json::make_obj();
                usage.set("prompt_tokens", Json::make_num((double) m.prompt_tokens));
                usage.set("completion_tokens", Json::make_num((double) m.generated_tokens));
                usage.set("total_tokens", Json::make_num((double) (m.prompt_tokens + m.generated_tokens)));
                usage.set("prompt_tokens_details", std::move(ptd));

                Json timings = Json::make_obj();
                timings.set("prefill_ms", Json::make_num(m.prefill_ms));
                timings.set("prefill_tok_s", Json::make_num(m.prefill_tok_s));
                timings.set("decode_ms", Json::make_num(m.decode_ms));
                timings.set("decode_tok_s", Json::make_num(m.decode_tok_s));

                Json resp = Json::make_obj();
                resp.set("id", Json::make_str(cmpl_id));
                resp.set("object", Json::make_str("chat.completion"));
                resp.set("created", Json::make_num((double) created));
                resp.set("model", Json::make_str(req_model));
                resp.set("choices", std::move(choices));
                resp.set("usage", std::move(usage));
                resp.set("timings", std::move(timings));

                send_json_response(cfd, 200, "OK", json_dump(resp));
                std::fprintf(stderr,
                             "[HTTP] POST %s | prompt=%d (cached=%d) | gen=%d | prefill=%.0f tok/s (%.1f ms) | decode=%.1f tok/s | tools=%zu | finish=%s\n",
                             req.path.c_str(), m.prompt_tokens, m.cached_prefix_tokens, m.generated_tokens,
                             m.prefill_tok_s, m.prefill_ms, m.decode_tok_s, full_tools.size(), fr.c_str());
            }

            ::close(cfd);
            return;
        }

        send_json_response(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not found\"}}");
        ::close(cfd);
    };

    while (!g_stop_server.load(std::memory_order_relaxed)) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        int cfd = ::accept(listen_fd, (sockaddr *) &caddr, &clen);
        if (cfd < 0) continue;
        std::thread(handle_client, cfd).detach();
    }

    ::close(listen_fd);
    std::fprintf(stderr, "\nROCmFPX OpenAI Server stopped cleanly.\n");
    return true;
}

} // namespace rocmfpx
