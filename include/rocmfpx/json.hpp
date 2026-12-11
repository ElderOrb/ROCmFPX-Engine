#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace rocmfpx {

// Minimal zero-dependency RFC-8259 JSON value, parser, and serializer (MIT).
struct Json {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
    Type type = J_NULL;
    bool bval = false;
    double nval = 0.0;
    int64_t ival = 0;
    bool is_int = false;
    std::string sval;
    std::vector<Json> arr;
    std::vector<std::string> keys;
    std::vector<Json> vals;

    static Json make_null() { return Json{}; }
    static Json make_bool(bool v) { Json j; j.type = J_BOOL; j.bval = v; return j; }
    static Json make_num(double v) { Json j; j.type = J_NUM; j.nval = v; j.ival = (int64_t) v; j.is_int = false; return j; }
    static Json make_int(int64_t v) { Json j; j.type = J_NUM; j.nval = (double) v; j.ival = v; j.is_int = true; return j; }
    static Json make_str(std::string s) { Json j; j.type = J_STR; j.sval = std::move(s); return j; }
    static Json make_arr() { Json j; j.type = J_ARR; return j; }
    static Json make_obj() { Json j; j.type = J_OBJ; return j; }

    bool is_null() const { return type == J_NULL; }
    bool is_bool() const { return type == J_BOOL; }
    bool is_num()  const { return type == J_NUM; }
    bool is_str()  const { return type == J_STR; }
    bool is_arr()  const { return type == J_ARR; }
    bool is_obj()  const { return type == J_OBJ; }

    const Json * get(const std::string & k) const {
        if (type != J_OBJ) return nullptr;
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) return &vals[i];
        }
        return nullptr;
    }

    void set(const std::string & k, Json v) {
        if (type != J_OBJ) { type = J_OBJ; keys.clear(); vals.clear(); }
        for (size_t i = 0; i < keys.size(); ++i) {
            if (keys[i] == k) { vals[i] = std::move(v); return; }
        }
        keys.push_back(k);
        vals.push_back(std::move(v));
    }

    std::string str_or(const std::string & k, const std::string & def = "") const {
        const Json * p = get(k);
        return (p && p->is_str()) ? p->sval : def;
    }

    bool bool_or(const std::string & k, bool def = false) const {
        const Json * p = get(k);
        return (p && p->is_bool()) ? p->bval : def;
    }

    double num_or(const std::string & k, double def = 0.0) const {
        const Json * p = get(k);
        return (p && p->is_num()) ? p->nval : def;
    }

    int64_t int_or(const std::string & k, int64_t def = 0) const {
        const Json * p = get(k);
        if (!p || !p->is_num()) return def;
        return p->is_int ? p->ival : (int64_t) std::llround(p->nval);
    }
};

inline void json_append_utf8(std::string & out, uint32_t cp) {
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
        if (c == '"') { out = Json{}; out.type = Json::J_STR; return parse_str(out.sval); }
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
                                json_append_utf8(out, cp);
                            }
                        } else {
                            json_append_utf8(out, u1);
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
        bool has_float_char = false;
        for (const char * p = start; p < end; ++p) {
            if (*p == '.' || *p == 'e' || *p == 'E') { has_float_char = true; break; }
        }
        if (!has_float_char) {
            char * iend = nullptr;
            long long iv = std::strtoll(start, &iend, 10);
            if (iend == end) {
                pos_ = (size_t) (end - s_.c_str());
                out = Json::make_int((int64_t) iv);
                return true;
            }
        }
        pos_ = (size_t) (end - s_.c_str());
        out = Json::make_num(v);
        return true;
    }

    bool parse_arr(Json & out) {
        ++pos_;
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
        ++pos_;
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

inline std::string json_escape_inner(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        const unsigned char c = (unsigned char) s[i];
        if (c < 0x80u) {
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
            ++i;
            continue;
        }
        // Validate UTF-8 multibyte sequences so partial BPE byte-tokens never emit invalid UTF-8 JSON.
        size_t len = 0;
        if (c >= 0xC2u && c <= 0xDFu && i + 1 < n) {
            const unsigned char c1 = (unsigned char) s[i + 1];
            if ((c1 & 0xC0u) == 0x80u) len = 2;
        } else if (c >= 0xE0u && c <= 0xEFu && i + 2 < n) {
            const unsigned char c1 = (unsigned char) s[i + 1];
            const unsigned char c2 = (unsigned char) s[i + 2];
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u &&
                !(c == 0xE0u && c1 < 0xA0u) && !(c == 0xEDu && c1 >= 0xA0u)) {
                len = 3;
            }
        } else if (c >= 0xF0u && c <= 0xF4u && i + 3 < n) {
            const unsigned char c1 = (unsigned char) s[i + 1];
            const unsigned char c2 = (unsigned char) s[i + 2];
            const unsigned char c3 = (unsigned char) s[i + 3];
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u &&
                !(c == 0xF0u && c1 < 0x90u) && !(c == 0xF4u && c1 > 0x8Fu)) {
                len = 4;
            }
        }
        if (len > 0) {
            out.append(s, i, len);
            i += len;
        } else {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
            out += buf;
            ++i;
        }
    }
    return out;
}

inline std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 18);
    out.push_back('"');
    out += json_escape_inner(s);
    out.push_back('"');
    return out;
}

inline std::string json_dump(const Json & j) {
    switch (j.type) {
        case Json::J_NULL: return "null";
        case Json::J_BOOL: return j.bval ? "true" : "false";
        case Json::J_NUM: {
            if (j.is_int) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%lld", (long long) j.ival);
                return buf;
            }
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

} // namespace rocmfpx
