#include "rocmfpx/gguf.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>

namespace rocmfpx {

namespace {

// Standard GPT-2 byte-to-unicode mapping (used by Qwen2/3/3.5/4, Llama3, GPT-2 BPE tokenizers).
void build_gpt2_byte_tables(std::string byte_to_utf8[256],
                            std::unordered_map<std::string, uint8_t> & utf8_to_byte) {
    std::vector<int> bs;
    for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
    for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
    for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    auto cp_to_utf8 = [](int cp) -> std::string {
        std::string s;
        if (cp < 0x80) {
            s.push_back((char) cp);
        } else if (cp < 0x800) {
            s.push_back((char) (0xC0 | (cp >> 6)));
            s.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            s.push_back((char) (0xE0 | (cp >> 12)));
            s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            s.push_back((char) (0x80 | (cp & 0x3F)));
        }
        return s;
    };
    for (size_t i = 0; i < bs.size(); ++i) {
        std::string u = cp_to_utf8(cs[i]);
        byte_to_utf8[bs[i]] = u;
        utf8_to_byte[u]     = (uint8_t) bs[i];
    }
}

struct Reader {
    const uint8_t * data = nullptr;
    size_t          size = 0;
    size_t          pos  = 0;

    bool ok(size_t n) const { return pos + n <= size; }

    template <typename T>
    bool read(T & out) {
        if (!ok(sizeof(T))) return false;
        std::memcpy(&out, data + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string & out) {
        uint64_t len = 0;
        if (!read(len) || !ok(len)) return false;
        out.assign((const char *) (data + pos), (size_t) len);
        pos += (size_t) len;
        return true;
    }

    bool skip(size_t n) {
        if (!ok(n)) return false;
        pos += n;
        return true;
    }
};

enum GgufValType : uint32_t {
    GGUF_UINT8   = 0,
    GGUF_INT8    = 1,
    GGUF_UINT16  = 2,
    GGUF_INT16   = 3,
    GGUF_UINT32  = 4,
    GGUF_INT32   = 5,
    GGUF_FLOAT32 = 6,
    GGUF_BOOL    = 7,
    GGUF_STRING  = 8,
    GGUF_ARRAY   = 9,
    GGUF_UINT64  = 10,
    GGUF_INT64   = 11,
    GGUF_FLOAT64 = 12,
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case GGUF_UINT8: case GGUF_INT8: case GGUF_BOOL: return 1;
        case GGUF_UINT16: case GGUF_INT16: return 2;
        case GGUF_UINT32: case GGUF_INT32: case GGUF_FLOAT32: return 4;
        case GGUF_UINT64: case GGUF_INT64: case GGUF_FLOAT64: return 8;
        default: return 0;
    }
}

bool read_scalar_u64(Reader & r, uint32_t t, uint64_t & out) {
    switch (t) {
        case GGUF_UINT8:  { uint8_t  v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT8:   { int8_t   v; if (!r.read(v)) return false; out = (uint64_t) (int64_t) v; return true; }
        case GGUF_UINT16: { uint16_t v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT16:  { int16_t  v; if (!r.read(v)) return false; out = (uint64_t) (int64_t) v; return true; }
        case GGUF_UINT32: { uint32_t v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT32:  { int32_t  v; if (!r.read(v)) return false; out = (uint64_t) (int64_t) v; return true; }
        case GGUF_UINT64: { uint64_t v; if (!r.read(v)) return false; out = v; return true; }
        case GGUF_INT64:  { int64_t  v; if (!r.read(v)) return false; out = (uint64_t) v; return true; }
        case GGUF_BOOL:   { uint8_t  v; if (!r.read(v)) return false; out = v != 0 ? 1 : 0; return true; }
        default: return false;
    }
}

bool read_scalar_f64(Reader & r, uint32_t t, double & out) {
    if (t == GGUF_FLOAT32) { float v; if (!r.read(v)) return false; out = v; return true; }
    if (t == GGUF_FLOAT64) { double v; if (!r.read(v)) return false; out = v; return true; }
    uint64_t u = 0;
    if (!read_scalar_u64(r, t, u)) return false;
    out = (double) u;
    return true;
}

bool skip_val(Reader & r, uint32_t t) {
    const size_t sz = scalar_size(t);
    if (sz > 0) return r.skip(sz);
    if (t == GGUF_STRING) {
        std::string s;
        return r.read_string(s);
    }
    if (t == GGUF_ARRAY) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r.read(et) || !r.read(cnt)) return false;
        const size_t esz = scalar_size(et);
        if (esz > 0) return r.skip((size_t) cnt * esz);
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_val(r, et)) return false;
        }
        return true;
    }
    return false;
}

} // namespace

void SimpleTokenizer::init_from_vocab(std::vector<std::string> tokens,
                                      std::vector<std::string> merges,
                                      int32_t bos, int32_t eos, bool byte_level,
                                      std::vector<uint8_t> special_flags) {
    id_to_token      = std::move(tokens);
    token_is_special = std::move(special_flags);
    bos_id           = bos;
    eos_id           = eos;
    is_byte_level    = byte_level;
    token_to_id.clear();
    token_to_id.reserve(id_to_token.size() * 2);
    for (size_t i = 0; i < id_to_token.size(); ++i) {
        token_to_id.emplace(id_to_token[i], (int32_t) i);
    }
    merge_ranks.clear();
    merge_ranks.reserve(merges.size() * 2);
    for (size_t i = 0; i < merges.size(); ++i) {
        merge_ranks.emplace(merges[i], (int32_t) i);
    }
}

int32_t SimpleTokenizer::find_token_id(const std::string & tok) const {
    auto it = token_to_id.find(tok);
    return (it != token_to_id.end()) ? it->second : -1;
}

std::vector<int32_t> SimpleTokenizer::encode(const std::string & text, bool add_special, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_special && bos_id >= 0) {
        out.push_back(bos_id);
    }
    if (text.empty()) return out;

    static std::once_flag tables_once;
    static std::string b2u[256];
    static std::unordered_map<std::string, uint8_t> u2b;
    std::call_once(tables_once, [&]() { build_gpt2_byte_tables(b2u, u2b); });

    // Match special control tokens (Qwen4 & MiniCPM5 chat/thinking/tool tokens) verbatim when parse_special is enabled!
    static const char * kSpecials[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"
    };
    static const char * kTypedSpecials[] = {
        "<s>", "</s>", "<tools>", "</tools>", "<function", "</function>", "<param", "</param>"
    };
    std::vector<std::pair<std::string, int32_t>> specials;
    if (parse_special) {
        for (const char * sp : kSpecials) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end()) specials.emplace_back(sp, it->second);
        }
        for (const char * sp : kTypedSpecials) {
            auto it = token_to_id.find(sp);
            if (it != token_to_id.end() &&
                (size_t) it->second < token_is_special.size() &&
                token_is_special[(size_t) it->second] != 0) {
                specials.emplace_back(sp, it->second);
            }
        }
    }

    auto encode_plain = [&](const std::string & seg) {
        if (seg.empty()) return;
        // Encode byte-level GPT-2 BPE word-by-word (grouping indentation spaces & newlines cleanly).
        std::vector<std::string> chunks;
        size_t i = 0;
        while (i < seg.size()) {
            size_t j = i + 1;
            if (seg[i] == '\n' || seg[i] == '\r') {
                while (j < seg.size() && (seg[j] == '\n' || seg[j] == '\r')) ++j;
            } else if (seg[i] == ' ' && j < seg.size() && seg[j] == ' ') {
                while (j < seg.size() && seg[j] == ' ') ++j;
                // Keep final space attached to the following word (matching GPT-2/Qwen BPE) when not at EOL.
                if (j < seg.size() && seg[j] != '\n' && seg[j] != '\r' && (j - i) > 1) --j;
            } else {
                while (j < seg.size() && seg[j] != ' ' && seg[j] != '\n' && seg[j] != '\r') ++j;
            }
            chunks.push_back(seg.substr(i, j - i));
            i = j;
        }

        for (const std::string & ch : chunks) {
            std::vector<std::string> syms;
            if (is_byte_level) {
                syms.reserve(ch.size());
                for (unsigned char c : ch) syms.push_back(b2u[c]);
            } else {
                for (size_t p = 0; p < ch.size(); ++p) syms.push_back(ch.substr(p, 1));
            }

            // Iterative BPE merges using GGUF merge table.
            while (syms.size() >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t  best_idx  = syms.size();
                for (size_t k = 0; k + 1 < syms.size(); ++k) {
                    std::string pair = syms[k] + " " + syms[k + 1];
                    auto it = merge_ranks.find(pair);
                    if (it != merge_ranks.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx  = k;
                    }
                }
                if (best_idx == syms.size()) break;
                syms[best_idx] += syms[best_idx + 1];
                syms.erase(syms.begin() + best_idx + 1);
            }

            for (const std::string & s : syms) {
                auto it = token_to_id.find(s);
                if (it != token_to_id.end()) {
                    out.push_back(it->second);
                } else {
                    // Fallback byte-by-byte
                    for (unsigned char c : s) {
                        auto bit = token_to_id.find(b2u[c]);
                        if (bit != token_to_id.end()) out.push_back(bit->second);
                    }
                }
            }
        }
    };

    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto & sp : specials) {
            size_t f = text.find(sp.first, pos);
            if (f != std::string::npos && (f < best_pos || (f == best_pos && sp.first.size() > best_len))) {
                best_pos = f;
                best_len = sp.first.size();
                best_id  = sp.second;
            }
        }
        if (best_pos == std::string::npos) {
            encode_plain(text.substr(pos));
            break;
        }
        if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos));
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::string SimpleTokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t) id >= id_to_token.size()) return "";
    const std::string & tok = id_to_token[id];
    if (!is_byte_level) {
        // SentencePiece U+2581 space replacement
        std::string res;
        for (size_t i = 0; i < tok.size(); ) {
            if (i + 2 < tok.size() && (uint8_t) tok[i] == 0xE2 && (uint8_t) tok[i + 1] == 0x96 && (uint8_t) tok[i + 2] == 0x81) {
                res.push_back(' ');
                i += 3;
            } else {
                res.push_back(tok[i++]);
            }
        }
        return res;
    }

    static std::once_flag dec_once;
    static std::string b2u[256];
    static std::unordered_map<std::string, uint8_t> u2b;
    std::call_once(dec_once, [&]() { build_gpt2_byte_tables(b2u, u2b); });

    std::string bytes;
    for (size_t i = 0; i < tok.size(); ) {
        unsigned char c = (unsigned char) tok[i];
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > tok.size()) len = 1;
        std::string ch = tok.substr(i, len);
        auto it = u2b.find(ch);
        if (it != u2b.end()) {
            bytes.push_back((char) it->second);
        } else {
            bytes.append(ch);
        }
        i += len;
    }
    return bytes;
}

std::string SimpleTokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) {
        if (id == eos_id) break;
        out += decode_token(id);
    }
    return out;
}

GgufFile::~GgufFile() {
    close();
}

void GgufFile::close() {
    if (mmap_base_ && mmap_base_ != MAP_FAILED) {
        munmap(mmap_base_, file_size_);
    }
    mmap_base_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    tensors_.clear();
    tensor_index_.clear();
}

bool GgufFile::open(const std::string & path, bool use_mmap) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        std::fprintf(stderr, "rocmfpx: failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        close();
        return false;
    }
    file_size_ = (size_t) st.st_size;

    // Always mmap header (and whole file when use_mmap == true) for fast zero-copy parsing.
    size_t map_len = use_mmap ? file_size_ : std::min<size_t>(file_size_, 128ull * 1024 * 1024);
    mmap_base_ = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mmap_base_ == MAP_FAILED) {
        mmap_base_ = nullptr;
        close();
        return false;
    }

    Reader r{ (const uint8_t *) mmap_base_, map_len, 0 };
    char magic[4];
    if (!r.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "rocmfpx: invalid GGUF magic in %s\n", path.c_str());
        close();
        return false;
    }
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(ver) || !r.read(n_tensors) || !r.read(n_kv)) {
        close();
        return false;
    }

    uint64_t alignment = 32;
    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, double>   kv_f64;
    std::unordered_map<std::string, std::string> kv_str;
    std::vector<uint32_t> had_widths;
    std::vector<int8_t>   had_signs;
    std::vector<std::string> had_weights;
    std::vector<uint8_t>  recr_flags;
    std::vector<uint64_t> ple_layers;
    std::vector<uint64_t> ple_mults;
    std::vector<uint64_t> ple_offsets;
    std::vector<uint64_t> ple_vocabs;
    std::vector<std::string> vocab_tokens;
    std::vector<uint8_t>     vocab_special_flags;
    std::vector<std::string> vocab_merges;
    std::string tok_model;

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_string(key) || !r.read(vt)) {
            close();
            return false;
        }
        if (vt == GGUF_STRING) {
            std::string v;
            if (!r.read_string(v)) { close(); return false; }
            if (key == "general.architecture") cfg_.architecture = v;
            else if (key == "general.name") cfg_.name = v;
            else if (key == "tokenizer.ggml.model") tok_model = v;
            else kv_str[key] = std::move(v);
        } else if (vt == GGUF_FLOAT32 || vt == GGUF_FLOAT64) {
            double v = 0.0;
            if (!read_scalar_f64(r, vt, v)) { close(); return false; }
            kv_f64[key] = v;
        } else if (scalar_size(vt) > 0) {
            uint64_t v = 0;
            if (!read_scalar_u64(r, vt, v)) { close(); return false; }
            if (key == "general.alignment") alignment = v;
            else kv_u64[key] = v;
        } else if (vt == GGUF_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt)) { close(); return false; }

            if (key == "tokenizer.ggml.tokens" && et == GGUF_STRING) {
                vocab_tokens.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_string(vocab_tokens[j])) { close(); return false; }
                }
            } else if (key == "tokenizer.ggml.token_type") {
                vocab_special_flags.resize((size_t) cnt, 0);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t tt = 0;
                    if (!read_scalar_u64(r, et, tt)) { close(); return false; }
                    vocab_special_flags[(size_t) j] = (tt == 3 || tt == 4) ? 1 : 0;
                }
            } else if (key == "tokenizer.ggml.merges" && et == GGUF_STRING) {
                vocab_merges.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_string(vocab_merges[j])) { close(); return false; }
                }
            } else if (key == "prism.hadamard.sign_widths") {
                had_widths.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    had_widths[j] = (uint32_t) u;
                }
            } else if (key == "prism.hadamard.sign_values") {
                had_signs.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    had_signs[j] = (int8_t) (int64_t) u;
                }
            } else if (key == "prism.hadamard.weight_names" && et == GGUF_STRING) {
                had_weights.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_string(had_weights[j])) { close(); return false; }
                }
            } else if (key.find(".attention.recurrent_layers") != std::string::npos) {
                recr_flags.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    recr_flags[j] = (uint8_t) (u != 0 ? 1 : 0);
                }
            } else if (key.find(".expert_feed_forward_length") != std::string::npos && cnt > 0) {
                for (uint64_t j = 0; j < cnt; ++j) {
                    uint64_t u = 0;
                    if (!read_scalar_u64(r, et, u)) { close(); return false; }
                    if (j == 0) kv_u64[key] = u;
                }
            } else if (key.find(".ple.layers") != std::string::npos) {
                ple_layers.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_layers[j])) { close(); return false; }
                }
            } else if (key.find(".ple.layer_multipliers") != std::string::npos) {
                ple_mults.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_mults[j])) { close(); return false; }
                }
            } else if (key.find(".ple.head_offsets") != std::string::npos) {
                ple_offsets.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_offsets[j])) { close(); return false; }
                }
            } else if (key.find(".ple.head_vocab_sizes") != std::string::npos) {
                ple_vocabs.resize((size_t) cnt);
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_scalar_u64(r, et, ple_vocabs[j])) { close(); return false; }
                }
            } else {
                const size_t esz = scalar_size(et);
                if (esz > 0) {
                    if (!r.skip((size_t) cnt * esz)) { close(); return false; }
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) {
                        if (!skip_val(r, et)) { close(); return false; }
                    }
                }
            }
        } else {
            if (!skip_val(r, vt)) { close(); return false; }
        }
    }

    // Parse tensor descriptors.
    tensors_.resize((size_t) n_tensors);
    tensor_index_.reserve((size_t) n_tensors * 2);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        auto & ti = tensors_[i];
        if (!r.read_string(ti.name) || !r.read(ti.n_dims)) { close(); return false; }
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
            uint64_t v = 1;
            if (!r.read(v)) { close(); return false; }
            ti.ne[d] = (int64_t) v;
        }
        uint32_t t_raw = 0;
        if (!r.read(t_raw) || !r.read(ti.rel_offset)) { close(); return false; }
        ti.type = (TensorType) t_raw;
        const size_t n_rows = (size_t) (ti.ne[1] * ti.ne[2] * ti.ne[3]);
        ti.nbytes = row_nbytes(ti.type, ti.ne[0]) * n_rows;
        tensor_index_[ti.name] = (size_t) i;
    }

    data_offset_ = (r.pos + alignment - 1) & ~(alignment - 1);
    for (auto & ti : tensors_) {
        ti.abs_offset = data_offset_ + ti.rel_offset;
    }

    // Populate universal ModelConfig from ${arch}.* keys.
    const std::string p = cfg_.architecture + ".";
    auto get_u = [&](const std::string & k, uint32_t def = 0) -> uint32_t {
        auto it = kv_u64.find(k);
        return it != kv_u64.end() ? (uint32_t) it->second : def;
    };
    auto get_f = [&](const std::string & k, float def = 0.0f) -> float {
        auto it = kv_f64.find(k);
        return it != kv_f64.end() ? (float) it->second : def;
    };

    cfg_.n_layer_all   = get_u(p + "block_count", 0);
    cfg_.n_layer_nextn = get_u(p + "nextn_predict_layers", 0);
    cfg_.n_layer       = cfg_.n_layer_all > cfg_.n_layer_nextn ? (cfg_.n_layer_all - cfg_.n_layer_nextn) : cfg_.n_layer_all;
    cfg_.n_ctx_train   = get_u(p + "context_length", 4096);
    cfg_.n_embd        = get_u(p + "embedding_length", 0);
    cfg_.n_ff          = get_u(p + "feed_forward_length", 0);
    cfg_.n_head        = get_u(p + "attention.head_count", 0);
    cfg_.n_head_kv     = get_u(p + "attention.head_count_kv", cfg_.n_head);
    cfg_.head_dim_k    = get_u(p + "attention.key_length", cfg_.n_head > 0 ? cfg_.n_embd / cfg_.n_head : 0);
    cfg_.head_dim_v    = get_u(p + "attention.value_length", cfg_.head_dim_k);
    cfg_.rope_dim      = get_u(p + "rope.dimension_count", cfg_.head_dim_k);
    cfg_.rope_freq_base = get_f(p + "rope.freq_base", 10000.0f);
    cfg_.rms_eps       = get_f(p + "attention.layer_norm_rms_epsilon", 1e-6f);

    cfg_.n_expert          = get_u(p + "expert_count", 0);
    cfg_.n_expert_used     = get_u(p + "expert_used_count", 0);
    cfg_.n_ff_exp          = get_u(p + "expert_feed_forward_length", 0);
    cfg_.n_ff_shexp        = get_u(p + "expert_shared_feed_forward_length", 0);
    cfg_.moe_routed_scale  = get_f(p + "expert_weights_scale", 1.0f);
    cfg_.moe_norm_topk_prob = kv_u64.count(p + "expert_weights_norm") ? (kv_u64[p + "expert_weights_norm"] != 0) : true;
    const uint32_t gating_func = get_u(p + "expert_gating_func", 0);
    cfg_.moe_use_sigmoid   = (gating_func == 2) || (cfg_.architecture == "minicpm5_moe");

    cfg_.ssm_conv_kernel = get_u(p + "ssm.conv_kernel", 0);
    cfg_.ssm_state_size  = get_u(p + "ssm.state_size", 0);
    cfg_.ssm_group_count = get_u(p + "ssm.group_count", 0);
    cfg_.ssm_dt_rank     = get_u(p + "ssm.time_step_rank", 0);
    cfg_.ssm_inner_size  = get_u(p + "ssm.inner_size", 0);
    cfg_.full_attn_interval = get_u(p + "full_attention_interval", 0);
    cfg_.hc_count        = get_u(p + "hyper_connection.count", 1);
    cfg_.hc_low_rank     = get_u(p + "hyper_connection.low_rank", 0);

    // PLE (Per-Layer Embeddings) n-gram hash table metadata
    if (!ple_layers.empty()) {
        cfg_.ple_layer           = (int32_t) ple_layers[0];
        cfg_.ple_ngram_size      = get_u(p + "ple.ngram_size", 0);
        cfg_.ple_heads_per_ngram = get_u(p + "ple.heads_per_ngram", 0);
        cfg_.ple_n_heads         = cfg_.ple_ngram_size >= 2 ? (cfg_.ple_ngram_size - 1) * cfg_.ple_heads_per_ngram : 0;
        cfg_.ple_head_dim        = get_u(p + "embedding_length_per_layer_input", 0);
        cfg_.ple_conv_kernel     = get_u(p + "ple.conv_kernel", 0);
        cfg_.ple_eos_token_id    = (int32_t) get_u(p + "ple.eos_token_id", 0);
        cfg_.ple_multipliers     = std::move(ple_mults);
        cfg_.ple_head_offsets    = std::move(ple_offsets);
        cfg_.ple_head_vocab_sizes = std::move(ple_vocabs);
    }

    cfg_.is_recurrent.assign(cfg_.n_layer_all, 0);
    if (!recr_flags.empty()) {
        for (size_t i = 0; i < std::min(recr_flags.size(), cfg_.is_recurrent.size()); ++i) {
            cfg_.is_recurrent[i] = recr_flags[i];
        }
    } else if (cfg_.ssm_inner_size > 0 && cfg_.full_attn_interval > 0) {
        for (uint32_t i = 0; i < cfg_.n_layer; ++i) {
            cfg_.is_recurrent[i] = ((i + 1) % cfg_.full_attn_interval != 0) ? 1 : 0;
        }
    }

    // Prism Hadamard-256 sign vectors.
    cfg_.hadamard_block_size = get_u("prism.hadamard.block_size", 0);
    size_t sign_off = 0;
    for (uint32_t w : had_widths) {
        if (sign_off + w <= had_signs.size()) {
            cfg_.hadamard_signs[w] = std::vector<int8_t>(had_signs.begin() + sign_off, had_signs.begin() + sign_off + w);
            sign_off += w;
        }
    }
    for (const auto & wn : had_weights) {
        cfg_.hadamard_weights.insert(wn);
    }

    // Infer vocab size, tied embeddings, and attention gate directly from tensor shapes.
    if (const auto * te = find_tensor("token_embd.weight")) {
        cfg_.n_vocab = (uint32_t) te->ne[1];
    } else if (!vocab_tokens.empty()) {
        cfg_.n_vocab = (uint32_t) vocab_tokens.size();
    }
    cfg_.tied_embeddings = (find_tensor("output.weight") == nullptr);

    // Detect Qwen3.5/Qwen4 joint Q+gate projection OR MiniCPM5 separate attn_gate.weight,
    // and infer n_ff_shexp / sigmoid exp_probs_b routing directly from tensors if omitted in KV!
    for (uint32_t il = 0; il < cfg_.n_layer; ++il) {
        const std::string lp = "blk." + std::to_string(il) + ".";
        if (!cfg_.is_recurrent[il]) {
            if (!cfg_.has_attn_gate) {
                if (const auto * wq = find_tensor(lp + "attn_q.weight")) {
                    cfg_.has_attn_gate = (wq->ne[1] == (int64_t) (cfg_.n_head * cfg_.head_dim_k * 2));
                }
            }
            if (!cfg_.has_sep_attn_gate && find_tensor(lp + "attn_gate.weight") != nullptr) {
                cfg_.has_sep_attn_gate = true;
            }
        }
        if (cfg_.n_ff_shexp == 0) {
            if (const auto * sh = find_tensor(lp + "ffn_gate_shexp.weight")) {
                cfg_.n_ff_shexp = (uint32_t) sh->ne[1];
            }
        }
        if (!cfg_.moe_use_sigmoid && find_tensor(lp + "exp_probs_b.bias") != nullptr) {
            cfg_.moe_use_sigmoid = true;
        }
    }

    cfg_.bos_token_id = kv_u64.count("tokenizer.ggml.bos_token_id") ? (int32_t) kv_u64["tokenizer.ggml.bos_token_id"] : -1;
    cfg_.eos_token_id = kv_u64.count("tokenizer.ggml.eos_token_id") ? (int32_t) kv_u64["tokenizer.ggml.eos_token_id"] : -1;
    cfg_.pad_token_id = kv_u64.count("tokenizer.ggml.padding_token_id") ? (int32_t) kv_u64["tokenizer.ggml.padding_token_id"] : -1;
    cfg_.add_bos      = kv_u64.count("tokenizer.ggml.add_bos_token") && kv_u64["tokenizer.ggml.add_bos_token"] != 0;

    // Gemma stores (w - 1) in GGUF; Qwen3.5/Qwen4 store full w (already +1 baked by llama.cpp converter).
    cfg_.rms_weight_plus1 = false;

    const bool byte_level = (tok_model == "gpt2");
    tok_.init_from_vocab(std::move(vocab_tokens), std::move(vocab_merges), cfg_.bos_token_id, cfg_.eos_token_id,
                         byte_level, std::move(vocab_special_flags));

    if (!use_mmap && mmap_base_) {
        munmap(mmap_base_, map_len);
        mmap_base_ = nullptr;
    }
    return true;
}

const GgufTensorInfo * GgufFile::find_tensor(const std::string & name) const {
    auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
}

const void * GgufFile::mapped_ptr(const GgufTensorInfo & ti) const {
    if (!mmap_base_) return nullptr;
    if (ti.abs_offset + ti.nbytes > file_size_) return nullptr;
    return (const uint8_t *) mmap_base_ + ti.abs_offset;
}

bool GgufFile::read_slice(uint64_t abs_off, void * dst, size_t nbytes) const {
    if (mmap_base_ && abs_off + nbytes <= file_size_) {
        std::memcpy(dst, (const uint8_t *) mmap_base_ + abs_off, nbytes);
        return true;
    }
    uint8_t * out = (uint8_t *) dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n = ::pread(fd_, out + done, nbytes - done, (off_t) (abs_off + done));
        if (n <= 0) return false;
        done += (size_t) n;
    }
    return true;
}

} // namespace rocmfpx
