#include "rocmfpx/speculative.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_map>

namespace rocmfpx {

SpecMode parse_spec_mode(const std::string & raw) {
    std::string s = raw;
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    if (s == "none" || s == "off")                return SpecMode::NONE;
    if (s == "mtp")                               return SpecMode::MTP;
    if (s == "mtp-greedy" || s == "mtp_greedy")   return SpecMode::MTP_GREEDY;
    if (s == "dflash")                            return SpecMode::DFLASH;
    if (s == "dflash2")                           return SpecMode::DFLASH2;
    if (s == "dspark")                            return SpecMode::DSPARK;
    if (s == "ngram" || s == "ngram-simple")      return SpecMode::NGRAM;
    if (s == "hybrid")                            return SpecMode::HYBRID;
    return SpecMode::NONE;
}

SpeculativeEngine::SpeculativeEngine(const SpecConfig & cfg)
    : cfg_(cfg), rng_(cfg.seed) {}

void SpeculativeEngine::reset() {
    stats_ = SpecStats{};
    rng_.seed(cfg_.seed);
}

// Longest-suffix-first n-gram matching with RDNA4 WMMA tile-aligned bucket snapping ({3,7,15,31}).
std::vector<int32_t> SpeculativeEngine::ngram_suffix_search(const std::vector<int32_t> & history,
                                                            int32_t last_token,
                                                            int min_n,
                                                            int max_m) {
    std::vector<int32_t> out;
    const size_t cur_len = history.size();
    if (min_n <= 0 || max_m <= 0 || cur_len <= (size_t) min_n) {
        return out;
    }

    const size_t n = (size_t) min_n;
    std::vector<int32_t> pat;
    pat.reserve(n);
    for (size_t i = cur_len - n + 1; i < cur_len; ++i) pat.push_back(history[i]);
    pat.push_back(last_token);

    const size_t suffix_start = cur_len - n + 1;
    constexpr size_t max_ext_limit = 16;

    bool   found     = false;
    size_t match_pos = 0;
    size_t best_len  = 0;

    for (size_t j = cur_len - n; j-- > 0; ) {
        bool ok = true;
        for (size_t k = 0; k < n; ++k) {
            if (history[j + k] != pat[k]) { ok = false; break; }
        }
        if (ok) {
            size_t ext = 0;
            const size_t max_ext = std::min({ max_ext_limit, j, suffix_start });
            while (ext < max_ext && history[j - 1 - ext] == history[suffix_start - 1 - ext]) {
                ++ext;
            }
            const size_t total_len = n + ext;
            if (!found || total_len > best_len) {
                found     = true;
                match_pos = j;
                best_len  = total_len;
                if (ext == max_ext_limit) break;
            }
        }
    }
    if (!found) return out;

    size_t copy_max = std::min((size_t) max_m, cur_len - (match_pos + n));
    if (copy_max < std::min((size_t) min_n, (size_t) max_m)) return out;

    // Snap truncated tail matches to clean tile-aligned buckets ({3, 7, 12, 15, 31}) so
    // code-edit N-gram bursts emit K=12..15 tokens/round while keeping verify HIP Graph count minimal!
    if (copy_max < (size_t) max_m && max_m >= 7) {
        if (copy_max >= 31)      copy_max = 31;
        else if (copy_max >= 15) copy_max = 15;
        else if (copy_max >= 12) copy_max = 12;
        else if (copy_max >= 7)  copy_max = 7;
        else if (copy_max >= 3)  copy_max = 3;
        else return out;
    }

    out.reserve(copy_max);
    for (size_t k = 0; k < copy_max; ++k) {
        out.push_back(history[match_pos + n + k]);
    }
    return out;
}

std::vector<int32_t> SpeculativeEngine::fallback_block_propose(const std::vector<int32_t> & history,
                                                               int32_t last_token,
                                                               int width) const {
    // Relaxed suffix continuation (tries n = 4, 3, 2, 1) to populate a parallel block draft
    // when an external DFlash2/MTP neural drafter checkpoint is not loaded.
    for (int n = std::min(4, cfg_.ngram_n + 1); n >= 1; --n) {
        if (history.size() <= (size_t) n) continue;
        std::vector<int32_t> cand = ngram_suffix_search(history, last_token, n, width);
        if (!cand.empty()) return cand;
    }
    return {};
}

DraftProposal SpeculativeEngine::propose(const std::vector<int32_t> & history, int32_t last_token) {
    DraftProposal prop;
    if (cfg_.mode == SpecMode::NONE) {
        return prop;
    }

    auto fill_linear_parents = [&](DraftProposal & p) {
        p.parent_idx.resize(p.tokens.size());
        for (size_t i = 0; i < p.tokens.size(); ++i) p.parent_idx[i] = (int32_t) i - 1;
        p.is_tree = false;
    };

    if (cfg_.mode == SpecMode::NGRAM || cfg_.mode == SpecMode::HYBRID) {
        auto ng = ngram_suffix_search(history, last_token, cfg_.ngram_n, cfg_.ngram_m);
        if (!ng.empty()) {
            prop.tokens = std::move(ng);
            prop.draft_probs.assign(prop.tokens.size(), 1.0f);
            prop.source = SpecMode::NGRAM;
            fill_linear_parents(prop);
            ++stats_.ngram_hits;
            return prop;
        }
        if (cfg_.mode == SpecMode::NGRAM) return prop;
    }

    const SpecMode active = (cfg_.mode == SpecMode::HYBRID) ? cfg_.fallback_mode : cfg_.mode;

    if (active == SpecMode::MTP || active == SpecMode::MTP_GREEDY) {
        const bool greedy = (active == SpecMode::MTP_GREEDY || cfg_.temperature <= 0.0f);
        if (hook_ && hook_->draft_linear(history, last_token, cfg_.draft_len, greedy, prop.tokens, prop.draft_probs)) {
            prop.source = active;
            fill_linear_parents(prop);
            ++stats_.neural_proposals;
            return prop;
        }
        // Fallback suffix continuation if no draft checkpoint is attached.
        prop.tokens = fallback_block_propose(history, last_token, cfg_.draft_len);
        prop.draft_probs.assign(prop.tokens.size(), 1.0f);
        prop.source = active;
        fill_linear_parents(prop);
        return prop;
    }

    if (active == SpecMode::DFLASH || active == SpecMode::DFLASH2) {
        const int steps = (active == SpecMode::DFLASH2) ? 1 : std::max(2, cfg_.diffusion_steps);
        if (hook_ && hook_->draft_block_parallel(history, last_token, cfg_.block_size, steps, prop.tokens, prop.draft_probs)) {
            prop.source = active;
            fill_linear_parents(prop);
            ++stats_.neural_proposals;
            return prop;
        }
        prop.tokens = fallback_block_propose(history, last_token, cfg_.block_size);
        prop.draft_probs.assign(prop.tokens.size(), 1.0f);
        prop.source = active;
        fill_linear_parents(prop);
        return prop;
    }

    if (active == SpecMode::DSPARK) {
        if (hook_ && hook_->draft_tree(history, last_token, cfg_.tree_width, cfg_.tree_branches,
                                       prop.tokens, prop.parent_idx, prop.draft_probs)) {
            prop.source  = SpecMode::DSPARK;
            prop.is_tree = true;
            ++stats_.neural_proposals;
            return prop;
        }
        // Build a compact suffix-guided linear/branching DSpark proposal.
        prop.tokens = fallback_block_propose(history, last_token, cfg_.tree_width);
        prop.draft_probs.assign(prop.tokens.size(), 1.0f);
        prop.source = SpecMode::DSPARK;
        fill_linear_parents(prop);
        return prop;
    }

    return prop;
}

SpecVerifyResult SpeculativeEngine::verify(const DraftProposal & prop,
                                           const std::vector<int32_t> & target_argmax,
                                           const std::vector<float> * target_probs_of_draft,
                                           const std::vector<int32_t> * target_resampled) {
    SpecVerifyResult res;
    const int K = (int) prop.tokens.size();
    res.n_drafted = K;
    ++stats_.rounds;
    stats_.total_drafted += (uint64_t) K;

    if (K == 0 || target_argmax.empty()) {
        if (!target_argmax.empty()) {
            res.accepted_tokens.push_back(target_argmax[0]);
            stats_.total_emitted += 1;
        }
        return res;
    }

    // Tree verification path (DSpark): walk from root (-1) picking matching child at each depth.
    if (prop.is_tree && prop.parent_idx.size() == prop.tokens.size()) {
        int cur_node = -1; // -1 maps to target_argmax[0]; node i maps to target_argmax[i + 1]
        while (true) {
            const int32_t target_next = target_argmax[cur_node + 1];
            int matched_child = -1;
            for (int i = 0; i < K; ++i) {
                if (prop.parent_idx[i] == cur_node && prop.tokens[i] == target_next) {
                    matched_child = i;
                    break;
                }
            }
            if (matched_child >= 0) {
                res.accepted_tokens.push_back(prop.tokens[matched_child]);
                ++res.n_accepted;
                cur_node = matched_child;
            } else {
                // Append the corrected/bonus token from target and stop.
                res.accepted_tokens.push_back(target_next);
                break;
            }
        }
        stats_.total_accepted += (uint64_t) res.n_accepted;
        stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
        return res;
    }

    // Linear chain verification (MTP, MTP-Greedy, DFlash, DFlash2, Ngram, Hybrid).
    const bool stochastic = (cfg_.mode == SpecMode::MTP && cfg_.temperature > 0.0f &&
                             target_probs_of_draft != nullptr && target_resampled != nullptr &&
                             target_probs_of_draft->size() >= (size_t) K &&
                             target_resampled->size() >= (size_t) (K + 1));

    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    for (int i = 0; i < K; ++i) {
        if (!stochastic) {
            if (prop.tokens[i] == target_argmax[i]) {
                res.accepted_tokens.push_back(prop.tokens[i]);
                ++res.n_accepted;
            } else {
                res.accepted_tokens.push_back(target_argmax[i]);
                res.rewind_from = i;
                stats_.total_accepted += (uint64_t) res.n_accepted;
                stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
                return res;
            }
        } else {
            const float p_t = (*target_probs_of_draft)[i];
            const float p_d = std::max(1e-8f, i < (int) prop.draft_probs.size() ? prop.draft_probs[i] : 1.0f);
            const float accept_prob = std::min(1.0f, p_t / p_d);
            if (u01(rng_) < accept_prob) {
                res.accepted_tokens.push_back(prop.tokens[i]);
                ++res.n_accepted;
            } else {
                res.accepted_tokens.push_back((*target_resampled)[i]);
                res.rewind_from = i;
                stats_.total_accepted += (uint64_t) res.n_accepted;
                stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
                return res;
            }
        }
    }

    // All K drafts accepted -> append the bonus token predicted after draft[K-1]!
    const int32_t bonus = stochastic ? (*target_resampled)[K] : target_argmax[K];
    res.accepted_tokens.push_back(bonus);
    res.rewind_from = K;
    stats_.total_accepted += (uint64_t) res.n_accepted;
    stats_.total_emitted  += (uint64_t) res.accepted_tokens.size();
    return res;
}

} // namespace rocmfpx
