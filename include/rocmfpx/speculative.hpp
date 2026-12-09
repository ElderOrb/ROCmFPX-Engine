#pragma once

#include "types.hpp"

#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace rocmfpx {

// Unified speculative decoding strategy selector.
enum class SpecMode : uint8_t {
    NONE       = 0, // Pure autoregressive decode
    MTP        = 1, // Multi-Token Prediction with lossless stochastic rejection sampling
    MTP_GREEDY = 2, // Multi-Token Prediction exact greedy fast path
    DFLASH     = 3, // Multi-step parallel Block-Diffusion drafter (B=8..16)
    DFLASH2    = 4, // Single-pass hidden-conditioned parallel Block-Diffusion drafter (B=8..16, alpha ~4-6)
    DSPARK     = 5, // Multi-branch adaptive speculative tree + suffix-guided branch pruning
    NGRAM      = 6, // Longest-suffix-first bucket-snapped n-gram drafter ({3,7,15,31})
    HYBRID     = 7, // Cascade: Ngram (bucket-snapped) -> DFlash2 / DSpark / MTP-Greedy
};

inline const char * spec_mode_name(SpecMode m) {
    switch (m) {
        case SpecMode::NONE:       return "none";
        case SpecMode::MTP:        return "mtp";
        case SpecMode::MTP_GREEDY: return "mtp-greedy";
        case SpecMode::DFLASH:     return "dflash";
        case SpecMode::DFLASH2:    return "dflash2";
        case SpecMode::DSPARK:     return "dspark";
        case SpecMode::NGRAM:      return "ngram";
        case SpecMode::HYBRID:     return "hybrid";
        default:                   return "unknown";
    }
}

SpecMode parse_spec_mode(const std::string & s);

struct SpecConfig {
    SpecMode mode            = SpecMode::NONE;
    SpecMode fallback_mode   = SpecMode::MTP_GREEDY; // Used by HYBRID when n-gram misses
    int      draft_len       = 4;                    // Draft tokens for MTP / MTP-Greedy
    int      block_size      = 12;                   // Parallel block width for DFlash / DFlash2 (8..16)
    int      diffusion_steps = 1;                    // Denoising steps (DFlash=2..4, DFlash2=1)
    int      tree_width      = 12;                   // Total tree nodes for DSpark (<= 31)
    int      tree_branches   = 2;                    // Top-K branching factor at high-entropy roots (DSpark)
    int      ngram_n         = 3;                    // Minimum suffix match length
    int      ngram_m         = 31;                   // Maximum n-gram draft length (bucket-snapped)
    float    temperature     = 0.0f;                 // 0.0 = exact greedy
    uint64_t seed            = 42;
};

// A proposed speculative batch (linear chain OR tree for DSpark!).
struct DraftProposal {
    std::vector<int32_t> tokens;         // Proposed draft token IDs (len K <= 31)
    std::vector<int32_t> parent_idx;     // Tree parent (-1 = root/last accepted token; i-1 for linear chains)
    std::vector<float>   draft_probs;    // Draft probability p_draft(token) for stochastic rejection (MTP)
    SpecMode             source = SpecMode::NONE;
    bool                 is_tree = false;
};

struct SpecVerifyResult {
    std::vector<int32_t> accepted_tokens; // Always >= 1 token (accepted drafts + bonus/corrected target token)
    int                  n_drafted   = 0;
    int                  n_accepted  = 0; // Draft tokens accepted (excludes final bonus token)
    int                  rewind_from = 0; // State rollback position if any draft rejected
};

struct SpecStats {
    uint64_t rounds            = 0;
    uint64_t total_drafted     = 0;
    uint64_t total_accepted    = 0;
    uint64_t total_emitted     = 0;
    uint64_t ngram_hits        = 0;
    uint64_t neural_proposals  = 0;
    double   draft_time_ms     = 0.0;
    double   verify_time_ms    = 0.0;

    double acceptance_rate() const {
        return total_drafted > 0 ? double(total_accepted) / double(total_drafted) : 0.0;
    }
    double mean_accepted_len() const {
        return rounds > 0 ? double(total_emitted) / double(rounds) : 0.0;
    }
};

// Callback into target or external draft model (e.g. standalone MTP / DFlash2 checkpoint)
// to obtain top-K token proposals conditioned on hidden state + history.
struct NeuralDraftHook {
    // Returns up to `count` drafted tokens (and optional top-2 branches + probabilities).
    virtual ~NeuralDraftHook() = default;
    virtual bool draft_linear(const std::vector<int32_t> & history,
                              int32_t last_token,
                              int count,
                              bool greedy,
                              std::vector<int32_t> & out_tokens,
                              std::vector<float> & out_probs) = 0;

    virtual bool draft_block_parallel(const std::vector<int32_t> & history,
                                      int32_t last_token,
                                      int block_size,
                                      int diffusion_steps,
                                      std::vector<int32_t> & out_tokens,
                                      std::vector<float> & out_probs) = 0;

    virtual bool draft_tree(const std::vector<int32_t> & history,
                            int32_t last_token,
                            int max_nodes,
                            int branches,
                            std::vector<int32_t> & out_tokens,
                            std::vector<int32_t> & out_parents,
                            std::vector<float> & out_probs) = 0;
};

// Unified Speculative Decoding Engine handling all modes (MTP, MTP-Greedy, DFlash, DFlash2, DSpark, Ngram, Hybrid).
class SpeculativeEngine {
public:
    explicit SpeculativeEngine(const SpecConfig & cfg);

    void set_neural_hook(NeuralDraftHook * hook) { hook_ = hook; }
    void reset();

    // Propose next speculative batch given committed token history & last accepted token.
    DraftProposal propose(const std::vector<int32_t> & history, int32_t last_token);

    // Exact target verification for linear chains (MTP, MTP-Greedy, DFlash, DFlash2, Ngram, Hybrid)
    // AND tree batches (DSpark)!
    // target_argmax[0..K]: greedy argmax token at each verified position (pos 0 = last_token, pos i = draft[i-1]).
    // target_probs_of_draft[0..K-1]: optional target prob of draft[i] (for stochastic MTP rejection).
    // target_resampled[0..K]: optional resampled token from target distribution (for stochastic MTP).
    SpecVerifyResult verify(const DraftProposal & prop,
                            const std::vector<int32_t> & target_argmax,
                            const std::vector<float> * target_probs_of_draft = nullptr,
                            const std::vector<int32_t> * target_resampled = nullptr);

    // Longest-suffix-first bucket-snapped n-gram search (snaps truncated tails to {3,7,15,31}).
    static std::vector<int32_t> ngram_suffix_search(const std::vector<int32_t> & history,
                                                    int32_t last_token,
                                                    int min_n,
                                                    int max_m);

    const SpecConfig & config() const { return cfg_; }
    const SpecStats &  stats() const { return stats_; }
    SpecStats &        stats_mut() { return stats_; }

private:
    SpecConfig        cfg_;
    SpecStats         stats_;
    NeuralDraftHook * hook_ = nullptr;
    std::mt19937_64   rng_;

    // Suffix trie/n-gram frequency table built on the fly for fast DSpark/DFlash fallback proposals
    // when no external DFlash2/MTP checkpoint file is supplied.
    std::vector<int32_t> fallback_block_propose(const std::vector<int32_t> & history,
                                                int32_t last_token,
                                                int width) const;
};

} // namespace rocmfpx
