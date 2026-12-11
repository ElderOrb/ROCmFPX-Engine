#pragma once

#include "gguf.hpp"
#include "types.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rocmfpx {

struct MemoryPolicy {
    std::vector<int> device_ids       = { 0 };
    ParallelMode     parallel_mode    = ParallelMode::SINGLE_GPU;
    bool             preswizzle_amd   = true;   // Load-time AMD tile-16 weight preswizzling
    size_t           vram_budget_mb   = 0;      // 0 = auto (85% of free VRAM per GPU)
    size_t           ram_offload_mb   = 0;      // Pinned Host RAM budget for overflow/cold layers
    size_t           ssd_cache_mb     = 2048;   // Pinned LRU cache for SSD-backed lazy tables (e.g. PLE)
    bool             ssd_direct_io    = false;  // Optional O_DIRECT reads for SSD cache
    bool             keep_ple_on_ssd  = true;   // Keep huge per_layer_token_embd on SSD LRU cache
    bool             force_uma        = false;  // Force Unified-Memory APU zero-copy mode (Strix Halo/Gorgon)
    std::vector<float> tp_split;                // Optional asymmetric TP MoE split ratios (empty = auto-balance)
};

struct MemoryStats {
    size_t vram_bytes_per_gpu[8] = {};
    size_t host_pinned_bytes     = 0;
    size_t ssd_backed_bytes      = 0;
    size_t preswizzled_tensors   = 0;
    uint64_t ssd_cache_hits      = 0;
    uint64_t ssd_cache_misses    = 0;
    uint64_t dma_prefetch_bytes  = 0;
    bool        gpu_is_uma[8]    = {};
    std::string gpu_arch[8];
    std::string gpu_name[8];
    std::string tp_moe_split_desc;
};

// Compute per-layer aligned [off, len] slices of n_ff_exp across W ranks matching target_weights.
void compute_moe_tp_splits(int n_layers,
                           int64_t n_ff_exp,
                           int64_t align_ff,
                           const std::vector<double> & target_weights,
                           std::vector<std::vector<int64_t>> & out_off,
                           std::vector<std::vector<int64_t>> & out_len);

// Pinned-RAM LRU cache backed by NVMe SSD pread() for giant sparse tables (PLE / cold experts).
class SsdRowCache {
public:
    SsdRowCache() = default;
    ~SsdRowCache();

    bool init(int fd, uint64_t base_offset, size_t row_bytes, size_t max_cache_bytes);
    // Fetches row_idx into caller's pinned/host buffer (zero syscalls on LRU hit).
    const void * get_row(uint64_t row_idx, bool & hit);
    // Batch-fetches n rows in parallel (posix_fadvise WILLNEED + persistent NVMe pread pool on misses).
    void get_rows_batch(const uint64_t * row_ids, size_t n, const void ** out_ptrs);
    // Non-blocking NVMe prefetch hint (used during MTP drafting to overlap NVMe reads with GPU compute!).
    void prefetch_rows(const uint64_t * row_ids, size_t n);
    // Clear LRU slots (and optionally drop OS page cache via POSIX_FADV_DONTNEED) for cold-NVMe benchmarks.
    void clear(bool drop_os_pagecache = false);
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    size_t   capacity_rows() const { return max_rows_; }

private:
    struct MissReq {
        size_t    out_i;
        uint64_t  row_idx;
        uint8_t * dst;
    };
    void stop_pool();
    void start_pool(int n_threads);

    int      fd_          = -1;
    uint64_t base_offset_ = 0;
    size_t   row_bytes_   = 0;
    size_t   max_rows_    = 0;
    uint8_t * pool_       = nullptr; // pinned host memory pool (hipHostMalloc)

    struct Slot {
        uint64_t row_idx = UINT64_MAX;
        size_t   pool_slot = 0;
    };
    std::list<Slot> lru_;
    std::unordered_map<uint64_t, std::list<Slot>::iterator> index_;
    size_t   used_slots_ = 0;
    uint64_t hits_       = 0;
    uint64_t misses_     = 0;

    // Persistent zero-spawn work-stealing NVMe I/O worker pool (16 threads -> QD=16!)
    std::vector<std::thread> workers_;
    std::mutex               pool_mtx_;
    std::condition_variable  pool_cv_;
    std::condition_variable  pool_done_cv_;
    const MissReq *          cur_misses_  = nullptr;
    size_t                   cur_count_   = 0;
    std::atomic<size_t>      cur_next_{ 0 };
    uint64_t                 cur_gen_     = 0;
    int                      active_cnt_  = 0;
    bool                     stop_flag_   = false;

    // Non-blocking background async NVMe page-cache prefetch pool (zero lock contention with LRU!)
    std::vector<std::thread> pf_workers_;
    std::mutex               pf_mtx_;
    std::condition_variable  pf_cv_;
    std::vector<uint64_t>    pf_offsets_;
    bool                     pf_stop_     = false;
};

// 3-tier hybrid allocator + load-time AMD preswizzler + async DMA prefetch manager.
class MemoryManager {
public:
    MemoryManager() = default;
    ~MemoryManager();

    bool init(const MemoryPolicy & policy);
    void release_all();

    // Load a tensor from GGUF onto VRAM (optionally preswizzled), Pinned Host RAM, or SSD cache.
    // For Tensor Parallelism, shard_dim = 0 (split K), 1 (split M/rows), or -1 (replicated).
    // Optional custom_off/custom_len override symmetric world_size slicing along shard_dim (asymmetric TP).
    bool load_tensor(const GgufFile & file,
                     const GgufTensorInfo & ti,
                     int shard_dim,
                     int rank,
                     int world_size,
                     bool allow_preswizzle,
                     bool force_host_ram,
                     DeviceTensor & out,
                     int64_t custom_off = -1,
                     int64_t custom_len = -1);

    // Load a tensor gathering arbitrary contiguous [start, count) ranges along dim 0 or dim 1
    // (enables exact modulo-grouped GDN head sharding across TP ranks with Hadamard support!).
    bool load_tensor_ranges(const GgufFile & file,
                            const GgufTensorInfo & ti,
                            int shard_dim,
                            const std::vector<std::pair<int64_t, int64_t>> & ranges,
                            int rank,
                            bool allow_preswizzle,
                            bool force_host_ram,
                            DeviceTensor & out);

    // Scratch / workspace allocation on a specific GPU.
    void * alloc_vram(int device_id, size_t nbytes);
    void * alloc_pinned(size_t nbytes);

    // Async DMA stream per GPU for overlapping Tier-1 Host RAM -> VRAM prefetches with compute.
    hipStream_t dma_stream(int rank) const { return dma_streams_[rank]; }
    hipStream_t compute_stream(int rank) const { return compute_streams_[rank]; }

    // Stream a HOST_RAM tensor into a VRAM staging buffer asynchronously on dma_stream.
    bool prefetch_to_vram(const DeviceTensor & src, void * dst_vram, int rank);

    const MemoryPolicy & policy() const { return policy_; }
    const MemoryStats &  stats() const { return stats_; }
    MemoryStats &        stats_mut() { return stats_; }

    // CPU-side preswizzle transform: packs 16 consecutive rows into tile-interleaved layout.
    static void preswizzle_tile16(const uint8_t * src, uint8_t * dst,
                                  TensorType type, int64_t n_rows, int64_t n_cols);
    static void unswizzle_tile16(const uint8_t * src, uint8_t * dst,
                                 TensorType type, int64_t n_rows, int64_t n_cols);

private:
    MemoryPolicy policy_;
    MemoryStats  stats_;
    std::vector<hipStream_t> compute_streams_;
    std::vector<hipStream_t> dma_streams_;
    std::vector<std::pair<int, void *>> vram_allocs_;
    std::vector<void *>                 pinned_allocs_;
    size_t vram_limit_per_gpu_[8] = {};
};

} // namespace rocmfpx
