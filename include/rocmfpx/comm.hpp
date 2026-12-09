#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#if ROCMFPX_HAS_RCCL
#include <rccl/rccl.h>
#endif

namespace rocmfpx {

enum class CommDtype : uint8_t {
    F32  = 0,
    BF16 = 1,
    F16  = 2,
};

// Multi-GPU collective communicator backed by AMD RCCL (zero-overhead no-op on 1 GPU).
class CommGroup {
public:
    CommGroup() = default;
    ~CommGroup();

    bool init(const std::vector<int> & device_ids);
    void destroy();

    int  world_size() const { return (int) device_ids_.size(); }
    bool is_distributed() const { return device_ids_.size() > 1; }
    bool p2p_enabled() const { return p2p_enabled_; }
    int  device_id(int rank) const { return device_ids_[rank]; }

    // In-place AllReduce-Sum across all ranks (each rank supplies its device pointer & stream).
    bool all_reduce_sum(const std::vector<void *> & bufs,
                        size_t count,
                        CommDtype dtype,
                        const std::vector<hipStream_t> & streams) const;

    // ReduceScatter-Sum across all ranks (each rank supplies W*recv_count in send_bufs, gets recv_count in recv_bufs).
    bool reduce_scatter_sum(const std::vector<const void *> & send_bufs,
                            const std::vector<void *> & recv_bufs,
                            size_t recv_count,
                            CommDtype dtype,
                            const std::vector<hipStream_t> & streams) const;

    // AllGather across all ranks (each rank supplies send_count in send_bufs, gets W*send_count in recv_bufs).
    bool all_gather(const std::vector<const void *> & send_bufs,
                    const std::vector<void *> & recv_bufs,
                    size_t send_count,
                    CommDtype dtype,
                    const std::vector<hipStream_t> & streams) const;

    // Broadcast from root rank to all ranks.
    bool broadcast(const std::vector<void *> & bufs,
                   size_t count,
                   CommDtype dtype,
                   int root_rank,
                   const std::vector<hipStream_t> & streams) const;

    // Point-to-point copy for pipeline / layer-parallel handoff between adjacent GPUs.
    bool send_p2p(int src_rank, const void * src_ptr,
                  int dst_rank, void * dst_ptr,
                  size_t nbytes, hipStream_t stream) const;

private:
    std::vector<int> device_ids_;
    bool             p2p_enabled_ = false;
#if ROCMFPX_HAS_RCCL
    std::vector<ncclComm_t> comms_;
#endif
};

} // namespace rocmfpx
