#include "rocmfpx/comm.hpp"

#include <cstdio>

namespace rocmfpx {

namespace {

#if ROCMFPX_HAS_RCCL
ncclDataType_t to_nccl_dtype(CommDtype dt) {
    switch (dt) {
        case CommDtype::F32:  return ncclFloat32;
        case CommDtype::BF16: return ncclBfloat16;
        case CommDtype::F16:  return ncclFloat16;
        default:              return ncclFloat32;
    }
}
#endif

} // namespace

CommGroup::~CommGroup() {
    destroy();
}

bool CommGroup::init(const std::vector<int> & device_ids) {
    destroy();
    device_ids_ = device_ids;
    if (device_ids_.empty()) return false;
    if (device_ids_.size() == 1) {
        p2p_enabled_ = false;
        return true;
    }

    // Enable peer-to-peer DMA where supported across AMD GPUs.
    p2p_enabled_ = true;
    for (size_t i = 0; i < device_ids_.size(); ++i) {
        (void) hipSetDevice(device_ids_[i]);
        for (size_t j = 0; j < device_ids_.size(); ++j) {
            if (i == j) continue;
            int can = 0;
            (void) hipDeviceCanAccessPeer(&can, device_ids_[i], device_ids_[j]);
            if (can) {
                hipError_t err = hipDeviceEnablePeerAccess(device_ids_[j], 0);
                if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
                    p2p_enabled_ = false;
                }
            } else {
                p2p_enabled_ = false;
            }
        }
    }

#if ROCMFPX_HAS_RCCL
    comms_.resize(device_ids_.size(), nullptr);
    ncclResult_t res = ncclCommInitAll(comms_.data(), (int) device_ids_.size(), device_ids_.data());
    if (res != ncclSuccess) {
        std::fprintf(stderr, "rocmfpx: ncclCommInitAll failed: %s\n", ncclGetErrorString(res));
        comms_.clear();
        return false;
    }
    return true;
#else
    std::fprintf(stderr, "rocmfpx: multi-GPU requested but RCCL is not compiled in\n");
    return false;
#endif
}

void CommGroup::destroy() {
#if ROCMFPX_HAS_RCCL
    for (auto & c : comms_) {
        if (c) {
            (void) ncclCommDestroy(c);
            c = nullptr;
        }
    }
    comms_.clear();
#endif
    device_ids_.clear();
    p2p_enabled_ = false;
}

bool CommGroup::all_reduce_sum(const std::vector<void *> & bufs,
                               size_t count,
                               CommDtype dtype,
                               const std::vector<hipStream_t> & streams) const {
    if (device_ids_.size() <= 1 || count == 0) return true;
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclAllReduce(bufs[r], bufs[r], count, dt, ncclSum, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            std::fprintf(stderr, "rocmfpx: ncclAllReduce rank %zu failed: %s\n", r, ncclGetErrorString(res));
            return false;
        }
    }
    ncclResult_t gres = ncclGroupEnd();
    return gres == ncclSuccess;
#else
    (void) bufs; (void) count; (void) dtype; (void) streams;
    return false;
#endif
}

bool CommGroup::reduce_scatter_sum(const std::vector<const void *> & send_bufs,
                                   const std::vector<void *> & recv_bufs,
                                   size_t recv_count,
                                   CommDtype dtype,
                                   const std::vector<hipStream_t> & streams) const {
    if (device_ids_.size() <= 1 || recv_count == 0) return true;
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclReduceScatter(send_bufs[r], recv_bufs[r], recv_count, dt, ncclSum, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            std::fprintf(stderr, "rocmfpx: ncclReduceScatter rank %zu failed: %s\n", r, ncclGetErrorString(res));
            return false;
        }
    }
    return ncclGroupEnd() == ncclSuccess;
#else
    (void) send_bufs; (void) recv_bufs; (void) recv_count; (void) dtype; (void) streams;
    return false;
#endif
}

bool CommGroup::all_gather(const std::vector<const void *> & send_bufs,
                           const std::vector<void *> & recv_bufs,
                           size_t send_count,
                           CommDtype dtype,
                           const std::vector<hipStream_t> & streams) const {
    if (device_ids_.size() <= 1 || send_count == 0) return true;
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclAllGather(send_bufs[r], recv_bufs[r], send_count, dt, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            std::fprintf(stderr, "rocmfpx: ncclAllGather rank %zu failed: %s\n", r, ncclGetErrorString(res));
            return false;
        }
    }
    return ncclGroupEnd() == ncclSuccess;
#else
    (void) send_bufs; (void) recv_bufs; (void) send_count; (void) dtype; (void) streams;
    return false;
#endif
}

bool CommGroup::broadcast(const std::vector<void *> & bufs,
                          size_t count,
                          CommDtype dtype,
                          int root_rank,
                          const std::vector<hipStream_t> & streams) const {
    if (device_ids_.size() <= 1 || count == 0) return true;
#if ROCMFPX_HAS_RCCL
    const ncclDataType_t dt = to_nccl_dtype(dtype);
    ncclGroupStart();
    for (size_t r = 0; r < comms_.size(); ++r) {
        ncclResult_t res = ncclBroadcast(bufs[r], bufs[r], count, dt, root_rank, comms_[r], streams[r]);
        if (res != ncclSuccess) {
            ncclGroupEnd();
            return false;
        }
    }
    return ncclGroupEnd() == ncclSuccess;
#else
    (void) bufs; (void) count; (void) dtype; (void) root_rank; (void) streams;
    return false;
#endif
}

bool CommGroup::send_p2p(int src_rank, const void * src_ptr,
                         int dst_rank, void * dst_ptr,
                         size_t nbytes, hipStream_t stream) const {
    if (nbytes == 0) return true;
    const int src_dev = device_ids_[src_rank];
    const int dst_dev = device_ids_[dst_rank];
    if (src_dev == dst_dev) {
        return hipMemcpyAsync(dst_ptr, src_ptr, nbytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
    }
    return hipMemcpyPeerAsync(dst_ptr, dst_dev, src_ptr, src_dev, nbytes, stream) == hipSuccess;
}

} // namespace rocmfpx
