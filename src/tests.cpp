#include "rocmfpx/comm.hpp"
#include "rocmfpx/engine.hpp"
#include "rocmfpx/kernels.hpp"
#include "rocmfpx/memory.hpp"
#include "rocmfpx/speculative.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace rocmfpx;

namespace {

// CPU reference dequantizer for ROCmTrellis Q2_T/Q3_T/Q4_T (bit-exact oracle).
void cpu_dequant_trellis(const uint8_t * src, float * dst, uint32_t k_bits, int64_t M, int64_t K) {
    const uint32_t nwords = 1u + 8u * k_bits;
    const int64_t nb = K / 256;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint32_t * w = (const uint32_t *) (src + ((size_t) r * (size_t) nb + (size_t) bk) * nwords * 4);
            const float d = fp16_to_f32_host((uint16_t) (w[0] & 0xFFFFu));
            for (uint32_t j = 0; j < 256; ++j) {
                const uint32_t p  = (32u - 14u + k_bits) + j * k_bits;
                const uint32_t wi = p >> 5;
                const uint32_t sh = p & 31u;
                uint32_t bits = w[wi] >> sh;
                if (sh != 0 && wi + 1 < nwords) bits |= w[wi + 1] << (32u - sh);
                dst[r * K + bk * 256 + j] = d * (float) trellis_decode_i8_host(bits);
            }
        }
    }
}

void cpu_dequant_rocmi4(const uint8_t * src, float * dst, int64_t M, int64_t K) {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t bk = 0; bk < nb; ++bk) {
            const uint8_t * blk = src + ((size_t) r * (size_t) nb + (size_t) bk) * 17;
            const float d = ue4m3_to_f32_host(blk[16]);
            for (int i = 0; i < 16; ++i) {
                int lo = blk[i] & 0x0F; if (lo >= 8) lo -= 16;
                int hi = blk[i] >> 4;   if (hi >= 8) hi -= 16;
                dst[r * K + bk * 32 + i]      = d * (float) lo;
                dst[r * K + bk * 32 + i + 16] = d * (float) hi;
            }
        }
    }
}

bool test_kernel_accuracy_and_preswizzle(int dev) {
    std::printf("[TEST 1] Preswizzle + Dequant + Decode GEMV (T=1) + BF16 WMMA Prefill (T=32) on GPU[%d]\n", dev);
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);

    const int64_t M = 256, K = 1024, T_pre = 32;
    KernelContext kctx;
    if (!kctx.init(dev, (size_t) M * K, (size_t) T_pre * K, st)) return false;

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> h_x((size_t) T_pre * K);
    for (float & v : h_x) v = dist(rng);

    float * d_x = nullptr, * d_y = nullptr;
    (void) hipMalloc(&d_x, h_x.size() * sizeof(float));
    (void) hipMalloc(&d_y, (size_t) T_pre * M * sizeof(float));
    (void) hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), hipMemcpyHostToDevice);

    const TensorType types[] = {
        TensorType::Q2_T_ROCMFPX, TensorType::Q3_T_ROCMFPX,
        TensorType::Q4_T_ROCMFPX, TensorType::Q4_0_ROCMI4
    };

    bool all_ok = true;
    for (TensorType tt : types) {
        const auto tr = get_type_traits(tt);
        const size_t nbytes = (size_t) M * row_nbytes(tt, K);
        std::vector<uint8_t> raw(nbytes), swiz(nbytes), unswiz(nbytes);
        for (size_t i = 0; i < nbytes; ++i) raw[i] = (uint8_t) (rng() & 0xFFu);

        // Set clean finite scales so random bytes produce well-scaled finite weights.
        if (tr.is_trellis) {
            const uint32_t nw = tr.block_bytes / 4;
            const int64_t nb = K / 256;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t bk = 0; bk < nb; ++bk) {
                    uint32_t * w = (uint32_t *) (raw.data() + ((size_t) r * nb + bk) * tr.block_bytes);
                    w[0] = (w[0] & 0xFFFF0000u) | 0x2C00u; // fp16 scale = 0.0625
                }
            }
            (void) nw;
        } else {
            const int64_t nb = K / 32;
            for (int64_t r = 0; r < M; ++r) {
                for (int64_t bk = 0; bk < nb; ++bk) {
                    raw[((size_t) r * nb + bk) * 17 + 16] = 0x28u; // valid finite UE4M3 scale
                }
            }
        }

        // Verify exact preswizzle <-> unswizzle round-trip.
        MemoryManager::preswizzle_tile16(raw.data(), swiz.data(), tt, M, K);
        MemoryManager::unswizzle_tile16(swiz.data(), unswiz.data(), tt, M, K);
        if (raw != unswiz) {
            std::printf("  FAIL: %s preswizzle round-trip mismatch!\n", tr.name);
            all_ok = false;
            continue;
        }

        // CPU FP32 oracle matrix
        std::vector<float> h_w((size_t) M * K);
        if (tt == TensorType::Q2_T_ROCMFPX)      cpu_dequant_trellis(raw.data(), h_w.data(), 2, M, K);
        else if (tt == TensorType::Q3_T_ROCMFPX) cpu_dequant_trellis(raw.data(), h_w.data(), 3, M, K);
        else if (tt == TensorType::Q4_T_ROCMFPX) cpu_dequant_trellis(raw.data(), h_w.data(), 4, M, K);
        else                                     cpu_dequant_rocmi4(raw.data(), h_w.data(), M, K);

        std::vector<float> ref_y((size_t) T_pre * M, 0.0f);
        for (int64_t t = 0; t < T_pre; ++t) {
            for (int64_t r = 0; r < M; ++r) {
                double s = 0.0;
                for (int64_t c = 0; c < K; ++c) s += (double) h_x[t * K + c] * (double) h_w[r * K + c];
                ref_y[t * M + r] = (float) s;
            }
        }

        void * d_w = nullptr;
        (void) hipMalloc(&d_w, nbytes);
        (void) hipMemcpy(d_w, swiz.data(), nbytes, hipMemcpyHostToDevice);

        DeviceTensor W;
        W.ptr = d_w; W.type = tt; W.layout = WeightLayout::AMD_TILE16_SWIZ;
        W.ne[0] = K; W.ne[1] = M; W.nbytes = nbytes;

        // Check T = 1 Preswizzled Decode GEMV
        launch_linear(kctx, W, d_x, d_y, 1, nullptr, st, false);
        std::vector<float> gpu_t1((size_t) M);
        (void) hipMemcpyAsync(gpu_t1.data(), d_y, M * sizeof(float), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        double sum_sq_err1 = 0.0, sum_sq_ref1 = 0.0;
        for (int64_t r = 0; r < M; ++r) {
            double d = (double) gpu_t1[r] - (double) ref_y[r];
            sum_sq_err1 += d * d;
            sum_sq_ref1 += (double) ref_y[r] * (double) ref_y[r];
        }
        const double rel_l2_t1 = std::sqrt(sum_sq_err1 / std::max(1e-12, sum_sq_ref1));

        // Check T = 32 Stream-Dequant BF16 WMMA Prefill GEMM
        launch_linear(kctx, W, d_x, d_y, T_pre, nullptr, st, false);
        std::vector<float> gpu_t32((size_t) T_pre * M);
        (void) hipMemcpyAsync(gpu_t32.data(), d_y, T_pre * M * sizeof(float), hipMemcpyDeviceToHost, st);
        (void) hipStreamSynchronize(st);

        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (int64_t i = 0; i < T_pre * M; ++i) {
            double d = (double) gpu_t32[i] - (double) ref_y[i];
            sum_sq_err += d * d;
            sum_sq_ref += (double) ref_y[i] * (double) ref_y[i];
        }
        const double rel_l2_t32 = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));

        const bool ok = (rel_l2_t1 < 5e-3) && (rel_l2_t32 < 5e-3);
        std::printf("  %-14s | swiz-RT: OK | T=1 Q8-sudot4 rel_L2=%.2e | T=32 BF16-WMMA rel_L2=%.2e | %s\n",
                    tr.name, rel_l2_t1, rel_l2_t32, ok ? "PASS" : "FAIL");
        if (!ok) all_ok = false;
        (void) hipFree(d_w);
    }

    (void) hipFree(d_x);
    (void) hipFree(d_y);
    kctx.destroy();
    (void) hipStreamDestroy(st);
    return all_ok;
}

bool test_fwht256_orthogonality(int dev) {
    std::printf("[TEST 2] Wave32 Register-Butterfly Hadamard-256 FWHT Involution Check on GPU[%d]\n", dev);
    (void) hipSetDevice(dev);
    const int64_t T = 8, D = 1024;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> h_x(T * D), h_out(T * D);
    std::vector<int8_t> h_s(D);
    for (float & v : h_x) v = dist(rng);
    for (int8_t & s : h_s) s = (rng() & 1) ? 1 : -1;

    float * d_x, * d_y, * d_z;
    int8_t * d_s;
    (void) hipMalloc(&d_x, T * D * sizeof(float));
    (void) hipMalloc(&d_y, T * D * sizeof(float));
    (void) hipMalloc(&d_z, T * D * sizeof(float));
    (void) hipMalloc(&d_s, D);
    (void) hipMemcpy(d_x, h_x.data(), T * D * sizeof(float), hipMemcpyHostToDevice);
    (void) hipMemcpy(d_s, h_s.data(), D, hipMemcpyHostToDevice);

    // H_256 * (S * x), then apply H_256 again (with unit signs) -> should equal S * x!
    launch_fwht256_f32(d_x, d_s, d_y, T, D, 0);
    launch_fwht256_f32(d_y, nullptr, d_z, T, D, 0);
    (void) hipMemcpy(h_out.data(), d_z, T * D * sizeof(float), hipMemcpyDeviceToHost);

    double max_err = 0.0;
    for (int64_t i = 0; i < T * D; ++i) {
        const float expected = h_x[i] * (float) h_s[i % D];
        max_err = std::max(max_err, (double) std::abs(h_out[i] - expected));
    }
    (void) hipFree(d_x); (void) hipFree(d_y); (void) hipFree(d_z); (void) hipFree(d_s);
    std::printf("  FWHT-256 H*(H*(S*x)) == S*x max_err=%.2e | %s\n", max_err, max_err < 1e-5 ? "PASS" : "FAIL");
    return max_err < 1e-5;
}

bool test_speculative_verifiers() {
    std::printf("[TEST 3] Speculative Verifier Exactness (MTP, MTP-Greedy, DFlash, DFlash2, DSpark, Ngram, Hybrid)\n");
    const SpecMode modes[] = {
        SpecMode::MTP_GREEDY, SpecMode::MTP, SpecMode::DFLASH,
        SpecMode::DFLASH2, SpecMode::DSPARK, SpecMode::NGRAM, SpecMode::HYBRID
    };

    bool all_ok = true;
    // Target oracle sequence: 10, 11, 12, 13, 14, 15
    const std::vector<int32_t> target_argmax = { 10, 11, 12, 13, 14, 15 };
    for (SpecMode mode : modes) {
        SpecConfig sc;
        sc.mode = mode;
        sc.temperature = (mode == SpecMode::MTP) ? 0.7f : 0.0f;
        SpeculativeEngine eng(sc);

        DraftProposal p;
        p.source = mode;
        if (mode == SpecMode::DSPARK) {
            // 2-branch tree: root(-1) -> {99 (wrong), 10 (right)} -> 10 -> {11 (right), 88 (wrong)} -> 11 -> {77 (wrong)}
            p.is_tree = true;
            p.tokens     = { 99, 10, 11, 88, 77 };
            p.parent_idx = { -1, -1,  1,  1,  2 };
            // target_argmax indexed by node+1: root->10, node0->0, node1->11, node2->12, node3->0, node4->0
            std::vector<int32_t> tree_target = { 10, 0, 11, 12, 0, 0 };
            auto r = eng.verify(p, tree_target);
            const bool ok = (r.n_accepted == 2 && r.accepted_tokens == std::vector<int32_t>({ 10, 11, 12 }));
            std::printf("  %-11s (tree)   | accepted=%d emitted=%zu | %s\n", spec_mode_name(mode), r.n_accepted, r.accepted_tokens.size(), ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        } else {
            // Linear draft: matches first 2 tokens (10, 11), mismatches 3rd (99 != 12) -> must emit {10, 11, 12}
            p.tokens     = { 10, 11, 99, 13, 14 };
            p.parent_idx = { -1, 0, 1, 2, 3 };
            p.draft_probs = { 0.8f, 0.8f, 0.8f, 0.8f, 0.8f };
            std::vector<float>   tp = { 0.9f, 0.9f, 0.0f, 0.0f, 0.0f };
            std::vector<int32_t> tr = { 10, 11, 12, 13, 14, 15 };
            auto r = eng.verify(p, target_argmax, &tp, &tr);
            const bool ok = (r.n_accepted == 2 && r.accepted_tokens == std::vector<int32_t>({ 10, 11, 12 }));
            std::printf("  %-11s (linear) | accepted=%d emitted=%zu | %s\n", spec_mode_name(mode), r.n_accepted, r.accepted_tokens.size(), ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
    }
    return all_ok;
}

bool test_rccl_dual_gpu() {
    int n_dev = 0;
    (void) hipGetDeviceCount(&n_dev);
    if (n_dev < 2) {
        std::printf("[TEST 4] Dual-GPU RCCL skipped (only %d GPU)\n", n_dev);
        return true;
    }
    std::printf("[TEST 4] Dual-GPU RCCL AllReduce Correctness + Bandwidth (GPU[0] + GPU[1])\n");
    CommGroup comm;
    if (!comm.init({ 0, 1 })) {
        std::printf("  FAIL: CommGroup::init({0,1}) failed\n");
        return false;
    }

    const size_t count = 4 * 1024 * 1024; // 16 MiB F32 tensor
    std::vector<void *> bufs(2, nullptr);
    std::vector<hipStream_t> streams(2, nullptr);
    std::vector<float> h0(count, 1.5f), h1(count, 2.25f), out0(count, 0.0f);

    for (int r = 0; r < 2; ++r) {
        (void) hipSetDevice(r);
        (void) hipStreamCreate(&streams[r]);
        (void) hipMalloc(&bufs[r], count * sizeof(float));
        (void) hipMemcpy(bufs[r], r == 0 ? h0.data() : h1.data(), count * sizeof(float), hipMemcpyHostToDevice);
    }

    if (!comm.all_reduce_sum(bufs, count, CommDtype::F32, streams)) return false;
    for (int r = 0; r < 2; ++r) { (void) hipSetDevice(r); (void) hipStreamSynchronize(streams[r]); }

    (void) hipSetDevice(0);
    (void) hipMemcpy(out0.data(), bufs[0], count * sizeof(float), hipMemcpyDeviceToHost);
    bool exact = true;
    for (size_t i = 0; i < count; i += 4096) {
        if (std::abs(out0[i] - 3.75f) > 1e-5f) { exact = false; break; }
    }

    // Time 20 iterations of 16 MiB AllReduce
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        (void) comm.all_reduce_sum(bufs, count, CommDtype::F32, streams);
    }
    for (int r = 0; r < 2; ++r) { (void) hipSetDevice(r); (void) hipStreamSynchronize(streams[r]); }
    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    double bw_gbs = (count * sizeof(float) / 1e9) / (dt_ms / 1e3);

    for (int r = 0; r < 2; ++r) {
        (void) hipSetDevice(r);
        (void) hipFree(bufs[r]);
        (void) hipStreamDestroy(streams[r]);
    }

    std::printf("  RCCL 16MiB AllReduce | P2P=%s | exact=%s | %.3f ms/call (%.2f GB/s algbw) | %s\n",
                comm.p2p_enabled() ? "ON" : "OFF", exact ? "YES" : "NO", dt_ms, bw_gbs, exact ? "PASS" : "FAIL");
    return exact;
}

bool test_chunked_wy_gdn_parity(int dev) {
    std::printf("[TEST 5] Chunked WY GDN (C=64 WMMA) vs Sequential GDN Parity on GPU[%d]\n", dev);
    if (hipSetDevice(dev) != hipSuccess) return false;
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev, 36ull * 1024 * 1024, 36ull * 1024 * 1024, st)) return false;

    const int64_t T = 195; // non-multiple of 64 to test tail chunks too!
    const int64_t Hk = 4, Hv = 8, D = 128;
    const int64_t conv_dim = 2 * Hk * D + Hv * D;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> g_dist(-0.3f, -0.01f);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.45f);

    std::vector<float> h_conv(T * conv_dim), h_g(T * Hv), h_b(T * Hv), h_s0(Hv * D * D);
    for (auto & v : h_conv) v = dist(rng);
    for (auto & v : h_g)    v = g_dist(rng);
    for (auto & v : h_b)    v = b_dist(rng);
    for (auto & v : h_s0)   v = dist(rng) * 0.1f;

    float *d_c1, *d_c2, *d_g, *d_b, *d_s1, *d_s2, *d_o1, *d_o2;
    (void) hipMalloc(&d_c1, h_conv.size() * 4); (void) hipMalloc(&d_c2, h_conv.size() * 4);
    (void) hipMalloc(&d_g,  h_g.size() * 4);    (void) hipMalloc(&d_b,  h_b.size() * 4);
    (void) hipMalloc(&d_s1, h_s0.size() * 4);   (void) hipMalloc(&d_s2, h_s0.size() * 4);
    (void) hipMalloc(&d_o1, T * Hv * D * 4);    (void) hipMalloc(&d_o2, T * Hv * D * 4);

    (void) hipMemcpy(d_c1, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_c2, h_conv.data(), h_conv.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_g,  h_g.data(),    h_g.size() * 4,    hipMemcpyHostToDevice);
    (void) hipMemcpy(d_b,  h_b.data(),    h_b.size() * 4,    hipMemcpyHostToDevice);
    (void) hipMemcpy(d_s1, h_s0.data(),   h_s0.size() * 4,   hipMemcpyHostToDevice);
    (void) hipMemcpy(d_s2, h_s0.data(),   h_s0.size() * 4,   hipMemcpyHostToDevice);

    // Reference sequential path (kctx = nullptr) vs Chunked WY WMMA path (kctx = &kctx)
    launch_gdn_step(d_c1, d_g, d_b, d_s1, d_o1, T, Hk, Hv, D, 1e-6f, st, nullptr, 0, nullptr);
    launch_gdn_step(d_c2, d_g, d_b, d_s2, d_o2, T, Hk, Hv, D, 1e-6f, st, nullptr, 0, &kctx);
    (void) hipStreamSynchronize(st);

    std::vector<float> o1(T * Hv * D), o2(T * Hv * D), s1(Hv * D * D), s2(Hv * D * D);
    (void) hipMemcpy(o1.data(), d_o1, o1.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(o2.data(), d_o2, o2.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(s1.data(), d_s1, s1.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(s2.data(), d_s2, s2.size() * 4, hipMemcpyDeviceToHost);

    double o_num = 0, o_den = 0, s_num = 0, s_den = 0;
    for (size_t i = 0; i < o1.size(); ++i) { double d = o1[i] - o2[i]; o_num += d*d; o_den += (double)o1[i]*o1[i]; }
    for (size_t i = 0; i < s1.size(); ++i) { double d = s1[i] - s2[i]; s_num += d*d; s_den += (double)s1[i]*s1[i]; }
    const double o_rel = std::sqrt(o_num / std::max(o_den, 1e-12));
    const double s_rel = std::sqrt(s_num / std::max(s_den, 1e-12));

    (void) hipFree(d_c1); (void) hipFree(d_c2); (void) hipFree(d_g); (void) hipFree(d_b);
    (void) hipFree(d_s1); (void) hipFree(d_s2); (void) hipFree(d_o1); (void) hipFree(d_o2);
    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (o_rel < 5e-3 && s_rel < 5e-3);
    std::printf("  Chunked WY GDN (T=195, tail chunk) | out rel_L2=%.2e | state rel_L2=%.2e | %s\n",
                o_rel, s_rel, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_fused_fa2_wmma_parity(int dev_id) {
    std::printf("[TEST 6] Fused RDNA4 Split-D WMMA FlashAttention-2 (D=256, GQA=8, pos=73, T=195) on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);

    const int64_t T = 195, pos_start = 73, max_seq = 512, H = 16, Hkv = 2, D = 256, GQA = H / Hkv;
    const int64_t kv_len = pos_start + T;
    const float scale = 1.0f / std::sqrt((float) D);

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    auto f32_to_f16 = [](float x) -> uint16_t {
        _Float16 h = (_Float16) x;
        uint16_t u;
        std::memcpy(&u, &h, 2);
        return u;
    };

    std::vector<float> h_q((size_t) (T * H * D));
    std::vector<uint16_t> h_k((size_t) (Hkv * max_seq * D), 0), h_v((size_t) (Hkv * max_seq * D), 0);
    std::vector<float> h_kf((size_t) (Hkv * max_seq * D), 0.f), h_vf((size_t) (Hkv * max_seq * D), 0.f);
    for (auto & v : h_q) v = nd(rng);
    for (int64_t hkv = 0; hkv < Hkv; ++hkv) {
        for (int64_t p = 0; p < kv_len; ++p) {
            for (int64_t d = 0; d < D; ++d) {
                const size_t idx = (size_t) ((hkv * max_seq + p) * D + d);
                const uint16_t ku = f32_to_f16(nd(rng));
                const uint16_t vu = f32_to_f16(nd(rng));
                h_k[idx]  = ku;
                h_v[idx]  = vu;
                h_kf[idx] = fp16_to_f32_host(ku);
                h_vf[idx] = fp16_to_f32_host(vu);
            }
        }
    }

    float * d_q = nullptr, * d_out = nullptr;
    uint16_t * d_k = nullptr, * d_v = nullptr;
    (void) hipMalloc(&d_q,   h_q.size() * 4);
    (void) hipMalloc(&d_out, h_q.size() * 4);
    (void) hipMalloc(&d_k,   h_k.size() * 2);
    (void) hipMalloc(&d_v,   h_v.size() * 2);
    (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice);

    launch_flash_attention(d_q, d_k, d_v, d_out, T, pos_start, H, Hkv, D, max_seq, scale, st, nullptr, nullptr);
    (void) hipStreamSynchronize(st);

    std::vector<float> h_out(h_q.size(), 0.0f);
    (void) hipMemcpy(h_out.data(), d_out, h_out.size() * 4, hipMemcpyDeviceToHost);

    // Exact CPU FP32 causal softmax attention reference!
    double num = 0.0, den = 0.0;
    double max_abs = 0.0;
    std::vector<float> scores((size_t) kv_len);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t q_pos = pos_start + t;
        for (int64_t h = 0; h < H; ++h) {
            const int64_t hkv = h / GQA;
            const float * qr = h_q.data() + ((t * H + h) * D);
            float mx = -1e30f;
            for (int64_t k = 0; k <= q_pos; ++k) {
                const float * kr = h_kf.data() + ((hkv * max_seq + k) * D);
                float s = 0.0f;
                for (int64_t d = 0; d < D; ++d) s += qr[d] * kr[d];
                s *= scale;
                scores[(size_t) k] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t k = 0; k <= q_pos; ++k) {
                scores[(size_t) k] = std::exp(scores[(size_t) k] - mx);
                sum += scores[(size_t) k];
            }
            const double inv = 1.0 / sum;
            const float * go = h_out.data() + ((t * H + h) * D);
            for (int64_t d = 0; d < D; ++d) {
                double ref = 0.0;
                for (int64_t k = 0; k <= q_pos; ++k) {
                    ref += scores[(size_t) k] * (double) h_vf[(size_t) ((hkv * max_seq + k) * D + d)];
                }
                ref *= inv;
                const double diff = (double) go[d] - ref;
                num += diff * diff;
                den += ref * ref;
                max_abs = std::max(max_abs, std::abs(diff));
            }
        }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-12));

    (void) hipFree(d_q); (void) hipFree(d_out); (void) hipFree(d_k); (void) hipFree(d_v);
    (void) hipStreamDestroy(st);

    const bool ok = (rel < 5e-3 && std::isfinite(rel));
    std::printf("  Fused WMMA FA2 (T=195, pos=73, D=256) | rel_L2=%.2e | max_abs=%.2e | %s\n",
                rel, max_abs, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_q8_kv_and_batched_splitkv_parity(int dev_id) {
    std::printf("[TEST 7] Q8_0 KV Store + FA2 Prefill + 64-Split Batched-T=6 Split-KV (F16 & Q8_0, Hkv=1) on GPU[%d]\n", dev_id);
    (void) hipSetDevice(dev_id);
    hipStream_t st = nullptr;
    (void) hipStreamCreate(&st);
    KernelContext kctx;
    if (!kctx.init(dev_id, 36ull * 1024 * 1024, 36ull * 1024 * 1024, st)) return false;

    const int64_t H = 8, Hkv = 1, D = 256, GQA = H / Hkv, max_seq = 512;
    const int64_t T_pre = 135, T_ver = 6;
    const int64_t T_tot = T_pre + T_ver;
    const float scale = 1.0f / std::sqrt((float) D);

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_q((size_t) (T_tot * H * D)), h_k((size_t) (T_tot * Hkv * D)), h_v((size_t) (T_tot * Hkv * D));
    for (auto & x : h_q) x = nd(rng);
    for (auto & x : h_k) x = nd(rng);
    for (auto & x : h_v) x = nd(rng);

    float * d_q = nullptr, * d_k = nullptr, * d_v = nullptr, * d_o_f16 = nullptr, * d_o_q8 = nullptr;
    uint16_t * d_kf16 = nullptr, * d_vf16 = nullptr, * d_ks = nullptr, * d_vs = nullptr;
    int8_t   * d_kq   = nullptr, * d_vq   = nullptr;
    (void) hipMalloc(&d_q,     h_q.size() * 4);
    (void) hipMalloc(&d_k,     h_k.size() * 4);
    (void) hipMalloc(&d_v,     h_v.size() * 4);
    (void) hipMalloc(&d_o_f16, h_q.size() * 4);
    (void) hipMalloc(&d_o_q8,  h_q.size() * 4);
    (void) hipMalloc(&d_kf16,  (size_t) Hkv * max_seq * D * 2);
    (void) hipMalloc(&d_vf16,  (size_t) Hkv * max_seq * D * 2);
    (void) hipMalloc(&d_kq,    (size_t) Hkv * max_seq * D);
    (void) hipMalloc(&d_vq,    (size_t) Hkv * max_seq * D);
    (void) hipMalloc(&d_ks,    (size_t) Hkv * max_seq * (D / 32) * 2);
    (void) hipMalloc(&d_vs,    (size_t) Hkv * max_seq * (D / 32) * 2);

    // 1. Store all T_tot tokens into F16 KV and Q8_0 KV (rope_dim=0 to isolate KV + attention parity!)
    (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_v, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);
    launch_rope_and_kv_store(d_q, d_k, d_v, d_kf16, d_vf16, T_tot, 0, H, Hkv, D, 64, 1e7f, max_seq, st);
    // Re-upload unrotated Q/K for Q8_0 store so both apply identical FP64-phase RoPE!
    (void) hipMemcpy(d_q, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    (void) hipMemcpy(d_k, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
    launch_rope_and_kv_store_q8(d_q, d_k, d_v, d_kq, d_ks, d_vq, d_vs, T_tot, 0, H, Hkv, D, 64, 1e7f, max_seq, st);

    // 2. Compare FA2 Prefill (T=135) F16 vs Q8_0, and 64-Split Batched-T=6 Verify (pos=135) F16 vs Q8_0 vs CPU ref!
    launch_flash_attention(d_q, d_kf16, d_vf16, d_o_f16, T_pre, 0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
    launch_flash_attention_q8(d_q, d_kq, d_ks, d_vq, d_vs, d_o_q8, T_pre, 0, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);

    const size_t ver_off = (size_t) T_pre * H * D;
    launch_flash_attention(d_q + ver_off, d_kf16, d_vf16, d_o_f16 + ver_off, T_ver, T_pre, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
    launch_flash_attention_q8(d_q + ver_off, d_kq, d_ks, d_vq, d_vs, d_o_q8 + ver_off, T_ver, T_pre, H, Hkv, D, max_seq, scale, st, nullptr, &kctx);
    (void) hipStreamSynchronize(st);

    std::vector<float> o_f16(h_q.size()), o_q8(h_q.size()), q_rot(h_q.size()), k_rot(h_k.size());
    (void) hipMemcpy(o_f16.data(), d_o_f16, o_f16.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(o_q8.data(),  d_o_q8,  o_q8.size() * 4,  hipMemcpyDeviceToHost);
    (void) hipMemcpy(q_rot.data(), d_q,     q_rot.size() * 4, hipMemcpyDeviceToHost);
    (void) hipMemcpy(k_rot.data(), d_k,     k_rot.size() * 4, hipMemcpyDeviceToHost);

    // Exact FP32 reference for T_ver=6 tokens at pos=135..140!
    double num_f16 = 0, num_q8 = 0, den = 0;
    std::vector<float> scores((size_t) T_tot);
    for (int64_t t = 0; t < T_ver; ++t) {
        const int64_t q_pos = T_pre + t;
        for (int64_t h = 0; h < H; ++h) {
            const float * qr = q_rot.data() + ((q_pos * H + h) * D);
            float mx = -1e30f;
            for (int64_t k = 0; k <= q_pos; ++k) {
                const float * kr = k_rot.data() + (k * D);
                float s = 0.0f;
                for (int64_t d = 0; d < D; ++d) s += qr[d] * kr[d];
                s *= scale;
                scores[(size_t) k] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (int64_t k = 0; k <= q_pos; ++k) { scores[(size_t) k] = std::exp(scores[(size_t) k] - mx); sum += scores[(size_t) k]; }
            const double inv = 1.0 / sum;
            for (int64_t d = 0; d < D; ++d) {
                double ref = 0.0;
                for (int64_t k = 0; k <= q_pos; ++k) ref += scores[(size_t) k] * (double) h_v[(size_t) (k * D + d)];
                ref *= inv;
                const size_t oi = (size_t) ((q_pos * H + h) * D + d);
                const double df = (double) o_f16[oi] - ref;
                const double dq = (double) o_q8[oi]  - ref;
                num_f16 += df * df;
                num_q8  += dq * dq;
                den     += ref * ref;
            }
        }
    }
    double pre_num = 0, pre_den = 0;
    for (size_t i = 0; i < ver_off; ++i) {
        double d = (double) o_q8[i] - (double) o_f16[i];
        pre_num += d * d;
        pre_den += (double) o_f16[i] * (double) o_f16[i];
    }
    const double rel_pre = std::sqrt(pre_num / std::max(pre_den, 1e-12));
    const double rel_f16 = std::sqrt(num_f16 / std::max(den, 1e-12));
    const double rel_q8  = std::sqrt(num_q8  / std::max(den, 1e-12));

    (void) hipFree(d_q); (void) hipFree(d_k); (void) hipFree(d_v);
    (void) hipFree(d_o_f16); (void) hipFree(d_o_q8);
    (void) hipFree(d_kf16); (void) hipFree(d_vf16);
    (void) hipFree(d_kq); (void) hipFree(d_vq); (void) hipFree(d_ks); (void) hipFree(d_vs);
    kctx.destroy();
    (void) hipStreamDestroy(st);

    const bool ok = (rel_pre < 1.5e-2 && rel_f16 < 2e-3 && rel_q8 < 1.5e-2);
    std::printf("  Q8_0 FA2 Prefill rel_L2=%.2e | 64-Split TB=6 F16 rel_L2=%.2e | Q8_0 rel_L2=%.2e | %s\n",
                rel_pre, rel_f16, rel_q8, ok ? "PASS" : "FAIL");
    return ok;
}

} // namespace

int main() {
    int n_dev = 0;
    (void) hipGetDeviceCount(&n_dev);
    // Prefer GPU[1] if available (100% idle), else GPU[0].
    const int test_dev = (n_dev >= 2) ? 1 : 0;
    bool ok = true;
    ok &= test_kernel_accuracy_and_preswizzle(test_dev);
    ok &= test_fwht256_orthogonality(test_dev);
    ok &= test_speculative_verifiers();
    ok &= test_rccl_dual_gpu();
    ok &= test_chunked_wy_gdn_parity(test_dev);
    ok &= test_fused_fa2_wmma_parity(test_dev);
    ok &= test_q8_kv_and_batched_splitkv_parity(test_dev);
    std::printf("\n=== ROCmFPX Engine Self-Test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
