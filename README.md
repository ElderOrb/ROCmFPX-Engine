# ROCmFPX-Engine

Standalone C++20 / HIP LLM inference engine written from scratch for AMD RDNA4 GPUs (`gfx1201`) and native **ROCmFPX / ROCmTrellis** GGUF quantization formats (`Q4_0_ROCMI4`, `Q4_T_ROCMFPX`, `Q3_T_ROCMFPX`, `Q2_T_ROCMFPX`, plus standard `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`).

Zero `llama.cpp`, `vLLM`, `Radiance`, or `TensorFold` runtime dependencies—just HIP, `rocBLAS`, `RCCL`, and standard C++20.

---

## Key Features

- **Native ROCmFPX & ROCmTrellis Kernels**: Load-time AMD Tile-16 weight preswizzling (`AMD_TILE16_SWIZ`), Wave32 `sudot4` (`v_dot4_i32_i8`) register-direct decode GEMVs, fused Hadamard-256 FWHT input rotation, and RDNA4 INT8/FP16 WMMA prefill kernels (`src/kernels.hip`).
- **Single-GPU & Dual-GPU Tensor Parallelism**: Multi-GPU TP over RCCL plus direct PCIe Gen5 P2P fused AllReduce + residual add + RMSNorm/Q8 inside full-model **2-GPU HIP Graphs** (zero CPU launch overhead during decode and speculative verification).
- **Native Long Context (512K–1M Tokens)**:
  - FP16 and per-32-element `Q8_0` KV cache (`--kv-type q8_0`, auto-enabled at `ctx >= 262144`) with FP64-phase RoPE.
  - Native RDNA4 FP16-WMMA FlashAttention-2 prefill (`head_dim=256`) and grouped Split-KV decode/verify kernels (`GQA-8 D=256` and `GQA-16 D=128`).
  - Chunked WY Gated DeltaNet (GDN) recurrent attention for hybrid models (Qwen4).
- **3-Tier Hybrid Memory Residency**: Resident VRAM + async-DMA Pinned Host RAM offload (`--ram-offload-mb`) + NVMe SSD pinned LRU row cache (`--ssd-cache-mb`) for giant Per-Layer Embedding (PLE) tables.
- **7 Speculative Decoding Modes**: `mtp`, `mtp-greedy`, `dflash`, `dflash2`, `dspark` (tree), `ngram`, and `hybrid`, including lossless Leviathan rejection sampling for `T > 0` and zero-replay GDN/PLE state snapshots.
- **Built-In OpenAI-Compatible HTTP/SSE Server**: `/health`, `/v1/models`, `/v1/chat/completions` (streaming & non-streaming), exact chat & XML tool-calling templates for Qwen4 and MiniCPM5, incremental SSE tool-argument streaming, `<think>` -> `reasoning_content` parsing, and dual-slot multi-turn prefix caching (`slot 0` System+Tools, `slot 1` last turn end-of-prompt).

---

## Prerequisites

- **OS**: Linux with AMD ROCm installed under `/opt/rocm` (tested on ROCm 10 / `gfx1201`)
- **Hardware**: 1× or 2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB VRAM each; override `-DCMAKE_HIP_ARCHITECTURES` for other AMD GPUs)
- **Toolchain**: CMake ≥ 3.21, `hipcc`, `rocBLAS`, and optionally `RCCL` (for multi-GPU TP)

---

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build -j"$(nproc)"
```

This produces two binaries in `build/`:
- `build/rocmfpx-engine` — main CLI, benchmark, perplexity, and OpenAI HTTP/SSE server binary
- `build/test-rocmfpx-engine` — 7-test GPU self-test suite (preswizzle/GEMV/WMMA parity, Hadamard-256 involution, all 7 speculative modes, 2-GPU RCCL AllReduce, chunked WY GDN parity, FP16-WMMA FA2, and `Q8_0` KV Split-KV)

Verify your build before running models:

```bash
./build/test-rocmfpx-engine
```

---

## How to Run

### 1. Direct CLI Generation

```bash
# Single GPU (MiniCPM5-15B-A2.5B Q4_T_ROCMFPX)
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf \
  --devices 0 --ctx 8192 --spec none -n 256 \
  -p "Explain how radix sort works in three concise sentences."

# Dual GPU TP with built-in MTP speculative decoding (Qwen4-35B-A3B Q4_0_ROCMI4)
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx 32768 --spec mtp-greedy --draft-len 5 -n 256 \
  -p "Write a C++20 lock-free ring buffer."

# External draft / MTP GGUF (for Q4_T / Q3_T quants without embedded blk.40)
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_T_ROCMFPX-ldlq-had256.gguf \
  -md /path/to/mtp-Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx 32768 --spec mtp-greedy --draft-len 5 -n 256 \
  -p "Write a C++20 lock-free ring buffer."
```

### 2. Prefill & Decode Throughput Benchmark (`--bench`)

```bash
# 5 timed repetitions of PP2048 + TG128 on dual R9700 TP
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx 8192 --batch 4096 --spec none \
  --bench 2048 128 --reps 5

# Full native 1M context benchmark with Q8_0 KV cache
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx native --kv-type q8_0 --batch 4096 --spec none \
  --bench 32768 128 --reps 3
```

### 3. WikiText-2 Perplexity Evaluation (`--ppl`)

```bash
# Evaluates exact FP32 cross-entropy over 32 chunks of 512 tokens (single GPU)
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf \
  --devices 0 --ctx 4096 --ppl /path/to/wiki.test.raw --chunks 32
```

For large BF16 checkpoints that exceed one GPU's VRAM, enable Tier-1 pinned Host RAM offload:

```bash
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-bf16.gguf \
  --devices 0 --ram-offload-mb 8192 --ctx 1024 --batch 512 \
  --ppl /path/to/wiki.test.raw --chunks 32
```

### 4. OpenAI-Compatible HTTP/SSE Server (`--server`)

Start the server directly:

```bash
# Qwen4-35B-A3B on 2x R9700 TP, 1M native context, Q8_0 KV, MTP K=5
./build/rocmfpx-engine \
  -m /path/to/Qwen4-35B-A3B-Q4_0_ROCMI4.gguf \
  --devices 0,1 --ctx native --kv-type q8_0 --batch 4096 \
  --spec mtp-greedy --draft-len 5 \
  --server --host 127.0.0.1 --port 8095 --alias qwen4-35b-a3b-rocmfpx

# MiniCPM5-15B-A2.5B on 2x R9700 TP, 512K native FP16 KV context
./build/rocmfpx-engine \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf \
  --devices 0,1 --ctx 524288 --batch 2048 --spec none \
  --server --host 127.0.0.1 --port 8095 --alias minicpm5-15b-a2.5b-rocmfpx
```

Or use the included launcher scripts:

```bash
# Qwen4 launcher (supports --q4t, --q3t, --single, --dual, --dflash2, --f16-kv, --port)
ROCMFPX_MODEL_DIR=/path/to/qwen4/quants ./start-server.sh

# MiniCPM5 launcher (defaults to Q4_T_ROCMFPX; pass --fast for Q4_0_ROCMI4)
ROCMFPX_MODEL_DIR=/path/to/minicpm5/quants ./start-minicpm5.sh
```

Test the live endpoint:

```bash
curl -s http://127.0.0.1:8095/health

curl -s http://127.0.0.1:8095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minicpm5-15b-a2.5b-rocmfpx",
    "temperature": 0.6,
    "max_tokens": 256,
    "messages": [
      {"role": "user", "content": "Summarize how speculative decoding preserves exact output distributions."}
    ]
  }'
```

### CLI Options Reference

| Flag | Description |
|---|---|
| `-m <path>` | Path to target GGUF model |
| `-md <path>` | Optional external draft / MTP GGUF model |
| `--devices <0\|1\|0,1>` | AMD GPU index or comma-separated list for Tensor Parallelism |
| `--parallel <tp\|pp>` | Multi-GPU strategy (`tp` default) |
| `--ctx <N\|native>` | Max sequence length (`native` or `0` uses GGUF `context_length`) |
| `--kv-type <f16\|q8_0>` | KV cache precision (`q8_0` auto-enabled at `ctx >= 262144` when supported) |
| `--batch <N>` | Max prefill chunk size (default `2048`; use `4096` for 8K+ prompts) |
| `--spec <mode>` | `none`, `mtp`, `mtp-greedy`, `dflash`, `dflash2`, `dspark`, `ngram`, `hybrid` |
| `--draft-len <N>` | Draft tokens per round for `mtp`/`mtp-greedy` (default `4`; `5` optimal for Qwen4) |
| `--block-size <N>` | Parallel block width for `dflash`/`dflash2` (default `12`) |
| `--ram-offload-mb <N>` | Tier-1 pinned Host RAM offload budget (MiB) |
| `--ssd-cache-mb <N>` | Tier-2 NVMe SSD LRU cache size for PLE tables (MiB, default `2048`) |
| `--cold-ssd` | Drop SSD LRU cache & OS page cache before each rep |
| `--no-preswizzle` | Disable load-time AMD Tile-16 preswizzling |
| `--bench <pp> <tg>` | Pure prefill (`pp`) + decode (`tg`) benchmark |
| `--reps <N>` | Repeat benchmark/generation `N` times and report median/mean/stdev |
| `--ppl <file>` | Evaluate FP32 WikiText-2 / text perplexity (`--chunks N`, default `32`) |
| `--server` | Start OpenAI-compatible HTTP/SSE server (`--host`, `--port`, `--alias`, `--api-key`) |

---

## Tested Models, Quants & Verified Results

All results below were measured on **2× AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6 / 640 GB/s each, PCIe Gen5 x16 P2P=ON)** with an AMD Ryzen Threadripper 9980X and NVMe SSD. Full reproduction details are in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

### A. `Qwen4-35B-A3B` (40L Hybrid GDN + Full-Attn + 256E/8A MoE + PLE + Built-In `blk.40` MTP, 1M Native Context)

#### 1. Tested Quants & Model Quality (Official EvalPlus `evalplus==0.3.1` + WikiText-2 PPL + BF16 KLD)

| Quant | Disk Size *(incl. 19.7 GiB SSD PLE)* | Engine VRAM (`1×` / `2× TP`) | HumanEval Pass@1 | HumanEval+ (80×) Pass@1 | WikiText-2 PPL *(32 chunks)* | Mean KLD vs BF16 | Top-1 BF16 Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| *BF16 Reference* | 106 GiB | ~68 GiB | — | — | `6.0325 ± 0.1724` | `0.0000` | `100.00%` |
| **`Q4_T_ROCMFPX-ldlq-had256`** | 37.91 GiB | `19.20 GiB` / `10.43 + 10.41 GiB` | **`93.29%` (153/164)** | **`89.63%` (147/164)** | **`6.0040 ± 0.1741`** | **`0.0557`** | **`90.78%`** |
| **`Q4_0_ROCMI4`** *(built-in MTP)* | 37.67 GiB | `18.96 GiB` / `10.14 + 10.12 GiB` | **`93.90%` (154/164)** | **`88.41%` (145/164)** | `6.3951 ± 0.1873` | `0.1742` | `83.97%` |
| **`Q3_T_ROCMFPX-ldlq-had256`** | 33.84 GiB | `15.10 GiB` / `8.30 + 8.28 GiB` | `90.24%` (148/164)* | *not run* | **`6.0844 ± 0.1775`** | **`0.1133`** | **`87.27%`** |

*\*`Q3_T` HumanEval score is from the raw CLI evaluation pass (`max_tokens=512`); `Q4_T` and `Q4_0_ROCMI4` were evaluated through the full `--server` EvalPlus harness.*

#### 2. Throughput Summary (5-Rep Medians, `--batch 4096`)

| Quant | `1× R9700` PP2048 / PP8192 / PP20480 | `2× TP` PP2048 / PP4096 / PP8192 / PP20480 / PP65536 | `1×` Plain TG128 | `2× TP` Plain TG128 | Spec Decode (`MTP K=5`, C++ Code) |
|---|---:|---:|---:|---:|---:|
| **`Q4_0_ROCMI4`** | **7,897 / 7,310 / 6,266 tok/s** | **11,267 / 11,531 / 10,966 / 9,491 / 6,378 tok/s** | **140.88 tok/s** *(142.28 TG256)* | **139.87 tok/s** | **251.39** (`1×`) / **270.06 tok/s** (`2× TP`) |
| **`Q4_T_ROCMFPX-ldlq-had256`** | **7,019 / 6,624 / 5,743 tok/s** | **10,278 / 10,647 / 10,149 / 8,817 / — tok/s** | **109.80 tok/s** | **105.97 tok/s** | **210.20 tok/s** (`1×` w/ ext. `-md` MTP) |
| **`Q3_T_ROCMFPX-ldlq-had256`** | **7,089 / 6,650 / 5,764 tok/s** | **10,393 / 10,641 / 10,168 / 8,886 / — tok/s** | **112.66 tok/s** | **104.66 tok/s** | **204.82 tok/s** (`1×` w/ ext. `-md` MTP) |

- **Code Refactor Spec Decode (`Q4_0_ROCMI4`, `-n 256`, 5-rep median)**: **`336.75 tok/s`** (`dflash2`, `block=15`, `2.40×`) and **`327.16 tok/s`** (`mtp-greedy`, `K=5`, `95.5%` acceptance, `2.33×`).
- **Full Native 1,048,576 (1M) Context (`2× R9700 TP`, `Q8_0` KV)**: fits in `19.01 / 16.77 GiB` (`Q4_0_ROCMI4`) and `19.30 / 17.06 GiB` (`Q4_T_ROCMFPX-ldlq-had256`); **100% Needle-in-a-Haystack retrieval pass** verified at 41K, 82K, 165K, and **330,527 tokens**.

---

### B. `MiniCPM5-15B-A2.5B` (28L Full-Attn w/ `attn_gate` + 1L Dense / 27L 160E/16A Sigmoid MoE + Shared Expert, 512K Native Context)

#### 1. Tested Quants, Exact Parity & Quality (WikiText-2 PPL, 32 chunks / 8,192 scored tokens)

| Quant | Disk Size | BPW | WikiText-2 PPL | ΔPPL vs BF16 | Greedy Parity vs Reference |
|---|---:|---:|---:|---:|---|
| **`MiniCPM5-15B-A2.5B-bf16.gguf`** *(GPU[1] + Tier-1 RAM)* | 28.0 GiB | 16.01 | **`10.9371 ± 0.3582`** | baseline | Reference |
| **`MiniCPM5-15B-A2.5B-Q4_T_ROCMFPX.gguf`** *(Recommended)* | **7.62 GiB** | **4.37** | **`11.2248 ± 0.3711`** | **`+0.2877` (+2.6%)** | **100% token-exact** (1× & 2× TP) |
| **`MiniCPM5-15B-A2.5B-Q4_0_ROCMI4.gguf`** *(Max-Speed)* | **7.52 GiB** | **4.31** | `13.1827 ± 0.4548` | `+2.2456` (+20.5%) | **100% token-exact** (1× & 2× TP) |

#### 2. Throughput Summary (3-Rep Medians, Warm Cache)

| Quant & Hardware | `PP512` Prefill / Decode | `PP2048` Prefill / Decode | `PP8192` Prefill / Decode | `PP32768` Prefill / Decode | VRAM / GPU |
|---|---:|---:|---:|---:|---:|
| **`Q4_T_ROCMFPX` — 2× R9700 TP** | **6,402 / 167.8 tok/s** | **7,555 / 162.6 tok/s** | **6,271 / 139.0 tok/s** | **3,554 / 88.3 tok/s** | 4.4–5.2 GiB |
| **`Q4_T_ROCMFPX` — 1× R9700** | 3,897 / 141.6 tok/s | 4,470 / 115.7 tok/s* | 3,618 / 115.8 tok/s | — | 8.3–8.8 GiB |
| **`Q4_0_ROCMI4` — 2× R9700 TP** | **6,992 / 202.7 tok/s** | **8,030 / 190.9 tok/s** | **6,578 / 161.3 tok/s** | **3,651 / 96.9 tok/s** (`117.6` @ 128 splits) | 4.3–5.1 GiB |
| **`Q4_0_ROCMI4` — 1× R9700** | 4,338 / 164.2 tok/s | 4,823 / 156.6 tok/s | 3,829 / 131.9 tok/s | — | 8.2–8.7 GiB |
| **`Q4_0_ROCMI4` — 2× TP (512K Native Ctx)** | — | **7,796 tok/s** (`ctx=524288`, FP16 KV) | — | — | **11.4 / 11.3 GiB** |

*\*Measured prior to the GQA-16 `D=128` Split-KV kernel; post-kernel 1× `Q4_T_ROCMFPX` holds `141.6 tok/s` at `PP512` and `115.8 tok/s` at `PP8192`.*

- **Live `--server` Verification (`Q4_T_ROCMFPX`, 512K context, 2× TP, `11.5 GiB`/GPU)**: Verified prose + `<think>` separation (`163.3 tok/s`), SSE XML tool calling with nested array schema (`todo_write`, `166.7 tok/s`), and multi-turn `<tool_response>` prefix cache hits (`272/413` cached tokens, `40.9 ms` TTFT, `167.2 tok/s`).

---

## Repository Layout

```text
CMakeLists.txt               # CMake C++20 + HIP build (gfx1201 default, optional RCCL)
include/rocmfpx/
  types.hpp                  # GGUF/ROCmFPX/ROCmTrellis type traits & host helpers
  gguf.hpp                   # Model-agnostic GGUF parser & BPE tokenizer
  memory.hpp                 # 3-tier VRAM / Pinned Host RAM / NVMe SSD LRU manager
  comm.hpp                   # RCCL + PCIe-P2P multi-GPU communicator
  kernels.hpp                # HIP kernel workspace & launcher declarations
  speculative.hpp            # 7-mode speculative decoding coordinator
  engine.hpp                 # Core inference engine & rank state
  server.hpp                 # OpenAI-compatible HTTP/SSE server interface
src/
  gguf.cpp                   # GGUF v3 mmap/pread reader + tokenizer
  memory.cpp                 # Load-time Tile-16 preswizzler + TP sharding + SSD cache
  comm.cpp                   # RCCL AllReduce / AllGather / ReduceScatter + P2P setup
  kernels.hip                # Native RDNA4 HIP kernels (ROCmFPX, Trellis, WMMA, FA2, GDN, MoE, P2P)
  speculative.cpp            # Exact lossless speculative verification (greedy & T > 0)
  engine.cpp                 # Forward execution, 2-GPU HIP Graph capture, MTP, PPL, benchmarks
  server.cpp                 # Zero-dependency POSIX HTTP/1.1 + SSE server & XML tool parsers
  cli.cpp                    # CLI entrypoint
  tests.cpp                  # 7-test GPU verification suite
scripts/
  run_humaneval_plus.py      # Official EvalPlus HumanEval / HumanEval+ runner
  test_long_context.py       # Long-context Needle-in-a-Haystack harness
start-server.sh              # Qwen4-35B-A3B 2x R9700 1M-ctx server launcher
start-minicpm5.sh            # MiniCPM5-15B-A2.5B 2x R9700 512K-ctx server launcher
BENCHMARK_REPORT.md          # Detailed reproducibility logs and sprint metrics
```
