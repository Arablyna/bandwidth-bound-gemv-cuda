# bandwidth-bound-gemv-cuda

Bandwidth-bound CUDA GEMV kernels for batch-size-1 LLM decode. I start from a naive baseline, optimize it around memory access, benchmark every version against cuBLAS, and use Nsight Compute to confirm the best kernel is memory-bandwidth-bound rather than compute-bound.

All CUDA is written as strings inside a single self-contained notebook and compiled with CuPy, so there is no separate build step or `.cu` file to manage.

## Why GEMV, and why batch size 1

At batch size 1, the performance-critical parts of LLM decoding behave like matrix-vector (GEMV) rather than matrix-matrix operations: the weight matrix is streamed once and each weight is used exactly once, so there is almost no reuse to amortize. FP32 GEMV has an arithmetic intensity of about 0.5 FLOP/byte, which puts it firmly on the memory-bandwidth-bound side of the roofline. In that regime, memory-bandwidth utilization (MBU) matters more than FLOP utilization (MFU). This project studies how far a simple GEMV kernel can be pushed toward the DRAM bandwidth roof, and how close it can get to a tuned library.

## What is in the notebook

- Six FP32 kernels, built as a progression: naive thread-per-row, block-per-row with a shared-memory reduction, block-per-row with a warp-shuffle reduction, `float4` vectorized loads, a `float4` + unroll variant, and a two-rows-per-block variant included as a deliberate contrast.
- An FP16 kernel (`float4`-of-halves, eight halves per vectorized load, FP32 accumulation), since decode runs in FP16/BF16 rather than FP32.
- A cuBLAS baseline, so each custom kernel is reported as a fraction of a tuned library rather than only relative to my own naive version.
- Correctness validation of every kernel against a NumPy reference.
- CUDA-event benchmarking on small and large matrices.
- Nsight Compute profiling of the best FP32 kernel and of the FP16 kernel, reading DRAM throughput, SM throughput, and kernel time.

## Results (Tesla T4, M = K = 8192)

Effective GB/s below is the algorithmic lower bound (minimum bytes moved divided by time). It is a sanity check; the Nsight DRAM percentage is the number I actually trust.

### FP32, large benchmark

| Kernel                               | Time (ms) | Est. eff. GB/s | % of cuBLAS |
| ------------------------------------ | --------: | -------------: | ----------: |
| thread_per_row (naive)               |    5.0077 |          53.62 |       20.0% |
| block_per_row (shared-mem reduction) |    1.0720 |         250.48 |       93.4% |
| block_per_row_shfl (warp-shuffle)    |    1.1544 |         232.59 |       86.7% |
| block_per_row_float4                 |    0.9758 |         275.17 |      parity |
| float4_unroll4                       |    1.0001 |         268.46 |      parity |
| two_rows_per_block                   |    1.0174 |         263.91 |       98.4% |
| cuBLAS (reference)                   |    1.0014 |         268.13 |        100% |

The best custom kernel reaches parity with cuBLAS (within run-to-run noise) at roughly 86% of the T4's approx. 320 GB/s spec peak. The dominant gain is the naive-to-coalesced step; vectorized loads add a few more percent.

### FP16, large benchmark

| Kernel                  | Time (ms) | Est. eff. GB/s |
| ----------------------- | --------: | -------------: |
| fp16_vec8               |    0.4807 |         279.30 |
| cuBLAS FP16 (reference) |    0.5297 |         253.47 |

FP16 runs in roughly half the FP32 time, which is the expected result for a bandwidth-bound workload: the same DRAM rate moves half the bytes.

### Nsight Compute (best kernels)

| Kernel                           | DRAM throughput | SM throughput | Kernel time |
| -------------------------------- | --------------: | ------------: | ----------: |
| gemv_block_per_row_float4 (FP32) |          96.71% |        13.59% |   988.29 us |
| gemv_fp16_vec8 (FP16)            |          95.28% |        32.65% |   493.15 us |

Both kernels sit near the DRAM roof with low SM utilization, which is the signature of a memory-bound kernel: the bottleneck is streaming weights from GPU memory, not floating-point throughput. Profiler kernel times match the CUDA-event times, confirming the benchmark measured the kernel itself rather than launch or synchronization overhead.

## How to run

The notebook runs on Google Colab (T4 or any NVIDIA GPU) or any local machine with an NVIDIA GPU, CUDA 12.x, and CuPy. Open `bandwidth_oriented_cuda_gemv.ipynb` and run all cells top to bottom. CuPy compiles the kernels from the in-notebook source. The Nsight Compute cells require `ncu` on the path and permission to read GPU performance counters (available by default on Colab; on some machines this needs elevated privileges).

## Limitations

This was run on a Tesla T4 (approx. 320 GB/s), which is very different from datacenter inference targets like MI300X (approx. 5.3 TB/s HBM3) or H200 (approx. 4.8 TB/s HBM3e). The methodology transfers (coalescing, vectorized loads, warp-level reductions, roofline reasoning, profiler-confirmed MBU), but the absolute numbers do not. On Hopper or CDNA the optimal vector width and grid would need retuning, and an AMD port would move to HIP with 64-wide wavefronts, changing the warp-shuffle reduction. The project also isolates a single GEMV rather than a fused decode pass, and uses a square 8192x8192 shape rather than real decoder projection sizes. These are stated in full in the notebook's limitations section.
