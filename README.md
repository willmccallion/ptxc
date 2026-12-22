# ptxc

A deep-learning compiler written from scratch in Rust. It takes an ONNX
model, optimises and fuses its graph, schedules each fused kernel for the
GPU, emits PTX directly, and runs the result through the CUDA driver API
with a statically planned memory arena and CUDA graphs.

**Status:** M6 is done and released as v0.1.0; M7, performance, is in
progress (D130).
- GPT-2 124M runs with FlashAttention-2-style fused attention. Its
  perplexity on WikiText-2 is within 0.001% of PyTorch's in f16 and equal
  in f32; ResNet-50 in f16 scores 76.54% top-1 on 5,000 ImageNet
  validation images, against PyTorch's 76.56%.
- The [results](#results) compare MLP, ResNet-50, BERT-base and GPT-2 in
  f32 and f16 with PyTorch eager, torch.compile, ONNX Runtime and
  TensorRT, and int8 and FP8 ResNet-50 and BERT-base with TensorRT.
- Where ptxc loses, the table shows it. TensorRT is the fastest framework
  on every case but FP8 ResNet-50 at batches 32 and 64, where ptxc is.
  ptxc is faster than PyTorch eager in 20 of the 28 float cases and than
  torch.compile in 15, and runs at 0.65x TensorRT in f32, 0.59x in f16,
  0.37x in int8 and 0.65x in FP8, as geometric means over each type's
  cases. Of M7's exit bars (D130), f16's and int8's against TensorRT are
  still short.
- From an ONNX file to a model ready to run, ptxc's compile and the
  driver's load of its PTX are faster than TensorRT's build at its
  thorough level 5 in all 42 cases, and at its default level 3 in 29.
- From M5, `ptxc tune` searches each model's kernels with a learned cost
  model, and tuned models beat TVM's MetaSchedule in 10 of 14 cases in a
  fraction of its tuning time.
- The correctness checks, from the ONNX node tests to fuzzing against ONNX
  Runtime, are described in [docs/TESTING.md](docs/TESTING.md).

See [the roadmap](docs/ROADMAP.md).

## Goals

- **Correct, checked from outside.**
  - Pass the official ONNX backend node tests.
  - Agree with a reference interpreter and ONNX Runtime on randomly
    generated graphs.
  - Match PyTorch on ResNet-50 ImageNet accuracy, GPT-2 perplexity and BERT
    outputs.
- **Fast, compared honestly.**
  - Matrix multiply against cuBLAS.
  - Whole models against PyTorch eager, torch.compile, the ONNX Runtime CUDA
    execution provider and TensorRT, in f16, int8 and FP8.
  - Tuning time against TVM/Ansor, and build time against TensorRT.
  - Published with the methodology in
    [docs/BENCHMARKING.md](docs/BENCHMARKING.md), including the cases where
    ptxc loses.
- **Self-contained.** The compiler path uses no cuBLAS, cuDNN, CUTLASS or
  NVRTC; those appear only as benchmark baselines. Kernels go from loop IR
  to PTX inside ptxc, with tensor cores used through `mma.sync`, `ldmatrix`
  and `cp.async`.

## Results

M5's GEMM, convolution and tuning sweeps, M7's whole-model and build
series of ptxc, and M6's of the baselines, whose driver and libraries are
unchanged since, on an RTX 4060 Ti with its SM locked at 2295 MHz, timed as
[docs/BENCHMARKING.md](docs/BENCHMARKING.md) describes and rendered from
the committed results by `ptxc-baselines render`. Percentages are of the
baseline's throughput, as a geometric mean over the problems.

### GEMM against cuBLAS

On this GPU cuBLASLt runs E4M3 only as NT, so the FP8 NN and TN rows have
no baseline. Its int8 NN and TN kernels are several times slower than its
NT ones, so ptxc's int8 percentages are highest where cuBLAS is slowest.

<!-- bench:gemm:begin -->
| Type | Layout | Problems | % of cuBLAS | % of best of 8 | Faster than cuBLAS | Slowest against cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| f16 | NN | 32 | 80% | 77% | 3 of 32 | 1x768x768 (53%) |
| f16 | NT | 32 | 86% | 82% | 6 of 32 | 16x2304x768 (52%) |
| f16 | TN | 32 | 78% | 74% | 4 of 32 | 1x2304x768 (37%) |
| bf16 | NN | 32 | 80% | 77% | 3 of 32 | 1x768x768 (53%) |
| bf16 | NT | 32 | 86% | 82% | 6 of 32 | 16x2304x768 (52%) |
| bf16 | TN | 32 | 78% | 75% | 4 of 32 | 1x2304x768 (38%) |
| e4m3 | NN | 32 | – | – | 0 of 0 | – |
| e4m3 | NT | 32 | 79% | 78% | 3 of 30 | 4x3072x768 (42%) |
| e4m3 | TN | 32 | – | – | 0 of 0 | – |
| i8 | NN | 32 | 129% | 123% | 26 of 32 | 1x3072x768 (52%) |
| i8 | NT | 32 | 94% | 82% | 10 of 32 | 4x768x3072 (56%) |
| i8 | TN | 32 | 115% | 108% | 17 of 32 | 1x3072x768 (46%) |
| f32 | NN | 32 | 96% | 90% | 7 of 32 | 1x768x768 (71%) |
| f32 | NT | 32 | 94% | 84% | 12 of 32 | 1000x1000x1000 (65%) |
| f32 | TN | 32 | 98% | 90% | 9 of 32 | 8192x8192x8192 (68%) |

f16 GEMMs with M, N and K at least 1024, geometric mean of cuBLAS's throughput: 90% (NN 90%, NT 89%, TN 91%).

Every case: [bench/results/2026-12-06-4ec2a09/gemm.md](bench/results/2026-12-06-4ec2a09/gemm.md).
<!-- bench:gemm:end -->

### ResNet-50's convolutions against cuDNN

ptxc compiles each layer NCHW, as ONNX gives it, and channels-last, the
layout its layout pass picks for convolution chains (D92). In NCHW its
input tiles copy element by element. The speed-up is ptxc channels-last
over ptxc NCHW.

<!-- bench:conv:begin -->
| Batch | Layers | % of cuDNN NCHW | Channels-last: % of cuDNN channels-last | Channels-last speed-up | Faster than NCHW | Slowest against NCHW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23 | 26% | 54% | 2.89x | 0 of 23 | layer4-reduce (9%) |
| 8 | 23 | 28% | 59% | 2.76x | 0 of 23 | layer3-3x3 (14%) |
| 32 | 23 | 32% | 64% | 2.75x | 0 of 23 | layer1-reduce (20%) |

Every case: [bench/results/2026-12-06-4ec2a09/conv.md](bench/results/2026-12-06-4ec2a09/conv.md).
<!-- bench:conv:end -->

### Whole models against PyTorch, torch.compile, ONNX Runtime and TensorRT

ptxc replays each model as one CUDA graph. PyTorch runs eager and compiled
with `torch.compile(mode="max-autotune")`; ONNX Runtime runs the same file
on its CUDA execution provider and TensorRT builds an engine from it, both
replayed from CUDA graphs. Quantized models are compared with TensorRT
alone (D126). Times are per batch, with the inputs and outputs on the
device; ptxc's copies to and from the host are timed apart. "vs fastest"
is ptxc's speed against the fastest baseline for the case.

<!-- bench:models:begin -->
| Model | Type | Batch | ptxc ms | PyTorch ms | torch.compile ms | ORT ms | TensorRT ms | vs fastest | ptxc samples/s | Copies ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | f32 | 1 | 0.01 | 0.03 | 0.04 | 0.02 | 0.01 | 0.86x | 111,841 | 0.01 |
| mlp | f32 | 64 | 0.05 | 0.04 | 0.05 | 0.03 | 0.03 | 0.60x | 1,314,060 | 0.03 |
| mlp | f32 | 1024 | 0.20 | 0.17 | 0.18 | 0.18 | 0.11 | 0.58x | 5,188,068 | 0.29 |
| mlp | f16 | 1 | 0.01 | 0.03 | 0.04 | 0.02 | 0.01 | 0.73x | 111,641 | 0.01 |
| mlp | f16 | 64 | 0.02 | 0.03 | 0.04 | 0.02 | 0.01 | 0.60x | 3,023,932 | 0.02 |
| mlp | f16 | 1024 | 0.06 | 0.06 | 0.06 | 0.07 | 0.03 | 0.51x | 16,907,175 | 0.16 |
| resnet50 | f32 | 1 | 2.97 | 2.91 | 2.60 | 2.65 | 1.37 | 0.46x | 337 | 0.07 |
| resnet50 | f32 | 8 | 10.92 | 10.95 | 10.34 | 11.12 | 6.22 | 0.57x | 733 | 0.42 |
| resnet50 | f32 | 32 | 39.46 | 49.82 | 40.46 | 51.76 | 23.78 | 0.60x | 811 | 1.60 |
| resnet50 | f32 | 64 | 77.85 | 104.60 | 81.04 | 102.30 | 46.24 | 0.59x | 822 | 3.21 |
| resnet50 | f16 | 1 | 1.18 | 1.61 | 0.88 | 4.47 | 0.47 | 0.40x | 847 | 0.04 |
| resnet50 | f16 | 8 | 3.96 | 5.16 | 3.34 | 10.86 | 1.48 | 0.37x | 2,018 | 0.22 |
| resnet50 | f16 | 32 | 14.08 | 23.31 | 14.30 | 35.04 | 7.46 | 0.53x | 2,273 | 0.81 |
| resnet50 | f16 | 64 | 27.01 | 51.52 | 30.37 | 69.48 | 15.74 | 0.58x | 2,370 | 1.60 |
| resnet50 | int8 | 1 | 1.02 | – | – | – | 0.35 | 0.34x | 979 | 0.07 |
| resnet50 | int8 | 8 | 3.85 | – | – | – | 1.13 | 0.29x | 2,076 | 0.42 |
| resnet50 | int8 | 32 | 13.12 | – | – | – | 4.76 | 0.36x | 2,440 | 1.60 |
| resnet50 | int8 | 64 | 25.27 | – | – | – | 10.20 | 0.40x | 2,533 | 3.20 |
| resnet50 | fp8 | 1 | 1.03 | – | – | – | 0.48 | 0.46x | 973 | 0.07 |
| resnet50 | fp8 | 8 | 3.86 | – | – | – | 3.08 | 0.80x | 2,072 | 0.42 |
| resnet50 | fp8 | 32 | 15.42 | – | – | – | 15.85 | 1.03x | 2,075 | 1.60 |
| resnet50 | fp8 | 64 | 30.02 | – | – | – | 32.49 | 1.08x | 2,132 | 3.21 |
| bert-base, 128 tokens | f32 | 1 | 3.43 | 4.08 | 3.68 | 3.51 | 2.62 | 0.76x | 291 | 0.06 |
| bert-base, 128 tokens | f32 | 8 | 21.02 | 19.04 | 18.34 | 18.78 | 14.21 | 0.68x | 381 | 0.31 |
| bert-base, 128 tokens | f32 | 32 | 82.77 | 79.22 | 74.82 | 79.65 | 62.75‡ | 0.76x | 387 | 1.05 |
| bert-base, 128 tokens | f16 | 1 | 1.28 | 2.19 | 1.47 | 1.41 | 0.97 | 0.76x | 780 | 0.03 |
| bert-base, 128 tokens | f16 | 8 | 6.45 | 7.02 | 6.21 | 6.81 | 3.41 | 0.53x | 1,240 | 0.18 |
| bert-base, 128 tokens | f16 | 32 | 23.33 | 27.78 | 26.06 | 27.42 | 12.21 | 0.52x | 1,372 | 0.56 |
| bert-base, 128 tokens | int8 | 1 | 1.48 | – | – | – | 0.75 | 0.51x | 675 | 0.06 |
| bert-base, 128 tokens | int8 | 8 | 6.92 | – | – | – | 2.68 | 0.39x | 1,156 | 0.31 |
| bert-base, 128 tokens | int8 | 32 | 25.21 | – | – | – | 8.84 | 0.35x | 1,270 | 1.04 |
| bert-base, 128 tokens | fp8 | 1 | 1.52 | – | – | – | 0.72 | 0.47x | 659 | 0.06 |
| bert-base, 128 tokens | fp8 | 8 | 7.11 | – | – | – | 3.14 | 0.44x | 1,125 | 0.31 |
| bert-base, 128 tokens | fp8 | 32 | 26.80 | – | – | – | 15.05 | 0.56x | 1,194 | 1.05 |
| gpt2, 128 tokens | f32 | 1 | 4.62 | 5.23 | 4.27 | 4.71 | 3.31 | 0.72x | 216 | 2.03 |
| gpt2, 512 tokens | f32 | 1 | 17.61 | 16.40 | 13.65 | 15.85 | 11.43‡ | 0.65x | 57 | 7.98 |
| gpt2, 128 tokens | f32 | 8 | 31.00 | 28.91 | 24.47 | 26.27 | 19.79‡ | 0.64x | 258 | 15.89 |
| gpt2, 512 tokens | f32 | 8 | 139.33 | 174.71 | 119.08 | 136.65 | 99.97† | 0.72x | 57 | 63.34 |
| gpt2, 128 tokens | f16 | 1 | 1.68 | 2.89 | 1.86 | 2.09 | 1.50 | 0.89x | 594 | 1.05 |
| gpt2, 512 tokens | f16 | 1 | 4.88 | 7.21 | 5.83 | 6.56 | 3.56 | 0.73x | 205 | 4.01 |
| gpt2, 128 tokens | f16 | 8 | 9.42 | 11.63 | 9.64 | 10.69 | 6.11 | 0.65x | 849 | 7.96 |
| gpt2, 512 tokens | f16 | 8 | 33.48 | 75.62 | 43.62 | 55.80 | 24.00 | 0.72x | 239 | 31.70 |

† The GPU reported a power or thermal cap during the series; its clocks held.

‡ The GPU's power cap pulled the SM clock below the lock during this baseline's series, which can only slow it; the lowest clock read at the end of one was 2235 MHz.

Every case: [bench/results/2026-12-22-c9ffe30/models.md](bench/results/2026-12-22-c9ffe30/models.md).
<!-- bench:models:end -->

### Tuning against TVM's MetaSchedule

`ptxc tune` searches each model's workloads for a trial budget; TVM's
MetaSchedule tunes the same file for as many trials. Times are as above;
tuning times are wall-clock, from the first trial to the last.

<!-- bench:tuning:begin -->
| Model | Type | Batch | Default ms | Tuned ms | Speed-up | TVM ms | vs TVM | Trials | ptxc tuning s | TVM trials | TVM tuning s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet50 | f32 | 1 | 8.28 | 2.76 | 3.00x | 3.14 | 1.14x | 1,000 | 51 | 1,029 | 804 |
| resnet50 | f32 | 8 | 32.47 | 15.69 | 2.07x | 14.29 | 0.91x | 1,000 | 120 | 1,020 | 853 |
| resnet50 | f32 | 32 | 121.10 | 54.62 | 2.22x | 54.98 | 1.01x | 1,000 | 382 | 1,024 | 1,050 |
| resnet50 | f32 | 64 | 239.46 | 108.29 | 2.21x | 103.40 | 0.95x | 1,000 | 730 | 1,018 | 1,127 |
| resnet50 | f16 | 1 | 1.28 | 0.82 | 1.57x | 1.48 | 1.82x | 1,000 | 72 | 1,027 | 966 |
| resnet50 | f16 | 8 | 4.87 | 3.81 | 1.28x | 5.05 | 1.32x | 1,000 | 119 | 1,026 | 978 |
| resnet50 | f16 | 32 | 17.54 | 14.30 | 1.23x | 16.89 | 1.18x | 1,000 | 305 | 1,024 | 986 |
| resnet50 | f16 | 64 | 33.15 | 27.84 | 1.19x | 34.46 | 1.24x | 1,000 | 526 | 1,024 | 1,056 |
| bert-base, 128 tokens | f32 | 1 | 3.70 | 3.03 | 1.22x | 5.02 | 1.66x | 1,000 | 46 | 1,016 | 957 |
| bert-base, 128 tokens | f32 | 8 | 22.50 | 18.11 | 1.24x | 22.24 | 1.23x | 1,000 | 68 | 1,059 | 995 |
| bert-base, 128 tokens | f32 | 32 | 88.95 | 73.27 | 1.21x | 87.11 | 1.19x | 1,000 | 217 | 1,055 | 1,031 |
| bert-base, 128 tokens | f16 | 1 | 1.66 | 1.56 | 1.06x | 1.74 | 1.12x | 1,000 | 60 | 1,015 | 1,021 |
| bert-base, 128 tokens | f16 | 8 | 10.52 | 7.54 | 1.40x | 5.16 | 0.68x | 1,000 | 96 | 1,057 | 1,070 |
| bert-base, 128 tokens | f16 | 32 | 34.01 | 27.72 | 1.23x | 19.54 | 0.70x | 1,000 | 229 | 1,053 | 1,102 |
<!-- bench:tuning:end -->

### Build time against TensorRT

The wall time from an ONNX file to a model ready to run: ptxc's compile and
the driver's load of its PTX, against TensorRT's engine build at its
default optimization level and at level 5, its timed engines' (D128).

<!-- bench:build:begin -->
| Model | Type | Batch | ptxc compile s | ptxc load s | ptxc total s | TensorRT level 3 s | TensorRT level 5 s | vs level 3 | vs level 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mlp | f32 | 1 | 0.0 | 0.0 | 0.0 | 0.7 | 1.5 | 32.72x | 65.66x |
| mlp | f32 | 64 | 0.0 | 0.1 | 0.1 | 0.4 | 1.4 | 3.00x | 10.59x |
| mlp | f32 | 1024 | 0.0 | 0.1 | 0.1 | 0.5 | 2.2 | 3.54x | 17.11x |
| mlp | f16 | 1 | 0.0 | 0.0 | 0.0 | 0.4 | 3.1 | 22.58x | 156.86x |
| mlp | f16 | 64 | 0.0 | 0.1 | 0.1 | 0.5 | 3.2 | 6.32x | 42.15x |
| mlp | f16 | 1024 | 0.0 | 0.1 | 0.1 | 0.5 | 3.7 | 5.40x | 39.91x |
| resnet50 | f32 | 1 | 0.5 | 2.2 | 2.7 | 11.2 | 27.8 | 4.12x | 10.25x |
| resnet50 | f32 | 8 | 0.5 | 2.3 | 2.7 | 12.0 | 33.2 | 4.42x | 12.19x |
| resnet50 | f32 | 32 | 0.5 | 2.2 | 2.6 | 19.3 | 58.3 | 7.32x | 22.16x |
| resnet50 | f32 | 64 | 0.5 | 2.2 | 2.6 | 31.0 | 92.3 | 11.71x | 34.82x |
| resnet50 | f16 | 1 | 0.3 | 2.1 | 2.4 | 12.2 | 35.0 | 5.12x | 14.65x |
| resnet50 | f16 | 8 | 0.3 | 3.6 | 4.0 | 12.2 | 38.5 | 3.10x | 9.74x |
| resnet50 | f16 | 32 | 0.3 | 2.9 | 3.2 | 14.6 | 54.1 | 4.53x | 16.71x |
| resnet50 | f16 | 64 | 0.3 | 1.7 | 2.0 | 19.2 | 78.9 | 9.77x | 40.11x |
| resnet50 | int8 | 1 | 0.6 | 3.5 | 4.1 | 14.3 | 38.1 | 3.53x | 9.37x |
| resnet50 | int8 | 8 | 0.6 | 6.1 | 6.8 | 60.4 | 85.9 | 8.95x | 12.72x |
| resnet50 | int8 | 32 | 0.6 | 4.7 | 5.3 | 63.5 | 99.5 | 11.89x | 18.64x |
| resnet50 | int8 | 64 | 0.6 | 2.7 | 3.3 | 67.2 | 111.2 | 20.65x | 34.17x |
| resnet50 | fp8 | 1 | 0.3 | 2.7 | 3.0 | 3.0 | 16.2 | 0.99x | 5.36x |
| resnet50 | fp8 | 8 | 0.3 | 4.3 | 4.6 | 3.2 | 17.5 | 0.70x | 3.79x |
| resnet50 | fp8 | 32 | 0.3 | 3.6 | 3.9 | 4.9 | 26.5 | 1.24x | 6.74x |
| resnet50 | fp8 | 64 | 0.3 | 2.1 | 2.5 | 7.2 | 40.0 | 2.93x | 16.32x |
| bert-base, 128 tokens | f32 | 1 | 1.2 | 3.7 | 4.9 | 2.1 | 13.4 | 0.42x | 2.73x |
| bert-base, 128 tokens | f32 | 8 | 1.3 | 3.6 | 4.9 | 2.9 | 22.9 | 0.60x | 4.72x |
| bert-base, 128 tokens | f32 | 32 | 1.3 | 3.6 | 4.8 | 5.4 | 44.5 | 1.11x | 9.21x |
| bert-base, 128 tokens | f16 | 1 | 0.6 | 5.5 | 6.1 | 11.2 | 32.7 | 1.85x | 5.40x |
| bert-base, 128 tokens | f16 | 8 | 0.6 | 5.1 | 5.7 | 11.3 | 35.8 | 1.99x | 6.31x |
| bert-base, 128 tokens | f16 | 32 | 0.6 | 5.1 | 5.7 | 17.1 | 51.9 | 3.00x | 9.09x |
| bert-base, 128 tokens | int8 | 1 | 1.4 | 4.0 | 5.4 | 2.2 | 16.9 | 0.41x | 3.13x |
| bert-base, 128 tokens | int8 | 8 | 1.4 | 4.1 | 5.6 | 2.3 | 18.6 | 0.41x | 3.34x |
| bert-base, 128 tokens | int8 | 32 | 1.4 | 4.1 | 5.6 | 2.5 | 22.6 | 0.44x | 4.06x |
| bert-base, 128 tokens | fp8 | 1 | 0.6 | 3.8 | 4.3 | 2.6 | 12.1 | 0.60x | 2.79x |
| bert-base, 128 tokens | fp8 | 8 | 0.6 | 3.9 | 4.4 | 3.0 | 14.1 | 0.67x | 3.17x |
| bert-base, 128 tokens | fp8 | 32 | 0.6 | 3.9 | 4.4 | 3.1 | 19.2 | 0.70x | 4.32x |
| gpt2, 128 tokens | f32 | 1 | 1.5 | 3.1 | 4.6 | 3.2 | 22.3 | 0.69x | 4.87x |
| gpt2, 512 tokens | f32 | 1 | 1.5 | 3.1 | 4.5 | 5.1 | 39.1 | 1.13x | 8.59x |
| gpt2, 128 tokens | f32 | 8 | 1.5 | 3.1 | 4.6 | 7.6 | 59.6 | 1.66x | 12.97x |
| gpt2, 512 tokens | f32 | 8 | 1.5 | 3.2 | 4.7 | 20.5 | 110.6 | 4.41x | 23.77x |
| gpt2, 128 tokens | f16 | 1 | 0.7 | 4.4 | 5.0 | 3.4 | 22.4 | 0.67x | 4.46x |
| gpt2, 512 tokens | f16 | 1 | 0.7 | 4.0 | 4.7 | 3.9 | 26.2 | 0.83x | 5.61x |
| gpt2, 128 tokens | f16 | 8 | 0.7 | 4.0 | 4.7 | 5.3 | 34.4 | 1.13x | 7.36x |
| gpt2, 512 tokens | f16 | 8 | 1.0 | 4.0 | 5.0 | 17.8 | 89.6 | 3.57x | 18.00x |
<!-- bench:build:end -->

## Pipeline

```
ONNX → graph IR → rewrites, folding, layout, fusion → loop IR (compute + schedule)
     → GPU schedules (tiling, tensor cores, pipelining; autotuned) → PTX → Program → runtime
```

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes each stage, its data
structures and the crate boundaries.

## Repository

| Path | Contents |
|---|---|
| `crates/` | The Rust workspace: 21 crates, IRs independent of the CUDA runtime |
| `baselines/` | Python (uv): model export, reference outputs, baseline benchmarks |
| `bench/results/` | Benchmark results as JSON, committed at milestones |
| `docs/` | Architecture, roadmap, testing, benchmarking, decisions |
| `data/` | Downloaded models, datasets and test data (not committed) |

## Development

The dev shell (`direnv allow`, or `nix develop`) provides the pinned Rust
toolchain, uv, ptxas and cuBLAS (for `ptxc-bench` only).

```sh
cargo build
cargo test                    # needs no GPU
cargo test --features gpu     # device tests
cargo xtask check-deps        # crate dependency rules
```

Target hardware: NVIDIA RTX 4060 Ti (Ada, sm_89). Architectures are
described as data in `ptxc-target`.

Pushing a tag `v<version>` that matches the workspace version releases it:
`.github/workflows/release.yml` runs CI's checks on the tagged commit and
attaches the `ptxc` binary for Linux x86-64.

## Licence

MIT or Apache-2.0, at your option.
