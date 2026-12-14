# ptxc

A deep-learning compiler written from scratch in Rust. It takes an ONNX
model, optimises and fuses its graph, schedules each fused kernel for the
GPU, emits PTX directly, and runs the result through the CUDA driver API
with a statically planned memory arena and CUDA graphs.

**Status:** M5, the autotuner and cost model, is done. `ptxc tune`
searches each model's kernels from sketch rules, checks every candidate
on the GPU against the default schedule's outputs before timing it, and
stores the best in a records file the compiler reads.
- Tuning for 1,000 trials makes every model case faster than its default
  schedules: ResNet-50 f32 2.07–3.00x, ResNet-50 f16 1.19–1.57x and
  BERT-base 1.06–1.40x.
- Against TVM's MetaSchedule tuning the same files for as many trials,
  ptxc's tuned models are faster in 10 of 14 cases, and its tuning takes
  46–730 s to MetaSchedule's 804–1,127 s.
- The learned cost model ranks held-out records with a Kendall τ of
  0.48–0.82, against 0.22–0.43 for the roofline model alone (−0.03 on
  BERT f16 at batch 32).
- New default schedules for the CUDA-core products lifted f32 GEMMs from
  55–56% to 94–98% of cuBLAS.
- From M4, ResNet-50 and BERT-base compile from ONNX in f32 and f16 and
  replay as one CUDA graph each, from an arena planned at compile time.
  ResNet-50 in f16 scores 76.54% top-1 on 5,000 ImageNet validation
  images, against PyTorch's 76.56%, and BERT-base matches ONNX Runtime and
  PyTorch within each type's tolerance.
- Where ptxc loses, the [results](#results) show it:
  - Tuned ResNet-50 in f32 at batches 8 to 64 runs at 0.70–0.97x of
    PyTorch eager.
  - Tuned BERT-base in f16 at batches 8 and 32 is about 1.4x slower than
    MetaSchedule's, and at batch 8 slower than PyTorch eager and ONNX
    Runtime.
  - The default schedules, without a records file, are still well behind
    on f32: ResNet-50 runs at 0.34–0.44x of PyTorch.
- M2's correctness checks, from the ONNX node tests to fuzzing against ONNX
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

M5's GEMM, convolution and tuning sweeps and M6's whole-model and build
series, on an RTX 4060 Ti with its SM locked at 2295 MHz, timed as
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
| mlp | f32 | 1 | 0.01 | 0.03 | 0.04 | 0.02 | 0.01 | 0.62x | 79,821 | 0.01 |
| mlp | f32 | 64 | 0.05 | 0.04 | 0.05 | 0.03 | 0.03 | 0.60x | 1,314,060 | 0.03 |
| mlp | f32 | 1024 | 0.20 | 0.17 | 0.18 | 0.18 | 0.11 | 0.58x | 5,188,068 | 0.30 |
| mlp | f16 | 1 | 0.01 | 0.03 | 0.04 | 0.02 | 0.01 | 0.53x | 80,697 | 0.01 |
| mlp | f16 | 64 | 0.02 | 0.03 | 0.04 | 0.02 | 0.01 | 0.60x | 3,033,391 | 0.02 |
| mlp | f16 | 1024 | 0.07 | 0.06 | 0.06 | 0.07 | 0.03 | 0.44x | 14,774,416 | 0.16 |
| resnet50 | f32 | 1 | 8.30 | 2.91 | 2.60 | 2.65 | 1.37 | 0.17x | 121 | 0.07 |
| resnet50 | f32 | 8 | 32.53 | 10.95 | 10.34 | 11.12 | 6.22 | 0.19x | 246 | 0.42 |
| resnet50 | f32 | 32 | 121.26 | 49.82 | 40.46 | 51.76 | 23.78 | 0.20x | 264 | 1.61 |
| resnet50 | f32 | 64 | 239.93 | 104.60 | 81.04 | 102.30 | 46.24 | 0.19x | 267 | 3.23 |
| resnet50 | f16 | 1 | 1.29 | 1.61 | 0.88 | 4.47 | 0.47 | 0.37x | 777 | 0.04 |
| resnet50 | f16 | 8 | 4.76 | 5.16 | 3.34 | 10.86 | 1.48 | 0.31x | 1,680 | 0.23 |
| resnet50 | f16 | 32 | 17.46 | 23.31 | 14.30 | 35.04 | 7.46 | 0.43x | 1,833 | 0.82 |
| resnet50 | f16 | 64 | 32.89 | 51.52 | 30.37 | 69.48 | 15.74 | 0.48x | 1,946 | 1.61 |
| resnet50 | int8 | 1 | 1.35 | – | – | – | 0.35 | 0.26x | 743 | 0.07 |
| resnet50 | int8 | 8 | 5.79 | – | – | – | 1.13 | 0.20x | 1,382 | 0.43 |
| resnet50 | int8 | 32 | 20.06 | – | – | – | 4.76 | 0.24x | 1,595 | 1.61 |
| resnet50 | int8 | 64 | 38.78 | – | – | – | 10.20 | 0.26x | 1,650 | 3.22 |
| resnet50 | fp8 | 1 | 9.76 | – | – | – | 0.48 | 0.05x | 102 | 0.07 |
| resnet50 | fp8 | 8 | 37.67 | – | – | – | 3.08 | 0.08x | 212 | 0.42 |
| resnet50 | fp8 | 32 | 140.01 | – | – | – | 15.85 | 0.11x | 229 | 1.61 |
| resnet50 | fp8 | 64 | 276.16 | – | – | – | 32.49 | 0.12x | 232 | 3.23 |
| bert-base, 128 tokens | f32 | 1 | 3.69 | 4.08 | 3.68 | 3.51 | 2.62 | 0.71x | 271 | 0.06 |
| bert-base, 128 tokens | f32 | 8 | 22.21 | 19.04 | 18.34 | 18.78 | 14.21 | 0.64x | 360 | 0.31 |
| bert-base, 128 tokens | f32 | 32 | 87.95 | 79.22 | 74.82 | 79.65 | 62.75‡ | 0.71x | 364 | 1.05 |
| bert-base, 128 tokens | f16 | 1 | 1.66 | 2.19 | 1.47 | 1.41 | 0.97 | 0.59x | 602 | 0.03 |
| bert-base, 128 tokens | f16 | 8 | 10.15 | 7.02 | 6.21 | 6.81 | 3.41 | 0.34x | 788 | 0.18 |
| bert-base, 128 tokens | f16 | 32 | 32.60 | 27.78 | 26.06 | 27.42 | 12.21 | 0.37x | 982 | 0.56 |
| bert-base, 128 tokens | int8 | 1 | 1.92 | – | – | – | 0.75 | 0.39x | 521 | 0.06 |
| bert-base, 128 tokens | int8 | 8 | 10.60 | – | – | – | 2.68 | 0.25x | 755 | 0.31 |
| bert-base, 128 tokens | int8 | 32 | 37.17 | – | – | – | 8.84 | 0.24x | 861 | 1.05 |
| bert-base, 128 tokens | fp8 | 1 | 1.77 | – | – | – | 0.72 | 0.40x | 564 | 0.06 |
| bert-base, 128 tokens | fp8 | 8 | 9.51 | – | – | – | 3.14 | 0.33x | 841 | 0.31 |
| bert-base, 128 tokens | fp8 | 32 | 34.39 | – | – | – | 15.05 | 0.44x | 930 | 1.05 |
| gpt2, 128 tokens | f32 | 1 | 5.22 | 5.23 | 4.27 | 4.71 | 3.31 | 0.63x | 192 | 2.03 |
| gpt2, 512 tokens | f32 | 1 | 19.72 | 16.40 | 13.65 | 15.85 | 11.43‡ | 0.58x | 51 | 7.98 |
| gpt2, 128 tokens | f32 | 8 | 34.58 | 28.91 | 24.47 | 26.27 | 19.79‡ | 0.57x | 231 | 15.91 |
| gpt2, 512 tokens | f32 | 8 | 175.02 | 174.71 | 119.08 | 136.65 | 99.97† | 0.57x | 46 | 63.35 |
| gpt2, 128 tokens | f16 | 1 | 2.38 | 2.89 | 1.86 | 2.09 | 1.50 | 0.63x | 420 | 1.04 |
| gpt2, 512 tokens | f16 | 1 | 7.79 | 7.21 | 5.83 | 6.56 | 3.56 | 0.46x | 128 | 4.01 |
| gpt2, 128 tokens | f16 | 8 | 14.61 | 11.63 | 9.64 | 10.69 | 6.11 | 0.42x | 547 | 7.97 |
| gpt2, 512 tokens | f16 | 8 | 57.11 | 75.62 | 43.62 | 55.80 | 24.00 | 0.42x | 140 | 31.70 |

† The GPU reported a power or thermal cap during the series; its clocks held.

‡ The GPU's power cap pulled the SM clock below the lock during this baseline's series, which can only slow it; the lowest clock read at the end of one was 2235 MHz.

Every case: [bench/results/2026-12-13-4eb6291/models.md](bench/results/2026-12-13-4eb6291/models.md).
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
| mlp | f32 | 1 | 0.0 | 0.0 | 0.0 | 0.7 | 1.5 | 29.04x | 58.28x |
| mlp | f32 | 64 | 0.0 | 0.1 | 0.1 | 0.4 | 1.4 | 2.88x | 10.19x |
| mlp | f32 | 1024 | 0.0 | 0.1 | 0.1 | 0.5 | 2.2 | 3.36x | 16.26x |
| mlp | f16 | 1 | 0.0 | 0.0 | 0.0 | 0.4 | 3.1 | 20.83x | 144.69x |
| mlp | f16 | 64 | 0.0 | 0.1 | 0.1 | 0.5 | 3.2 | 5.73x | 38.22x |
| mlp | f16 | 1024 | 0.0 | 0.4 | 0.4 | 0.5 | 3.7 | 1.26x | 9.29x |
| resnet50 | f32 | 1 | 0.5 | 1.9 | 2.4 | 11.2 | 27.8 | 4.65x | 11.58x |
| resnet50 | f32 | 8 | 0.5 | 2.1 | 2.5 | 12.0 | 33.2 | 4.75x | 13.12x |
| resnet50 | f32 | 32 | 0.5 | 1.9 | 2.4 | 19.3 | 58.3 | 7.93x | 24.04x |
| resnet50 | f32 | 64 | 0.5 | 1.9 | 2.4 | 31.0 | 92.3 | 12.86x | 38.25x |
| resnet50 | f16 | 1 | 0.3 | 3.0 | 3.3 | 12.2 | 35.0 | 3.72x | 10.65x |
| resnet50 | f16 | 8 | 0.4 | 6.4 | 6.7 | 12.2 | 38.5 | 1.82x | 5.73x |
| resnet50 | f16 | 32 | 0.4 | 7.0 | 7.4 | 14.6 | 54.1 | 1.99x | 7.33x |
| resnet50 | f16 | 64 | 0.4 | 6.7 | 7.1 | 19.2 | 78.9 | 2.72x | 11.14x |
| resnet50 | int8 | 1 | 0.5 | 6.3 | 6.8 | 14.3 | 38.1 | 2.10x | 5.57x |
| resnet50 | int8 | 8 | 0.7 | 12.5 | 13.2 | 60.4 | 85.9 | 4.58x | 6.51x |
| resnet50 | int8 | 32 | 0.8 | 14.9 | 15.7 | 63.5 | 99.5 | 4.04x | 6.34x |
| resnet50 | int8 | 64 | 0.7 | 15.0 | 15.7 | 67.2 | 111.2 | 4.27x | 7.07x |
| resnet50 | fp8 | 1 | 0.2 | 2.7 | 2.9 | 3.0 | 16.2 | 1.04x | 5.67x |
| resnet50 | fp8 | 8 | 0.2 | 2.8 | 3.0 | 3.2 | 17.5 | 1.07x | 5.79x |
| resnet50 | fp8 | 32 | 0.2 | 2.7 | 2.9 | 4.9 | 26.5 | 1.67x | 9.12x |
| resnet50 | fp8 | 64 | 0.2 | 2.7 | 2.9 | 7.2 | 40.0 | 2.46x | 13.71x |
| bert-base, 128 tokens | f32 | 1 | 1.3 | 4.1 | 5.4 | 2.1 | 13.4 | 0.38x | 2.47x |
| bert-base, 128 tokens | f32 | 8 | 1.3 | 4.1 | 5.4 | 2.9 | 22.9 | 0.54x | 4.25x |
| bert-base, 128 tokens | f32 | 32 | 1.3 | 4.1 | 5.4 | 5.4 | 44.5 | 1.00x | 8.31x |
| bert-base, 128 tokens | f16 | 1 | 0.6 | 5.9 | 6.5 | 11.2 | 32.7 | 1.73x | 5.03x |
| bert-base, 128 tokens | f16 | 8 | 0.6 | 6.8 | 7.4 | 11.3 | 35.8 | 1.52x | 4.82x |
| bert-base, 128 tokens | f16 | 32 | 0.7 | 6.8 | 7.4 | 17.1 | 51.9 | 2.30x | 6.97x |
| bert-base, 128 tokens | int8 | 1 | 1.0 | 6.2 | 7.2 | 2.2 | 16.9 | 0.31x | 2.34x |
| bert-base, 128 tokens | int8 | 8 | 1.2 | 18.9 | 20.1 | 2.3 | 18.6 | 0.11x | 0.92x |
| bert-base, 128 tokens | int8 | 32 | 1.2 | 19.1 | 20.4 | 2.5 | 22.6 | 0.12x | 1.11x |
| bert-base, 128 tokens | fp8 | 1 | 0.6 | 4.2 | 4.8 | 2.6 | 12.1 | 0.54x | 2.52x |
| bert-base, 128 tokens | fp8 | 8 | 0.7 | 9.7 | 10.4 | 3.0 | 14.1 | 0.29x | 1.35x |
| bert-base, 128 tokens | fp8 | 32 | 0.7 | 9.6 | 10.3 | 3.1 | 19.2 | 0.30x | 1.87x |
| gpt2, 128 tokens | f32 | 1 | 1.5 | 3.7 | 5.2 | 3.2 | 22.3 | 0.60x | 4.25x |
| gpt2, 512 tokens | f32 | 1 | 1.5 | 3.7 | 5.2 | 5.1 | 39.1 | 0.99x | 7.54x |
| gpt2, 128 tokens | f32 | 8 | 1.5 | 3.7 | 5.3 | 7.6 | 59.6 | 1.45x | 11.34x |
| gpt2, 512 tokens | f32 | 8 | 1.5 | 3.8 | 5.3 | 20.5 | 110.6 | 3.85x | 20.75x |
| gpt2, 128 tokens | f16 | 1 | 0.7 | 4.7 | 5.3 | 3.4 | 22.4 | 0.63x | 4.18x |
| gpt2, 512 tokens | f16 | 1 | 0.7 | 4.0 | 4.7 | 3.9 | 26.2 | 0.82x | 5.58x |
| gpt2, 128 tokens | f16 | 8 | 0.7 | 4.2 | 5.0 | 5.3 | 34.4 | 1.06x | 6.94x |
| gpt2, 512 tokens | f16 | 8 | 1.0 | 4.3 | 5.3 | 17.8 | 89.6 | 3.34x | 16.81x |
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
