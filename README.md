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

M5's sweeps on an RTX 4060 Ti with its SM locked at 2295 MHz, timed as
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
| Model | Type | Batch | ptxc ms | PyTorch ms | ORT ms | vs PyTorch | vs ORT | ptxc samples/s | Copies ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet50 | f32 | 1 | 8.28 | 2.91 | 2.65 | 0.35x | 0.32x | 121 | 0.07 |
| resnet50 | f32 | 8 | 32.47 | 11.02 | 11.11 | 0.34x | 0.34x | 246 | 0.42 |
| resnet50 | f32 | 32 | 121.10 | 49.69 | 51.74 | 0.41x | 0.43x | 264 | 1.60 |
| resnet50 | f32 | 64 | 239.46 | 105.23 | 102.26 | 0.44x | 0.43x | 267 | 3.21 |
| resnet50 | f16 | 1 | 1.28 | 1.65 | 4.49 | 1.29x | 3.51x | 781 | 0.04 |
| resnet50 | f16 | 8 | 4.87 | 5.17 | 10.88 | 1.06x | 2.23x | 1,641 | 0.22 |
| resnet50 | f16 | 32 | 17.54 | 23.35 | 35.09 | 1.33x | 2.00x | 1,825 | 0.82 |
| resnet50 | f16 | 64 | 33.15 | 51.51 | 69.49 | 1.55x | 2.10x | 1,931 | 1.60 |
| bert-base, 128 tokens | f32 | 1 | 3.70 | 4.17 | 3.50 | 1.13x | 0.95x | 270 | 0.06 |
| bert-base, 128 tokens | f32 | 8 | 22.50 | 19.19 | 18.74 | 0.85x | 0.83x | 356 | 0.31 |
| bert-base, 128 tokens | f32 | 32 | 88.95 | 81.72 | 79.52 | 0.92x | 0.89x | 360 | 1.05 |
| bert-base, 128 tokens | f16 | 1 | 1.66 | 2.26 | 1.41 | 1.36x | 0.85x | 603 | 0.03 |
| bert-base, 128 tokens | f16 | 8 | 10.52 | 7.17 | 6.79 | 0.68x | 0.65x | 761 | 0.18 |
| bert-base, 128 tokens | f16 | 32 | 34.01 | 28.70 | 27.33 | 0.84x | 0.80x | 941 | 0.56 |

Every case: [bench/results/2026-12-06-4ec2a09/models.md](bench/results/2026-12-06-4ec2a09/models.md).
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

## Licence

MIT or Apache-2.0, at your option.
