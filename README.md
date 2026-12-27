# ptxc

A deep-learning compiler written from scratch in Rust. It takes an ONNX
model, optimises and fuses its graph, schedules each fused kernel for the
GPU, emits PTX directly, and runs the result through the CUDA driver API
with a statically planned memory arena and CUDA graphs.

**Status:** M9, text generation, is done; the latest release is v0.3.0, from
M8.
- `ptxc chat` holds a conversation with Qwen3-0.6B in the terminal. On one
  conversation at a time in bf16, ptxc reads prompts of 128 to 2048 tokens
  faster than TensorRT-LLM, vLLM and llama.cpp, and writes at 0.97x to 0.99x
  the speed of the fastest of them, which meets M9's exit bars (D158). Its
  perplexity on WikiText-2 is within 0.1% of PyTorch's, and its likeliest
  tokens are PyTorch's but for near-ties (D186).
- `ptxc quantize` turns a float ONNX model into an int8 one any ONNX runtime
  reads. Averaged over five calibration sets, its default method keeps
  BERT-base at 91.31% on SST-2, against 90.05% for ONNX Runtime's best
  method and 92.43% in f32, and ResNet-50 at 76.18% top-1, against 76.25%
  and 76.58%.
- GPT-2 124M runs with FlashAttention-2-style fused attention. Its
  perplexity on WikiText-2 is within 0.001% of PyTorch's in f16 and equal
  in f32; ResNet-50 in f16 scores 76.54% top-1 on 5,000 ImageNet
  validation images, against PyTorch's 76.56%.
- The [results](#results) compare MLP, ResNet-50, BERT-base and GPT-2 in
  f32 and f16 with PyTorch eager, torch.compile, ONNX Runtime and
  TensorRT, and int8 and FP8 ResNet-50 and BERT-base with TensorRT.
- Where ptxc loses, the table shows it. TensorRT is the fastest framework
  on every case but FP8 ResNet-50 at batches 8, 32 and 64 and f16 GPT-2
  at batch 1 and 128 tokens, where ptxc is. ptxc is faster than PyTorch eager in 20 of
  the 28 float cases and than torch.compile in 17, and runs at 0.65x
  TensorRT in f32, 0.66x in f16, 0.56x in int8 and 0.91x in FP8, as
  geometric means over each type's cases, which meets all of M7's exit
  bars (D130).
- From an ONNX file to a model ready to run, ptxc's compile and the
  driver's load of its PTX are faster than TensorRT's build at its
  thorough level 5 in all 42 cases, and at its default level 3 in 31.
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
  - Text generation against TensorRT-LLM, vLLM and llama.cpp.
  - Tuning time against TVM/Ansor, and build time against TensorRT.
  - Published with the methodology in
    [docs/BENCHMARKING.md](docs/BENCHMARKING.md), including the cases where
    ptxc loses.
- **Self-contained.** The compiler path uses no cuBLAS, cuDNN, CUTLASS or
  NVRTC; those appear only as benchmark baselines. Kernels go from loop IR
  to PTX inside ptxc, with tensor cores used through `mma.sync`, `ldmatrix`
  and `cp.async`.

## Results

M5's GEMM, convolution and tuning sweeps, M7's whole-model and build series
of ptxc beside M6's of the baselines, on the same driver and libraries, and
M9's text generation, all on an RTX 4060 Ti with its SM locked at 2295 MHz,
timed as [docs/BENCHMARKING.md](docs/BENCHMARKING.md) describes and rendered
from the committed results by `ptxc-baselines render`. Percentages are of the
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
| mlp | f32 | 1 | 0.01 | 0.03 | 0.04 | 0.02 | 0.01 | 0.86x | 112,039 | 0.01 |
| mlp | f32 | 64 | 0.05 | 0.04 | 0.05 | 0.03 | 0.03 | 0.60x | 1,314,978 | 0.03 |
| mlp | f32 | 1024 | 0.20 | 0.17 | 0.18 | 0.18 | 0.11 | 0.58x | 5,185,755 | 0.29 |
| mlp | f16 | 1 | 0.01 | 0.03 | 0.04 | 0.02 | 0.01 | 0.74x | 111,807 | 0.01 |
| mlp | f16 | 64 | 0.02 | 0.03 | 0.04 | 0.02 | 0.01 | 0.67x | 3,352,892 | 0.02 |
| mlp | f16 | 1024 | 0.06 | 0.06 | 0.06 | 0.07 | 0.03 | 0.53x | 17,681,390 | 0.16 |
| resnet50 | f32 | 1 | 2.97 | 2.91 | 2.60 | 2.65 | 1.37 | 0.46x | 337 | 0.07 |
| resnet50 | f32 | 8 | 10.92 | 10.95 | 10.34 | 11.12 | 6.22 | 0.57x | 733 | 0.42 |
| resnet50 | f32 | 32 | 39.46 | 49.82 | 40.46 | 51.76 | 23.78 | 0.60x | 811 | 1.61 |
| resnet50 | f32 | 64 | 77.85 | 104.60 | 81.04 | 102.30 | 46.24 | 0.59x | 822 | 3.21 |
| resnet50 | f16 | 1 | 0.97 | 1.61 | 0.88 | 4.47 | 0.47 | 0.49x | 1,027 | 0.04 |
| resnet50 | f16 | 8 | 2.94 | 5.16 | 3.34 | 10.86 | 1.48 | 0.50x | 2,720 | 0.22 |
| resnet50 | f16 | 32 | 11.98 | 23.31 | 14.30 | 35.04 | 7.46 | 0.62x | 2,671 | 0.82 |
| resnet50 | f16 | 64 | 23.89 | 51.52 | 30.37 | 69.48 | 15.74 | 0.66x | 2,679 | 1.60 |
| resnet50 | int8 | 1 | 0.76 | – | – | – | 0.35 | 0.45x | 1,317 | 0.07 |
| resnet50 | int8 | 8 | 2.79 | – | – | – | 1.13 | 0.41x | 2,872 | 0.42 |
| resnet50 | int8 | 32 | 10.17 | – | – | – | 4.76 | 0.47x | 3,147 | 1.60 |
| resnet50 | int8 | 64 | 19.87 | – | – | – | 10.20 | 0.51x | 3,220 | 3.21 |
| resnet50 | fp8 | 1 | 0.77 | – | – | – | 0.48 | 0.62x | 1,297 | 0.07 |
| resnet50 | fp8 | 8 | 2.86 | – | – | – | 3.08 | 1.08x | 2,798 | 0.42 |
| resnet50 | fp8 | 32 | 13.31 | – | – | – | 15.85 | 1.19x | 2,405 | 1.60 |
| resnet50 | fp8 | 64 | 27.07 | – | – | – | 32.49 | 1.20x | 2,364 | 3.21 |
| bert-base, 128 tokens | f32 | 1 | 3.40 | 4.08 | 3.68 | 3.51 | 2.62 | 0.77x | 294 | 0.06 |
| bert-base, 128 tokens | f32 | 8 | 20.47 | 19.04 | 18.34 | 18.78 | 14.21 | 0.69x | 391 | 0.31 |
| bert-base, 128 tokens | f32 | 32 | 81.96 | 79.22 | 74.82 | 79.65 | 62.75‡ | 0.77x | 390 | 1.05 |
| bert-base, 128 tokens | f16 | 1 | 1.17 | 2.19 | 1.47 | 1.41 | 0.97 | 0.83x | 854 | 0.03 |
| bert-base, 128 tokens | f16 | 8 | 5.99 | 7.02 | 6.21 | 6.81 | 3.41 | 0.57x | 1,335 | 0.18 |
| bert-base, 128 tokens | f16 | 32 | 22.15 | 27.78 | 26.06 | 27.42 | 12.21 | 0.55x | 1,444 | 0.56 |
| bert-base, 128 tokens | int8 | 1 | 0.91 | – | – | – | 0.75 | 0.83x | 1,097 | 0.06 |
| bert-base, 128 tokens | int8 | 8 | 3.79 | – | – | – | 2.68 | 0.71x | 2,109 | 0.31 |
| bert-base, 128 tokens | int8 | 32 | 13.09 | – | – | – | 8.84 | 0.68x | 2,445 | 1.05 |
| bert-base, 128 tokens | fp8 | 1 | 0.95 | – | – | – | 0.72 | 0.76x | 1,056 | 0.06 |
| bert-base, 128 tokens | fp8 | 8 | 4.11 | – | – | – | 3.14 | 0.76x | 1,947 | 0.31 |
| bert-base, 128 tokens | fp8 | 32 | 16.27 | – | – | – | 15.05 | 0.92x | 1,967 | 1.05 |
| gpt2, 128 tokens | f32 | 1 | 4.59 | 5.23 | 4.27 | 4.71 | 3.31 | 0.72x | 218 | 2.03 |
| gpt2, 512 tokens | f32 | 1 | 17.17 | 16.40 | 13.65 | 15.85 | 11.43‡ | 0.67x | 58 | 7.98 |
| gpt2, 128 tokens | f32 | 8 | 30.41 | 28.91 | 24.47 | 26.27 | 19.79‡ | 0.65x | 263 | 15.87 |
| gpt2, 512 tokens | f32 | 8 | 139.56 | 174.71 | 119.08 | 136.65 | 99.97† | 0.72x | 57 | 63.36 |
| gpt2, 128 tokens | f16 | 1 | 1.46 | 2.89 | 1.86 | 2.09 | 1.50 | 1.02x | 685 | 1.05 |
| gpt2, 512 tokens | f16 | 1 | 4.72 | 7.21 | 5.83 | 6.56 | 3.56 | 0.75x | 212 | 4.01 |
| gpt2, 128 tokens | f16 | 8 | 8.45 | 11.63 | 9.64 | 10.69 | 6.11 | 0.72x | 947 | 7.97 |
| gpt2, 512 tokens | f16 | 8 | 32.86 | 75.62 | 43.62 | 55.80 | 24.00 | 0.73x | 243 | 31.69 |

† The GPU reported a power or thermal cap during the series; its clocks held.

‡ The GPU's power cap pulled the SM clock below the lock during this baseline's series, which can only slow it; the lowest clock read at the end of one was 2235 MHz.

Every case: [bench/results/2026-12-22-3140795/models.md](bench/results/2026-12-22-3140795/models.md).
<!-- bench:models:end -->

### Text generation against TensorRT-LLM, vLLM and llama.cpp

Qwen3-0.6B, one conversation at a time: the time to read a prompt, and apart
from it the rate of the 256 tokens written after it (D158). Every framework
runs it in bf16; the other types are files `ptxc quantize` made, which the
engines are not timed on. "vs fastest" is ptxc's speed against the
fastest engine.

<!-- bench:generation:begin -->
Reading the prompt:

| Model | Type | Prompt tokens | ptxc ms | TensorRT-LLM ms | vLLM ms | llama.cpp ms | vs fastest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | bf16 | 128 | 6.99 | 8.85 | 7.95 | 7.99 | 1.14x |
| qwen3-0.6b | bf16 | 512 | 18.11 | 18.60 | 18.85 | 23.00 | 1.03x |
| qwen3-0.6b | bf16 | 2,048 | 75.97 | 77.96 | 78.08 | 97.90 | 1.03x |
| qwen3-0.6b | bf16-int8 | 128 | 7.33 | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 512 | 19.26 | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 2,048 | 80.39 | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 128 | 7.24 | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 512 | 20.72 | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 2,048 | 85.23 | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 128 | 5.40 | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 512 | 13.27 | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 2,048 | 56.38 | – | – | – | – |

Writing after it:

| Model | Type | Prompt tokens | ptxc tokens/s | TensorRT-LLM tokens/s | vLLM tokens/s | llama.cpp tokens/s | vs fastest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen3-0.6b | bf16 | 128 | 188.3 | 187.7 | 189.8 | 189.7 | 0.99x |
| qwen3-0.6b | bf16 | 512 | 182.0 | 184.7 | 182.5 | 184.6 | 0.99x |
| qwen3-0.6b | bf16 | 2,048 | 160.4 | 164.8 | 162.1 | 164.7 | 0.97x |
| qwen3-0.6b | bf16-int8 | 128 | 315.1 | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 512 | 298.0 | – | – | – | – |
| qwen3-0.6b | bf16-int8 | 2,048 | 244.6 | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 128 | 396.6 | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 512 | 369.8 | – | – | – | – |
| qwen3-0.6b | bf16-int4 | 2,048 | 290.9 | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 128 | 308.4 | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 512 | 291.8 | – | – | – | – |
| qwen3-0.6b | bf16-smooth-int8 | 2,048 | 240.3 | – | – | – | – |

Every case: [bench/results/2026-12-27-dcf5bba/generation.md](bench/results/2026-12-27-dcf5bba/generation.md).
<!-- bench:generation:end -->

What quantizing costs, as perplexity on WikiText-2's test split, where lower
is better, against PyTorch's 23.8833 in bf16 (D173):

| Type | Quantized by `ptxc quantize` | Perplexity | Against PyTorch |
| --- | --- | ---: | ---: |
| bf16 | nothing | 23.8636 | -0.08% |
| bf16-smooth-int8 | int8 weights, and most of what they multiply | 23.8756 | -0.03% |
| bf16-int8 | int8 weights | 24.0137 | +0.55% |
| bf16-int4 | int4 matrices, int8 embeddings | 24.7445 | +3.61% |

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
| mlp | f32 | 1 | 0.0 | 0.0 | 0.0 | 0.7 | 1.5 | 33.95x | 68.13x |
| mlp | f32 | 64 | 0.0 | 0.1 | 0.1 | 0.4 | 1.4 | 3.04x | 10.73x |
| mlp | f32 | 1024 | 0.0 | 0.1 | 0.1 | 0.5 | 2.2 | 3.50x | 16.92x |
| mlp | f16 | 1 | 0.0 | 0.0 | 0.0 | 0.4 | 3.1 | 20.82x | 144.69x |
| mlp | f16 | 64 | 0.0 | 0.1 | 0.1 | 0.5 | 3.2 | 5.86x | 39.07x |
| mlp | f16 | 1024 | 0.0 | 0.1 | 0.1 | 0.5 | 3.7 | 4.40x | 32.55x |
| resnet50 | f32 | 1 | 0.5 | 2.1 | 2.6 | 11.2 | 27.8 | 4.31x | 10.73x |
| resnet50 | f32 | 8 | 0.5 | 2.3 | 2.7 | 12.0 | 33.2 | 4.42x | 12.19x |
| resnet50 | f32 | 32 | 0.5 | 2.2 | 2.6 | 19.3 | 58.3 | 7.31x | 22.13x |
| resnet50 | f32 | 64 | 0.5 | 2.2 | 2.6 | 31.0 | 92.3 | 11.73x | 34.90x |
| resnet50 | f16 | 1 | 0.3 | 1.4 | 1.7 | 12.2 | 35.0 | 7.29x | 20.86x |
| resnet50 | f16 | 8 | 0.3 | 1.6 | 1.9 | 12.2 | 38.5 | 6.57x | 20.70x |
| resnet50 | f16 | 32 | 0.3 | 1.6 | 1.9 | 14.6 | 54.1 | 7.58x | 27.99x |
| resnet50 | f16 | 64 | 0.3 | 1.6 | 2.0 | 19.2 | 78.9 | 9.83x | 40.37x |
| resnet50 | int8 | 1 | 0.7 | 2.5 | 3.2 | 14.3 | 38.1 | 4.51x | 11.98x |
| resnet50 | int8 | 8 | 0.7 | 2.7 | 3.4 | 60.4 | 85.9 | 17.89x | 25.44x |
| resnet50 | int8 | 32 | 0.7 | 2.6 | 3.3 | 63.5 | 99.5 | 19.30x | 30.26x |
| resnet50 | int8 | 64 | 0.7 | 2.7 | 3.3 | 67.2 | 111.2 | 20.24x | 33.49x |
| resnet50 | fp8 | 1 | 0.3 | 2.0 | 2.4 | 3.0 | 16.2 | 1.25x | 6.81x |
| resnet50 | fp8 | 8 | 0.4 | 2.2 | 2.6 | 3.2 | 17.5 | 1.25x | 6.76x |
| resnet50 | fp8 | 32 | 0.3 | 2.1 | 2.5 | 4.9 | 26.5 | 1.96x | 10.70x |
| resnet50 | fp8 | 64 | 0.4 | 2.2 | 2.5 | 7.2 | 40.0 | 2.85x | 15.86x |
| bert-base, 128 tokens | f32 | 1 | 1.3 | 3.7 | 4.9 | 2.1 | 13.4 | 0.42x | 2.71x |
| bert-base, 128 tokens | f32 | 8 | 1.3 | 3.6 | 4.9 | 2.9 | 22.9 | 0.59x | 4.68x |
| bert-base, 128 tokens | f32 | 32 | 1.3 | 3.6 | 4.9 | 5.4 | 44.5 | 1.10x | 9.13x |
| bert-base, 128 tokens | f16 | 1 | 0.6 | 5.4 | 6.1 | 11.2 | 32.7 | 1.85x | 5.40x |
| bert-base, 128 tokens | f16 | 8 | 0.6 | 4.9 | 5.5 | 11.3 | 35.8 | 2.04x | 6.48x |
| bert-base, 128 tokens | f16 | 32 | 0.6 | 4.9 | 5.5 | 17.1 | 51.9 | 3.09x | 9.36x |
| bert-base, 128 tokens | int8 | 1 | 3.2 | 5.4 | 8.5 | 2.2 | 16.9 | 0.26x | 1.98x |
| bert-base, 128 tokens | int8 | 8 | 3.3 | 5.2 | 8.5 | 2.3 | 18.6 | 0.27x | 2.18x |
| bert-base, 128 tokens | int8 | 32 | 3.3 | 5.2 | 8.5 | 2.5 | 22.6 | 0.29x | 2.65x |
| bert-base, 128 tokens | fp8 | 1 | 1.8 | 4.9 | 6.7 | 2.6 | 12.1 | 0.39x | 1.82x |
| bert-base, 128 tokens | fp8 | 8 | 1.8 | 4.7 | 6.5 | 3.0 | 14.1 | 0.45x | 2.15x |
| bert-base, 128 tokens | fp8 | 32 | 1.8 | 4.7 | 6.5 | 3.1 | 19.2 | 0.48x | 2.94x |
| gpt2, 128 tokens | f32 | 1 | 1.5 | 3.1 | 4.6 | 3.2 | 22.3 | 0.68x | 4.80x |
| gpt2, 512 tokens | f32 | 1 | 1.5 | 3.2 | 4.7 | 5.1 | 39.1 | 1.08x | 8.24x |
| gpt2, 128 tokens | f32 | 8 | 1.5 | 3.1 | 4.6 | 7.6 | 59.6 | 1.64x | 12.84x |
| gpt2, 512 tokens | f32 | 8 | 1.5 | 3.3 | 4.9 | 20.5 | 110.6 | 4.23x | 22.77x |
| gpt2, 128 tokens | f16 | 1 | 0.7 | 4.2 | 4.9 | 3.4 | 22.4 | 0.69x | 4.55x |
| gpt2, 512 tokens | f16 | 1 | 0.7 | 3.8 | 4.5 | 3.9 | 26.2 | 0.85x | 5.79x |
| gpt2, 128 tokens | f16 | 8 | 0.7 | 3.8 | 4.5 | 5.3 | 34.4 | 1.18x | 7.69x |
| gpt2, 512 tokens | f16 | 8 | 1.0 | 3.8 | 4.8 | 17.8 | 89.6 | 3.73x | 18.79x |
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
| `crates/` | The Rust workspace: 23 crates, IRs independent of the CUDA runtime |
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
