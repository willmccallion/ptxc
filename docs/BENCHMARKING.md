# Benchmarking

Every published number is reproducible from committed code, a recorded
environment, and one command. Baselines get their best documented
configuration. Where ptxc loses, the table says so.

## Machine

Recorded 2026-11-22:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Ti, compute capability 8.9 (Ada) |
| Memory | 8188 MiB |
| Max clocks | SM 3105 MHz, memory 9001 MHz |
| Power limit | 160 W |
| PCIe | gen 4 ×8 |
| Driver | 595.112.07 (CUDA 13.2 driver API) |
| CUDA toolkit | none installed system-wide; ptxas 13.5.37 comes from the flake, test-only |
| Rust | rustc 1.99.1, cargo 1.99.0 |

Each results file records these values again at run time, so a driver
upgrade shows up in the data.

## Methodology

- **Clocks.** Locked by hand around a published series (see Clock
  locking below). The harness records the actual SM and memory clocks,
  temperature and throttle reasons (`nvidia-smi --query-gpu`) before and
  after each timed series, once its warmup has run, and marks a series
  invalid if the clocks moved.
- **Timing.**
  - A warmup of at least 20 iterations and 1 s, each between CUDA events on
    one stream.
  - Then at least 100 timed samples, or 2 s, whichever is longer. A sample
    is a batch of back-to-back launches between two events, its size the
    smallest power of two the warmup's median says lasts 1 ms, and records
    the time per launch. Short kernels are timed in batches, so the events'
    0.5 µs resolution and the gaps between launches stay small against
    each sample.
  - Reported as the median, with p10 and p90 alongside, interpolated
    linearly between the nearest ranks as numpy's default percentile is.
    Raw samples are kept in the JSON.
- **Whole models.** All frameworks are timed the same way:
  - from inputs already on the device to outputs on the device;
  - one stream, with CUDA graphs where the framework supports them (ptxc
    `Executor<Graphed>`, torch.compile `mode="max-autotune"`, ORT with CUDA
    graphs enabled, TensorRT's enqueue captured in a CUDA graph);
  - with host-to-device and device-to-host copies reported separately.
- **Fairness.**
  - The same ONNX file feeds ptxc, ORT and TensorRT. PyTorch runs the module
    the ONNX file was exported from.
  - Same precision: f16 means f16 storage with f32 accumulation everywhere.
    TF32 is off for f32 baselines unless a row says otherwise.
  - Quantized rows use the same QDQ model for ptxc and TensorRT's explicit
    quantization.
  - Every library version is recorded.
- **Noise.** Desktop processes are idle. No other GPU work runs during a
  series; the harness checks `nvidia-smi` for other compute processes and
  refuses to start if there are any.

## Clock locking

Run these by hand before and after a published series. They need root.

```sh
nvidia-smi -q -d SUPPORTED_CLOCKS | head -40            # no sudo: list supported clocks
sudo nvidia-smi --persistence-mode=1                    # keep the driver loaded between runs
sudo nvidia-smi --lock-gpu-clocks=<MHz>,<MHz>           # pin the SM clock (min = max)
sudo nvidia-smi --lock-memory-clocks=<MHz>,<MHz>        # may be unsupported on GeForce; the harness records it either way

# afterwards
sudo nvidia-smi --reset-gpu-clocks
sudo nvidia-smi --reset-memory-clocks
sudo nvidia-smi --persistence-mode=0
```

The SM frequency is the highest clock this card holds without power or
thermal throttling through the sweeps' hungriest loads, chosen again when a
milestone adds a suite. Those loads are ptxc's and cuBLAS's GEMMs back to
back (f32 2048³ NT on CUDA cores, and int8 4096³ and f16 8192³ on tensor
cores) and, from M4, f32 BERT-base at batch 32 under ptxc, and under
PyTorch eager and ONNX Runtime back to back.
- A clock holds a load when every busy sample of `nvidia-smi`, taken every
  0.5 s, reads the lock with no throttle reason.
- The search bisects a range of supported clocks (2100 to 2700 MHz at M3)
  with 60 s of each load, then confirms the clock it finds with 180 s of
  each, stepping down while it does not hold.

Recorded 2026-11-30, for M4: **2295 MHz**. The search ran from 2100 to
2355 MHz, M3's lock. Through 180 s of each load, every busy sample read
2295 MHz with no throttle reason, at up to 157 W of the 160 W limit and
70 °C under the baselines' BERT, 150 W under f32 GEMMs, 128 W under
ptxc's BERT, 126 W under int8 and 93 W under f16. At 2310 MHz the
baselines' BERT reached 160 W and hit the software power cap within 60 s.

Recorded 2026-11-25, for M3: 2355 MHz. Through 180 s of each load, every
busy sample read 2355 MHz with no throttle reason, at up to 160 W of the
160 W limit and 69 °C under f32, 135 W under int8 and 98 W under f16. At
2370 MHz the f32 load held for 60 s but fell to 2355 MHz in 21 of 350
samples over 180 s; at 2385 and 2400 MHz it fell below the lock within
60 s. With the SM clock locked, the memory clock reads 8751 MHz.

The first choice, 2700 MHz on 2026-11-24, came from f16 8192³ GEMMs
alone, which drew at most 147 W there. At that lock the M3 sweep's
CUDA-core f32 and int8 GEMMs and some of cuDNN's convolutions hit the
power cap, falling as low as 2325 MHz.

## Suites

### GEMM against cuBLAS (`ptxc-bench gemm`, M3)

- **Shapes:**
  - squares M = N = K in {256, 512, 1024, 2048, 4096, 8192};
  - the transformer shapes of BERT-base and GPT-2: M = batch × sequence
    length in {128, 1024, 4096} (batch 1, 8 and 32 at sequence length 128),
    with (N, K) in {(768, 768), (3072, 768), (768, 3072), (2304, 768)};
  - skinny shapes with M in {1, 4, 16}, as in decoding, with the same N
    and K;
  - squares no power-of-two tile divides: 1000 and 3000.
- **Data types:** f16→f32, bf16→f32, E4M3→f32, int8→i32, f32 (SIMT).
- **Layouts:** NN, NT, TN.
- **Baseline:** cuBLAS (cuBLASLt for FP8 and int8), loaded with dlopen by
  `ptxc-bench` only, with its default heuristic algorithm. The best of its
  top 8 algorithms is also recorded, as an upper bound.
  - On sm_89, cuBLASLt runs E4M3 only as NT: A transposed and B as is, in
    its column-major terms. The FP8 NN and TN rows have no baseline.
- **Metrics:** TFLOP/s (or TOP/s) and the percentage of cuBLAS. Every result
  is checked against a reference before it is timed.
  - Inputs are multiples of 1/8 in [-1, 1] (integers in [-8, 8] for int8),
    which every type holds exactly. Their products sum exactly in f32, so
    256 evenly spaced output elements recomputed on the host match within
    the output type's tolerance for a K-long sum.
  - A result that fails its check is reported and not timed, and the run
    fails.
- **Frameworks:** each writes its own file: `gemm-ptxc.json`,
  `gemm-cublas.json` (the default heuristic: `GemmEx`, or cuBLASLt's first
  algorithm for E4M3 and int8) and `gemm-cublas-best-of-8.json`. A cuBLAS
  file records cuBLAS's version; its `commit` is the harness's.
- ptxc compiles each problem from an ONNX graph: a `Gemm` with A and B
  transposed as the layout stores them for the float types; a
  `MatMulInteger` for int8 to i32; and, for E4M3, the quantized matmul
  with unit scales and an f32 result that `DequantizeLinear` feeding
  `MatMul` folds into (D72). Neither quantized product takes a transpose,
  so a transposed A or B is a `Transpose` node before it, timed with the
  product. Fusion folds B's into the product's reads (#176); A's runs as a
  kernel of its own, as folding it would stride A's depth (D94).

### Convolution (`ptxc-bench conv`, M3)

ResNet-50's distinct convolution layers at batch sizes 1, 8 and 32, against
PyTorch with cuDNN, with `cudnn.benchmark = True`.

- **Layers:** ResNet-50 v1.5's 23 distinct convolutions at a 224 by 224
  input: the stem, and each stage's 1 by 1, 3 by 3, strided 3 by 3 and
  strided projection layers. `bench/conv.json` lists them with the batch
  sizes and the element type, and both frameworks read it.
- **Data type:** f16 input, weights and output, summed in f32. No bias.
- **Layout:** NCHW input and output, OIHW weights, as ONNX's `Conv` takes
  them; ptxc compiles each layer as one. It also compiles each layer
  channels-last (D92), its input, weights and output bound channels-last.
  The runtime arranges the inputs once, when they are bound, so a sample
  times the convolution alone, as cuDNN's channels-last rows, given
  tensors already channels-last, do.
- **Check:** inputs and weights are multiples of 1/8 in [-1, 1], whose
  products f32 sums exactly. 256 evenly spaced output elements recomputed
  on the host match within f16's tolerance for the layer's sum. A result
  that fails its check is reported and not timed, and the run fails.
- **Baseline:** PyTorch with cuDNN, `cudnn.benchmark = True`, run from
  `baselines/` on the same layers. Each layer is captured in a CUDA graph
  after cuDNN has chosen its algorithm and replayed, so a sample times the
  GPU's work rather than Python's launch overhead. It runs NCHW, as ptxc
  takes the layer, and channels-last, cuDNN's documented best layout for
  tensor cores. Its result is checked as ptxc's is, against a float64
  convolution, within the same tolerance.
- **Metric:** time per layer, and TFLOP/s at two operations per
  multiply-add of the direct convolution.
- **Files:** `conv-ptxc.json` and `conv-pytorch.json` (NCHW), and
  `conv-ptxc-channels-last.json` and `conv-pytorch-channels-last.json`. A
  PyTorch file's version names PyTorch's and cuDNN's; its `commit` is the
  harness's.

### Whole models (`ptxc-bench models`, M4 to M6)

| Model | Batch sizes | Baselines |
|---|---|---|
| MLP | 1, 64, 1024 | PyTorch eager, torch.compile, ORT CUDA EP, TensorRT |
| ResNet-50 | 1, 8, 32, 64 | same |
| BERT-base, sequence length 128 | 1, 8, 32 | same |
| GPT-2 124M, prefill at 128 and 512 tokens | 1, 8 | same |
| Later: ViT-B/16, SD UNet | | |

Reported: latency (median, p10, p90) and throughput (samples per second).

`bench/models.json` lists the cases both harnesses run: each model in
f32 and f16 at the batch sizes and sequence lengths above (D91), and
ResNet-50 and BERT-base in int8 and FP8 too, from the QDQ files of D124
and D122. A case of
a model of sequences has its length in its id, as
`models/gpt2/f16/b8/s512`.

- **ptxc:** each model is compiled for the case's batch, captured by
  `Executor<Graphed>`, and its replays timed on the executor's stream.
  With `--tuning-db`, each stage with a record takes its fastest
  record's schedule, and the results are written as `ptxc-tuned`'s; a
  record that no longer applies stops the run. The
  copies of the inputs to the device and of the outputs back are timed apart,
  as `/upload` and `/download` cases, on a stream of their own.
- **PyTorch eager:** the module the file was exported from, in the case's
  type, accumulating in f32 without TF32 as its references do (D88), but
  with cuDNN free to time its algorithms and keep the fastest rather than
  held to deterministic ones.
- **torch.compile:** the same module compiled with
  `mode="max-autotune"`, Inductor's kernels autotuned and replayed from
  CUDA graphs, for the case's shapes alone (`dynamic=False`), with
  PyTorch eager's numerics; timed after three calls, the first compiling
  it and the next recording its graphs.
- **ONNX Runtime:** the same file on the CUDA execution provider with CUDA
  graphs and its default graph optimisations, but TF32 off, which it would
  otherwise turn on for f32; its inputs and outputs bound on the device. It queues on PyTorch's stream without waiting, so the same
  CUDA events time every baseline.
- **TensorRT:** the same file, built by TensorRT 11.5's builder for the
  case's shapes alone, strongly typed, TF32 off, at optimization level 5;
  its enqueue captured in a CUDA graph and replayed on PyTorch's stream
  (D125).
- **Quantized cases:** ptxc and TensorRT alone (D126). PyTorch has no run
  of a QDQ file, and ONNX Runtime's CUDA provider puts some of its nodes
  on the CPU, which its CUDA graphs refuse. TensorRT's outputs must stray
  from PyTorch's f32 model no further than ONNX Runtime's CPU run of the
  same file does, within 25% at the median and the 99th percentile, as
  ptxc's must (D121).
- **Inputs:** float inputs a fixed pattern of values in [-1, 1); integer
  inputs as `bench/models.json` describes each: token ids 7919 apart,
  wrapping around the model's vocabulary, BERT's attention mask all ones
  and its token types zeros. Every framework sees the same data without
  input sets. Degenerate inputs make the frameworks' outputs disagree for
  reasons other than their code: GPT-2 given one token repeated grows
  logits past 300, where f16's steps are coarse, and BERT with every token
  masked leaves each softmax to its implementation's handling of a row of
  large negatives.
- **Checks:** ptxc's graphed outputs must equal its eager executor's, bit for
  bit; each baseline's must be within the type's tolerance of PyTorch's,
  or it is not timed, and the run fails naming it.

### Tuning time and build time (M5, M6)

- **Tuning:** ptxc against TVM on the same models, each given the same
  trial budget (1,000, 5,000 and 20,000 trials). Reported: wall-clock tuning
  time and the latency reached. TVM 0.27 has no Ansor; MetaSchedule, its
  successor, tunes through TVM's `static_shape_tuning_pipeline` from the
  same ONNX file, its symbolic sizes fixed to the case's and its computed
  shapes folded first, and the tuned model is timed and checked as
  `bench-models` times PyTorch (D108). `ptxc-bench tune` tunes each case
  as `ptxc tune` does, appending to one tuning database and writing each
  case's trials and wall time to `tune-ptxc.json`, and `ptxc-bench models
  --tuning-db` times the tuned models as `ptxc-tuned` (D109).
- **Build:** the wall-clock time from an ONNX file to a model ready to run,
  for every case of `bench/models.json` (D128). `ptxc-bench build` times
  ptxc's compilation, import to PTX, and the driver's load of the PTX,
  which compiles it to machine code, three times each, with
  `CUDA_CACHE_DISABLE=1` so no load reads the driver's cache.
  `ptxc-baselines bench-build` times TensorRT's builder, from parsing the
  file to the serialized engine, at its default optimization level, 3,
  and at level 5, the timed engines' (D125). A serialized engine already
  holds machine code.

### Text generation (M9)

- **Engines:** TensorRT-LLM, vLLM and llama.cpp, on Qwen3-0.6B in bf16, one
  conversation at a time (D158).
- **Reading:** the time of a request for one token, after prompts of 128,
  512 and 2048 fixed token ids, no two alike.
- **Writing:** the further time of a request for 257 tokens, over 256. Ten
  requests of each kind follow a warmup of two; a writing request already
  averages 256 tokens, so the methodology's 100 samples are not taken.
- vLLM and TensorRT-LLM are timed around their `generate` call, llama.cpp
  by `llama-bench`. Caches of earlier prompts are off.
- The GPU falls idle once `llama-bench` exits, so its clocks are read while
  it runs: of 30 runs the middle ten are timed, and the clocks are read
  during the first ten and the last.
- **ptxc,** by `ptxc-bench generation`, answers the same requests, timed
  on the host from a prompt's ids to the last token's, each token the
  likeliest. No prompt starts as the one before it does, so its cache is
  read anew. A prompt must give the same first token in both kinds of
  request. The int8 and int4 models are timed beside bf16's.

## Layout and commands

```
crates/bench/                    Rust harness (ptxc and cuBLAS)
baselines/ptxc_baselines/        PyTorch, torch.compile, ORT, TensorRT runners; render_tables.py
bench/results/<date>-<commit>/   committed at milestones: one JSON file per suite and framework
bench/results/scratch/           gitignored, for runs during development
```

```sh
ptxc-bench gemm --out bench/results/scratch/              # --only f16/NN for a subset
ptxc-bench conv --out bench/results/scratch/              # --only b32 or --only layer1 for a subset
uv run --project baselines ptxc-baselines bench-conv --out bench/results/scratch/
ptxc-bench models --out bench/results/scratch/            # --only resnet50 or --only f16/b8 for a subset
ptxc-bench tune --trials 1000 --tuning-db bench/results/scratch/tuning.jsonl --out bench/results/scratch/
ptxc-bench models --tuning-db bench/results/scratch/tuning.jsonl --out bench/results/scratch/
CUDA_CACHE_DISABLE=1 ptxc-bench build --out bench/results/scratch/
ptxc-bench generation --out bench/results/scratch/        # --only bf16/p128 for a subset
uv run --project baselines ptxc-baselines bench-build --out bench/results/scratch/
uv run --project baselines ptxc-baselines bench-models --out bench/results/scratch/
nix develop .#generation -c uv run --project baselines ptxc-baselines bench-generation --out bench/results/scratch/
uv run --project baselines ptxc-baselines tune-metaschedule --trials 1000 --out bench/results/scratch/
uv run --project baselines ptxc-baselines render --results bench/results/<run>/ --readme README.md
```

`ptxc profile <model> --dim batch=8` shows where a model's time goes: each
step of an eager run timed between CUDA events over repeated runs, the
slowest kernels listed by median with their launch shapes and their names,
which name the ops each was fused from. Events between launches add their
gaps to the step after, so the total runs above the graphed time; it is for
finding the kernels to work on, not for published numbers.

## Results schema

One file per suite and framework:

```json
{
  "schema": 1,
  "suite": "gemm",
  "framework": { "name": "ptxc", "version": "0.1.0", "commit": "abc1234def56", "dirty": false },
  "environment": { "gpu": "NVIDIA GeForce RTX 4060 Ti", "driver": "595.112.07" },
  "cases": [
    {
      "id": "gemm/f16/NN/4096x4096x4096",
      "params": { "m": 4096, "n": 4096, "k": 4096, "dtype": "f16", "layout": "NN" },
      "verified": true,
      "iterations_per_sample": 256,
      "clocks": {
        "before": { "sm_mhz": 2520, "mem_mhz": 9001, "temperature_c": 52, "events": [] },
        "after": { "sm_mhz": 2520, "mem_mhz": 9001, "temperature_c": 61, "events": ["sw_power_cap"] },
        "held": true
      },
      "samples_us": [...],
      "median_us": 0.0, "p10_us": 0.0, "p90_us": 0.0
    }
  ]
}
```

- `dirty` records uncommitted changes in the working tree; published
  results come only from committed code.
- `clocks` is the GPU's state just before and just after the case's
  timed series, after its warmup. `events` are the reasons `nvidia-smi`
  gives for holding the clocks down, named as its `clocks_event_reasons`
  fields are. `held` is whether the SM and memory clocks were the same
  before and after.
- Whether clocks were locked is not recorded: the harness cannot read it.
  Clocks that held are what locking is for.

`render_tables.py` joins a run's files on `id` (D77).
- It rewrites each suite's summary in the README, between
  `<!-- bench:<suite>:begin -->` and `<!-- bench:<suite>:end -->` markers:
  - GEMM: ptxc's geometric-mean percentage of cuBLAS's throughput, against
    its default algorithm and its best of 8, for each type and layout, with
    the problems ptxc wins and its slowest, then the M3 exit's metric;
  - convolution: ptxc's NCHW layers against cuDNN's NCHW, its
    channels-last layers against cuDNN's channels-last, and its
    channels-last speed-up over its NCHW, for each batch size;
  - text generation: the time to read each prompt, and in a table of its own
    the tokens written a second after it, against each engine, with ptxc's
    speed against the fastest.
- It writes every case, with its time, its throughput and each baseline's,
  to `<suite>.md` beside the results, under the GPU, driver, SM clock and
  each framework's version and commit, and the summary links to it.
- It refuses the whole run if any file comes from uncommitted changes or
  another schema, or holds a case that is unverified or whose clocks moved
  (`held` false). A series during which the GPU reported a power or
  thermal cap, its clocks held, is marked †. A baseline's series whose SM
  clock the power cap pulled below the lock is published marked ‡, with
  the lowest clock read at the end of one; ptxc's must hold (D129).
