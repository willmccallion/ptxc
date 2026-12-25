# Testing

Correctness comes from outside: the ONNX backend test suite, ONNX Runtime and
PyTorch outputs, and ptxas. Inside the repository, the reference interpreter
(`ptxc-interp`) is the golden model every other executor is compared with.
It plays the role spike plays for rvsim.

## Layers

| Layer | What it proves | Needs | Runs in |
|---|---|---|---|
| Unit tests | each function's contract, including its error paths | nothing | `cargo test` |
| Golden IR tests | passes, lowering and printing produce the expected IR text | nothing | `cargo test` |
| Float format tests | every encoding round-trips; every f32 rounds to nearest-even | nothing | `cargo test` (exhaustive: `--release -- --ignored`) |
| Loop-interpreter checks | scheduled kernels compute what the graph interpreter computes, without races | nothing | `cargo test` |
| Bank-conflict checks | a warp's shared-memory accesses, evaluated from a lowered kernel's indices, take the fewest wavefronts their width needs (`ptxc_testkit::banks`, as Nsight Compute counts them) | nothing | `cargo test` |
| ptxas checks | every emitted kernel assembles for its target | ptxas (the flake; CI fetches NVIDIA's checksummed redistributable) | `cargo test` |
| GPU tests | every op family's kernels, and whole compiled programs run by the runtime, match the loop interpreter bit for bit on the device (within tolerance where a stage multiplies on tensor cores, D60) | GPU | `cargo test --features gpu` |
| ONNX conformance | interpreter and GPU agree with the official node tests | `data/onnx` | `ptxc conformance` |
| Differential fuzzing | random well-typed graphs agree across executors | GPU for `--backend gpu` | `ptxc fuzz` |
| Whole models | accuracy on real data matches PyTorch | models, datasets, cached references | `ptxc check-model` |

## Commands

```sh
cargo test                                   # everything that needs no GPU and no downloads
cargo test --features gpu                    # also the device tests (crates: cuda, runtime, autotune, cli)
cargo test --release -p ptxc-core -- --ignored   # exhaustive float-format checks
cargo test --release -p ptxc-loop --test math -- --ignored every_sin   # one math program over every f32
cargo test --release -p ptxc-runtime --features gpu -- --ignored  # every ResNet-50 conv layer on tensor cores
PROPTEST_CASES=200000 cargo test --release -p ptxc-loop   # longer property-test runs
cargo xtask fetch onnx-tests                 # pinned ONNX node tests into data/onnx/
cargo xtask fetch wikitext2                  # WikiText-2's test and training splits, for the language models
ptxc conformance --backend interp            # M1
ptxc conformance --backend gpu               # M2 onwards
ptxc fuzz --backend gpu --seed 1 --cases 10000
ptxc check-model resnet50 --dtype f16        # M4 onwards
ptxc check-model gpt2 --dtype f16            # M6 onwards
```

GPU tests are compiled only with the `gpu` feature. Without it, they don't
exist; with it, a missing GPU is a test failure, never a silent skip.

## Directory layout

```
crates/<crate>/tests/            integration tests through the crate's public API
crates/<crate>/tests/golden/     expected outputs (IR text, reports)
crates/<crate>/tests/fixtures/   small hand-written inputs (graph IR text, tiny .onnx files)
data/onnx/<tag>/node/            ONNX backend node tests (gitignored, fetched)
data/models/<name>/              exported ONNX models (gitignored, produced by baselines/)
data/datasets/                   ImageNet validation subset, ImageNetV2 (D35), WikiText-2 (gitignored)
data/tokenizers/<name>/          a language model's tokenizer, and WikiText-2 as it reads it (gitignored, produced by baselines/)
data/inputs/<set>/               input sets: input_k.pb and input_set.json (gitignored, produced by baselines/)
data/reference/                  cached reference outputs (gitignored)
data/fuzz/                       shrunk failing cases (gitignored; promoted to fixtures by hand)
```

## Golden files

`ptxc_testkit::golden::check(path, actual)` compares with
`tests/golden/<path>`. `PTXC_BLESS=1 cargo test` rewrites the golden files.
Bless only on unchanged code, and review every golden diff in the commit
that changes it.

Codegen's selection tables (`crates/codegen/tests/golden/*.txt`) list, for
every cast, operation and element type, the instructions a rank-0 kernel
runs between its parameter loads and its `ret`. ptxas only proves a module
well formed; until the GPU tests compare kernels with the loop interpreter,
the tables are where a reviewer checks that each selection computes the
right value.

## ONNX backend node tests

- Each case is a directory holding `model.onnx` and
  `test_data_set_N/{input,output}_K.pb`. The `.pb` files are `TensorProto`s,
  read with the same importer as model weights; tests of sequences and
  optionals store other protobufs there, and count by their model's reason.
- `ptxc conformance --backend interp [--tests <dir>] [--out <dir>]` runs
  every case through the chosen backend and writes:
  - `report.json`: per test, one of `pass`, `fail { failure }` (the worst
    mismatch, or an import, evaluation or loading error) or
    `unsupported { reason }`, where the reason is an op, an element type,
    an attribute value, an opset, control flow, a dynamic shape, or a
    shape computed from values no input fixes, or on the GPU a result of
    4-bit integers, which kernels only read (D174);
  - `report.md`: totals by status and by ONNX op (`composite` for the
    multi-node `_expanded` tests), every failure, and the unsupported tests
    by reason.
- It exits with 1 if any test fails, and 2 if it cannot run at all.
- The tolerance is the suite's own: rtol 1e-3, atol 1e-7, compared as
  `|actual - expected| <= atol + rtol * |expected|`.
- The GPU report is diffed against the interpreter report. Any test that
  passes on one backend and not the other is a bug.
- On the GPU, each data set's outputs must also match the loop
  interpreter exactly (within tolerance where a stage multiplies on tensor
  cores, D60), running the same lowered stages, before they are
  compared with the expected ones. A difference is a
  `loop_interpreter` failure.

## Differential fuzzing

- `ptxc_testkit::generate` builds a random well-typed graph from a `Seed`
  as a `Recipe`: its input tensors and its nodes (D53). Each node is one
  of two kinds, half and half:
  - a case spliced in from an op family, so every op in the v0.1.0 set
    appears with the attributes and input values its family draws to reach
    its edge cases. Each operand reads an earlier value of the same type
    half the time one exists, and the family's own input otherwise;
  - a connector: a continuous op (elementwise arithmetic, activations,
    matmul, reductions, softmax, transposes, reshapes, concatenation) on an
    earlier value, with moderate new inputs whose extents favour edge
    cases: 0 and 1, primes, and sizes either side of a power of two.
- `ptxc fuzz` checks each case:
  - the lowered graph runs on the loop interpreter. A case whose values it
    refuses, an index out of range or an integer division by zero, is
    counted as rejected, not compared;
  - when every input is moderate and every op continuous, the loop
    interpreter matches the reference within each output's tolerance,
    widened for the longest reduction. A last-bit difference then stays
    one rather than flipping a floor or a comparison;
  - with `--backend gpu`, the GPU matches the loop interpreter exactly. A
    case whose stages multiply on tensor cores is compared within
    tolerance, and only when it is continuous with moderate inputs (D60).
- Every case runs on at least two executors through the `Evaluate` trait:
  - the reference interpreter;
  - the loop-IR interpreter;
  - the GPU runtime;
  - cached ONNX Runtime outputs, for cases exported to ONNX.
- ONNX Runtime checks the cases the reference can (D54):
  - `ptxc fuzz-export` writes the first such seeds as `seed-<n>/model.onnx`
    and an input set. It skips cases with bf16 values, for which ONNX
    Runtime's CPU provider has no kernels, and cases that take the mean of
    no elements, which ONNX leaves undefined;
  - `ptxc-baselines fuzz-reference` caches ONNX Runtime's outputs for
    each, listing any case it has no kernel for;
  - `ptxc fuzz-ort` imports each model with ptxc's own importer and checks
    the loop interpreter against ONNX Runtime within tolerance, and the
    backend against the loop interpreter exactly.
- On a mismatch, `shrink.rs` tries, until nothing smaller still fails:
  - bypassing a node, its readers reading one of its operands instead;
  - replacing a node by inputs holding what it computed, where its readers
    take none of its operands;
  - dropping an input nothing reads;
  - cutting every input axis of one extent to its first half, so extents
    the inputs share shrink together.
- The shrunk case is written to `data/fuzz/` as graph IR text with its seed.
  When fixed, it becomes a fixture and a regression test.
- Fuzzing is deterministic per seed and runs on stable Rust. It is not
  cargo-fuzz, which needs nightly (D13).

### Tolerances

`compare.rs` uses `|a - r| <= atol + rtol * |r|` per element and reports the
worst element by both measures, with its index.

| DType | atol | rtol | Notes |
|---|---|---|---|
| f32 | 1e-5 | 1e-4 | scaled by √K for reductions of length K |
| f16 | 1e-3 | 1e-2 | scaled by √K for reductions |
| bf16 | 1e-2 | 2e-2 | scaled by √K for reductions |
| E4M3FN / E5M2 | ± 1 step of the output format | — | compared in the encoded domain |
| i8 / u8 (quantized outputs) | ± 1 step | — | rounding ties can legitimately differ after rescaling |
| integer, bool | exact | exact | |

A quantized product of FP8 operands is held to an error bound instead: its
terms are summed in f32 and may cancel, so the exact value before the last
rounding is placed within `γₙ Σ|xᵢ|` of an estimate, for `n` f32 roundings
(D81).

These are starting values, to be calibrated against the observed error of
ORT and PyTorch on the same graphs during M2 and recorded in DECISIONS.md.
A tolerance is never loosened to make a single test pass.

## Whole-model checks

| Model | Data | Metric | Reference | Pass |
|---|---|---|---|---|
| ResNet-50 | ImageNet validation subset (fixed list of 5,000 images) | top-1 | PyTorch, same weights and preprocessing | within 0.1 points (f16); quantized: see below |
| BERT-base | fixed set of 256 sequences | final hidden states and pooled output | PyTorch | per-dtype tolerance |
| GPT-2 124M | WikiText-2 test split | perplexity | PyTorch | within 0.5% |
| Qwen3-0.6B | WikiText-2 test split | perplexity | PyTorch (bf16) | bf16 within 0.5%, int8 weights or products within 1%, int4 within 5% |
| Qwen3-0.6B | one random sequence of 128 tokens | every position's logits | ORT (f32), PyTorch (bf16) | per-dtype tolerance |
| MLP | random inputs | outputs | interpreter and PyTorch | per-dtype tolerance |

A quantized model's budget is its distance from the f32 model: no further
than ONNX Runtime's run of the same QDQ file, within 25% (D121).

## Reference outputs and caching

- `baselines/` (Python, uv) exports models to ONNX and computes reference
  outputs with ORT and PyTorch.
- Outputs are written as ONNX `TensorProto` `.pb` files, so Rust reads them
  with the importer it already has.
- Cache key: `data/reference/<sha256 of model>/<input set id>/<tool>-<tool version>/`,
  plus `manifest.json` (tool versions, device, command line). A model whose
  weights pass protobuf's 2 GB is hashed with its `.data` file. A changed
  model, input set or tool version is a cache miss, never a stale hit.
- An input set's id is the SHA-256, in hex, over each `input_k.pb` in
  order: its length as 8 little-endian bytes, then its bytes. Python and
  Rust both check it against `crates/testkit/tests/fixtures/input-set/`.
- ORT runs on the CPU with graph optimisations disabled, so it computes the
  model as written.
- PyTorch runs the module the model was exported from on the GPU, cached
  as `torch-<version>/` under the exported file's key, with its CUDA and
  cuDNN versions and numerics settings in the manifest (D88).
- Rust never runs Python. If a cached reference is missing, the Rust side
  fails with the exact `uv run` command that produces it.

The target models are checked against ORT by ignored tests in
`ptxc-testkit`, after their data is made:

```
cargo xtask fetch imagenetv2
uv run --project baselines ptxc-baselines export --model resnet50     # also resnet50-unfolded, mlp, bert-base, gpt2
uv run --project baselines ptxc-baselines images --source imagenetv2 --count 16
uv run --project baselines ptxc-baselines random --model gpt2 --batch 1 --sequence 128 --seed 0
uv run --project baselines ptxc-baselines reference --model resnet50 --inputs imagenetv2-16
cargo test --release -p ptxc-testkit --test models -- --ignored
```

ResNet-50, BERT-base and GPT-2 are also exported in f16 and checked against
PyTorch running the halved modules on the GPU, with f32 accumulation and
no TF32 (D88). The interpreter is checked by the same `models` tests, the
compiled programs on the GPU by `ptxc-runtime`'s:

```
uv run --project baselines ptxc-baselines export --model resnet50 --dtype f16   # data/models/resnet50-f16/
uv run --project baselines ptxc-baselines images --source imagenetv2 --count 16 --dtype f16
uv run --project baselines ptxc-baselines reference --tool torch --model resnet50-f16 --inputs imagenetv2-16-f16
uv run --project baselines ptxc-baselines export --model bert-base --dtype f16
uv run --project baselines ptxc-baselines reference --tool torch --model bert-base-f16 --inputs bert-base-batch1-sequence128-seed0
uv run --project baselines ptxc-baselines export --model gpt2 --dtype f16
uv run --project baselines ptxc-baselines reference --tool torch --model gpt2-f16 --inputs gpt2-batch1-sequence128-seed0
cargo test --release -p ptxc-runtime --features gpu --test gpu -- --ignored models::
```

Qwen3-0.6B is checked on the GPU alone, by the same tests: in f32 against
ORT, and in bf16, the type it is published in, against PyTorch:

```
uv run --project baselines ptxc-baselines export --model qwen3
uv run --project baselines ptxc-baselines export --model qwen3 --dtype bf16
uv run --project baselines ptxc-baselines random --model qwen3 --batch 1 --sequence 128 --seed 0
uv run --project baselines ptxc-baselines reference --model qwen3 --inputs qwen3-batch1-sequence128-seed0
uv run --project baselines ptxc-baselines reference --tool torch --model qwen3-bf16 --inputs qwen3-batch1-sequence128-seed0
```

The same bf16 reference checks the model's cached forms (D161): the sequence
read in prompt runs, full and short of full, and single tokens, each run's
logits against PyTorch's after that position of the whole sequence.

Its tokenizer (D184) is checked against Hugging Face's on WikiText-2's test
split; `tokenizer-golden` rewrites the small one that `cargo test` reads, and
the conversations it checks `ptxc chat`'s layout on against Qwen3's own chat
template:

```
uv run --project baselines ptxc-baselines tokenizer --model qwen3
uv run --project baselines ptxc-baselines tokenizer-golden
cargo test --release -p ptxc-tokenizer -- --ignored
```

Its greedy replies to eight fixed conversations are checked against PyTorch's.
PyTorch reads everything again for each token, so its replies rest on no cache
of its own; ptxc reads them through its cache, and each token it finds
likeliest is PyTorch's, or one whose logit PyTorch puts at most two steps of
bf16 below (D186):

```
uv run --project baselines ptxc-baselines conversations --model qwen3
uv run --project baselines ptxc-baselines reference --tool torch-greedy --model qwen3-bf16 --inputs conversations-qwen3
cargo test --release -p ptxc-runtime --features gpu --test gpu -- --ignored greedy
```

With the export and the tokenizer, `ptxc chat` is checked to answer, remember
and forget:

```
cargo test --release -p ptxc-cli --features gpu --test model -- --ignored qwen3
cargo run --release -p ptxc-cli -- chat data/models/qwen3-bf16/model.onnx --tokenizer data/tokenizers/qwen3/tokenizer.json
```

Its int8-weights form that computes in f32 (D170, D171) is held to ONNX
Runtime's logits on the same file. ONNX Runtime's CPU has no bf16
`DequantizeLinear`, so the forms that compute in bf16, on int8 and int4
weights (D176), are held to the same model with its weights dequantized
first, whose kernels are those the bf16 reference checks, whole and through
its cache. The int4 form is made with `ptxc quantize`, below:

```
cargo run --release -p ptxc-cli -- quantize data/models/qwen3/model.onnx --weights-only int8 -o data/models/qwen3-f32-int8/model.onnx
cargo run --release -p ptxc-cli -- quantize data/models/qwen3-bf16/model.onnx --weights-only int8 -o data/models/qwen3-bf16-int8/model.onnx
uv run --project baselines ptxc-baselines reference --model data/models/qwen3-f32-int8/model.onnx --inputs qwen3-batch1-sequence128-seed0
```

The int8 QDQ models are quantized from the f32 exports with ONNX
Runtime's quantizer, configured as TensorRT needs (D124), the FP8 ones
with NVIDIA's max-scaled recipe (D122), both calibrated on ImageNetV2
images and random sequences no check reads. For `--dtype fp8`, swap `int8` for `fp8` throughout:

```
uv run --project baselines ptxc-baselines quantize --model resnet50 --dtype int8   # data/models/resnet50-int8/
uv run --project baselines ptxc-baselines quantize --model bert-base --dtype int8  # data/models/bert-base-int8/
uv run --project baselines ptxc-baselines reference --model resnet50-int8 --inputs imagenetv2-16
uv run --project baselines ptxc-baselines reference --model bert-base-int8 --inputs bert-base-batch1-sequence128-seed0
cargo test --release -p ptxc-runtime --features gpu --test gpu -- --ignored models::int8
```

Two compilers round requantization differently, so a quantized model is
not checked element by element: its outputs must stray from the f32
model's reference no further than ONNX Runtime's run of the same QDQ file
does, within 25%, at the median and the 99th percentile (D121).

`ptxc quantize` calibrates a float model on the GPU and writes its QDQ
model (D153). On D120's calibration data its min-max and percentile
models must equal ONNX Runtime's int8 files made by the same method
(D154), every weight exactly and every scale within 1e-5, which ignored
tests check. Entropy calibration is TensorRT's, not ONNX Runtime's
(D155), so its thresholds are pinned instead to those NVIDIA's ModelOpt
computes on the same histograms, where their clip errs no more than the
range (D157); the entropy models below are for M8's accuracy
comparison:

```
uv run --project baselines ptxc-baselines images --source imagenetv2 --count 64 --batch 8
uv run --project baselines ptxc-baselines random --model bert-base --batch 32 --sequence 128 --seed 1
uv run --project baselines ptxc-baselines quantize --model resnet50 --dtype int8 --method percentile
uv run --project baselines ptxc-baselines quantize --model bert-base --dtype int8 --method percentile
uv run --project baselines ptxc-baselines quantize --model resnet50 --dtype int8 --method entropy
uv run --project baselines ptxc-baselines quantize --model bert-base --dtype int8 --method entropy
cargo test --release -p ptxc-cli --features gpu --test model -- --ignored quantize
```

`ptxc quantize --weights-only int8` calibrates nothing: it stores the
matrices `MatMul`s multiply and the embeddings in int8 and leaves the rest
of the model as it was (D170). It needs no GPU:

```
cargo run --release -p ptxc-cli -- quantize data/models/qwen3-bf16/model.onnx --weights-only int8 -o data/models/qwen3-bf16-int8/model.onnx
```

`--weights-only int4` rounds the matrices by GPTQ and leaves embeddings in
int8 (D176). It takes `--calibration`, input sets as above, and runs them on
the GPU for the moments of what each matrix multiplies. Its tests check
every rounded weight against a solution by plain elimination, and run the
command's own steps on the interpreter; a gpu-feature test runs the command.
Qwen3 is calibrated on 128 windows spread over WikiText-2's training split,
none of it the text its perplexity is measured on:

```
uv run --project baselines ptxc-baselines wikitext --model qwen3 --split train --count 128 --batch 1
cargo run --release -p ptxc-cli -- quantize data/models/qwen3-bf16/model.onnx --weights-only int4 --calibration data/inputs/wikitext-2-train-qwen3-window1024-128-batch1 --dim batch=1 --dim sequence=1024 -o data/models/qwen3-bf16-int4/model.onnx
```

`--method smooth-quant` quantizes the same matrices to int8, and what they
multiply too, where int8 holds it (D182, D183). It takes the same calibration
data as int4 weights and runs it twice on the GPU. Its tests check the grids
by hand, the measured errors, and the command's own steps on the interpreter;
a gpu-feature test runs the command:

```
cargo run --release -p ptxc-cli -- quantize data/models/qwen3-bf16/model.onnx --method smooth-quant --calibration data/inputs/wikitext-2-train-qwen3-window1024-128-batch1 --dim batch=1 --dim sequence=1024 -o data/models/qwen3-bf16-smooth-int8/model.onnx
```

`ptxc check-quantized resnet50|bert-sst2 --model A --reference B` runs
two QDQ files of the same classifier, such as ptxc's and ONNX Runtime's
calibrations, on its labelled set in f32 inputs, and passes if their
top-1s are within 0.5 points, M8's exit bound.

`ptxc check-model` checks M4's and M6's accuracy bounds on the GPU (D89,
D123):

- **ResNet-50:** top-1 on D25's 5,000 validation images, in parts of 100,
  against PyTorch's on the same preprocessed images, with how often the two
  pick the same class. It passes when the two top-1s are within 0.1 points,
  compared in whole images.
- **BERT-base:** its outputs on 256 fixed sequences, within the per-dtype
  tolerance of PyTorch's.
- **BERT-base on SST-2:** its accuracy on SST-2's 872 validation
  sentences against PyTorch's, within 0.2 points (D156).
- **GPT-2:** its perplexity on WikiText-2's test split, in 280 windows of
  1024 tokens in parts of 4, within 0.5% of PyTorch's on the same windows.
  Each next token's log-probability is taken in f64 from ptxc's logits as
  each part runs, and PyTorch's are cached.
- **Qwen3-0.6B:** the same in 292 windows of its own tokens (D173): in bf16
  within 0.5% of PyTorch's; with int8 weights, or int8 products (D182),
  within 1%; and with int4 weights within 5% (D181). All are against PyTorch's
  bf16 model, so the difference is what quantizing costs.

The validation images come from Hugging Face's `ILSVRC/imagenet-1k`
(accept ImageNet's terms there first), downloaded into
`data/datasets/imagenet-1k/` with its `SHA256SUMS` and `REVISION`:

```
uv run --project baselines ptxc-baselines imagenet-val                 # data/datasets/imagenet-val/
uv run --project baselines ptxc-baselines images --source imagenet --count 5000 --batch 100 --dtype f16
uv run --project baselines ptxc-baselines reference --tool torch --model resnet50-f16 --inputs imagenet-val-5000-batch100-f16
uv run --project baselines ptxc-baselines random --model bert-base --batch 256 --sequence 128 --seed 0
uv run --project baselines ptxc-baselines reference --tool torch --model bert-base-f16 --inputs bert-base-batch256-sequence128-seed0
cargo run --release -p ptxc-cli -- check-model resnet50 --dtype f16
cargo run --release -p ptxc-cli -- check-model bert-base --dtype f16
```

The fine-tuned SST-2 BERT-base (D156) is scored on SST-2's validation
sentences, from the pinned GLUE download:

```
cargo xtask fetch sst2                                                 # data/datasets/sst2-{validation,train}/
uv run --project baselines ptxc-baselines export --model bert-sst2     # also --dtype f16
uv run --project baselines ptxc-baselines sst2 --split validation --batch 8
uv run --project baselines ptxc-baselines reference --tool torch --model bert-sst2 --inputs sst2-validation-872-batch8
cargo run --release -p ptxc-cli -- check-model bert-sst2 --dtype f32
```

GPT-2's windows come from the pinned WikiText-2 download:

```
cargo xtask fetch wikitext2                                            # data/datasets/wikitext-2/ and wikitext-2-train/
uv run --project baselines ptxc-baselines wikitext --batch 4
uv run --project baselines ptxc-baselines reference --tool torch-log-probs --model gpt2-f16 --inputs wikitext-2-test-window1024-batch4
cargo run --release -p ptxc-cli -- check-model gpt2 --dtype f16
uv run --project baselines ptxc-baselines wikitext --model qwen3 --batch 4
uv run --project baselines ptxc-baselines reference --tool torch-log-probs --model qwen3-bf16 --inputs wikitext-2-test-qwen3-window1024-batch4
cargo run --release -p ptxc-cli -- check-model qwen3 --dtype bf16      # also --dtype bf16-int8 and bf16-int4
```

The fuzz cases are checked against ONNX Runtime the same way:

```
cargo run --release -p ptxc-cli -- fuzz-export --cases 1000           # data/fuzz-ort/
uv run --project baselines ptxc-baselines fuzz-reference
cargo run --release -p ptxc-cli -- fuzz-ort --backend gpu
```

`random` makes MLP inputs with `--batch 4` and BERT and GPT-2 inputs with
`--batch 1`, as the tests expect. `uv run pytest` in `baselines/`
tests the baselines themselves.

## Test quality

Passing tests show only that the code does what the tests check. Two tools
show what they don't check.

- **Mutation testing** (`p quality mutants`, which runs cargo-mutants) makes
  small edits to the code, such as replacing a function body, flipping a
  comparison or deleting a statement. It then lists every edit that all the
  tests still pass.
  - CI's Mutants workflow tests the mutants of each pull request's diff:
    each by its own crate's tests, then any survivor by the whole
    workspace's, since many crates are tested from others. The Mutants
    catch-up workflow, run by hand with a base commit, tests everything
    changed since in the same two passes, each split into 16 shards. The
    GPU crates (`cuda`, `runtime`, `bench`)
    need a GPU to catch their mutants, so test those locally with
    `--features gpu` before opening a pull request that changes them.
  - Locally, after the first run it tests only the previous survivors and
    changed code.
  - Every surviving mutant is either killed by a new test, or excluded in
    `.cargo/mutants.toml` with a comment saying why no test can see it (for
    example, code that needs the network).
  - A mutant that makes the tests hang (a lexer that stops advancing, say)
    is reported as a timeout. That counts as caught, but `--iterate` tests
    it again on every run, so the run exits non-zero for timeouts alone.
- **Coverage** (`p quality cover`, which runs cargo llvm-cov) lists lines no
  test runs, worst file first. It is a map of untested code, not a target to
  reach: a line can run without anything checking its result, which is what
  mutation testing catches. The flake points cargo llvm-cov at the LLVM tools
  of rustc's own LLVM version.

## Rules

- Every bug fix comes with a test that fails without it: a fixture from the
  fuzzer, a conformance case, or a unit test.
- Tests are deterministic. Seeds are explicit; there is no sleeping and no
  network in `cargo test`.
- Before refactoring a path, pin its behaviour with golden tests first and
  commit them.
- No mutant survives a pull request unless `.cargo/mutants.toml` excludes it
  with a reason.
