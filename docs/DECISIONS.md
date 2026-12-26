# Decisions

Each entry gives the options considered, the choice, and the reason. A
decision is changed by adding a new entry that supersedes it, not by editing
the old one.

## D1. Stable Rust, pinned to the flake's rustc

- **Options:** stable or nightly.
- **Choice:** stable. `rust-toolchain.toml` pins 1.99.1, the rustc in the
  flake's nixpkgs.
- **Reason:** nothing planned needs nightly. The interpreter is scalar, PTX
  is text, and FFI is plain `extern "C"`. Pinning keeps the deny-level
  pedantic and nursery lints from drifting.

## D2. Graph IR: SSA in typed arenas, ops as a typed enum

- **Options:** `Rc<RefCell<Node>>` graphs; arenas with typed ids; an e-graph
  as the main representation.
- **Choice:**
  - arenas (`IndexVec<NodeId, _>`, `IndexVec<ValueId, _>`) in SSA form;
  - an `Op` enum whose variants carry typed attribute structs;
  - all mutation through `Rewriter`;
  - erased nodes are tombstoned and removed by `compact()`.
- **Reason:**
  - ONNX is already SSA;
  - arenas give cheap copies, stable ids for side tables, and no borrow
    tangles;
  - typed attributes are parsed once at the boundary.
- **E-graph path:**
  - `Op` is `Eq + Hash`, with float attributes stored as bits;
  - rewrite rules are data (`Pattern`, `Template`, `Guard`) consumed through
    the `RewriteEngine` trait;
  - an e-graph engine can be added beside the greedy one without touching
    `Op` or any rule.

## D3. Static shapes in v0.1.0

- **Options:** static only; symbolic dimensions with shape functions;
  bucketed specialisation.
- **Choice:** every dimension is known at compile time. A model with a
  symbolic batch dimension is compiled once per requested batch size
  (`--batch`).
- **Reason:**
  - static shapes make tiling, memory planning and CUDA graphs exact;
  - the benchmarks fix their batch sizes anyway.
- `Dim` is a newtype, so a symbolic variant can be added later without
  changing signatures that take `Dim`.

## D4. Loop IR: compute, schedule as a trace, lowered tree

- **Options:** a TVM-style tensor-expression and schedule split; Triton-style
  block programs; an affine/polyhedral IR.
- **Choice:**
  - Halide and TVM's split between `ComputeDef` (what) and schedule (how);
  - the schedule is recorded as a replayable `Trace` of `Primitive`s (TVM
    MetaSchedule);
  - lowering produces an owned `Stmt` tree (TIR-like) with index expressions
    hash-consed in an `ExprArena`.
- **Reason:**
  - the trace is the tuning record and the search space at once;
  - an owned tree is the simplest structure for a loop nest;
  - hash-consing makes the simplifier and CSE on index arithmetic cheap.
- Index expressions and value expressions are separate types.

## D5. Data types in v0.1.0

- **Choice:** f32, f16, bf16, FP8 E4M3FN and E5M2, i8, u8, i32, i64 and
  bool.
  - ONNX's FNUZ FP8 variants and 4-bit types are rejected at import with a
    typed error.
  - Quantization enters as QDQ ONNX models: `QuantizeLinear`/`DequantizeLinear`
    nodes carry the scales.
  - QDQ chains fold into quantized compute ops.
  - Calibration, choosing the scales ourselves, is M7.
- **Reason:**
  - Ada's tensor cores support FP8 and int8, and TensorRT's quantized modes
    are where it is strongest, so the comparison needs them;
  - designing them in from the start costs little: dtype enum variants, mma
    table rows, interpreter evaluation rules;
  - QDQ input gives ptxc and TensorRT identical scales.

## D6. Our own float formats, no `half` crate

- **Options:** `half` for f16 and bf16 with our own FP8; our own for all.
- **Choice:** our own. One `FloatFormat` (exponent bits, mantissa bits,
  bias, overflow behaviour) and one encoder and decoder cover f16, bf16,
  E4M3FN and E5M2.
- **Reason:**
  - the four formats are one algorithm with four parameter sets;
  - one implementation means one set of rounding and saturation rules,
    tested once;
  - decoding is exact, and encoding is checked exhaustively over every f32
    input against the property "nearest representable value, ties to even".

## D7. ONNX protobuf types: prost, generated code committed

- **Options:** `prost-build` in `build.rs`; `prost-build` run by hand with
  the output committed; `rust-protobuf`; a hand-written decoder.
- **Choice:** `cargo xtask proto` runs `prost-build` on a pinned
  `onnx.proto` and writes `crates/onnx-proto/src/generated.rs`, which is
  committed. CI regenerates it and fails on a difference.
- **Reason:**
  - an ordinary build needs no protoc;
  - the generated code is reviewable;
  - lint exemptions for generated code are confined to one crate.

## D8. CUDA: our own driver API bindings, loaded with dlopen

- **Options:** `cudarc`; bindgen against `cuda.h`; hand-written bindings
  with dlopen.
- **Choice:** hand-written bindings for the roughly 40 driver functions ptxc
  uses, resolved from `libcuda.so.1` at runtime, behind a small RAII API.
- **Reason:**
  - small, readable surface;
  - exact control of streams, events and graph capture;
  - builds without CUDA installed, so CI and GPU-free tests need nothing;
  - consistent with building the stack from scratch.
- `cudarc` would have saved about a week.

## D9. Memory planning at compile time; `Program` is the IR-free boundary

- **Options:** a runtime allocator or caching allocator; offsets planned at
  compile time.
- **Choice:** the compiler assigns every intermediate buffer an offset in
  one arena (XLA's BufferAssignment). The runtime consumes a `Program` that
  contains no IR.
- **Reason:**
  - planning is a pure algorithm and is tested without a GPU;
  - fixed addresses are what CUDA graph replay needs;
  - a serialised `Program` is comparable with a TensorRT engine;
  - the runtime does not depend on any IR crate.

## D10. A CPU interpreter for lowered loop IR

- **Choice:** `ptxc-loop` interprets `LoweredKernel`s:
  - threads run in lockstep between barriers;
  - shared-memory races are detected;
  - `mma`/`ldmatrix` fragments are modelled from the PTX ISA.
- **Reason:** schedules, which are where GPU compilers break, become
  testable in `cargo test` without a GPU.

## D11. ptxas as a test-only checker

- **Choice:** the flake provides ptxas (`cudaPackages.cuda_nvcc`, the only
  unfree package allowed). Tests assemble every emitted module. At runtime
  the driver JIT-compiles PTX.
- **Reason:** an outside assembler catches malformed PTX early, with a
  precise message. The compiler path still depends only on the driver.
- ptxas (13.5) is newer than the driver (CUDA 13.2). ptxas accepting a
  module is therefore necessary but not sufficient: the `.version`
  directive ptxc emits is capped by `Target`'s `PtxIsaVersion`, which
  `ptxc-runtime` derives from the driver's reported version.
- nixpkgs needs every CUDA package nvcc pulls in to be allowed, so the
  flake allows exactly the packages under the CUDA EULA licence.

## D12. Shape inference in op type rules; constant folding by the interpreter

- **Choice:**
  - each op's `TypeRule` infers its output types, and `GraphBuilder`
    applies the rule as nodes are added;
  - constant folding evaluates constant subgraphs with `ptxc-interp` (as
    XLA does with HloEvaluator).
- **Reason:**
  - every pass that creates nodes gets inference, not just the importer;
  - folding cannot disagree with the golden model.

## D13. Differential fuzzing on stable, without cargo-fuzz

- **Choice:** a seeded, type-directed graph generator and a shrinker in
  `ptxc-testkit`, driven by `ptxc fuzz`.
- **Reason:**
  - the inputs are structured graphs, not byte strings;
  - cargo-fuzz needs nightly;
  - a fixed seed reproduces a case exactly.
- A cargo-fuzz target for the protobuf parser could be added later as a
  nightly-only extra.

## D14. Crate layout and enforced dependency rules

- **Choice:** the 21 crates and the dependency rules in ARCHITECTURE.md.
  `cargo xtask check-deps` enforces the rules:
  - the GPU-free core;
  - cuBLAS only in `bench`;
  - unsafe code only in `cuda`;
  - `interp` independent of `lower`.
- **Reason:** most tests run without a GPU, and the boundaries hold because
  a check fails when they are crossed.

## D15. Code structure conventions

- **Typestate** for objects whose phases the code drives:
  - `Compilation<S>`;
  - `Schedule<S>`;
  - `GraphCapture<S>`;
  - `Executor<S>`;
  - the launch builder.
- **Distinct types** when a phase changes the data's shape:
  - `Graph` to `Partitioned`;
  - `ComputeDef` to `LoweredKernel`.
- **Enums** for state known only at runtime.
- **Newtypes** for every quantity with a meaning: ids, sizes, offsets in
  each memory space, dimensions, axes, versions, tiles, quantization
  parameters, times.
- **Traits** only where the roadmap commits to at least two implementations
  (the table in ARCHITECTURE.md).
- **Files:** one concept each, with a soft cap of about 300 lines. Op families
  are mirrored file for file across `onnx/import`, `graph/ops`, `interp/eval`
  and `lower/ops`.
- **Functions:** clippy's `too_many_lines` at 60 as a hard ceiling, as in
  PARE. Most functions should be well under it.

## D16. Python only for baselines

- **Choice:**
  - `baselines/` is a uv project (nix-ld is set up on this machine);
  - it exports models, produces reference outputs, and runs PyTorch,
    torch.compile, ORT and TensorRT;
  - Rust never invokes Python; a missing reference fails with the command
    that produces it.
- **Reason:** keeps the compiler and its tests free of a Python runtime.

## D17. Repository tasks in Rust (`xtask`)

- **Choice:** `cargo xtask proto | fetch | check-deps`.
- **Reason:** the task scripts stay in the same language and lints as the
  code, and Python stays confined to baselines (D16).

## D18. No control flow in v0.1.0

- **Choice:** `If`, `Loop` and `Scan` are rejected at import. The
  conformance report counts them as unsupported (`ControlFlow`).
- **Reason:** none of the target models need them, and with static shapes
  they would need a different execution model.

## D19. Interpreter numerics

- **Choice:**
  - floats accumulate in f64 and integers in i64;
  - narrow float types are widened to f32 per op and rounded to nearest-even
    on output;
  - quantization follows the ONNX definitions exactly.
- **Reason:** the golden model should be at least as accurate as everything
  it judges, so tolerances measure the compiled code's error.

## D20. Error types with `thiserror`

- **Choice:** each crate has its own error enums, derived with `thiserror`.
  The CLI alone uses `anyhow` to add context at the top level.
- **Reason:** typed errors at every library boundary, as in rvsim and PARE.

## D21. Serialisation with `serde`

- **Choice:**
  - `serde` + `serde_json` for tuning records (JSON lines), reports and
    benchmark results;
  - a `Program` file is a JSON header followed by the raw constant blob.
- **Reason:** the header can be read and diffed by hand, and the weights are
  not inflated by text encoding.

## D22. CLI in the style of PARE

- **Choice:**
  - `clap` derive with one subcommand per command and a global
    `--report <path>` for a JSON report of the run;
  - styled output on stderr (`yansi`, with TTY detection) through `ui.rs`;
  - timed phases as an enum in `phase.rs`;
  - `env_logger` in `logger.rs`.
- **Reason:** the same look and behaviour as PARE. stdout stays clean for
  piping.

## D23. Repository and licence

- **Choice:** `github.com/willmccallion/ptxc`, dual-licensed MIT OR
  Apache-2.0, as rvsim and PARE are.

## D24. Our own `dlopen`/`dlsym` declarations

- **Options:** the `libloading` crate; our own `extern "C"` declarations of
  `dlopen`, `dlsym` and `dlerror`.
- **Choice:** our own, in `ptxc-cuda/src/sys/library.rs`, reused by the
  cuBLAS baseline in `ptxc-bench`.
- **Reason:** libcuda is loaded once and never unloaded, so `libloading`'s
  lifetime-bound symbols buy nothing. Our own is about 50 lines, has no
  dependency, and keeps every unsafe line in one auditable file.

## D25. ImageNet validation set for ResNet-50 accuracy

- **Choice:** the official ILSVRC2012 validation set, downloaded by hand
  after registering (its terms forbid redistribution) into
  `data/datasets/imagenet-val/`. The repository commits only the list of
  5,000 file names used.
- **Reason:** it is the number people recognise. The rate at which ptxc and
  PyTorch pick the same class is reported alongside, and needs no labels.

## D26. Clock locking by hand for now

- **Choice:** published series are run after the clock commands in
  BENCHMARKING.md, typed by hand with sudo. A sudoers rule may replace this
  later. The harness records the clocks either way.

## D27. CI: GitHub-hosted, GPU-free

- **Choice:** `.github/workflows/ci.yml` runs fmt, clippy, `cargo test`
  and `cargo doc` on GitHub's runners, as PARE's `check` job does.
  `check-deps` and the protobuf diff join it when those tasks exist (M1,
  M2).
- GPU suites run locally. A local pre-merge GPU check, or a self-hosted
  runner, can be added if GPU-only bugs start getting through.

## D28. ONNX pin and minimum opset

- **Options:** for the pin, the latest ONNX release or an older one that
  more exporters target; for the minimum opset, 7 (the oldest ORT still
  runs), 13, or 17.
- **Choice:**
  - pin the latest ONNX release at the time the `onnx-proto` task (M1
    task 3) starts. `onnx.proto` and the node tests come from the same
    tag, recorded in `xtask` with the archive's SHA-256;
  - accept models whose default-domain opset is 13 or later. Older models
    are rejected at import with a typed error, and the conformance report
    counts them as unsupported (`Opset`).
- **Reason:**
  - opset 13 moved `axes` and `split` from attributes to inputs (`Squeeze`,
    `Unsqueeze`, `ReduceSum`, `Split`), added per-axis
    `QuantizeLinear`/`DequantizeLinear`, and added bf16 to most ops.
    Starting there means one canonical form per op, with fewer per-version
    import paths;
  - current PyTorch exporters and ONNX Runtime's quantizer emit opset 13 or
    later, so none of the target models is lost.

## D29. TVM/Ansor comparison deferred to M5

- **Choice:** whether to build TVM for the tuning-time comparison is
  decided at M5, when the autotuner exists to compare.
- **Reason:** the comparison only means something against a working
  tuner, and building TVM costs time that M1 to M4 don't need to spend.

## D30. onnx.proto committed and parsed by protox

- **Refines:** D7, which stays otherwise: prost-build generates the code,
  and `generated.rs` is committed and checked by CI.
- **Options:** for the source, download `onnx.proto` at the pinned tag or
  commit a copy; for the parser, protoc or protox, a protobuf compiler
  written in Rust.
- **Choice:**
  - `crates/onnx-proto/proto/onnx.proto` is ONNX v1.23.2's file, committed
    unchanged. An ONNX upgrade replaces it and the tag in `xtask`;
  - `cargo xtask proto` parses it with protox and passes the descriptors to
    prost-build. protoc is no longer in the flake.
- **Reason:**
  - regenerating needs no network, and an upgrade shows up as a diff of the
    `.proto` itself;
  - protox and prost-build are both locked in `Cargo.lock`, so local and CI
    regeneration produce the same bytes, and CI installs nothing.

## D31. ONNX pinned at v1.22.0, the last release with node-test files

- **Supersedes:** D28's "the latest ONNX release", and the version in D30.
  The minimum opset of 13 stands.
- **Context:** ONNX v1.23.0 deleted the node-test files from its repository
  and its packages (ONNX PR #7959). They are now generated in Python at test
  time, so v1.23 has no archive of fixed test data to pin and checksum.
- **Options:**
  - pin v1.22.0 for `onnx.proto` and the node tests;
  - pin `onnx.proto` at v1.23.2 and the node tests at v1.22.0;
  - keep v1.23.2 and generate the node tests with `baselines/`.
- **Choice:** v1.22.0 for both, from ONNX's source distribution on PyPI.
  `cargo xtask fetch onnx-tests` downloads it, checks its SHA-256 before
  unpacking anything, and unpacks the 1,765 node tests into
  `data/onnx/v1.22.0/node/`.
- **Reason:**
  - the node tests stay fixed data from outside, checked by hash, rather
    than files we generate. ONNX seeds its generators, but the expected
    outputs come from numpy, so regenerated files need not be bit-identical
    across machines;
  - one tag for the proto and the tests, as D28 intended;
  - PyPI never replaces a published file and publishes its SHA-256.
    GitHub's tag archives are generated on demand and changed once (2023);
  - v1.22.0 covers default-domain opsets up to 27. v1.23 adds opset 28, so
    only operator versions introduced in opset 28 lack node tests here.

## D32. Canonical forms in the graph IR

- **Context:** ONNX often has several ways to say one thing: optional
  operands, defaulted attributes, tensors that are constants in practice,
  and ops that differ only in how they compute a shape. Every pass, the
  interpreter and lowering would otherwise handle each variant.
- **Choice:** the importer (M1 task 8) resolves each op to one form, and
  type rules accept only that form:
  - shape-like operands become attributes, since static shapes (D3) make
    them constants: `Reshape` and `Expand` targets, `Slice` bounds, `Pad`
    widths, `Tile` repeats, `Split` sizes, `Trilu`'s `k`, `Resize` scales
    and sizes, and quantization scales and zero points;
  - `Squeeze`, `Unsqueeze` and `Flatten` become `Reshape`, as XLA's HLO has
    only reshape;
  - derived values are resolved once:
    - `auto_pad` into explicit pads;
    - reduction axes into an explicit list;
    - `Slice` into a start, step and length per axis;
    - `Split`'s `num_outputs` into sizes;
    - negative `Pad` widths into a `Slice`;
  - optional operands get their defaults: `Clip` always has both bounds, and
    constant `Pad` always has its value;
  - attributes that only matter in one case are normalised elsewhere, so
    equal ops compare equal (`Cast` and `Quantize` keep `saturate` for FP8
    targets only);
  - `Attention` follows ONNX's `Attention` op, which the M6 matcher also
    produces, rather than a separate ptxc op.
- **Reason:** one form per op means the interpreter, lowering and every
  rewrite rule handle one case, and structural equality (CSE) sees equal
  ops as equal.

## D33. The node tests v0.1.0 leaves unsupported

- **Context:** M1's exit criteria ask for the unsupported node tests to be
  reviewed. `ptxc conformance --backend interp` on the 1765 ONNX v1.22.0
  node tests gives 979 passed, 0 failed and 786 unsupported.
- **Choice:** these stay unsupported for v0.1.0:
  - 345 tests of ops outside the v0.1.0 set: training losses
    (`NegativeLogLikelihoodLoss`, `SoftmaxCrossEntropyLoss`) and optimisers,
    recurrent ops (`RNN`, `LSTM`, `GRU`), signal processing (`DFT`, `STFT`,
    window functions), image ops (`GridSample`, `RoiAlign`,
    `ImageDecoder`, `Col2Im`, `DeformConv`), scatter and `GatherND`,
    `TopK`, `ConvTranspose`, `LpPool`, the newest attention variants
    (`LinearAttention`, `FlexAttention`, `RotaryEmbedding`), random ops,
    bitwise ops, the less common unary ops (`Tan`, `Asin`, `Cosh`, …) and
    the `ai.onnx.ml` domain;
  - 289 tests of element types outside `DType`: f64, strings, the 16-bit,
    unsigned 32- and 64-bit and sub-byte integers, FP8 FNUZ, FP4 and E8M0,
    sequence and optional types, and `Range` on f16 and bf16;
  - 107 tests at opsets below 13 (D28);
  - 24 tests of control flow (`If`, `Loop`, `Scan`, D18);
  - 15 tests of attribute values ptxc does not support: training-mode
    `Dropout` and `BatchNormalization`, `Dropout`'s mask and `MaxPool`'s
    indices outputs, and blocked quantization;
  - 6 tests whose shapes are computed through float ops from inputs, which
    the importer cannot resolve even with the inputs bound.
- **Reason:** v0.1.0's target models (MLP, ResNet-50, BERT-base, GPT-2)
  are not expected to need any of these; M1 task 12 exports them, and the
  exit criteria check that they import. Each category maps to one importer
  error, so a model that needs one fails at import with its reason rather
  than running wrongly.

## D34. `GatherND` and `CumSum` join the v0.1.0 op set

- **Context:** BERT-base and GPT-2, exported from transformers 5 with
  `torch.onnx.export(dynamo=True)`, build their attention masks with
  `GatherND` (one in BERT, four in GPT-2) and `CumSum` (one in GPT-2).
  D33 left `GatherND` unsupported on the expectation that the target models
  would not need it, so both models failed to import.
- **Options:** support both ops; export with fixed shapes and fold the mask
  construction away, which works for GPT-2 but not BERT, whose mask reads
  the `attention_mask` input; drop BERT and GPT-2 from the v0.1.0 checks.
- **Choice:** support both, as `Op::GatherNd(batch_dims)` in the gather
  family and `Op::CumSum` in the reduce family. `CumSum`'s axis input must
  be known at import, as other shape-like operands are (D32).
- **Reason:** the models should be checked as users export them. Every
  `GatherND` node test and both `CumSum` tests on supported element types
  pass; the other seven `CumSum` tests are f64, which stays unsupported.
  Conformance on the v1.22.0 node tests gives 984 passed, 0 failed and 781
  unsupported.
- **Supersedes:** `GatherND` in D33's list of ops outside the v0.1.0 set.

## D35. ImageNetV2 stands in for ImageNet until it can be downloaded

- **Context:** M1's ResNet-50 check compares the interpreter with ONNX
  Runtime on 16 preprocessed images, and D25 takes them from the ImageNet
  validation set. image-net.org's downloads were unreachable when the
  baselines were built.
- **Options:** wait for ImageNet; Kaggle's copy of ImageNet, which needs an
  account; Imagenette, ten ImageNet classes; ImageNetV2's matched-frequency
  set, 10,000 images of all 1,000 classes under the MIT licence.
- **Choice:** ImageNetV2, fetched by `cargo xtask fetch imagenetv2` from a
  pinned Hugging Face revision with its SHA-256. `ptxc-baselines images
  --source imagenetv2` takes evenly spaced images, ordered by class and then
  name; `--source imagenet` keeps D25's list for when ImageNet is in place.
- **Reason:** the interpreter-against-ORT check needs only realistic inputs,
  not labels, and ImageNetV2 comes from the same distribution ResNet-50 was
  trained on. M4's top-1 accuracy still uses ImageNet itself, as D25 says.

## D36. Targets declare their SM's minimum PTX ISA version

- **Context:** D11 caps the `.version` ptxc emits by `Target`'s
  `PtxIsaVersion`, derived from the driver. The GPU-free crates and their
  tests need a version before any driver is involved, so the presets in
  `ptxc-target` carry one.
- **Options:** the version that introduced the SM (7.8 for `sm_89`, CUDA
  11.8); the newest version the pinned ptxas accepts, lowered at runtime to
  what the driver supports.
- **Choice:** the SM's minimum. `Target::from_device` checks that the
  driver supports at least the preset's version and fails otherwise; it
  does not raise it.
- **Reason:** what M2 and M3 emit (`mma.sync`, `ldmatrix`, `cp.async`)
  exists at 7.8, so modules load on any driver that knows `sm_89`, and the
  emitted text does not depend on which driver and ptxas produced it. A
  feature that needs a newer version is a new decision.
- **Evidence:** ptxas 13.5 rejects `.version 7.7` with `.target sm_89` ("PTX
  .version 7.7 does not support .target sm_89") and accepts 7.8. The
  preset's limits are what the RTX 4060 Ti's driver reports through
  `cuDeviceGetAttribute`, and agree with the CUDA programming guide's
  tables for compute capability 8.9; registers per thread (255) is from the
  guide, as no attribute gives it.
- **Supersedes:** D11's "which `ptxc-runtime` derives from the driver's
  reported version".

## D37. CUDA handles: shared contexts, byte buffers, no device-visible host memory

- **Context:** `ptxc-cuda` is the only crate allowed unsafe code, so
  everything above it, including kernel launches, must be a safe API.
- **Options and choices:**
  - *Ownership:* handles borrowing the context with lifetimes, or holding
    an `Arc` of it. **`Arc`:** `ptxc-runtime` can then own modules,
    buffers and streams together, without self-referential lifetimes. The
    function table is a process-wide `&'static`, as libcuda is never
    unloaded (D24).
  - *Buffers:* typed `DeviceBuffer<T>` or bytes. **Bytes:** the memory plan
    is a byte arena at offsets, and `HostTensor` already knows its element
    type.
  - *Launch soundness:* Rust cannot check what a kernel does. **No host
    memory is mapped into the device's address space** (no pinned, mapped
    or managed memory), so a wrong kernel corrupts only device memory and
    fails with a CUDA error; the launch builder also checks the arguments
    against the kernel's parameter sizes (`cuFuncGetParamInfo`). Pinned
    staging buffers for CUDA graphs (M4) need a new decision.
  - *Current context:* an explicit guard, or setting it on every call.
    **Every call** makes its context current (`cuCtxSetCurrent`), so
    handles work from any thread, as `cargo test`'s threads need.
- **Consequence:** copies are synchronous and run on the legacy default
  stream, so ptxc's streams are created blocking (`CU_STREAM_DEFAULT`) to
  keep copies ordered after the kernels queued before them.

## D38. A range-aware index simplifier, property-tested with proptest

- **Context:** split and fuse produce index arithmetic such as
  `floordiv(io*4 + ii, 4)`, which is `io` only because `0 <= ii < 4`.
- **Options:** algebraic simplification only (folding, identities, like
  terms), or also TVM's floor division and modulo rules, which need each
  variable's range; for the property tests, `proptest` or a seeded
  generator of our own, as D13 has for graphs.
- **Choice:** range-aware simplification, with ranges passed in as
  `VarRanges`; random expressions from `proptest`, a dev-dependency of
  `ptxc-loop` only.
- **Reason:** without the range rules every split and fuse leaves a
  division and a modulo in the index, which M3's kernels pay for in every
  thread. proptest generates expression trees from a strategy and shrinks a
  failure to a minimal expression, which a hand-written generator would
  have to reimplement; D13's generator stays for graphs, whose shrinking is
  domain-specific.
- **Properties:** for every expression and every assignment within the
  ranges under which it evaluates, the simplified expression evaluates to
  the same value; and simplifying twice changes nothing.

## D39. Schedule semantics: TVM's primitives, guards for uneven splits

- **Context:** M2's schedules need split, reorder, fuse, bind, unroll and
  vectorize, and M3's tiled GEMM must be expressible with them.
- **Choice:**
  - a split rounds its outer loop up when its factors do not divide the
    extent, and records a guard `index < extent`, as TVM's `split` does;
    lowering emits it as an `If`;
  - reorder may put reduction loops between spatial loops, as a tiled GEMM
    does with `k` between its block and thread tiles; lowering then keeps
    an accumulator per inner spatial point;
  - a reduction loop may be bound to a thread axis, whose threads combine
    their partial results, but not to a block axis;
  - each axis's index is an expression over the loop variables, simplified
    after every primitive; a rejected primitive changes nothing, so a trace
    holds only steps that applied.
- **Reason:** these are TVM's semantics, which the M3 rules are written
  against. The property tests check that any sequence of splits, fuses and
  reorders visits every point of the iteration domain exactly once.

## D40. A compute definition is one stage with at most one reduction

- **Context:** a schedule is one loop nest. It says how one reduction is
  tiled, reordered and bound to threads, but not how a second reduction
  nested in the first would be. Softmax, layer norm and log-sum-exp each
  need several reductions in sequence.
- **Options:** any number of reductions per definition, each computed
  where it is used with its own serial loops; or TVM's model, one reduction
  per definition (a stage), with multi-reduction ops as chains of stages.
- **Choice:** one reduction per definition, and then exactly one output;
  `ComputeBuilder::finish` rejects more. Lowering an op family gives a list
  of stages joined by intermediate buffers. In M2 each stage is a kernel;
  M3's `compute_at` places stages in one kernel.
- **Also:** every load whose index does not come from a gather must stay
  within its tensor over the iteration domain, which `finish` proves with
  the index simplifier's interval bounds. Schedules visit exactly the
  domain (D39), so lowered loads are in bounds by construction, and ops
  that read outside a tensor (padding) must clamp the index rather than
  rely on a select, whose branches are both evaluated.
- **Reason:** every reduction stays schedulable, so M3's fast reduction and
  GEMM schedules apply to each stage, and lowering handles one reduction
  shape well instead of many shapes slowly. It is TVM's model, which the
  M3 and M5 rules follow.

## D41. The loop interpreter computes as a GPU does

- **Context:** `ptxc-interp` is the reference: it widens floats and
  accumulates in f64 (D19). The loop interpreter checks schedules and,
  from M2 on, that it agrees with the GPU on every conformance kernel.
- **Options:** reuse the reference's numerics; or round every operation to
  its element type, as the GPU does.
- **Choice:** round every operation: floats to their type (f32 results are
  exact through f64, whose precision suffices), integers wrapped to their
  width, casts from floats to integers truncated and saturated as PTX's
  `cvt.rzi.sat` does. Threads run in lockstep with masks; memory starts
  unset; races are errors.
- **Reason:** a schedule's reassociation (cross-thread trees, split
  reductions) changes f32 results exactly as it will on the device, so the
  interpreter predicts the GPU's output rather than the reference's, and
  the GPU agreement check in M2's exit criteria can be exact for integer and
  arg-reduction kernels. Agreement with the reference stays a tolerance
  check, as it is for the GPU.

## D42. Lowering binds stages to graph values and computes narrow floats in f32

- **Context:** a `ComputeDef` names its tensors for printing only. The
  compiler must know which graph value or intermediate buffer each tensor
  is, and arithmetic on f16, bf16 and FP8 values needs a rounding rule.
- **Options:** encode value ids in tensor names, or return a `Stage` that
  binds each tensor to a value; compute in each value's own type, or widen
  narrow floats to f32 and round back once.
- **Choice:** lowering returns `IndexVec<GroupId, Vec<Stage>>`, each stage a
  `ComputeDef` with a `ValueId` per input tensor and per output (this
  supersedes the `Vec<ComputeDef>` of D40). Float arithmetic on types
  narrower than f32 widens to f32 and rounds once at the end;
  comparisons, selects and integer arithmetic stay in their own types.
  `Pow` of an integer base and a float exponent runs in f32 (a `NOTE` in
  `elementwise.rs`): exact while the base and result stay below 2^24,
  where the reference computes in f64.
- **Reason:** bindings are typed, so a stage cannot be wired to the wrong
  buffer through a string. Widening matches `ptxc-interp` (D19) and what
  GPU kernels do outside tensor cores, costs nothing in memory-bound
  elementwise kernels, and avoids rounding every intermediate of a
  composed op (a mean, a GELU) to f16. Loop IR has no f64, and f64
  throughput on sm_89 is 1/64 of f32, which one rare `Pow` form does not
  justify.

## D43. Reductions accumulate in f32, and groups own their intermediates

- **Context:** `ptxc-interp` accumulates float reductions in f64 (D19).
  `ReduceLogSumExp` needs a maximum before its sum, which D40 makes two
  stages joined by a buffer that is no graph value. Loop IR has no scan for
  `CumSum`.
- **Options:** for accumulation, f64 or f32; for the joining buffer, a graph
  value added by lowering, or a buffer the group owns; for `CumSum`, a new
  scan construct, or a reduction masked to the elements the scan has
  reached.
- **Choice:**
  - Float reductions accumulate in f32 and round once to the output type.
    Integer `Sum`, `Prod`, `SumSquare` and `L1` wrap in their own type, and
    integer `Mean` divides an exact `i64` sum. Integer `L2`, `LogSum` and
    `LogSumExp` run in f32 (a `NOTE` in `reduce.rs`).
  - Lowering returns `IndexVec<GroupId, LoweredGroup>`. A group lists its
    intermediates' types, and a stage's `Binding` is a graph value or one
    of its group's intermediates (this supersedes D42's `Vec<Stage>`).
  - `CumSum` is a sum along the axis masked by comparing positions, read as
    values through the new `TensorExpr::Index`. It is O(n²) along the axis.
  - An arg-reduction over an empty axis gives 0, as the reference does, and
    an empty loop cannot be bound to a thread or block axis, which would
    launch nothing.
- **Reason:**
  - f32 accumulation is what ONNX Runtime and every GPU library do, and f64
    on sm_89 runs at 1/64 of f32's rate. The difference is rounding, which
    testkit's per-length reduction tolerance covers, and intermediate
    overflow past f32's range (an `L2` or `Prod` of values near 1e30),
    which ORT shares.
  - An intermediate is not a graph value: graph passes never see it, and
    the memory plan can place it in the group's scratch.
  - The masked sum needs nothing new in schedules or codegen. The
    sequences ptxc meets are short, such as positions along a sequence
    axis. A scan schedule comes when a model needs long scans.

## D44. Softmax and normalisation are chains of f32 statistics stages

- **Context:** softmax and the normalisations each need two or three
  reductions in sequence. D40 makes each reduction its own stage, and D43
  keeps statistics in f32.
- **Options:** one-pass statistics (Welford's variance, the online
  softmax), or two-pass statistics, a stage per statistic; an f32 mean, or
  a compensated one.
- **Choice:**
  - `Softmax` and `LogSoftmax` are three stages: the row maximum, the sum of
    `e^(x - max)`, then the elementwise result.
  - Layer and instance normalisation take the mean, then the inverse
    deviation `1 / sqrt(variance + epsilon)` from squared deviations about
    that mean, then the normalised tensor. RMS normalisation skips the mean.
  - A statistics stage writes `LayerNormalization`'s mean and inverse
    standard deviation outputs in their stash type, only when they are read.
  - Inference batch normalisation is one elementwise stage.
- **Reason:**
  - Each stage is a plain reduction or elementwise kernel, which M2's
    default schedules handle. Two passes are the reference's algorithm and
    the most accurate uncompensated one.
  - The online softmax and Welford fusion arrive with M3's `compute_at` and
    M6's fused attention, where they save memory passes.
  - An f32 mean rounds by half an ulp of the inputs, and normalising
    multiplies that by up to `1 / sqrt(epsilon)` when a block barely varies.
    That is f32's conditioning, shared by ONNX Runtime and PyTorch.
    Compensating would cost another pass of every block for inputs that
    are ill-conditioned anyway. The differential tests draw normalisation
    inputs from whole numbers, which keeps them well-conditioned.

## D45. A gather wraps its indices into the axis

- **Context:** ONNX makes a gather index outside `[-extent, extent)` an
  error. A GPU kernel cannot return one, and an out-of-bounds read can
  fault, which leaves the CUDA context unusable for every later call.
- **Options:** read at the raw index (undefined behaviour on bad input);
  clamp the index into the axis; or wrap it, as `floormod(index, extent)`.
- **Choice:** wrap. For every valid index, wrapping is exactly ONNX's
  resolution of negative indices. An invalid one reads some element of the
  axis instead of faulting. A gather over an empty axis reads nothing.
- **Reason:** one remainder both resolves negative indices and keeps every
  read in bounds, so a bad input can never take down the process's GPU
  context. Clamping would still need a select to resolve negative indices.
  Invalid indices give wrong values rather than an error. A later runtime
  check could report them with a device-side flag, without changing the
  kernels' reads.

## D46. Lowered groups own constant tables, and quantized products rescale in f32

- **Context:** quantization parameters are op attributes (D19), not graph
  tensors. A per-axis map has one scale and zero point per channel, and a
  stage can only read tensors bound to it. `QLinearMatMul` and
  `QLinearConv` rescale an exact integer sum by
  `a_scale * b_scale / y_scale`.
- **Options:** for per-axis maps, a chain of selects on the channel index,
  growing with the channel count, or small tables the group owns; for the
  rescale, the reference's f64 or f32.
- **Choice:**
  - A `LoweredGroup` lists constant tables built from attributes, and
    `Binding::Table` binds one to a stage input. The runtime uploads tables
    once with the program. One map stays an inlined constant.
  - Quantized products sum exactly in `i64` and rescale in f32. FP8
    operands of a quantized product are an `UnsupportedDType` error, as the
    reference does not take them either.
- **Reason:**
  - A table read costs one load per element whatever the channel count;
    select chains cost a comparison per channel. Tables also keep the graph
    free of tensors no model has.
  - f32 epilogues are what int8 GPU kernels use. A rounding tie can land
    one step apart once a sum passes 2^24, which testkit's `QUANTIZED`
    tolerance of one step already allows for.

## D47. Resize reads selected elements directly and interpolates from tables

- **Context:** ONNX's reference resize multiplies every tap by its weight,
  zero weights included, so a NaN or an infinity beside a selected element
  spreads to it. Following it literally reads every tap of every axis: the
  batch and channel axes of an image tensor, which resizing leaves
  unchanged, would multiply a 2-D linear resize's 4 taps to 16.
- **Options:** follow the reference tap for tap; or read an axis directly
  where every output position selects one element, as ONNX Runtime and
  PyTorch do.
- **Choice:** lowering computes each axis's taps once, in f64, from ONNX's
  definitions. An axis whose every position selects one element with
  weight 1 is a direct read: the identity, or an index table. Any other axis
  interpolates over its taps, read from index and weight tables (D46).
  `tf_crop_and_resize` positions outside the region read a flag table and
  give the extrapolation value. Integer results interpolate in f32 and
  truncate (a `NOTE`).
- **Reason:** direct reads cost one load and no arithmetic, where the
  reference's form multiplies the work by two per unchanged axis. The
  results differ only where a zero-weight neighbour is NaN or infinite,
  which no model relies on; the differential test uses finite inputs and
  says why.

## D48. Attention lowers unfused in M2

- **Context:** ONNX `Attention` is a softmax between two matrix products,
  with masks, causality, a key-value cache, softcapping and an optional
  intermediate output. M6 fuses it as FlashAttention-2 does; M2 needs it
  correct on every option first.
- **Options:** a fused kernel now, or a chain of plain stages.
- **Choice:** four stages over f32 intermediates:
  - the scores, `softcap(scale * Q K^T)` plus the bias;
  - each row's maximum;
  - each row's sum of `exp(score - max)`;
  - `Y = sum of exp(score - max) / sum * V`, laid out as `Y` is.

  The bias is negative infinity where the mask, causality or a non-pad
  length hides a key, the additive mask's value, or nothing. Keys and
  values after a past are read through a select between the past and
  current operands, each clamped (D40). Grouped heads read key head
  `head / (q_heads / kv_heads)`. Present keys and values and the QK
  intermediate are stages of their own, built only when read; its matmul
  and softcapped forms recompute the scores.
- **Reason:**
  - Each stage is a plain reduction or elementwise kernel that M2's
    default schedules and codegen handle, and two-pass softmax statistics
    are the reference's algorithm.
  - The scores take memory quadratic in the sequence, as an unfused
    attention does everywhere. M6's fused kernel removes it, and with it
    the recomputation for the QK output.

## D49. M2's default schedules are two fixed rules

- **Context:** every stage needs a schedule before codegen. The tuned
  schedules come later: tensor-core GEMM and convolution in M3, search over
  sketches in M5.
- **Options:** the `ScheduleRule` trait now, with sketches whose knobs are
  fixed, or plain functions until there are knobs to search.
- **Choice:** `default_schedule` picks one of two plain functions.
  - An injective stage fuses its loops and splits them into blocks of 256
    threads, or fewer for a smaller output, so consecutive threads write
    consecutive elements.
  - A reduction binds its fused output rows to blocks. It fuses its
    reduction loops and splits them so `threadIdx.x` takes consecutive
    elements, with a shared-memory tree combining the threads.
  - An empty output stays serial, as does an empty row's reduction: an
    empty loop cannot be bound.
- **Reason:** a trait whose only implementations have no knobs would fix
  an interface before the search that shapes it. These two rules make every
  stage a valid GPU kernel. The differential tests run every lowered op
  family under them in the loop interpreter, races and barriers checked.

## D50. sm_89 targets PTX ISA 8.4, and FP8 converts in hardware

- **Context:** codegen converts every FP8 load, store, cast and constant.
  sm_89's `cvt.rn.satfinite.e4m3x2.f32` and `cvt.rn.f16x2.e4m3x2` need PTX
  ISA 8.1. Its FP8 `mma.sync`, which M3 uses, needs 8.4. D36 fixed the
  preset at 7.8.
- **Options:**
  - keep 7.8 and convert FP8 in software, about twenty integer
    instructions per element;
  - declare each module's version from the features it uses, so a target
    carries a minimum and a maximum;
  - raise the preset to 8.4.
- **Choice:** the sm_89 preset declares 8.4.
  - FP8 converts with one `cvt` each way.
  - A cast or store that overflows FP8 without saturating fixes up the
    saturated result. E4M3FN overflows to NaN above 464, and E5M2 to
    infinity from 61440: the ties where rounding to nearest even leaves
    the largest finite value.
  - An integer cast to a float narrower than f32 goes through an f32
    rounded to odd. sm_89 has no direct `cvt` from an integer to bf16
    (it needs sm_90), and rounding twice through f32 differs from
    rounding once for some integers above 2^24.
- **Reason:** FP8 is sm_89's headline datatype, and software conversion
  would tax every FP8 tensor to support drivers older than CUDA 12.4
  (2024). Per-module versions add a second version to every target to
  serve those drivers. The emitted text still does not depend on which
  driver or ptxas produced it.
- **Evidence:** ptxas 13.5, `--gpu-name sm_89`:
  - FP8 `cvt` at 8.0: "requires .target sm_90 or higher"; accepted at 8.1.
  - FP8 `mma.sync.m16n8k32` at 8.3: "requires PTX ISA .version 8.4 or
    later"; accepted at 8.4.
  - `cvt.rn.bf16.s32`: "requires .target sm_90 or higher".
- **Supersedes:** D36's choice of the SM's minimum version. Its check that
  the driver supports the preset's version stands.

## D51. Transcendental functions are math programs both executors run

- **Context:** M2's exit criteria ask the loop interpreter to agree with the
  GPU on every conformance kernel.
  - The interpreter computed exp, log and the other transcendental
    functions in f64 through libm.
  - PTX has no correctly rounded transcendental instructions. Its `.approx`
    instructions are specified only by error bounds, which the
    interpreter cannot reproduce.
- **Options:**
  - libm in the interpreter, approximate instructions on the GPU, and a
    tolerance between them;
  - a GPU implementation in codegen only, with the interpreter keeping
    libm;
  - one program per function that both run.
- **Choice:** a function is a `MathProgram` in `ptxc_loop::math`.
  - It is straight-line code over f32, 32-bit integer and predicate slots.
  - Every step is exact IEEE arithmetic (add, sub, mul, div and fma
    rounding to nearest even with subnormals kept, rounding to an
    integer, conversions) or integer arithmetic, which PTX without `.ftz`
    computes the same way.
  - The loop interpreter evaluates programs, and codegen emits each step
    as one instruction, so the two agree bit for bit, NaN payloads aside.
  - exp uses Cody and Waite's reduction, a degree-7 Taylor polynomial and
    a scale in two steps, so a subnormal result rounds once: within 1.06
    ulps of the exact value over every f32.
  - log uses fdlibm's formulation with five terms of the atanh series:
    within 0.84 ulps.
  - Coefficients are Taylor coefficients computed in code, not fitted
    constants.
- **Reason:**
  - Exact agreement makes the loop interpreter an oracle for codegen: a
    mismatch is a codegen bug, never accuracy noise.
  - Accuracy is checked on the host, over every f32.
  - Programs are data, so a better algorithm replaces one without
    touching either executor.
  - The graph interpreter keeps f64 libm as the reference both are
    compared with.
- **Evidence:** `cargo test --release -p ptxc-loop --test math -- --ignored`
  checks every f32 for both functions in about ten minutes on 28 threads.

## D52. Test generators shared as a library keep their panics

- **Context:** the op-family generators and the stage-by-stage runner lived
  in testkit's lowering tests. The GPU tests in `ptxc-runtime` need the
  same cases, and the fuzz commands will too, so they moved into the
  testkit library, where the workspace denies `unwrap` and `panic`.
- **Options:**
  - return errors from every generator;
  - keep the panics in the generators, under an `expect` that names the
    reason.
- **Choice:**
  - `ptxc_testkit::families` keeps its panics. A generator that builds an
    invalid shape or graph has a bug, and a proptest strategy has no way to
    report an error.
  - The fuzzer's graph generator, `ptxc_testkit::generate`, does the same
    for its own invariants, such as drawing from a non-empty table.
  - `ptxc_testkit::lowered::run_lowered`, which callers drive with their
    own executors, returns typed errors.
- **Reason:** the panics guard invariants the generators establish
  themselves, so threading `Result` through roughly forty strategies would
  add noise without catching anything. In test code a panic is already a
  failure with its message.

## D53. The fuzzer splices op-family cases into its graphs

- **Context:** the first graph generator drew only continuous ops, with
  one element type per graph, so that its graphs could be compared with
  the reference within tolerance. That left most of the v0.1.0 op set, and
  every change of element type inside a graph, out of the fuzzer.
- **Options:**
  - a second catalogue of every op in the generator, deriving attributes
    from the operand types;
  - splicing cases drawn from the op-family generators, which already
    produce valid attributes and inputs that reach each op's edge cases.
- **Choice:** splice family cases, drawn through proptest with a ChaCha
  stream seeded from the fuzz seed. An operand reads an earlier value of
  the same type half the time one exists. Continuous connectors join the
  values up, and the reference comparison applies only to graphs of
  continuous ops on moderate inputs; the GPU is always compared with the
  loop interpreter exactly.
- **Reason:** one description of each op's valid cases, kept by the
  families, serves the op tests, the GPU tests and the fuzzer. Exact
  comparison needs no tolerance, so the discontinuous ops are fuzzed as
  thoroughly as the rest.
- A recipe holds its input tensors rather than a seed for them, so a
  shrunk case is self-contained. A seed reproduces its recipe only while
  proptest's sampling stays the same: an upgrade may change which case a
  seed draws, but never a case written to `data/fuzz/`.

## D54. Fuzz cases are checked against ONNX Runtime through an ONNX export

- **Context:** M2 asks for 1,000 fuzz cases checked against cached ONNX
  Runtime outputs. Rust never runs Python, so the cases have to reach ONNX
  Runtime as files, and ptxc had no way to write a graph as ONNX.
- **Options:**
  - export every op in the v0.1.0 set;
  - export only the ops of the cases ONNX Runtime can usefully check.
- **Choice:** `ptxc_onnx::model_to_bytes` writes a graph at opset 21 for
  the ops the fuzzer's connectors draw, and names any other op in an
  error.
  - `ptxc fuzz-export` writes cases the reference can check;
    `ptxc-baselines fuzz-reference` caches ONNX Runtime's outputs;
    `ptxc fuzz-ort` compares them, reading each model back through ptxc's
    own importer.
  - Cases with bf16 values are not exported: ONNX Runtime's CPU provider
    has no bf16 kernels for these ops, and opset 21 does not define
    `Softsign` on bf16.
  - Cases that take the mean of no elements are not exported. ONNX leaves
    that result undefined. ptxc computes NaN, as numpy does; ONNX Runtime
    computes 0.
- **Reason:** another implementation can only be compared within
  tolerance, so like the reference it checks graphs of continuous ops on
  moderate inputs, and those use only the connectors' ops. The exact GPU
  comparison already covers the rest of the op set. Writing every op
  would add about forty mappings that nothing reads.

## D55. The cuBLAS baseline's bindings may use unsafe code

- **Context:** D24 has `ptxc-bench` load cuBLAS with ptxc-cuda's `dlopen`
  wrapper, but calling the functions it loads is unsafe, and the rules
  allowed unsafe code only in `ptxc-cuda` while letting only `ptxc-bench`
  mention cuBLAS.
- **Options:**
  - allow unsafe code in one `ptxc-bench` file;
  - put the cuBLAS bindings in `ptxc-cuda` behind a feature only
    `ptxc-bench` enables.
- **Choice:** `crates/bench/src/cublas/sys/`, one file for cuBLAS and one
  for cuBLASLt, may use unsafe code. It holds the function tables and the
  calls, each with a `// SAFETY:` line. Everything else in
  `ptxc-bench` stays safe. `ptxc-cuda` exposes its `dlopen` wrapper, a
  buffer's device address and a stream's handle for it.
- **Reason:** cuBLAS stays wholly out of the CUDA crate the runtime builds
  on, and `ptxc-cuda` stays the only unsafe crate on the compiler and
  runtime path. `cargo xtask check-deps` names the one file, so no other
  unsafe code can join it unnoticed.

## D56. Matrix products are tiled on CUDA cores by a third fixed rule

- **Context:** D49's reduction rule gives a matrix product one block per
  output row, its threads splitting the sum, so every block rereads both
  operands from global memory. A 256³ f32 GEMM takes about 1 ms against
  cuBLAS's 7 µs. Tensor cores come later in M3, the search in M5.
- **Options:**
  - recognise MatMul and Gemm stages by the op that made them;
  - recognise a matrix product from the compute definition alone, as
    Ansor's multi-level tiling recognises the data reuse that pays for
    tiling.
- **Choice:** `default_schedule` recognises the structure.
  - A product is a sum over one axis of two loads multiplied, each reading
    an output axis the other does not. The innermost such axis is the row
    or column and any other a broadcast batch. Every index part is a plain
    axis or a constant, each operand is read by its one load alone, and no
    axis is empty.
  - The rule tiles it as CUTLASS's SIMT GEMM does. A block of 16 × 16
    threads computes a 64 × 64 output tile, each thread a 4 × 4 tile in
    registers. Each 8-deep step of the sum stages both operands' slices
    with `cache_read`, and the step's depth and the thread's tile are
    unrolled. The batch and block loops fuse onto `blockIdx.x`, which no
    grid limit binds.
  - Like D49's rules, it is a plain function with fixed tiles until the
    search has knobs to tune.
- **Reason:** the structure, not the op, is what tiling depends on, so any
  stage of that shape benefits, and the tensor-core rule reuses the same
  recognition. Every output still sums its axis in order, so a tiled
  kernel matches the serial schedule bit for bit, which the tests check in
  the interpreter and on the GPU.

## D57. An f32 sum of products is fused into multiply-adds

- **Context:** CUDA-core kernels issued a multiply and an add for every
  product they summed, keeping the GPU bit-exact with the loop
  interpreter, which rounded each. An FFMA does both at the throughput of
  one, and nvcc contracts `acc + a * b` into it by default.
- **Options:**
  - keep separate operations, and so half the arithmetic throughput;
  - contract in codegen alone, so the GPU no longer matches the
    interpreter bit for bit;
  - contract in the loop IR, which both executors follow.
- **Choice:** `ValueExpr::MulAdd` computes `lhs * rhs + addend` on f32,
  rounded once. Lowering combines a reduction's f32 sum with a product
  body into it. Codegen selects `fma.rn.f32`, and the interpreter uses
  `f32::mul_add`, IEEE's fused operation, rather than its f64 arithmetic,
  which would round twice. Other sums, and products outside a sum, keep
  their separate operations.
- **Reason:** both executors compute the same rounding, so the GPU still
  matches the interpreter bit for bit, while the hot loop of every matrix
  product, convolution and attention stage issues one instruction per
  term. A fused sum is at least as accurate as a separate one, and the
  reference comparisons already allow a sum's rounding.

## D58. Tensor-core fragments are logical tiles in the loop IR

- **Context:** a warp's `mma.sync` operands live in registers spread over
  its 32 lanes, in layouts the PTX ISA fixes per shape and type, and
  `ldmatrix` has its own x1, x2, x4 and transposed forms. M3's plan had the
  loop IR and its interpreter model those per-lane layouts, so
  tensor-core schedules could be checked without a GPU, and codegen encode
  them again.
- **Options:**
  - per-lane fragments in the loop IR, the interpreter following the PTX
    layouts and codegen repeating them;
  - fragments as logical tiles one warp owns, with codegen the only place
    that maps them to lanes, as Triton's block-level dot and TVM's first
    wmma fragments do.
- **Choice:** a `Fragment` memory scope carries its tile's rows and
  columns. Four statements, each executed by a whole warp at once, touch
  fragments: fill, load a tile from shared memory (stored or transposed),
  `Mma` for an instruction of the target's table, and store a tile. The
  interpreter runs each once per warp on the logical tile; its `Mma` adds
  the exact products to the accumulator in `k` order and rounds once. The
  verifier checks shapes and types against the instruction, that tiles
  stay in their buffers, and that whole warps reach the statements.
- **Reason:** what CPU verification protects is the schedule: which tiles
  are staged, loaded and multiplied, and that, at the logical level, still
  runs in the interpreter. The lane layouts belong to instruction
  selection, like every other register assignment, and the GPU tests check
  them. One encoding of them instead of two is less code and one fewer
  place to be wrong, and the PTX emitted is the same. NVIDIA does not
  document how tensor cores round a sum, so GPU and interpreter are
  compared bit for bit on inputs whose sums are exact in any order, and
  within the type's tolerance otherwise.

## D59. Fragments leave a warp only through `FragmentEach`

- **Context:** D58 gave fragments a store statement, writing a tile to
  memory at a `TileAccess`. Tensorizing then added `FragmentEach`, which
  runs a body for each element of a tile with its row and column bound, so
  the output's own store, guards and epilogue apply to an accumulator. No
  schedule emits the tile store, and on `sm_89` it would select to the
  same per-element stores a `FragmentEach` does: `stmatrix` needs `sm_90`.
- **Options:** keep both, or keep only `FragmentEach`.
- **Choice:** only `FragmentEach`. A tile store is a `FragmentEach` whose
  body stores the element at the tile's position.
- **Reason:** one way out of a fragment, which every executor, the
  verifier and codegen implement and every schedule exercises, rather than
  two, one of them untested. A target with `stmatrix` can select it for a
  `FragmentEach` whose body is a plain store into shared memory.
- **Supersedes:** the tile store among D58's fragment statements.

## D60. Tensor-core stages match the interpreter within tolerance

- **Context:** every check of the GPU against the loop interpreter was
  exact. Tensor cores round a sum their own way, which NVIDIA does not
  document, so under D58 a kernel with `mma` matches bit for bit only on
  inputs whose sums are exact in any order. Once the default schedule
  multiplies f16 and bf16 matrices on tensor cores (#106), random inputs
  in the family tests, fuzzing and the ONNX suite would differ in the last
  bits of those sums.
- **Options:**
  - model a GPU's tensor-core rounding in the interpreter, which ties the
    interpreter to one architecture's undocumented behaviour;
  - keep tensor cores off by default, which leaves every f16 model on CUDA
    cores;
  - hold only tensor-core stages to a tolerance.
- **Choice:** a GPU run whose lowered stages include one that multiplies
  on tensor cores is compared with the loop interpreter within each
  output type's tolerance from TESTING.md, widened for the longest axis
  of those stages' arguments, which bounds their reductions. Integer
  sums stay exact. Everything else is still compared exactly. Fuzzing
  compares such a case only where it is continuous with moderate inputs,
  as it already does with the reference, since a last-bit difference can
  flip a later floor or comparison. Tests of tensor-core codegen keep
  exact-sum inputs and compare exactly.
- **Reason:** the interpreter stays the target-independent meaning of a
  kernel, and every kernel without `mma` keeps the bit-for-bit check. A
  wrong fragment layout, tile or step is far outside the tolerance, and
  the exact-sum tests still pin tensor-core codegen bit for bit.

## D61. `MatMulInteger` subtracts its zero points through operand sums

- **Context:** ONNX `MatMulInteger` multiplies 8-bit integer operands less
  their zero points into `i32`. Subtracting the zero points inside the sum
  makes each term a product of two differences, which no `mma` takes. Real
  int8 GEMMs have nonzero activation zero points, so that would keep them
  off tensor cores.
- **Options:** sum `(a - za)(b - zb)` directly; or sum `ab` and correct
  it, as int8 GEMM libraries do:
  `sum((a - za)(b - zb)) = sum(ab) - zb sum(a) - za sum(b) + k za zb`.
- **Choice:**
  - The product stage sums `ab` in wrapping `i32`, which the default
    schedule multiplies on tensor cores when both operands have one 8-bit
    type.
  - Stages of their own sum `a` along its rows and `b` along its columns,
    only where the other operand's zero points are not all 0. The
    product's epilogue subtracts them and adds `k za zb`.
  - Zero points are attributes (D32): one per tensor, or one per row of
    `a` or column of `b`, read from a table (D46). Zero points that also
    vary over a batch are unsupported.
- **Reason:** in wrapping `i32` the identity is exact, so the result is
  ONNX's bit for bit, including where ONNX lets the sum overflow. The
  sums cost one pass over each operand, against a product that reads each
  of them once per tile of the other.

## D62. Codegen holds constant-indexed local arrays in registers

- **Context:** codegen declares accumulators and `mma` fragments as
  `.local` arrays and relied on ptxas to keep them in registers, which it
  does where every access is at a constant offset. ptxas 13.5 stops doing
  so in any function with a `cp.async`, whatever its cache operator or
  address form; a 40-line kernel reproduces it. Every staged kernel is to
  fill its tiles with `cp.async` (#108), which would move every fragment
  to the stack.
- **Options:** keep synchronous fills and stage through registers, as
  pre-Ampere GEMMs do; or hold the arrays in registers in codegen, as
  LLVM's SROA does before NVVM emits PTX, so ptxas never sees them as
  memory.
- **Choice:** codegen holds a local or fragment array of elements of at
  most 4 bytes in registers when every access to it is at a constant index
  after unrolling. Each 4 bytes is one 32-bit register; `ldmatrix` and
  `mma` take the words, and a narrower element is shifted and masked out of
  its word, or merged into it, as a load or store of its type would.
  Arrays with a computed index stay in local memory.
- **Reason:** NVCC's code never depends on ptxas promoting local memory,
  because NVVM hands it registers; doing the same keeps register residency
  under ptxc's control and independent of what else a kernel contains.
  Fragments are already accessed at constant indices for ptxas's sake, so
  the rule holds every fragment the default schedules make.

## D63. Staged tiles fill with `cp.async`

- **Context:** a staged fill loaded each run into registers and stored it
  to shared memory, 16 bytes at a time where the tile allowed (#146) and
  one element otherwise. Multi-stage pipelining (#109) needs copies that
  land later than they are issued, which only `cp.async` gives on sm_80
  and later.
- **Options:** keep synchronous fills and add `cp.async` only with
  pipelining; or fill with `cp.async` now, one stage deep, so the pipeline
  only moves waits.
- **Choice:**
  - A fill copies each run of 16, 8 or 4 bytes with one `AsyncCopy`, the
    longest the tile's rows allow. It then commits once and waits for
    every group before its closing barrier.
  - A copy carries its input bounds and copies zeros where they fail, so a
    tensorized tile overhanging its input needs no separate clear.
  - Tiles whose rows fit no such run, for example 8- or 16-bit elements at
    an odd offset, still copy one element at a time.
  - The interpreter lands a copy only at its wait and rejects any access
    before it, so a missing or misplaced wait fails on the CPU.
- **Reason:** this is the copy CUTLASS's Ampere GEMMs make, and a pipeline
  then only reorders waits, which the interpreter checks. One stage deep,
  it is 3 to 5% slower than loads and stores on large GEMMs whose tiles
  fit (`.ca` instead of `.cg` changes nothing), and up to 1.8 times faster
  where tiles overhang their input or the product is skinny. The f16 NN
  sweep's shapes of at least 1024 go from 70% to 78% of cuBLAS. It
  depends on codegen holding fragments in registers (D62).

## D64. Pipelining fills a loop's tiles `S - 1` iterations ahead

- **Context:** with one stage, each reduction step waits for its own
  copies before computing (D63), so the copies' latency is never hidden.
- **Options:**
  - Double buffering only, as TVM's `double_buffer` scope.
  - An `S`-stage pipeline, as CUTLASS's multistage mainloop.
  - A pipeline annotation per stage, as TVM's `software_pipeline_stage`.
- **Choice:**
  - `Primitive::Pipeline { loop_, stages }` marks a serial loop with at
    least one input staged at it `Pipelined(stages)`, for any `stages` of
    2 or more. Like the other annotations, it keeps the loop from being
    split, fused or annotated again.
  - Lowering gives each tile `stages` slots. Before the loop it starts the
    first `stages - 1` iterations' copies, a group each.
  - Each iteration waits until at most `stages - 2` groups are in flight,
    passes one barrier, starts iteration `i + stages - 1`'s copies into
    the slot iteration `i - 1` read, commits them, and computes on slot
    `i mod stages`.
  - A barrier before the prologue keeps the loop safe inside an outer one.
- **Reason:** the structure is the one CUTLASS's Ampere GEMMs use, and two
  stages give double buffering as a case of it. The interpreter checks every wait and barrier, so a schedule
  with too few of either fails on the CPU. The tuner can search the stage
  count against shared memory.

## D65. Default schedules pipeline every tile but the 128 by 128 one

- **Context:** #153 added pipelining (D64), and the default matmul rules
  had to choose stage counts. Swept on the RTX 4060 Ti against one stage
  (D63):
  - the SIMT tile and the 64 by 64 tensor-core tile gain at 2, 3 or 4
    stages;
  - the 128 by 128 tile loses 3 to 10% at 2 and at 3. Registers fall with
    pipelining and occupancy does not change, and preferring the most
    shared memory per SM changes nothing.
  - Its loop has 255 instructions an iteration against 151. With one copy
    of each tile, ptxas folds every `ldmatrix` address into a register
    and an immediate outside the loop; with a slot that rotates, it
    recomputes the 24 addresses every iteration.
  - A pipelined loop's slot, `floormod(k, S)`, was also divided again in
    every guarded load of a SIMT body, which made 3 stages up to 4 times
    slower than 1.
- **Choice:**
  - Codegen computes each loop body's dividing index expressions that the
    body's own loops and elements do not change once, at its start, as it
    already did for the kernel's grid-only ones (#145).
  - The SIMT tile and the 64 by 64 tile pipeline over four stages, or as
    many as fit shared memory if fewer: a power of two makes the slot a
    mask, and four was as fast as two or faster everywhere measured.
  - The 128 by 128 tile is not pipelined until its addresses rotate
    cheaply.
- **Reason:** each choice is the faster one measured, and none gives up
  the large tile's speed. Pipelining the large tile profitably needs
  `ldmatrix` addresses that advance with the slot by an immediate or one
  add, as CUTLASS's iterators do, which is codegen work of its own (#155).

## D66. A swizzle is a shared buffer's layout

- **Context:**
  - The 128 by 128 tensor-core tile is bound by shared memory. Nsight
    Compute on 3000³ shows 5.2M `ldmatrix` taking 83.2M wavefronts, 69.3M
    of them bank-conflict replays.
  - The tiles are row-major. The 8 rows an `ldmatrix` reads lie 64 or 256
    bytes apart and share 2 or 1 of the 8 groups of 16-byte banks a
    128-byte line spans.
- **Options:**
  - An XOR in the index expressions, which would make them non-affine for
    the simplifier, bounds, alignment and run analyses.
  - Padding the rows, which wastes shared memory and still leaves `cp.async`
    runs to place.
  - A permutation of the buffer's bytes that indices never see, as
    CUTLASS's swizzled layouts are.
- **Choice:**
  - `MemScope::Shared { swizzle: Option<Swizzle> }`: a swizzle is part of
    a shared buffer's scope and nothing else's.
  - `Primitive::Swizzle` gives a staged tile one, and `Swizzle::for_tile`
    picks CUTLASS's: 16-byte units permuted by the row's place among 8.
  - The interpreter stores through the permutation and codegen applies it
    to every byte offset into the buffer.
  - The default schedule swizzles the 64 by 64 tensor-core tile: shapes
    using it gain up to 19%, and none is slower beyond noise.
  - It does not swizzle the 128 by 128 tile yet: its swizzled addresses
    cost a 64-bit shift, mask, shift and exclusive-or each. At 215
    registers ptxas recomputes them every iteration, and 3000³ becomes 10%
    slower though 4096³ becomes 6% faster. Cheap addresses are #157.
- **Reason:** indices stay affine, so every analysis on them stands; a
  swizzle that loses elements fails on the CPU; and a unit of 16 bytes
  keeps every copy and `ldmatrix` row whole.

## D67. Swizzled addresses fold their constants in apart

- **Context:**
  - Under D66 every swizzled address costs a 64-bit shift, mask, shift and
    exclusive-or. Yet the `ldmatrix` reads and `cp.async` writes of an
    unrolled step differ only by constants: tile origins and steps along
    the reduction.
  - Computing shared addresses in 32 bits first made the plain 128 by 128
    tile 10% slower at 4096³. Truncating before scaling hides each tile's
    constant from ptxas, which then keeps a register per copy instead of
    one base and immediates (236 registers, from 228).
- **Options:**
  - Per-thread base pointers in the loop IR, which needs exclusive-or in
    index expressions (rejected in D66).
  - In codegen, the per-thread part of an address swizzled once and each
    constant folded in after, as CUTLASS's iterators do. This needs to know
    which bits the per-thread part can have.
- **Choice:**
  - A swizzled buffer's index is split into its constant addend and the
    rest. With the swizzle's period `T` (`2^(M+S+B)` bytes) and the
    constant `kT + r`:
    - where the rest's possible bits miss `r`'s, the address is
      `(swz(rest) ^ swz(r)) + kT`, with `kT` the immediate offset;
    - otherwise the whole sum is swizzled, as before.
  - `possible_bits` is a known-bits analysis over the emitted PTX, as
    LLVM's `computeKnownBits`, following each register to the one
    instruction that defines it. The launch bounds lane, thread and block
    indices.
  - A register set more than once is a `Var`: only
    `FunctionBuilder::variable` makes one, and only `assign` and
    `increment` write one. It is known to have several definitions from its
    creation, so the analysis never takes a loop counter's first value for
    all of its values.
  - Plain buffers' addresses are unchanged: ptxas folds their constants
    itself.
  - The 64 by 64 tile, swizzled and pipelined, becomes 9 to 20% faster on
    every f16 NN shape that uses it, measured at a locked 2700 MHz.
  - The 128 by 128 tile stays plain:
    - Its swizzled loop is now the same 151 instructions as the plain one.
      Nsight Compute on 1024³ shows its shared-load bank conflicts gone
      (2.6M before) and shared wavefronts down from 3.1M to 0.5M.
    - But with no pipeline, the two blocks an SM holds start together and
      stay in step: they wait on their loads and contend for the tensor
      cores at the same times (`math_pipe_throttle` up from 11.5 to 13.8
      cycles an instruction).
    - An SM with one block finishes 13% sooner, one with two 3% later, so
      one-wave grids lose 5 to 10%. Grids of many waves, whose blocks fall
      out of step, gain 5 to 8%.
    - Pipelining the tile comes first.
- **Supersedes:** D66's reason for leaving the 128 by 128 tile plain.
- **Reason:** a swizzle is linear over exclusive-or (`swz(x ^ y) =
  swz(x) ^ swz(y)`) and commutes with adding a multiple of its period, and
  a sum of values with disjoint bits is their exclusive-or. The analysis
  runs on what codegen emits, so it sees the lane arithmetic that the loop
  IR does not express.

## D68. The 128 by 128 tile pipelines over two stages, swizzled

- **Context:**
  - Alone, neither change pays on this tile. Pipelined but plain, it is
    3 to 12% slower from 1024³ to 4096³ (D65). Swizzled but unpipelined,
    grids of one wave lose 5 to 10% (D67).
  - Together they cover each other's loss. The pipeline keeps each
    block's next loads in flight while it computes, so the two blocks an
    SM holds no longer wait in step. The swizzle removes the bank
    conflicts that otherwise bind the pipelined loop.
- **Options:** two or three stages, plain or swizzled. Four stages need
  64 KiB a block, which leaves one block an SM.
- **Measured:** f16 NN on the RTX 4060 Ti locked at 2700 MHz, two
  interleaved rounds that agree within 0.4%, as a share of cuBLAS:

  | shape | unpipelined, plain | 2 stages, swizzled | 3 stages, swizzled |
  |---|---|---|---|
  | 1024³ | 74.7% | 76.3% | 75.8% |
  | 2048³ | 79.2% | 82.7% | 82.9% |
  | 3000³ | 82.4% | 85.3% | 85.5% |
  | 4096³ | 80.2% | 87.5% | 87.2% |
  | 8192³ | 71.8% | 75.9% | 72.3% |
  | geomean | 77.5% | 81.4% | 80.5% |

  - Of the other shapes using the tile, two stages make 4096×2304×768
    12% faster, 4096×3072×768 11%, 1024×3072×768 5%, 4096×768×3072 4.5%
    and 1000³ 2%.
  - 1024×768×3072 is unchanged (+0.5%). 1024×768×768 is 2.8% slower: a
    grid of one wave and 24 steps, whose fill the pipeline adds to.
- **Choice:**
  - The 128 by 128 tile pipelines over two stages and is swizzled.
  - Every tensor-core tile is now swizzled where its rows have a swizzle,
    so the schedule no longer carries a layout choice.
- **Supersedes:** D65's leaving the 128 by 128 tile unpipelined, and D67's
  leaving it plain.
- **Reason:** it is the fastest measured, and the one loss is under 3%
  on the smallest grid. The pipelined loop still does much more integer
  work an iteration than the unpipelined one: 287 instructions against
  152 at 4096³, and 322 against 286 at 3000³. That is #155's to remove.

## D69. Addresses are summed outermost loop first, their invariant part before the loop

- **Context:** the 128 by 128 tile's pipelined loop (D68) ran 287
  instructions an iteration at 4096³, against 152 for the unpipelined one.
  - A swizzled address swizzled its whole offset, though a pipeline slot
    (8 KiB), a warp's tile origin and a copy loop's chunk (2 KiB) are
    whole multiples of the swizzle's period (1 or 2 KiB).
  - An index was emitted in the order its expression's tree held it. A
    refill's global address, `((inv₁ + k·32) + inv₂) + …`, then had no
    partial sum the loop did not change, so ptxas recomputed all of it
    every iteration, before and after pipelining.
  - ptxas does not hoist out of a branch the body runs only sometimes, as
    it runs the refill.
  - Each refill copy checked bounds its guard already implied.
- **Choice:**
  - An index is taken apart into terms, constant factors distributed over
    sums. It is summed outermost loop first, as LLVM's Reassociate ranks
    operands: a term's rank is the depth of the innermost loop whose
    variable it reads.
  - An address is the buffer's start plus each rank's part in bytes,
    outermost first, with the constant as its immediate offset.
  - In a swizzled buffer, terms that are whole multiples of the period are
    added after the swizzle, since `swz(x + mT) = swz(x) + mT`. Only the
    rest is swizzled, and the constant folds in as in D67.
  - 64-bit index operations are value-numbered within a block, except
    those reading a `Var`, whose value changes.
  - Before each serial loop, codegen computes the part of every address in
    its body that reads no variable of the loop or of a loop inside it, as
    LLVM's LICM does. Value numbering hands the body those registers.
  - Lowering builds a refill's copies with the loop variable's range
    narrowed to what their guard allows, so they check no bound the guard
    implies.
- **Result:**
  - The 128 by 128 tile's loop has 150 instructions an iteration at 4096³
    (from 287) and 210 at 3000³ (from 322), fewer than unpipelined (152
    and 286), at 212 and 229 registers.
  - The golden kernels' PTX shrinks: the row argmax from 449 instructions
    to 404, and the row sum from 146 to 124.
  - Against main, f16 NN on the RTX 4060 Ti locked at 2700 MHz, two
    interleaved rounds within 0.5%:
    - the 64 by 64 tile's shapes are 13 to 27% faster: 128×768×768 from
      10.95 to 7.95 µs;
    - the 128 by 128 tile's are 3 to 5% faster, but 8192³, which is
      bound elsewhere, is unchanged;
    - the M3 exit geomean goes from 81.4% to 84.1% of cuBLAS.
  - f32 NN on CUDA cores is 2 to 12% faster.
- **Reason:** these are the standard passes for this shape of loop. ptxas
  does not reassociate a sum by loop depth or hoist out of a branch, so
  codegen does both.

## D70. A convolution is an implicit GEMM by its schedule, its tiles reindexed

- **Context:** a convolution is a sum over taps and input channels of an
  input element times a weight. On a GPU it runs fastest as an implicit
  GEMM, as cuDNN's and CUTLASS's kernels run it: output positions `n·p·q`
  are the rows, output channels the columns and `r·s·c` the depth, and
  each step stages a rows-by-depth slice of the input.
  - That slice is not a box of the input: a row's window moves with `p`
    and `q`, and a step's depth crosses taps and channels. `CacheRead`
    stages a box per input axis, so it cannot stage it.
  - A compute definition rewritten as the GEMM, its axes the fused ones,
    would make the interpreter, the default rules and every other
    schedule see that layout, and the output's shape its own.
- **Choice:**
  - The compute definition stays the direct convolution. A schedule fuses
    `(n, p, q)` and `(r, s, c)` with `Fuse` and tiles the result as a GEMM,
    as TVM's convolution schedules do.
  - `Reindex` makes a staged tile a box in the iteration space, as
    MetaSchedule's `ReIndex` stages a block's read: each coordinate is a
    group of axes fused row-major. The input reindexed by
    `[n, p, q] [r, s, c]` stages as the GEMM's left matrix, the weights by
    `[m] [r, s, c]` as its right.
  - The loop tree carries each reindexed coordinate through later fuses
    and splits, as it carries axis indices, so a group fused into one loop
    stays that loop's index and the tile stays affine in the loops it
    spans. Reindexing comes before the groups' loops are fused and split,
    as MetaSchedule reindexes before tiling: rebuilding the coordinate
    from its axes after a split needs a canonical form for fused and split
    iterators (TVM's `IterMapDetector`) that the simplifier does not have.
  - The fill places each element by splitting its coordinates back into
    their axes and evaluating the input's index there. A run of elements
    copies as one `cp.async` where the innermost group's innermost axis
    steps the input's innermost index by one, as channels do in NHWC; the
    copy checks each coordinate against its group's extent and the index
    against the input.
  - Validation refuses a reindexed tile whose coordinates miss an axis
    the input's index reads and the tile spans.
- **Result:** a padded, strided, dilated convolution in NHWC or NCHW,
  staged both ways and pipelined, matches the default schedule in the
  loop interpreter. In NHWC, with four 32-bit channels, both tiles copy
  16 bytes at a time; in NCHW, element by element.
- **Reason:** the convolution's meaning stays in one place, the compute
  definition, and implicit GEMM is a schedule like any tiling, open to
  the tuner. MetaSchedule reaches tensor cores on convolutions the same
  way.

## D71. A window reads its padding through the load

- **Context:** a convolution's or pool's tap that reads padding was handled
  after the load. The index was clamped into the input and a select took
  the padding value: zero in place of a convolution's product, the lowest
  value for a max pool, zero for an average.
  - A tile staged for `mma` (D70) is multiplied as it lies, so padding
    has to be in the tile. A select over the product is not a value the
    fill can copy, and `cp.async` copies or zero-fills, nothing between.
  - The reference interpreter skipped a convolution's padded taps. ONNX,
    ONNX Runtime and cuDNN pad the input with zeros and multiply them in,
    so an infinite weight at a padded tap gives NaN there.
- **Choice:**
  - `TensorExpr::Load` carries `padding: Option<Scalar>`: the value it
    reads where its index lies outside the tensor, as Halide's
    `BoundaryConditions::constant_exterior` and TVM's inlined padding
    stage read one. Without padding, the index lies inside wherever the
    load runs, as `ComputeBuilder::finish` checks.
  - Unstaged, a padded load lowers to the load clamped into the tensor,
    selected against the padding wherever the index can leave it.
  - Staged, the fill already checks each copy's bounds and zero-fills what
    lies outside the input, as CUTLASS's implicit-GEMM iterators do, so a
    tile holds zero padding with no select. A non-zero padding is stored
    before an element copy, which then copies only what lies inside.
  - A convolution pads its input with zero, a quantized convolution with
    its input's zero point, a max pool with the lowest value and an
    average pool with zero. The reference convolution multiplies padding
    as ONNX does.
- **Result:**
  - The implicit GEMM's inner loop is a multiply-add with no select, and
    its input tile copies with bounds on the window's taps.
  - An empty input is all padding, so a padded convolution of one sums
    zeros times its weights rather than returning zero early.
- **Reason:** padding is a property of how a window reads its input, so
  it belongs with the read, where staging, lowering and the interpreter all
  see it, rather than in a mask around whatever uses the value.

## D72. A quantized matmul may give a float result, from FP8 operands too

- **Context:** the GEMM sweep's FP8 rows take E4M3 operands to an f32
  result. No ONNX op does that directly: models write `DequantizeLinear`
  on FP8 operands feeding `MatMul`, which QDQ folding (M4) is to fold into
  a quantized matmul. But `QMatMul` always requantized its result, and D46
  made FP8 operands of a quantized product an error.
- **Choice:** this supersedes D46's FP8 sentence.
  - `QMatMulAttrs::output` is a `QMatMulOutput`. `Quantized` is the grid
    the product is requantized onto, as `QLinearMatMul` gives it, from
    operands on integer grids. `Float` is a float type the dequantized
    product is given in, from operands both on integer grids or both on
    FP8 ones, whose zero points are 0.
  - Lowered, integer operands keep the exact zero-centred sum. FP8 operands
    sum their products widened to f32, the plain product of two loads that
    the tensor-core rule tiles on FP8 `mma`. A float result is the sum in
    f32 times both scales, converted to its type; per-row and per-column
    scales are tables, as D46 has them.
  - The reference gives a float result as the exact sum times both scales
    in f64, rounded once: the dequantized product as real numbers. The
    lowering's f32 sum is within f32's tolerance for the inner extent.
  - A requantized result keeps integer operands and an integer grid, which
    is all `QLinearMatMul` imports. FP8 operands with a requantized result
    are refused by the type rule.
- **Reason:** a float result is how FP8 GEMMs are used, by TensorRT and
  Transformer Engine alike: the scales go into the epilogue and the
  product stays in f32 or f16, not back on a grid. Keeping the operands'
  dequantization out of the sum lets the FP8 `mma` multiply them as
  stored.

## D73. A reduction no longer than a warp gets a thread per output

- **Context:** D49 gives every reduction one block per output row, its
  threads sharing the row through a shared-memory tree. For a short row and
  many rows that launches a block of a few threads per output: split-K's
  combine (D75) adds 3 slices for each of 16 by 768 outputs, and as 12,288
  blocks of 3 threads it made the split 16 by 768 by 768 product take
  18.1 µs where the unsplit one took 6.9.
- **Choice:** this supersedes D49's reduction bullet for short rows. A
  reduction of no more values than a warp has fuses its output loops onto
  blocks of 256 threads, as an injective stage does, and each thread
  reduces its own output serially. A longer one keeps D49's block per row.
- **Reason:** Ansor's cross-thread reduction rule makes the same cut,
  sharing a reduction among threads only where it is longer than a warp
  (`RuleCrossThreadReduction`): below that a tree's barriers cost more than
  the few additions it spreads.

## D74. The large tensor-core tile covers only outputs it fills

- **Context:** D58 and D68 give a product the 128 by 128 tile wherever 32
  of them cover its output, counting its batch. Split-K's partials (D75)
  are a batched product over the slices, so a 1 by 768 by 3072 product
  split 8 ways counts 48 large tiles and took them: 128-row tiles over one
  row, pipelined over two stages, at 23.8 µs against 17.7 for 3 slices of
  small tiles.
- **Choice:** the large tile also needs the output to be at least 128 rows
  tall and 128 columns wide. Anything shorter or narrower takes the 64 by
  64 tile, as any output with fewer than 32 large tiles does.
- **Reason:** a large tile over a few rows or columns multiplies mostly
  overhang, and its two stages hide less latency than the small tile's
  four, so its only gain, fewer blocks to stage each operand slice for,
  does not arise. With it the split product took 10.6 µs.

## D75. A product that leaves the GPU idle is split along its sum

- **Context:** a product whose output has fewer tiles than the GPU has SMs
  runs on a few of them, each block through the whole depth: decoding's
  1 by 768 by 3072 has 12 tiles of 64 by 64 and took 29.3 µs against
  cuBLAS's 7.2. Splitting the depth across blocks needs a second pass to
  add the slices, and how many slices pay depends on how many blocks the
  GPU runs at once, which lowering, knowing no GPU, cannot see.
- **Options:**
  - atomic adds of each slice into the output: it must be zeroed first and
    be f32, so an f16 result needs a second pass anyway, and the order the
    slices land in changes from run to run;
  - serial split-K, as CUTLASS's semaphore variant: one kernel whose blocks
    of a tile add into it in turn, which needs synchronization between
    blocks that the loop IR does not express and its interpreter cannot
    check;
  - parallel split-K, as CUTLASS's `GemmSplitKParallel` and TVM's
    `rfactor`: each slice's sums to a buffer of partials, and a second
    kernel that adds them.
- **Choice:** parallel split-K.
  - `ptxc_loop::rfactor` splits a definition's reduction over one axis into
    equal slices: a partial definition, the slice its outermost spatial
    axis, and a combine definition that reduces the slices with the same op
    inside the original's output expression. Each input the axis indexes is
    viewed with that dimension split as `[slices, chunk]`, which moves no
    element, so every index stays a plain axis and the partial is a batched
    product the tiling rules take unchanged.
  - `ptxc_schedule::split_k` splits a product whose default schedule
    launches fewer than 32 blocks, one per SM or so, into the fewest
    slices that launch 96, the small tiles the GPU holds at once, or into
    the most there can be. Each slice is a multiple of 64 deep, so it
    ends on a whole step of every tiled rule, and at least 128, and the
    slices' partials, written and read, move no more bytes than the
    operands hold.
  - `Compilation::schedule` replaces such a stage with its two, joined by an
    intermediate holding the partials, before scheduling each stage; the
    testkit's stage runner does the same, so the loop interpreter and the
    GPU run what the compiler emits.
- **Reason:** the result does not depend on timing, and the loop
  interpreter checks both stages as it checks any. The second kernel costs
  a launch and `slices * M * N` partials written and read, which the byte
  bound keeps below the operands' reads: without it 128 by 768 by 768 split
  4 ways took 12.2 µs against 7.9 unsplit. Under it the sweep's K = 3072
  products at M = 1, 4 and 16 went from 29 µs to 10.6 to 11.5, against
  cuBLAS's 7.2 to 10.7, and 128 by 768 by 3072 from 30.4 to 21.6. Splitting
  below 96 blocks instead of 32 gained about 1 µs on the N = 3072 skinny
  products but cost 13 on 128 by 2304 by 768, whose partials then took the
  large tile. The split is per target, so it is scheduling's to make, and
  a tuning record (M5) can hold the slice count beside each stage's trace.

## D76. An update reading only its tiles is guarded only on its reduction

- **Context:** D39 makes an uneven split's guards `If`s, and lowering put
  every guard around a reduction's update. The update of a tiled product
  is a multiply-add per element of a thread's tile, so each sat under its
  own row and column guards: ptxas could share no operand load among them
  and loaded both operands again for every multiply-add, 259 shared loads
  for 128 multiply-adds a step, in the SIMT tile of a 4 by 3072 by 768 f32
  product. It ran 306.9 µs against cuBLAS's 9.2 (#178).
- **Choice:** this supersedes D39's guards for an update that reads no
  input directly. Such an update runs under the guards of its reduction
  loops alone; the store keeps every spatial guard. Every staged tile now
  holds each of its elements, its padding or zero where it overhangs its
  input, whether an asynchronous copy or an element copy fills it.
- **Reason:** the tiles cover the rounded-up loops, so a point past the
  output reads only their zeros, and the store's guard discards what it
  sums there. This is how CUTLASS predicates a tile, on its global loads
  and stores and never on the inner product, and how the tensor-core
  update already ran (D58). A reduction's guards stay, as summing past the
  axis is only harmless for some ops and bodies.

## D77. The README summarises each sweep; every case is published beside its results

- **Context:** the GEMM sweep is 330 problems, five types in three layouts
  over 22 shapes, and the convolution sweep 69 layers and batch sizes.
  BENCHMARKING.md had `render_tables.py` rewrite the README's tables, and
  M3's exit publishes the full table, the cases where ptxc loses included.
- **Options:** every case in the README; the README with a summary only;
  a summary in the README and every case beside the results it comes from.
- **Choice:** the last. Each suite's README summary gives, per type and
  layout (GEMM) or batch size (convolution), ptxc's geometric-mean
  percentage of each baseline's throughput, the cases ptxc wins, and the
  one it loses worst; the GEMM summary ends with the exit metric. Every
  case goes to `bench/results/<run>/<suite>.md`, under the run's GPU,
  driver, SM clock, versions and commits, and the summary links to it.
  Rendering refuses a run from uncommitted code or in another schema, and
  any unverified case or moved clock; a series the GPU capped, its clocks
  held, is marked.
- **Reason:** 400 rows would bury the README's purpose, and a summary
  alone would hide the losses M3 commits to showing. Beside the results,
  the full tables are versioned with the data they come from, and a
  reader checking a number finds its file next to it.

## D78. A product's blocks run in groups of rows, a column at a time

- **Context:** a product's batch, block-row and block-column loops were
  fused onto `blockIdx.x` in that order, so the blocks running at once
  cover one or two rows of blocks and every column, and each row of blocks
  reads all of the right operand. Where it is larger than L2 each row
  streams it from DRAM again: at 8192 cubed in f16, B is 128 MiB against
  the 4060 Ti's 32 MiB, and ptxc ran at 76% of cuBLAS NN and 43% NT, whose
  B rows put each block's reads 16 KiB apart.
- **Options:**
  - grouped ordering, as Triton's `GROUP_SIZE_M` and CUTLASS's
    threadblock swizzle order a GEMM's blocks: a group of rows walked a
    column at a time, so the blocks running at once share a few rows of A
    and columns of B. Triton shortens the last group where the rows do not
    divide, which takes a `min` in the block's index;
  - a space-filling curve over the blocks, whose index is not affine;
  - choosing an order per problem from its operands' size against L2.
- **Choice:** grouped ordering, from the schedule's own primitives: the
  block-row loop is split by the largest divisor of its extent up to 8,
  and the parts reordered as the group, the column, then the row in the
  group, and these and the batch loops are fused onto `blockIdx.x`. Every
  product takes it, on tensor cores and CUDA cores and as a convolution's
  implicit GEMM, unless its row count has no divisor from 2 to 8 or its
  grid has no more blocks than the 96 split-K takes the GPU to hold at
  once (D75); those keep the row-major order.
- **Reason:**
  - A split by a divisor, a reorder and a fuse are affine, so the grid's
    index folds into the tiles' addresses as before and no group
    overhangs; a shortened last group would guard every block.
  - Eight is Triton's choice: with two large tiles per SM, the 68 blocks
    running at once cover 8 rows by 9 columns.
  - A grid the GPU holds at once reads all its tiles together in any
    order, so grouping one only moves its blocks between SMs. Measured
    interleaved against row-major, that cost 1% to 2% on 1000 cubed and
    the split and small-tile products of 128 rows, and 4.8% on ResNet-50's
    layer1 expansion at batch 1, a grid of 50.
  - Larger grids gain where their operands outgrow L2. At 8192 cubed in
    f16, NN went from 31.3 ms to 24.9 (95% of cuBLAS), NT from 55.1 to
    25.0 (96%) and TN from 31.2 to 24.8 (97%), and the M3 exit metric
    rose from 82% to 89%. The other f16 problems moved by 2% or less.
  - Of the 69 convolutions, measured interleaved, 52 moved by 0.3% or
    less, as much as the stem at batch 1 did, whose one column of blocks
    keeps its order. Seven ran 1% to 16% faster: the projections at
    batch 32, layer1's expansion at batch 32 and four of layer3's layers
    at batch 8. Ten, each grouped 7 rows high over 2 to 8 columns, ran
    0.5% to 2.7% slower. Their geometric mean gained 0.5%. The group's
    height is the search's to tune per problem (M5).

## D79. A graph output is named by its slot, not by the value it reads

- **Context:** a graph output's name was the name of the value it reads,
  which the importer takes from the ONNX output. A rewrite that makes an
  output read another value took the other value's name, or none. Common
  subexpression elimination turned `%y0 = neg %x`, `%y1 = neg %x`,
  `return %y0, %y1` into two outputs named `y0`, and an output moved onto
  an unnamed value left the program unable to bind it: two of 2,000 fuzz
  cases failed to compile. Constant folding and the algebraic rewrites
  (`y = x * 1` becoming `x`) would do the same.
- **Options:**
  - names on the output slots, kept whichever value a slot reads, as ONNX
    names its outputs as part of the graph's interface;
  - a rule every rewrite keeps, as ONNX Runtime's elimination passes do,
    of never replacing a value an output reads, which keeps both copies
    of a repeated output and blocks folding an output;
  - an identity node in front of each output, which every pass then has
    to step around.
- **Choice:** names on the slots. `GraphBuilder::finish` names each output
  as its value is named; rewrites move the value a slot reads and never
  its name; `Graph::output_name` gives it, and emission binds program
  outputs by it. The text format writes an output named apart from its
  value as `%y0 as %y1`.
- **Reason:** the name is the interface a caller binds outputs by, and it
  belongs to the graph, not to whichever value computes the output. With
  it on the slot no pass needs a rule about outputs, and two outputs that
  compute the same value share one buffer and a copy, as emission already
  does for an output repeated in the source.

## D80. Fusion inlines one compute definition into another

- **Context:** each node lowered to definitions of its own (D40), each a
  kernel, so every intermediate went to memory and back. M4 fuses
  producers and consumers: an injective consumer into its producer's
  epilogue, injective producers into their consumer's reads.
- **Options:**
  - lowering a group's nodes into one stage, substituting the expression
    of an operand computed in the group for its load: every op family's
    lowering would have to compose, and an operand read through a
    broadcast would need its expression re-indexed anyway;
  - inlining definitions in the loop IR, as TVM's `compute_inline`
    substitutes a producer's body for its consumer's reads: each node
    lowers as before, and fusion is one operation on definitions;
  - computing the producer into a tile inside the consumer's loops, as
    Halide's `compute_at` does: a kernel of several stages, which the loop
    IR does not have.
- **Choice:** inlining. `inline(consumer, input, producer)` rebuilds the
  consumer with each read of `input` replaced by the producer's output at
  that read's index, the producer's spatial variables taking the read's
  index; the inputs are the consumer's others, then the producer's.
  - A producer without a reduction inlines at every read, at any index,
    and is computed again at each.
  - A producer that reduces inlines only where the consumer reads it at
    the consumer's own element and reduces nothing itself: its reduction
    stays the definition's one (D40), and the consumer becomes its
    epilogue.
  - An output may read its one reduction more than once, each read the
    same expression: GELU after a product reads the product twice. Kernel
    lowering already takes every `Reduce` in an output for the one
    accumulated value.
  - A padded read of the producer, a producer of several outputs and a
    definition with loaded indices (a gather) are refused.
- **Reason:** the definitions stay the one statement of what each op
  computes; fusion needs no op family's help and its result is checked by
  the same checker and run by the same rules and interpreter as any
  definition. The refusals keep every inlined definition one the default
  schedules and kernel lowering already handle.

## D81. An FP8 product is held to its f32 sum's error bound

- **Context:** D72 sums an FP8 product's terms in f32 and expects the
  result within f32's tolerance for the inner extent; the lowering test
  held it within one step of the result's type. Both allowances are
  relative to the result, and FP8's range lets terms cancel: in
  `4.5 × -3.5 + 448 × 57344 + 448 × -57344` f32's spacing at 25690112 is
  2, so the first term rounds to -16 and the result lands 1.6% from the
  exact one (#218). No allowance relative to the result holds a sum whose
  terms cancel.
- **Options:**
  - a bound on the magnitudes of the summed terms, the standard one for a
    float sum;
  - drawing values whose sums don't cancel, which stops testing large FP8
    values where the accumulation's precision matters most.
- **Choice:** the bound.
  - `SumBound` in `ptxc-testkit` places each exact sum within Higham's
    `γₙ Σ|xᵢ|` of a wide estimate, `n` counting the f32 roundings on a
    term's way into it, and `compare_bounded` accepts an element that lies
    between that interval's ends rounded into the result's type.
  - An FP8 product's estimate is the reference's product given in f32, and
    `Σ|xᵢ|` is its product of the operands' magnitudes. `n` is the inner
    extent plus 3: one fewer additions than terms, two scalings, and one
    rounding each for the estimate and the magnitudes, which also covers
    the reference's own f64 roundings.
  - A product of integer operands sums exactly and keeps one step.
- **Reason:** the bound holds in any order of summation and however far
  the terms cancel. Where they don't cancel it is narrower than one step
  of an f16 or bf16 result, and a few steps of an f32 one.
- **Supersedes:** D72's tolerance for the lowering's f32 sum.

## D82. Groups grow from the last, absorbing producers only they read

- **Context:** the compiler ran every node as its own kernel. Lowering
  can now merge a group's stages (D80); a partitioner decides the groups.
  ResNet-50 and BERT are chains of products and convolutions with bias,
  activation and residual epilogues, normalisations fed by elementwise
  ops, and GELU, which reads its product twice through a chain.
- **Options:**
  - fusing forward: each elementwise node joins its producer's group. GELU
    blocks it: the product's value is read by both the division and the
    final multiply, so neither may take it first;
  - XLA's producer-consumer fusion, from the last: a group absorbs a
    producer once every reader of the producer's outputs is in it, so
    GELU's chain gathers back to the product;
  - a cost-model search over partitions, as the autotuner's (M5).
- **Choice:** greedy producer-consumer fusion. Groups, from the last node
  back, each absorb producer groups to a fixed point, when:
  - nothing outside the group reads what the producer computes, and no
    graph output is among it;
  - a producer with a product, convolution, window or reduction joins
    only a group that has none, whose readers of it are elementwise ops of
    its shape: its reduction becomes their epilogue;
  - a producer without one is inlined into its readers' loads, except
    into a product, which takes only transposes (any arithmetic in its
    operands would lose its tiling), and never into a convolution or pool,
    which read their input padded, a gather or the other data movement.
  Gathers, reshapes and the other data movement, and ops of several
  outputs, stay in groups of their own. `OneNodePerGroup` keeps M2's
  partition for tests and comparison.
- **Result:** ResNet-50 at batch 16 runs 58 kernels where it ran 123,
  BERT-base 334 where it ran 507, GPT-2 428 where it ran 578, all matching
  ONNX Runtime as before. The loop interpreter's reference runs, as the
  compiler does, the standard passes and this partition, so the GPU still
  matches it bit for bit: a product fused into a reduction's body rounds
  once in a multiply-add (D57) on both.
- **Reason:** absorbing only producers no one else reads never computes a
  value twice, never makes groups depend on each other in a cycle, and
  keeps every fused stage one the default schedules tile as before. The
  rules are the ones XLA starts from; which ops fuse with which becomes a
  cost the M5 search can weigh.

## D83. Rewrite rules match by op name and guard with data

- **Context:** ARCHITECTURE.md describes rewrite rules as data
  (`RewriteRule { name, lhs, rhs, guard }`), so an e-graph engine can apply
  the same rule sets later, and a greedy engine as MLIR's worklist driver.
  The first rule set removes ops that leave their input as it was.
- **Options:**
  - match ops by an enum of op kinds, or by the text format's mnemonic;
  - guards as closures, or as an enum of named conditions;
  - a worklist that re-adds what each rewrite touches, or one sweep.
- **Choice:**
  - A `Pattern` is a value bound to a capture, or the only output of a
    node whose op has a given mnemonic, reading operands that match in
    order. A capture used twice must bind one value.
  - A `Guard` is an enum of conditions on bound values: `SameType` and
    `IdentityTranspose` so far. A transpose that swaps a square tensor's
    axes keeps its type, so the type alone cannot say it is the identity.
  - A `Template` is a bound value so far; building nodes comes with the
    rules that need it (#200, #201).
  - `GreedyEngine` sweeps the nodes once in topological order, applying the
    first rule that rewrites each. A pattern matches a node by what it
    reads, and a rewrite changes only the readers of the value it
    replaces, which come later, so one sweep reaches a fixed point. MLIR
    re-adds ops to a worklist because its rewrites create ops anywhere; a
    `NOTE` in `greedy.rs` records it.
  - `Canonicalize` runs the `canonical` rules (a reshape to its input's
    shape, a transpose keeping every axis, a cast to its input's type)
    between constant folding and CSE.
- **Reason:** the mnemonic is the op's name every graph already prints, so
  a rule reads as the text it matches and needs no second list of op kinds.
  An enum of guards keeps rules comparable and printable, which closures
  are not. The sweep is the worklist's fixed point without the bookkeeping
  until a template can add nodes.

## D84. Templates build nodes, and a rewrite erases what it leaves unread

- **Context:** batch normalisation after a convolution folds into the
  convolution's weights and bias (#200), which needs a template that
  builds new nodes, not only forwards a value (D83). Folding then has to
  compute the new weights, and constant folding refuses to copy a weight
  another node still reads.
- **Options:** fold the weights in the rewrite, computing tensors in
  `graph-opt`; or build the arithmetic as nodes and leave it to constant
  folding, which evaluates them with the reference interpreter.
- **Choice:** build nodes.
  - A `Template` may be a new node: an exact op, the op of a captured
    node, a reshape of a per-channel vector to `[C, 1, ..., 1]` of a
    captured value's rank, or the composition of two captured transposes.
    A batch normalisation's epsilon becomes a scalar of the variance's type.
  - Guards gain `SameElementType`, `SoleReader`, `Filled` (a constant all
    zero or all one) and `All`; `All` of none always holds.
  - After a rewrite, the engine erases the matched nodes left unread, as
    MLIR's greedy driver removes trivially dead ops. A folded convolution's
    old weights then have one reader, so constant folding computes the new
    ones in place.
  - `Simplify` runs the `algebraic` rules first in the standard passes, so
    constant folding computes what they build: batch normalisation into a
    convolution it alone reads, with parameters of the weights' type; `x *
    1` and `x + 0` where the constant does not broadcast `x`; a transpose
    of a transpose and a reshape of a reshape merged. A `NOTE` records that
    dropping `x + 0` keeps a `-0` input where IEEE addition gives `+0`, as
    XLA's simplifier does.
- **Reason:** the arithmetic of a fold is then computed by the golden
  model, as all folding is (D12), and checked like any other subgraph; a
  rule stays data. ResNet-50 exported without the exporter's optimiser has
  53 batch normalisations, and all fold.

## D85. Constant folding weighs constant subgraphs as cones

- **Context:** folding weighed each node alone: a node could leave no more
  bytes than the constants only it reads, or 4 KiB. A batch normalisation
  folded into a convolution (D84) reads its per-channel parameters for both
  the new weights and the new bias, so no node computing from them reads
  them alone, and at 2,048 channels each f32 vector is 8 KiB. ResNet-50
  exported with its batch normalisations compiled to 75 kernels with them
  folded, against 59 without.
- **Options:**
  - raise the 4 KiB allowance, which would also materialise the broadcasts
    it exists to refuse;
  - have the rule copy the parameters for each path, which inflates the
    weights to game the size check;
  - weigh the nodes computed from constants together, by what folding them
    all leaves and frees.
- **Choice:** cones.
  - The nodes computed from constants alone are joined into cones by the
    values they pass and the constants of more than 4 KiB they share. A
    smaller shared constant joins nothing: its bytes are within the
    allowance either way, and joining by it would let one computation's
    freed bytes pay for an unrelated one's, such as a broadcast of a scalar
    some other fold also reads.
  - A cone folds whole if the results it leaves, the values something
    outside it reads, take no more bytes than the constants only it reads,
    or 4 KiB. A cone that does not fit is folded node by node under the old
    rule, so nothing that folded before stops folding.
- **Reason:** the rule exists so folding never inflates the weights, and a
  cone's intermediates vanish with it; measuring what the cone leaves
  against what it frees applies the rule to what actually disappears. The
  unfolded ResNet-50 now compiles to 58 kernels with 102,121,888 bytes of
  constants, exactly the exporter's own folded model. ResNet-50 and
  BERT-base are unchanged. GPT-2's causal mask now folds with its position
  lookup, one cone whose 3 MB position table outweighs the 64 KB mask: one
  kernel fewer, 65,536 bytes less arena and 60,672 more of constants.

## D86. QDQ folding composes, and a rule applies only if its op type-checks

- **Context:** QDQ models write quantized compute as float compute between
  `DequantizeLinear` and `QuantizeLinear` nodes, which TensorRT's explicit
  quantization folds into quantized kernels (#201). A matmul's chain has
  two endings: quantized again, or left in float (D72). Whether a chain
  folds depends on more than its shape: `QMatMul` takes no FP8 operands
  with a requantized result, nor maps varying along the summed axis, and
  `QConv` adds an `i32` bias to the integer sum only on that sum's grid.
- **Options:**
  - one rule per whole chain, `quantize(matmul(dequantize, dequantize))`
    beside `matmul(dequantize, dequantize)`, with guards restating every
    condition the quantized op's type rule checks;
  - compose: fold the product first, then requantize a float-result
    product a quantization alone reads; and let a rule whose built op its
    type rule refuses simply not apply.
- **Choice:** compose, with the type rule as the one judge of what a
  quantized op can express.
  - A `Template` resolves into a `Replacement` against the unchanged graph,
    each node it would build checked by its op's type rule, before the
    engine builds anything. A refusal means the rule does not apply, and
    the engine tries the next one; it never leaves half a replacement
    behind.
  - `FoldQdq` runs the `qdq` rules after `Simplify` and before
    `ConstFold`, which would otherwise dequantize constant weights into
    float ones.
  - `matmul(dequantize(a), dequantize(b))` is `QMatMul(a, b)` giving the
    product's float type. An unscaled `Gemm` (alpha 1, and beta 1 if it
    reads `C`) folds the same way: an operand it transposes is read
    through a `Transpose`, whose per-axis map moves to the other axis, and
    `C` is added after. The greedy partitioner takes the transposes into
    the product's reads and the addition into its epilogue (D82).
  - `quantize(QMatMul)` with a float result it alone reads is that product
    requantized. The sweep visits the quantization after the product it
    reads, so one pass folds the whole chain.
  - `quantize(conv(dequantize(x), dequantize(w)[, dequantize(b)]))` is a
    `QConv` if the convolution has no other reader, the grids are integer
    ones, and the bias has zero point 0 and, per output channel, the input
    scale times the weight scale in f32, exactly.
  - Guards gain `IntegerElements`, `UnscaledGemm` and `BiasOnGrid`.
- **Reason:** composing keeps each rule one step a reader can check, and
  every chain the type rules accept folds without a guard repeating them.
  Resolving before building makes "does not apply" leave the graph exactly
  as it was. `QConv`'s type rule takes FP8 grids that neither the
  interpreter nor the lowering computes yet, so its rules alone guard for
  integer grids; a `NOTE` records that TensorRT folds FP8 convolutions too.
  TensorRT also folds `C` into the product; `QMatMul` takes no bias, and
  the addition fused as an epilogue does the same work.

## D87. Host copies are queued on non-blocking streams

- **Context:** D37 ran host copies synchronously on the legacy default
  stream, and created ptxc's streams blocking so that those copies stayed
  ordered after the kernels queued before them. Stream capture came later
  (#194). A legacy-stream operation depends on every blocking stream in its
  context, so a host copy on one thread while another thread captures
  depends on the capturing stream: the driver refuses the copy
  (`CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`) and invalidates the capture
  (#232). Thread-local capture does not lift that dependency.
- **Options:**
  - keep the legacy stream, and serialize captures and host copies with a
    lock in the context;
  - non-blocking streams, leaving the synchronous copies on the legacy
    stream;
  - non-blocking streams, with every host copy queued on a stream of
    ptxc's.
- **Choice:** the last.
  - `Stream::copy_from_host` and `Stream::copy_to_host` queue
    `cuMemcpyHtoDAsync` and `cuMemcpyDtoHAsync` after the stream's earlier
    work, and wait for the stream before returning.
  - Streams are created `CU_STREAM_NON_BLOCKING`; ptxc never uses the
    legacy stream.
  - The runtime's `bind` and `Bound::outputs` take the stream their copies
    run on; `Executor::run` copies on its own stream.
- **Reason:**
  - A lock would make every copy wait on any capture in the process, and
    would still let another library's legacy-stream work break a capture.
  - Synchronous copies beside non-blocking streams would be unordered with
    them: a synchronous copy from pageable memory may return before its
    DMA lands, so a kernel queued next on a non-blocking stream could read
    stale bytes.
  - A copy queued on the stream that runs the work around it is ordered
    explicitly, as PyTorch queues its device copies on the current stream.
  - Waiting before returning keeps D37's soundness argument: the copy has
    run, or never can, before the host bytes' borrow ends.
- **Supersedes:** D37's consequence: copies are no longer synchronous on
  the legacy default stream, and streams are no longer blocking.

## D88. f16 models are the halved modules, checked against PyTorch on the GPU

- **Context:** M4's exit compares ResNet-50's f16 top-1 and BERT-base's f16
  outputs with PyTorch's (#206). The exports so far were f32, checked
  against ONNX Runtime on the CPU, whose CPU provider lacks f16 kernels for
  much of what these models use.
- **Options:**
  - export f32 models with casts to f16 inside, so every input set serves
    both;
  - export the halved modules, f16 from inputs to outputs, as
    `module.half()` makes them and as TensorRT and ORT take f16 models;
  - for the reference, PyTorch on the CPU, or on the GPU with its default
    numerics, or on the GPU with f32 accumulation.
- **Choice:**
  - `ptxc-baselines export --dtype f16` exports the halved module: its
    weights, float inputs and float outputs all f16, under the model's name
    suffixed `-f16`. Integer inputs, such as BERT's token ids, are
    unchanged, so BERT's f16 model takes the f32 model's input sets.
  - `images --dtype f16` makes an image set for it, preprocessed in f32 and
    then rounded to f16, as `.half()` rounds, named with the same suffix.
  - `reference --tool torch` runs the module the export came from on GPU 0
    and caches its outputs as `torch-<version>/` under the exported file's
    key, beside ONNX Runtime's. It turns off TF32 and PyTorch's reduced
    precision reductions in f16 and bf16 products, and asks cuDNN for
    deterministic algorithms; the manifest records them with the GPU,
    CUDA and cuDNN.
  - In Rust, a `Tool` chooses which cached reference to read, and
    `Tool::PyTorch` carries the `Export` whose command makes it.
  - The interpreter and the compiled program on the GPU are both checked
    against PyTorch within the f16 tolerance for the model's longest
    reduction.
- **Reason:** BENCHMARKING.md defines f16 as f16 storage with f32
  accumulation everywhere, and its fairness rule has PyTorch run the module
  the ONNX file came from. A halved module is what each framework is given
  in f16, so the same file feeds ptxc, ORT and TensorRT, with nothing in the
  graph that a framework would not normally run. PyTorch's default lets
  cuBLAS reduce an f16 product in f16, which would make the reference
  looser than the precision it stands for.

## D89. ImageNet from Hugging Face's shards, scored in parts against PyTorch

- **Context:** M4's exit compares ResNet-50's f16 top-1 on D25's 5,000
  validation images with PyTorch's, and BERT-base's outputs within
  tolerance (#207). image-net.org refused connections when the images were
  needed, so D25's download could not be made.
- **Options:**
  - for the images: wait for image-net.org; Hugging Face's gated
    `ILSVRC/imagenet-1k`, the same validation set under ImageNet's own terms,
    as parquet shards; Kaggle's copy;
  - for a set of 5,000 images: one input set, a 1.5 GB tensor in f16 and
    one run of 5,000; or parts of a batch each, each an input set of its
    own;
  - for the bound: compare the top-1s as floats, or count images.
- **Choice:**
  - The validation split is downloaded by hand from Hugging Face, after
    accepting ImageNet's terms, into `data/datasets/imagenet-1k/` with its
    `SHA256SUMS` and `REVISION`. `ptxc-baselines imagenet-val` checks every
    shard against its checksum and writes D25's 5,000 images, byte for byte,
    under their original names into `data/datasets/imagenet-val/`, with each
    image's class in `labels.json`. It checks that every listed image is
    there once, and that every class is its synset's position in sorted
    order, as torchvision numbers them.
  - `images --batch N` writes a set in parts of N images, `part-<k>/`, each
    an input set with its images' classes in `label_0.pb`. References are
    cached part by part. ResNet-50's set is in parts of 100, whose working
    memory in f16, 361 MB, fits an 8 GB GPU.
  - `ptxc check-model resnet50` compiles the model once for a part, runs
    every part on GPU 0, and counts the images ptxc, PyTorch and both get
    right. It passes when the counts the two get right differ by at most a
    thousandth of the images, which is 0.1 points in whole numbers, and
    reports how often the two pick the same class.
  - `ptxc check-model bert-base` runs 256 of the seeded random sequences as
    one batch and compares both outputs with PyTorch's within the per-dtype
    tolerance for its longest reduction.
- **Reason:**
  - The shards are ImageNet's validation set itself, under its own terms,
    and their checksums and the class-order check catch a corrupt download
    or a relabelled one before any accuracy is measured.
  - Parts keep every run, file and cached reference the size of one batch,
    and each part is an input set like any other, so the existing reference
    caching applies unchanged.
  - Comparing counts of images makes the bound exact: no rounding in the
    checker can move a result across it.
  - The comparison is paired: both models see the same images, so only the
    images where they disagree move the difference, and the rate at which
    they pick the same class needs no labels at all (D25).
- **Supersedes:** D25's manual download from image-net.org; its list of
  5,000 images, and where they are kept, stand.

## D90. A greedy planner also orders buffers by area

- **Context:** M4's exit asks for the peak arena within 10% of the lower
  bound. BERT-base's arena was at its bound at batch 1 but 15% above it at
  every batch from 8 up (#235). Its attention mask is small but live for
  most of the program, and each layer has a hidden-state buffer live for
  the whole layer. Greedy-by-size places both after the larger,
  short-lived buffers around them, which by then fill every gap they could
  take, so they go above them all. Linear scan did worse.
- **Options:**
  - replace the size order with another order: by area, size times the
    steps live; by lifetime first, as XLA's temporal sort does; or
    TensorFlow Lite's greedy-by-breadth;
  - keep the size order and add another order, keeping the smaller plan, as
    XLA tries several heap algorithms and keeps the best;
  - an exact solver over the packing.
- **Choice:** `Greedy { order }` places buffers by `Order::Size`, as
  before, or by `Order::Area`. Emission runs greedy by size, linear scan
  and greedy by area, in that order, and keeps the smallest arena, the
  earlier on a tie, so the area order takes over only where it is strictly
  smaller.
- **Reason:**
  - Measured on the target models at batches 1 to 256: area alone fixes
    BERT-base but leaves ResNet-50 and GPT-2 11% above their bounds at
    batch 8; the temporal and breadth orders leave BERT-base 15% above.
    Size and area together reach the bound on every model at every batch.
  - The orders share one placement, so the new planner is a sort key. A
    tie keeps the existing planner's plan, so no program that already
    reached its bound changes.
  - Packing buffers optimally is NP-hard, and the greedy pair already
    reaches the lower bound, which no plan can beat.

## D91. Whole models timed on one stream, with ONNX Runtime's GPU build

- **Context:** M4's exit publishes a latency table for ResNet-50 and
  BERT-base against PyTorch eager and the ONNX Runtime CUDA execution
  provider (#208). The baselines installed ONNX Runtime's CPU build, which
  computes the cached references, and the CPU and GPU builds cannot be
  installed together.
- **Options:**
  - for ONNX Runtime: a second environment holding the GPU build; or the
    GPU build alone, if its CPU provider computes what the CPU build does;
  - for timing ONNX Runtime: its `run`, which waits for the GPU before it
    returns; or queueing on PyTorch's stream without waiting, as the other
    frameworks are timed;
  - for inputs: input sets made for every case, or a pattern both
    harnesses make.
- **Choice:**
  - `onnxruntime-gpu` 1.32.0 replaces `onnxruntime` 1.32.0. Its CPU
    provider gives the cached references byte for byte (checked on the MLP
    and ResNet-50's), so they stay valid under `ort-1.32.0/`.
  - ONNX Runtime runs the exported file on the CUDA provider with CUDA
    graphs and its default graph optimisations, TF32 off (its default is
    on, and its f32 outputs were then 0.005 from PyTorch's on ResNet-50's
    logits), inputs and outputs bound on the device, on PyTorch's current stream (`user_compute_stream`) with
    synchronisation off, so CUDA events time it as they time PyTorch and
    ptxc.
  - PyTorch eager accumulates in f32 without TF32, as its references do,
    but with cuDNN benchmarking its algorithms and keeping the fastest: the
    deterministic algorithms its references are held to are not the ones it
    runs in production, and are slower.
  - ptxc's replays are timed on the graphed executor's stream; the copies
    of a run's inputs and outputs are timed apart, on a stream of their own.
  - Float inputs are a pattern of values in [-1, 1), integer inputs zeros:
    BERT's are padding under a zero mask, which runs the same kernels as
    real text.
  - A case is timed only once it is checked: ptxc's graphed outputs against
    its eager executor's, exactly, and ONNX Runtime's against PyTorch's
    within the type's tolerance.
- **Reason:** one environment keeps one set of versions, and the GPU build
  changes no reference. Every framework measured the same way, from inputs
  on the device to outputs on the device on one stream, is BENCHMARKING.md's
  rule, and each runs as it would in production. A model's time does not
  depend on its data, so a pattern avoids input sets of gigabytes made only
  to be timed.

## D92. A layout is the order a value's elements are stored in

- **Context:** ONNX gives ResNet-50 NCHW, where a convolution's tiles copy
  their input element by element; cuDNN's channels-last kernels copy runs
  of channels (#205). `TensorType` carried a layout from M0, always
  row-major.
- **Options:**
  - a layout as the shape itself: NHWC tensors of permuted shape, with
    every convolution taking a data-format attribute and transposes
    inserted at chain boundaries, as TVM's `ConvertLayout` does;
  - a layout as the order a value's elements are stored in, its shape and
    every op's coordinates unchanged, as XLA's layouts are.
- **Choice:** the second.
  - `Layout` (`RowMajor`, `ChannelsLast`) lives in `ptxc-core` with each
    layout's memory order. Channels-last stores axis 1 innermost, after
    the axes from 2 on; under three axes it is row-major.
  - An op's type rule fixes its outputs' element types and shapes; their
    layouts are free. The verifier and the text format compare types
    without layouts, and the text format writes `channels_last` after a
    non-row-major type.
  - The loop IR's inputs and outputs carry layouts, which every global
    load and store honours: indices are taken in the layout's memory order
    before they are linearized. Fills copy runs along the axis stored
    innermost. Inlining and `rfactor` carry layouts through; `rfactor` and
    so split-K leave a split tensor that is not row-major unsplit.
  - The convolution rule reads its operands' indices in memory order, so a
    channels-last input and channels-last (KRSC) weights sum their taps in
    the order kh, kw, c, and both tiles copy 16-byte runs of channels.
  - The layout pass, last in the standard pipeline, stores a convolution's
    output channels-last where it has at least 8 channels, the
    elementwise, normalisation and pooling values computed from such a
    value alike, and the weights of each convolution reading one where
    convolutions alone read them. Graph inputs and outputs keep their
    layouts.
  - Constants are written into a program in their layout. A program's
    bindings record their layouts (format 2), and the runtime arranges an
    input into its binding's layout and restores an output, so callers
    pass and get row-major tensors; the conv sweep binds channels-last to
    time a layer as cuDNN's channels-last rows do.
- **Reason:** every op already computes over logical coordinates, so only
  addressing changes, in one place, and every op reads and writes any
  layout: a boundary between layouts needs no transpose, as the op on
  either side converts as it loads or stores. Inserted transposes would
  have doubled the traffic at each boundary and needed a data-format
  variant of every op a chain holds. Random graphs with values laid out at
  random compute, in the loop interpreter, what they compute row-major,
  bit for bit where no convolution's sums are reordered.
- **Supersedes:** the row-major `Layout` of `TensorType` (D2), and
  ARCHITECTURE.md's layout pass inserting transposes at group boundaries.

## D93. A tile filled down its columns pads its rows

- **Context:**
  - On CUDA cores, a product's right operand stored depth innermost (NT)
    is staged depth by columns, `[k][n]`, as the threads read it. Its fill
    reads the operand along its rows and writes down the tile's columns
    (#189).
  - A warp's fill writes 4 columns of 8 rows. The tile's rows are 64 words
    long, so each column's 8 elements share a bank: every write conflicts
    8 ways.
- **Options:**
  - The tile's XOR swizzle (D66). `Swizzle::for_rows` permutes 256-byte
    rows the right way, but each swizzled read in the unrolled step needs
    its own exclusive-or and add: about 64 instructions a step, against
    128 FMAs. NT became 8% slower.
  - A transposing copy through registers, as CUTLASS's two-stage SIMT
    mainloop makes. Each 16-byte load along the depth is stored as 4
    elements of a column, and those writes are conflict-free. But it needs
    a fill that loads into registers and stores a step later, outside the
    asynchronous pipeline every staged tile shares (D63, D68).
  - Padded rows, as CUTLASS's SIMT mainloops pad the tile of an operand
    they transpose (`simt_transpose_padding`). Each row is followed by a
    warp's lanes over the tile's depth in words: 4 for the 8-deep tile.
- **Choice:** the third.
  - `Primitive::PadRows` follows each row of a staged tile with unused
    elements (`RowPadding`, never zero).
  - Lowering places the tile's elements over the padded extents, for its
    fills and its reads alike. A fill's runs divide the padded rows, so
    `cp.async` runs still land aligned. Validation counts the padding
    against shared memory.
  - The CUDA-core rule pads the tile of each right operand it stages depth
    by columns. The tensor-core rules still swizzle: their `ldmatrix` rows
    need 16-byte units in 8 bank groups, which padding would cost shared
    memory to give.
- **Reason:** each row starts 4 banks after the one before, so a warp's 32
  writes fall in 32 banks, and reads along a row keep their constant
  offsets, so they cost nothing. On an RTX 4060 Ti, padding made f32 NT
  products 1.32 times faster over 32 shapes, from 0.68 of NN's speed to
  0.90; NN and TN were unchanged.

## D94. A transpose folds into an 8-bit operand only where ldmatrix loads it

- **Context:**
  - Fusion inlines a `Transpose` into the reads of the product it feeds
    (D82). Tensor cores load an operand's fragments with `ldmatrix` where
    the operand stores its depth, the axis the product sums, innermost,
    and with `ldmatrix.trans` where it does not. On the GPUs ptxc targets
    `.trans` moves only 16-bit elements, so an 8-bit operand stored
    otherwise is loaded a byte at a time.
  - Folded into an int8 or FP8 product with A transposed (TN), the
    transpose left A's depth strided, and the product loaded both
    operands byte by byte: 256 single-byte shared loads a step, where NN
    makes 128 and NT none. M4's published run found int8 TN at 0.50 of
    M3's speed, where M3 had run the transpose as a kernel of its own
    (#248).
- **Options:**
  - fold every transpose, as D82 did;
  - fold a transpose into an 8-bit operand only where the fold does not
    stride a depth the transpose stores innermost, as XLA's
    `TransposeFolding` folds only the transposes the backend says a dot
    reads;
  - a fill that transposes 8-bit tiles in registers as it stages them, so
    every transpose folds. It loads into registers outside the
    asynchronous pipeline, as D93's second option would have.
- **Choice:** the second. The partitioner follows each product operand's
  depth back through the transposes in its group, by their permutations,
  and compares where the transpose and its input store it, by their
  layouts' memory order.
- **Result:** on an RTX 4060 Ti, int8 TN products ran 1.99 times faster
  over the sweep's 32 shapes (3.87 times where M is at least 1000), at
  115% of cuBLAS's throughput where they had fallen to 58%; E4M3 TN ran
  1.84 times faster. Both are back at M3's speed, and int8 NT kept its
  fold and its speed, 97% of cuBLAS.
- **Reason:** the transpose kernel reads and writes A once, where the
  folded product pays 128 more byte loads, and the shifts and ors that
  pack them, in every step of every warp. The third option
  would let TN fold too, at the cost of a fill outside the pipeline; the
  search can weigh it later.
- **Supersedes:** D82's rule that a product takes every transpose into its
  reads.

## D95. A reduction's guard is checked once, outside the loops it does not read

- **Context:** D76 left a reduction's guard on its update, and lowering put
  every guard innermost. In the SIMT tile that is around each of a step's
  128 multiply-adds, inside the thread's unrolled rows and columns. An f32
  product whose depth is not a multiple of the tile's 8 ran about 4 times
  slower than the next whole depth (#244).
- **Options:**
  - hoist each guard to just inside the innermost loop it reads, one check
    per row of the step;
  - also unswitch it: check once per step, at the last iteration of the
    loops inside, and run a step the guard holds throughout with no
    guard, as TVM's `LoopPartition` gives a loop's full iterations a body
    with no condition;
  - peel the partial step out of the pipelined loop, or take the remainder
    first as CUTLASS's mainloop does, so the loop checks no depth at all.
- **Choice:** the first two.
  - A guard sits just inside the innermost loop it reads, and inside every
    loop that fills a tile, whose barriers the whole block reaches.
  - A guard on loops inside the outermost one it reads is checked once
    more there, at their last iterations, where that is their largest
    value: each enters its index alone, with a positive coefficient. Where
    it holds, the loops run without it; elsewhere, hoisted.
  - Loop IR's `If` takes an `otherwise` branch for the second body, as
    TVM's `IfThenElse` does.
- **Result:** on an RTX 4060 Ti at 2295 MHz, f32 1000 by 1000 by 1004 NN
  fell from 1063 µs to 322, and 3000 by 3000 by 3004 from 25.1 ms to
  6.99, against 271 µs and 6.61 ms at depths of 1000 and 3000. Hoisting
  alone reached 359 µs and 8.53 ms. Products whose depth the tile divides
  are unchanged.
- **Reason:** the guarded rows share their operand loads again, and a
  whole step runs the same instructions as a product with no partial
  step. What remains is the pipelined loop's: every fill bounds-checks
  the depth, and the branches cost ptxas's tighter loop, 227 instructions
  a step against 188. The third option removes both, at the cost of
  restructuring pipeline lowering, and is left for #251.
- **Supersedes:** D76's placement of the update's guards around the update
  itself.

## D96. A loop whose guard fails only in its last iteration runs that one apart

- **Context:** D95 checks a split depth's guard once a step and runs a
  whole step unguarded, but a product whose depth leaves a partial last
  step still trailed the next whole depth by up to 19%. In the pipelined
  SIMT loop every refill bounds-checked the depth, since one refill fills
  the partial step, and the step's branch cost ptxas's tighter loop: 227
  instructions an iteration against 188 (#251).
- **Options:**
  - peel the last iteration out of the loop, as TVM's `LoopPartition`
    splits off the iterations a condition fails in;
  - take the remainder first, as CUTLASS's mainloop does: the first tile
    holds the partial step and every later tile is whole. Its overhang
    falls below the depth's start, which needs guards on lower bounds
    that loop IR's guards do not have.
- **Choice:** the first.
  - Where the guard D95 checks once fails only in the last iteration of
    the outermost loop it reads, lowering runs that loop to its last
    iteration with the unguarded body and the last iteration after it,
    under the guards.
  - Loop IR gains `Let`, as TVM's `LetStmt`: the peeled iteration binds
    the loop's variable to its last value. Unrolling substitutes it.
  - A pipelined loop's refills stop before the last iteration's tiles, so
    none checks the depth; the peeled iteration fills them into the slot
    it reads, which no iteration still reads, and waits for every copy.
    A loop whose prologue fills its last iteration keeps D95's check.
- **Result:** on an RTX 4060 Ti at 2295 MHz, f32 NN 1000 by 1000 by 1004
  ran in 294 µs, where D95 took 322 and whole depths 1008 and 996 take 294
  and 291; 3000 by 3000 by 3004 in 6.55 ms against 6.61 at 3000, and NT
  1000 by 1000 by 1004 in 331 µs against 328 at 1000. Depth 1000 itself
  runs in 271 µs, which its neighbours do not match with or without a
  partial step.
- **Reason:** the loop's iterations become those of a product with no
  partial step, and only the last one checks the depth. It waits for its
  own copies rather than overlapping them, once per product.
- **Supersedes:** D95's per-step check, where the guard fails only in the
  loop's last iteration.

## D97. A thread's operands are copied into registers by `cache_local`

- **Context:** the CUDA-core product kernel reads each multiply-add's
  operands from shared memory one 4-byte element at a time: 64
  `ld.shared.f32` a step, and B's reads conflict 2 ways in every layout
  (#246). CUTLASS's SIMT warp iterators load a thread's fragment of both
  operands once per element of the depth, with 16-byte loads.
- **Options:**
  - merge adjacent scalar loads into vector loads in code generation, as
    LLVM's load-store vectorizer does: general, but code generation would
    have to find runs across the unrolled step and prove them adjacent,
    aligned and unwritten in between;
  - a scheduling primitive staging a thread's part of a shared tile in a
    local array, as TVM's `cache_read` to `"local"` with `compute_at`
    does, filled by a vectorized loop that code generation selects as one
    vector load, as it already selects a fill's copies.
- **Choice:** the second.
  - `Primitive::CacheLocal { tensor, at }` holds the elements of a staged
    input's tile that each iteration of `at`, a loop each thread runs in
    turn inside the tile's loop, reads: a box over the tile's coordinates
    spanning the loops inside `at` that no axis binds.
  - Lowering copies the box from the tile at the start of each iteration:
    an unrolled loop per coordinate, the innermost split into runs of 16
    or 8 bytes, each a vectorized loop, where the run divides the box's
    row and the tile's and starts aligned; else one element at a time.
    The input's loads read the array.
  - Code generation selects a vectorized copy from a global or shared run
    into a local array as one vector load into the array's registers, and
    counts the array's run as constant-indexed, so D62 keeps it in
    registers.
  - The CUDA-core rule holds both operands every 4 elements of the depth:
    a thread's 4 rows or columns over 4 of the depth, 16 floats, read with
    16-byte loads along whichever the tile holds adjacent. Every read then
    takes the fewest wavefronts a 16-byte load can, in NN, NT and TN.
    Holding them at each element instead reads `a`, stored depth innermost
    in NN and NT, a row apart; staging it depth by rows, as #189 stages a
    transposed `b`, turns its fill's 16-byte copies into 4-byte ones, and
    that made NN 5 to 7% slower and NT up to 15%.
- **Result:** on an RTX 4060 Ti at 2295 MHz, over f32 squares of 1000 to
  4096 and BERT's 1024 by 3072 by 768, NN ran 0 to 2% slower, NT 0 to 1%
  slower, and TN from 2% slower to 4% faster. With 16 multiply-adds a
  thread per pair of operand loads, the 64 by 64 tile is not bound by its
  shared-memory reads; a thread tile of 8 by 8, as CUTLASS's SIMT kernels
  use, does twice the work per load, and needs fragments loaded so.
- **Reason:** the decision what to hold and where is the schedule's, as
  TVM's and CUTLASS's are, and the search can tune it; code generation
  needs only the vector copy it already makes, into registers.

## D98. The CUDA-core tile is staged 32 deep

- **Context:** the SIMT rule staged 8 elements of the depth a step, a
  hand-picked depth (#245). Deeper steps serve more multiply-adds per
  barrier and wait, but two things held them back: a transposed right
  operand's tile, filled down its columns, needed its rows padded by a
  warp's lanes over the depth (D93), 2 words at 16 deep, which leaves its
  rows 8-byte aligned and its fragments' 16-byte loads (D97) impossible;
  and a partial last step, which #244 and D96 have since made free.
- **Options:**
  - pad by a warp's lanes over the depth, as D93 did, giving up 16-byte
    fragment loads of a transposed operand past 8 deep;
  - pad by one 16-byte unit and have the fill write each column as many
    rows at a time as start in different banks: rows 4 banks apart, 8 at
    a time, so a warp's 32 writes to 4 columns fall in 32 banks, at any
    depth that 8 divides.
- **Choice:** the second.
  - A fill that writes down a tile's columns walks its column a chunk of
    rows at a time, `128 / (row bytes mod 128)` rows where that divides a
    wavefront and the column, the chunks outermost.
  - The SIMT rule pads such a tile's rows by 16 bytes, keeping them
    aligned for its fragments.
  - A pipeline's stages are sized by its tiles as their buffers store
    them, padding included, rather than by the unpadded slices: a padded
    32-deep tile and its partner take more than a third of shared memory.
  - The SIMT tile is staged 32 deep, over three stages, or two where a
    padded tile leaves no room for a third.
- **Result:** on an RTX 4060 Ti at 2295 MHz, against 8 deep, over f32
  squares of 1000 to 4096, BERT's 1024 by 3072 by 768 and 4096 by 768 by
  3072, and 128 by 768 by 768: NN 10 to 17% faster, TN 10 to 18%, NT 5 to
  9%, and NT 3000 by 3000 by 3000 1.77 times faster. 16 deep ran 3 to 8%
  slower than 32 on NN and TN and 4 to 9% on NT; deeper than 32 leaves room
  for one stage.
- **Reason:** a step of 32 serves 512 multiply-adds a thread per barrier
  and wait rather than 128. The depth is a knob the search will tune
  (#64); this is the default until it does.
- **Supersedes:** D93's padding by a warp's lanes over the depth.

## D99. A CUDA-core product of few rows takes a tile as tall as they are

- **Context:** the SIMT rule's one tile is 64 rows tall, so a product of
  1 to 16 rows, as decoding's projections are, kept 16 rows of threads
  summing rows past the output, and its 64-column blocks numbered too few
  to keep the GPU busy, with too little work each for split-K (D75) to
  divide. Its time did not fall with its rows: 45 µs for 4 by 3072 by 768,
  where cuBLAS takes 11 (#180).
- **Options:**
  - a GEMV kernel, a warp's lanes along the depth and a shuffle to sum
    them, as cuBLAS's `gemv` and TVM's schedules for one row do: loop IR
    combines a reduction across threads only through shared memory and
    stages no tile in such a kernel (`CacheCrossThread`);
  - the SIMT rule's own structure with a tile chosen by the output's
    rows, as the tensor-core rule chooses its tile (D74).
- **Choice:** the second. An output of at most 16 rows takes a tile as
  tall as covers them, each thread summing up to 4 of them, and 128
  columns wide, 32 threads of 4 each: 1 by 128 for one row, 4 by 128 for
  up to 4, and up to 16 by 128 with 4 rows of threads. Its blocks number
  few enough that split-K divides the sum among more.
- **Result:** on an RTX 4060 Ti at 2295 MHz, f32 NN products of 1, 4 and
  16 rows with BERT's and GPT-2's projections ran 1.8 to 3.5 times faster,
  ahead of cuBLAS at 16 rows, and at 1 and 4 within 3 µs of it or ahead.
  NT gained 1.6 to 2.8 times at 16 rows but only 1.0 to 2.0 at 1 and 4,
  still 2 to 3 times cuBLAS: its transposed right operand, nearly all the
  bytes such a product moves, is filled 4 bytes a copy.
- **Reason:** the rule keeps one structure, which the search can tune
  across row counts, and the kernel class it lacks, a warp summing one
  output, is a separate change.

## D100. Tuning records are keyed by a definition's text and replayed as text

- **Context:** the tuner needs a place to put the best schedule it finds
  for each workload, and the compiler a way to use it (#258). The same
  stage occurs many times in one model and across models, under compute
  names that carry the node it was lowered from.
- **Options:**
  - key by the definition's structure, as Ansor keys a workload by its
    compute function's name and arguments; ptxc has no named compute
    functions, only definitions;
  - key by a hash of the definition's printed text without its name.
- **Choice:** the second.
  - `WorkloadKey` is FNV-1a over that text: stable across builds, unlike
    the standard library's hasher. A collision only shares a record, and
    a schedule never changes what a definition computes.
  - A record stores its trace as `print_trace` text (#257), parsed against
    the definition when used, in a JSON-lines file, the fastest record per
    workload and target kept, as Ansor's records log is.
  - `Compilation::lower` now splits products along their sums (D75), so
    its stages are the workloads; `schedule_with` gives each stage with a
    record its schedule, and one whose trace no longer replays or
    validates its default schedule, reporting the record.
- **Reason:** the text already names everything a trace refers to: inputs,
  axes and extents. A record that goes stale as the rules or the
  definitions change costs speed, not a failed compile.

## D101. A rule's choices are knobs with finite domains, its heuristics a default point

- **Context:** Ansor's sketches are rules with their choices left open.
  ptxc's rules hard-coded theirs: the SIMT tile (D98, D99), the
  tensor-core tiles (D74), and the blocks' threads (#259).
- **Options:**
  - traces with symbolic loop extents, as Ansor's sketches are, filled in
    by an annotation pass;
  - rules parametrised by typed tiles, each exposing its parameters as
    named knobs with finite domains, a point a value per knob.
- **Choice:** the second.
  - `ScheduleRule`, private to `ptxc-schedule`: `applies`, `space`,
    `default_point`, `apply`. Five rules: elementwise, a thread per
    output, a block per row, CUDA cores and tensor cores; a workload's
    sketches are those that apply.
  - Each rule's heuristic is its default point, and `default_schedule`
    the default rule at it, so every default schedule is a point of its
    sketch's space.
  - `RuleError` is a point outside a space, a rule that does not apply,
    or the `ScheduleError` its schedule meets, and is what
    `default_schedule` now returns.
  - Domains are powers of two around the defaults: threads and outputs a
    thread, warps and tiles a warp, depths that are multiples of a
    thread's fragment, and the stages a pipeline wants, which take as many
    as fit (D98).
- **Reason:** a point is a short vector the search can sample, mutate and
  cross, and a record replays a trace, not a point, so the knobs can
  change without invalidating records. The typed tiles were already the
  rules' parameters; only their values move.

## D102. A candidate is checked against its workload's default schedule on the device

- **Context:** the tuner must not record a fast wrong kernel (#260).
  ARCHITECTURE.md planned to check each candidate against the loop
  interpreter on small inputs, but a candidate is a kernel for one
  workload's fixed shapes, and the interpreter takes minutes on a 4096-cube
  product.
- **Options:**
  - the interpreter on the workload's shapes, too slow to check every
    candidate;
  - the workload's default schedule on the device, on the same inputs,
    whose own correctness the GPU tests establish against the
    interpreter.
- **Choice:** the second. Each workload's inputs are fixed values of each
  input's type, its default schedule's outputs computed once on the device
  and kept. A candidate's outputs must match them within the outputs'
  type's tolerance, widened by the square root of the values each output
  sums, as testkit's reductions are, since two schedules may sum in
  different orders. A 64-bit integer input, which a gather reads as
  indices, is all zeros, an index into any axis.
- **Reason:** the check runs at the speed of the candidates themselves, so
  every candidate is checked before it is timed.


## D103. The learned cost model is gradient-boosted trees on relative throughput

- **Context:** ARCHITECTURE.md left the learned model's kind to M5 (#263):
  gradient-boosted trees, as Ansor's XGBoost model, or a small MLP, as
  TLP's.
- **Options:**
  - gradient-boosted regression trees over `KernelFeatures`, written in
    the crate, about 200 lines;
  - an MLP over the same features, which needs scaled inputs, an
    optimiser and its tuning, and more records than a few tuning rounds
    give;
  - an MLP over the schedule's primitives as a sequence, as TLP's, which
    needs a tokenised trace and far more data;
  - an XGBoost binding, a C++ dependency in a crate with none.
- **Choice:** the first. Eleven features of a whole kernel, each on a log
  scale, and a few hundred to a few thousand records: trees need no
  scaling, train in milliseconds, and are deterministic. Each record's
  target is its throughput relative to the fastest record of its workload,
  as Ansor normalises its labels, so workloads of any size train alike; the
  loss is squared error. Each update retrains on every record, as Ansor's
  does. Records carry their `WorkloadKey`, moved to `ptxc-loop` for it.
  The model is judged by τ over pairs of one workload's records, on
  workloads held out of training whole (`WorkloadSplit`).
- **Reason:** the trees are the model Ansor reports working, at the scale
  of data ptxc's tuner produces; an MLP is the M6 option if the trees'
  held-out τ falls short.
- **Divergence:** Ansor sums per-statement features into its trees'
  objective ("pack-sum"); ptxc's features already sum over the kernel, so
  each record is one row.

## D104. The tuner spends rounds by Ansor's gradient forecast and records every measurement

- **Context:** `ptxc tune` divides a trial budget between a model's tasks
  and must leave records the compiler reads (#264).
- **Options:** for dividing the budget, round-robin, or Ansor's
  gradient-based scheduler, which forecasts each task's saving; for what
  is recorded, each round's best, or every measurement, as Ansor's log.
- **Choice:**
  - Each task is tuned once in order, then each round goes to the task
    whose next round is expected to save the model the most: its
    occurrences times a blend, 0.2 to 0.8 as Ansor's α, of how fast its
    best fell over its last 3 rounds and how fast it would fall were it to
    reach zero in as many rounds again. Ansor also bounds the forecast by
    similar tasks' throughput and picks a random task 5% of the time;
    ptxc does neither, as it has no measure of similarity and every
    forecast stays above zero. A task whose spaces are measured out
    retires.
  - A task's sketches, its default rule's first, take its rounds in turn.
    A task's first round measures its default point and random ones, so
    its best starts at the default schedule's latency; until the model has
    trained, points are random, then the evolutionary search's.
  - Every correct measurement is a `TuningRecord`, appended to the
    database as Ansor appends to its log; the compiler keeps the fastest
    per workload (D100), and the rest train the cost model and measure
    its τ.
- **Reason:** the forecast spends trials where the model's latency is,
  as the M5 exit asks of tuned models; every record kept costs a line and
  gives the learned model its data.

## D105. A compute definition's tensor and axis names are unique

- **Context:** a trace names the tensors and loops it schedules (D100),
  but `inline` copied the producer's and the consumer's input names into
  the definition it built, so a fused stage could hold two inputs named
  `in0`. A trace's `cache_read in0` then staged the wrong input on replay,
  and half of BERT-base's tuning records did not replay (#264). The
  definition's text, which `WorkloadKey` hashes, was ambiguous the same
  way.
- **Options:** refer to tensors by position in traces; or keep names and
  make them unique.
- **Choice:** names are unique: `ComputeBuilder::finish` refuses two
  tensors or two axes of one name, and `inline` keeps each name unless it
  is taken, giving the first free `in<n>` or `k<n>` otherwise, as lowering
  names inputs and reduction axes.
- **Reason:** traces stay readable and keep working for definitions
  written by hand, and the printed definition, and so its key, says which
  input each read is of.

## D106. A reduction shared by one warp's lanes combines by shuffles

- **Context:** NT products of a few rows run 2 to 3 times cuBLAS's time
  (#256). A block per output, its lanes along the depth, already matches
  cuBLAS for one row, but every output then pays the shared tree's five
  barrier-separated steps.
- **Options:** keep the shared tree for every cross-thread reduction; or a
  warp-collective `ShuffleDown` statement in loop IR, lowered to
  `shfl.sync.down.b32`, for a reduction whose lanes are one warp.
- **Choice:** the second, where the reduction loop is bound to
  `threadIdx.x` and it and the block's x extent are 32, so each warp is one
  reduction's lanes: each lane takes the partial `offset` lanes above for
  16, 8, 4, 2 and 1, and folds it in as the tree's step would, so sums and
  arg-reductions combine in the tree's order. A shuffle is a statement,
  not a value, as every lane of the warp must run it at once: the
  verifier and the interpreter refuse one some lanes skip, as they refuse
  a divergent fragment statement. Code generation moves 32 bits at a
  time: an f32 as its bits, a 64-bit integer as two halves, a predicate
  as 0 or 1.
  Spatial loops may then sit inside the reduction's serial loops: each
  lane keeps a partial per point of them, as a serial reduction does, and
  the lanes combine each point's in turn; the shared tree, which would need
  a partial per point per thread in shared memory, still refuses them.
- **Reason:** no shared memory, no barrier, and five instructions where
  the tree takes five rounds through memory; other lane counts keep the
  tree. Partials per point let a lane read one element of an operand for
  several outputs, as a product of few rows needs.

## D107. A transposed product of few rows takes a warp per column

- **Context:** f32 NT products of 1 to 4 rows ran 2 to 3 times cuBLAS's
  time on the CUDA-core tile for few rows (#256): staging B `[k][n]` writes
  the tile's columns 4 bytes a copy, and nothing reuses B.
- **Options:** keep the tile; one block per output, its lanes along the
  depth combining in shared memory, which matched cuBLAS for one row but
  read B again for every row; or a warp per column, its lanes along the
  depth, each holding every row's partial (D106), as cuBLAS's `gemv` does.
- **Choice:** the warp per column, a rule of its own, `warp_gemv`: blocks
  of `warps` columns over `blockIdx.x` with any batch, a column's warp on
  `threadIdx.y`, its lanes over the depth on `threadIdx.x`, the rows
  unrolled inside. It applies where the right operand is stored depth
  innermost, the rows are at most 16 and the depth at least a warp; it is
  the default up to 4 rows, where it matched or beat cuBLAS's best of 8
  algorithms on every f32 NT problem of the sweep, 0.84 to 1.00 times its
  time, against the tile's 2.3 to 3.6. At 16 rows the tile, staging both
  operands, was 1.2 to 2.6 times faster, so it stays the default there and
  the tuner weighs the two.
- **Reason:** B is read once, by consecutive lanes; a lane reads each of
  its elements once for every row's partial; and the shuffles leave no
  shared memory or barrier.
- **Divergence:** cuBLAS's `gemv` reads B with 16-byte loads. Here each
  lane reads one element a step: four elements a lane, unvectorized,
  measured slower, as each load then strides the warp's accesses. Elements
  that share bytes are the exception (D180).

## D108. The tuning baseline is TVM's MetaSchedule, run as TVM runs it

- **Context:** the M5 exit compares tuning with Ansor's on the same models
  (#265). TVM 0.27, the release whose wheels have CUDA, has removed
  Ansor's auto-scheduler; MetaSchedule replaced it.
- **Options:** an older TVM with Ansor, built from source against this
  CUDA; or MetaSchedule in TVM 0.27 from PyPI, pinned in `baselines/`.
- **Choice:** MetaSchedule, through TVM's own end-to-end path:
  `static_shape_tuning_pipeline` with the trial budget `ptxc tune` takes,
  then `tvm.compile`, run by Relax's VM on inputs already on the device
  and timed as `bench-models` times PyTorch. The ONNX file is ptxc's;
  TVM's importer needs static shapes, so its symbolic sizes are fixed to
  the case's and ONNX's shape inference and onnxscript's optimizer fold
  the shapes the export computes. Each case records the trials measured,
  which MetaSchedule rounds up to whole rounds, and the tuning's wall time.
- **Reason:** Ansor's successor in the project that made Ansor, installed
  as the other baselines are; the trial budget is shared, so the
  comparison is of searches and code, not of effort.
- **Divergences:** `apache-tvm-ffi` is pinned to 0.1.14.post1, the release
  TVM 0.27.0.post1 was built with: its open bound admits 0.1.16, which
  crashes in `ToJSONGraph`. TVM's NVRTC compile finds CUDA headers beside
  `nvcc`, and CCCL under a toolkit's per-target directory; Nix keeps
  neither there, so a CUDA root of links to the pip packages' headers,
  CCCL pinned to the runtime's CUDA 13.0, stands in through `CUDA_PATH`.
  Tensor-core kernels also include CUDA's `crt` headers, which no pip
  package of 13.0 ships, so the dev shell names nixpkgs' `cuda_crt` of
  the locked NVRTC's release (13.0.88) and the root links it beside CCCL
  (#283).
  The pipeline's tuning pass seeds MetaSchedule at random and takes no
  seed, and on f16 ResNet-50 at batch 1 some seeds make its tensor-core
  rule fail while generating a design space, which stops the run; the
  pipeline's passes run with `tune_relax` seeded with 0 instead, as
  `ptxc tune` seeds its search (#285).

## D109. The benchmark harness tunes the models it times

- **Context:** the M5 exit compares tuned models with their defaults and
  with TVM's, and publishes how long tuning took (#66, #265); a published
  number must come from a committed results file.
- **Options:** run `ptxc tune` by hand per case and copy its times; or a
  `ptxc-bench tune` suite over `bench/models.json`'s cases.
- **Choice:** the suite. `ptxc-bench tune --trials <n> --tuning-db <file>`
  tunes each case on the GPU as `ptxc tune` does, appending every record
  to one database, and writes `tune-ptxc.json`: each case's trials and
  wall time. `ptxc-bench models --tuning-db` then times the tuned models,
  and `render` puts the tuning table beside TVM's results. `ptxc-bench`
  depends on `ptxc-autotune` for it.
- **Reason:** the same cases, the same harness, and one file per run that
  `render` can refuse if dirty, as it refuses the others.

## D110. Attention is matched as a declarative rewrite of the exported chain

- **Context:** BERT's and GPT-2's exports write attention as plain ops:
  `MatMul(Q, Kᵀ)`, a `Mul` by a constant, an optional `Add` of a mask, a
  `Softmax` over the keys and a `MatMul` with V (#288). Fusing it needs it
  whole, as one `Attention` node.
- **Options:**
  - a hand-written matcher walking up from each `Softmax`, as ONNX
    Runtime's attention fusion does;
  - rewrite rules as data, a pattern of the chain and a template building
    the node, as the algebraic and QDQ rules are (D83, D84).
- **Choice:** the rules. `masked-attention` and `attention` match the
  chain with and without the mask and build `Attention` in the heads
  layout: K is `Kᵀ` transposed back, which simplification merges into the
  transpose that split K's heads, and the scale is the `Mul`'s constant,
  which must hold one float element. The softmax must run over the last
  axis and each intermediate be read by the chain alone, so nothing is
  computed twice; the fused op's type rule checks the shapes. The engine
  now skips a replacement whose type differs from the value it replaces,
  rather than failing the pass.
  `FuseAttention` stays out of the standard pipeline until `Attention`
  lowers as one stage (#289): on BERT-base its four unfused stages (D48)
  take 358 kernels where the unfused chain, its scaling and mask fused
  into the products' epilogues, takes 334. Fused, BERT-base still matches
  PyTorch on its 256 sequences in f32 and f16.
- **Reason:** the chain is a fixed tree of single-output ops, which the
  pattern language matches as it is, and a rule refused at any check
  leaves the graph as it was.

## D111. Attention's output is one reduction, a softmax sum

- **Context:** fusing attention (#289) means computing
  `Y = softmax(Q Kᵀ) V` without storing the scores, as FlashAttention-2
  does: one pass over the keys keeping each row's running maximum `m`, its
  running sum `l` of `exp(score - m)` and its running output, each scaled
  by `exp(m_old - m_new)` when the maximum grows. D40 allows one plain
  reduction per definition, and this is neither a plain reduction nor one
  alone: each score is itself a sum over the head size.
- **Options:**
  - keep the stages of D48 and place them in one kernel with
    `compute_at`, which the loop IR does not have, and which still
    computes the softmax in two passes;
  - a general reduction over a tuple of accumulators with a user-defined
    combine, as TVM's `comm_reducer` is, which every schedule rule and
    lowering would then have to understand;
  - one new reduction, the softmax-weighted sum.
- **Choice:** the softmax sum. `TensorExpr::SoftmaxSum { axis, logit,
  value }` is `sum over k of exp(logit_k - m) * value_k / sum over k of
  exp(logit_k - m)`, `m` the largest logit, in f32. It is the
  definition's one reduction (D40 otherwise holds). Its logit may hold
  one `Reduce` over other axes, the product of query and key, whose body
  reads the softmax's axis; its value holds none. It prints as
  `softmax_sum[%key](logit, value)`. `rfactor` does not split it, and
  validation refuses it until lowering builds it.
- **Reason:** the node says what attention computes, not how, so the
  online recurrence is lowering's choice and the tiling is a schedule
  rule's (#290), as for every other reduction. One fixed form keeps the
  rest of the loop IR's reductions as they are: a generic tuple reducer
  would buy nothing until a second op needs one.

## D112. A softmax sum lowers as the online softmax, a thread per row

- **Context:** D111 left lowering a softmax sum to a later step; until
  then validation refused it. The pass must give the two-pass softmax's
  answer, NaN where every key is hidden, and work on the nests a schedule
  makes, with nothing staged until the tiled rule (#290).
- **Options:**
  - the four stages' two passes inside one kernel, recomputing each logit;
  - FlashAttention-2's one pass with running statistics per query row.
- **Choice:** the one pass. Lowering splits the loops inside the first
  key loop by role: the keys; the product's loops and the spatial loops
  the logit reads (the rows); every spatial loop (the elements). Inside
  the keys, three nests run in turn: the product per row, the row update
  (maximum, sum, the rescale `exp(old - new maximum)` and the key's
  weight), and the element update `weighted * rescale + weight * value`.
  Each nest checks only the guards over the keys, its own loops and the
  loops outside the keys. While a row's maximum is negative infinity the
  exponentials subtract 0, as FlashAttention-2's kernels do, so a hidden
  key before the first visible one weighs `exp(-inf) = 0` instead of
  making the row NaN; a row hiding every key ends with a sum of 0 and is
  NaN, as the two-pass softmax is. Over no keys the output is 0, as a sum
  of nothing is. Validation accepts a nest whose key loops are serial and
  come first from the first reduction loop on, over the keys alone, with
  no staged input, tensorized tile, vectorized loop or gather; it names
  the first rule broken. The default rule, `thread_per_row`, fuses the
  spatial loops the logit reads into rows spread over blocks of 256
  threads, then runs the keys, the product, and the row's elements.
- **Reason:** one pass reads each key and value once per row and never
  stores a score, and a row's statistics stay in registers. It matches
  the loop interpreter bit for bit on the GPU, and the f64 softmax within
  f32's rounding on every nest validation accepts. It does not use tensor
  cores: the tiled rule (#290) shares K and V tiles between a block's rows
  and computes the products with `mma`.

## D113. Attention's output lowers as one softmax-sum stage

- **Context:** D48 lowered `Attention` as four stages over f32
  intermediates: the scores, each row's maximum, its sum, then `Y`. With
  the softmax sum (D111) lowered in one pass (D112), `Y` needs none of
  them.
- **Options:** keep the stages for the outputs that read them and build
  `Y` from them; or build `Y` as one softmax sum and the stages only for
  an output that needs them.
- **Choice:** `Y` is one stage: the softmax sum over every key, past ones
  first, of the value by the logit `softcap(scale * Q K^T) + bias`, the
  bias negative infinity where the mask, causality or a non-pad length
  hides the key, or the additive mask's value (D48's scores, unchanged).
  Present keys and values stay stages of their own. The QK output's matmul,
  softcapped and masked forms recompute the scores in their own stage; only
  its softmax form builds the scores, maximum and sum stages it reads.
  `FuseAttention` stays out of the standard pipeline: on BERT-base in f16
  at batch 8 the fused model takes 11.7 ms against 8.8 ms unfused (median
  of the models suite, unlocked clocks, back to back), as a thread per row
  runs the products on CUDA cores where the unfused chain runs them on
  tensor cores. The tiled rule (#290) turns it on.
- **Reason:** the scores never reach memory, so the stage's traffic is
  linear in the sequence; every attention case of the op family agrees
  with the reference interpreter in every option, and BERT-base fused
  matches PyTorch on its 256 sequences in f32 and f16.

## D114. Fragments compute in registers: row reductions, updates and packs

- **Context:** FlashAttention-2 keeps each warp's scores in the `mma`
  accumulator's registers (#290): it takes each row's maximum and sum
  there, exponentiates the scores and rescales the output accumulator
  element by element, and passes the probabilities to the second `mma`
  as its multiplicand without a trip through shared memory. The loop IR's
  fragments could only be filled, loaded, multiplied and read element by
  element for an epilogue (D58).
- **Options:**
  - stage the scores through shared memory and compute the softmax with
    plain threads, which needs no new fragment operations but moves every
    score twice;
  - general per-lane access to a fragment's registers, which would put
    the lane layout, known only to code generation (D58), into the IR;
  - three logical operations on whole tiles, with code generation
    choosing how lanes carry them out.
- **Choice:** the logical operations, each run by the whole warp:
  - `FragmentReduceRows` combines each row of a tile into a one-column
    fragment of per-row values, `rows[r] = op(rows[r], op over c of
    source[r, c])`;
  - `FragmentUpdate` sets each element of a tile from an expression of
    the element, its row and column, loads, and `ValueExpr::Aligned`: the
    element beside it in another fragment, at its row and its column, or
    at its row alone in a one-column fragment;
  - `FragmentPack` lays `m × n` accumulator tiles side by side as one
    `m × k` multiplicand tile, converted to its type.

  The interpreter sums a row exactly and rounds once, as it does an
  `mma`, so the two agree exactly where the sum is exact in any order.
  The verifier checks shapes, types, tile bounds and that an aligned
  read sits in a loop or update over a fragment it lines up with. Code
  generation selects them with the first kernels that use them, the
  tensorized softmax sum (#290); until then it refuses them by name.
- **Reason:** each operation is what FlashAttention-2 does to a tile, and
  none names a lane, so the IR stays free of layouts. Code generation can
  carry each out in the lanes that hold the elements: a row's elements
  sit in one group of four lanes, which two butterfly shuffles combine,
  and an `m16n8` accumulator's lanes hold exactly the elements of the
  `m16k16` multiplicand they pack into.

## D115. A softmax sum tensorizes as FlashAttention-2's kernel

- **Context:** the one-pass softmax sum (D112) gives a thread a row and
  multiplies on CUDA cores; on BERT-base it is slower than the unfused
  chain (D113). FlashAttention-2 gives a warp 16 rows, streams K and V
  tiles through shared memory, computes both products with `mma`, and
  keeps the scores, the rows' statistics and the output in registers.
- **Options:** a new primitive for the two products; or `Tensorize` as it
  is (D58), read on a softmax sum as the tile of its second product,
  `P · V`, so traces, records and the tuner's knobs keep their form.
- **Choice:** `Tensorize { m, n, k }` on a softmax sum names the tile of
  `P · V`: 16 rows, 8 output elements, 16 keys. Validation requires the
  serial loops to end with that tile and the first product's 16-deep
  depth loop; every other serial loop is a step over the keys, then over
  the depth or the output's elements; every loop over the rows the logit
  reads is bound, but the tile's; Q and K are staged in shared memory at
  a step over the keys or the depth and V at a step over the keys, so each
  tile is filled around the product reading it, each laid out as an `mma`
  loads it;
  no reduction loop is bound; and no loop has a guard, so every tile is
  whole and the logit's loads stay inside their tensors. Lowering gives
  each warp its rows' maximum, previous maximum, shift, rescale and sum as
  one-column fragments, and for each step of 16 keys: two `Q · Kᵀ` score
  tiles over the depth steps; the logit's epilogue on them as an update,
  the score at its row and key; the online softmax of D112 with
  `FragmentReduceRows` and `FragmentUpdate` (D114); the scores packed into
  the probabilities' f16 multiplicand; and `P · V` into each output tile.
  The output is each tile over its row's sum. Code generation holds a
  one-column fragment's rows in the four lanes of each group holding them
  in the accumulator, reduces a row by two butterfly shuffles, and packs
  an `m16n8` accumulator pair into an `m16k16` multiplicand lane by lane.
- **Reason:** both products run on tensor cores and no score leaves
  registers, as in FlashAttention-2. On the loop interpreter it matches
  the f64 softmax within the probabilities' f16 rounding, hidden keys and
  a row hiding all of them included; on the GPU it matches the
  interpreter within the tensor cores' tolerance, which a broken row
  reduction exceeds 900 times over.

## D116. Half-precision softmax sums take FlashAttention-2's tiles

- **Context:** with the tensorized softmax sum (D115) a schedule can run
  attention as FlashAttention-2 does; a rule must build that nest, choose
  its tiles, and leave them to the tuner (D101).
- **Choice:** the `flash_attention` rule takes a softmax sum whose logit
  sums the product of a load of Q and a load of K over one axis and whose
  value is a load of V, all f16 or bf16 indexed by plain axes, on a target
  with that type's `m16n8k16`. It fuses the batch and head axes with
  blocks of query rows onto `blockIdx.x`, puts a block's warps of 16 rows
  on `threadIdx.y`, and steps over the keys in tiles staging Q, K and V,
  pipelined, then over 16 keys, the depth and 8 output elements, with the
  tile innermost. Its knobs are the warps (1, 2, 4), the key tile (16,
  32, 64) and the stages (1, 2); the default takes the most warps and the
  longest key tile that divide the queries and keys and two stages. It is
  the default for a softmax sum its smallest tiles divide, and
  `thread_per_row` the default otherwise.
- **Reason:** every point of the space computes the thread-per-row result
  on the loop interpreter, and the default matches the interpreter on the
  GPU. On BERT-base in f16 fused (D117), pipelining over two stages is 2%
  faster at batch 8 and within 0.5% at batches 1 and 32; fewer warps, to
  give a small grid more blocks, made batch 1 no faster.

## D117. Half-precision attention is fused in the standard pipeline

- **Context:** `FuseAttention` (D110) stayed out of the standard pipeline
  while the fused stage was slower than the unfused chain (D113). With
  FlashAttention-2's tiles (D116) the half-precision stage runs on tensor
  cores; an f32 one has no tensor-core instruction here and still runs a
  thread per row.
- **Choice:** `FuseAttention` runs first in the standard pipeline, and its
  rules fuse a chain only where Q is f16 or bf16.
- **Reason:** on BERT-base in f16 (medians of the models suite, unlocked
  clocks, two rounds back to back) the fused model takes 1.47, 8.53 and
  27.53 ms at batches 1, 8 and 32 against 1.46, 8.83 and 28.63 ms
  unfused: 3 and 4% faster at 8 and 32, 1% slower at 1, where the GPU is
  short of blocks either way. An f32 stage a thread per row is a third
  slower than the unfused chain (D113), so f32 attention stays unfused.
  BERT-base matches PyTorch on its 256 sequences in f32 and f16.

## D118. A causal mask computed from constants becomes causal attention

- **Context:** GPT-2's export computes its causal mask in the graph: a
  `Where` over comparisons of ranges and cumulative sums built from the
  input's shape, adding 0 to each visible key and `torch.finfo(dtype).min`
  to each hidden one. The attention matcher (D110) fuses it as an additive
  mask, so the fused stage reads a `[batch, 1, sequence, sequence]` mask
  and computes every key, where `Causality::Causal` says which keys are
  hidden without one and lets the kernel skip them (#291).
- **Options:** match the mask's ops as a pattern, which ties the rule to
  one exporter's version; or evaluate the mask and recognise its values.
- **Choice:** `CausalAttention`, after `FuseAttention` in the standard
  pipeline, evaluates the additive mask of each fused attention in the
  heads layout without a cache, where the mask is computed from constants
  alone (import makes the input's shape one), with the reference
  interpreter, as constant folding does. Where, over every leading index,
  it adds 0 to each key at or before its query and the type's lowest value
  or negative infinity to each after, over a square attention, the node
  becomes causal attention without the mask, which dead-code elimination
  then removes.
- **Reason:** recognising the values holds for any way an exporter writes
  the mask. The two compute the same: every row sees its own key, so a
  hidden key's exponential underflows to 0 against the row's maximum
  either way. On GPT-2's export all twelve attentions become causal.

## D119. A softmax sum limits each output's keys, and warps skip hidden ones

- **Context:** causal attention hid a key with a select in the logit,
  negative infinity past the query (D48), so every kernel computed every
  key's score and exponential. Above the diagonal a tile of keys is
  hidden from every row of a warp; FlashAttention-2's kernels skip such
  tiles (#291).
- **Options:** keep the select and have lowering recognise its pattern;
  or say in the IR which keys an output sees.
- **Choice:** `TensorExpr::SoftmaxSum` gains `visible`, an index over the
  spatial axes: the last key each output element sees, the keys after it
  weighing nothing. Causal attention's `Y` sets it to the query plus the
  past and drops causality from its scores' bias; its QK outputs, which
  are no softmax sum, keep it there. A thread per row runs its row and
  element updates only for a visible key. A tensorized softmax sum masks
  each score past its row's limit to negative infinity, and runs each
  step of 16 keys only where its first key is at or before the limit of
  the warp's last row, where the limit provably grows with the row; the
  block's copies of K and V are not skipped, as the pipeline fills them
  ahead. The verifier now tells apart a condition every thread of a block
  agrees on, under which a barrier may sit, from one every lane of each
  warp agrees on, under which a fragment statement may sit: a block
  index, and `threadIdx.y` where `threadIdx.x` spans whole warps (or `z`
  where `x` and `y` do), are warp-uniform.
- **Reason:** the limit states the semantics, so each lowering chooses how
  to honour it. On GPT-2 in f16 at a locked 2295 MHz the skip takes 2.382
  and 14.61 ms at batches 1 and 8 against 2.416 and 14.94 ms without it,
  1.4 and 2.2% faster, and it grows with the sequence.

## D120. Quantized models come from ONNX Runtime's static QDQ quantizer

- **Context:** M6 compares ptxc's int8 and FP8 models with TensorRT's
  explicit quantization on the same QDQ files (#68). Something must make
  them, reproducibly, and calibrate them on data the accuracy checks never
  read.
- **Choice:** `ptxc-baselines quantize --model <m> --dtype <int8|fp8>`
  runs ORT's `quantize_static` in the QDQ format on the f32 export, after
  its preprocessing (without ORT's symbolic shape inference, which stops
  at BERT's dynamic dimensions), and writes `data/models/<m>-<dtype>/`.
  - int8: activations and weights `QInt8`, weights per output channel,
    min-max calibration, ORT's default set of ops.
  - FP8: E4M3 activations and weights per tensor, the distribution
    calibration ORT requires for FP8, and only `Conv`, `MatMul` and `Gemm`
    quantized: FP8 is a tensor-core type, and ORT's FP8 calibration has no
    statistics for BERT's other ops.
  - ResNet-50 calibrates on 64 evenly spaced ImageNetV2 images, none of
    D25's validation images; BERT-base on 32 random sequences of seed 1,
    no input set's; both in batches of 8.
- **Reason:** ORT's quantizer is what the ONNX ecosystem uses, and its QDQ
  files are what TensorRT's explicit quantization reads, so both compilers
  see the same scales. ptxc compiles all four models (ResNet-50 int8 to 59
  kernels, BERT-base int8 to 325).

## D121. A quantized model strays from f32 no further than ONNX Runtime's

- **Context:** ptxc's int8 ResNet-50 differs from ONNX Runtime's run of
  the same QDQ file in 37% of its logits, by up to 4 output quantization
  steps; its BERT-base hidden states by 0.087 at the median. Both
  compilers requantize with their own rounding, so the elementwise
  tolerances that check float models do not apply (#68).
- **Options:** a wider elementwise tolerance, which would hide a real
  error as well as rounding; top-1 agreement alone, which says nothing of
  BERT; or each compiler's distance from the f32 model the QDQ model
  approximates.
- **Choice:** a quantized model's check compares ptxc's outputs and ONNX
  Runtime's, on the same QDQ file and inputs, each with the f32 model's
  reference outputs: ptxc's median and 99th-percentile absolute errors
  must each be within 25% of ONNX Runtime's.
- **Reason:** the check needs no tolerance tuned per model, and it holds
  ptxc to the quantizer's own standard. On the int8 models ptxc strays
  0.101 and 0.475 (ResNet-50, median and p99) and 0.067 and 0.269
  (BERT-base) from f32, against ONNX Runtime's 0.103 and 0.482, and 0.069
  and 0.280: the same distance, rounded differently. ResNet-50's 16 top-1
  classes match ONNX Runtime's.

## D122. FP8 models are scaled by each product input's absolute maximum

- **Context:** D120's FP8 models come from ONNX Runtime's FP8 scheme, which
  scales each tensor by its standard deviation rather than its range, so
  the weights' outliers saturate: ResNet-50's first convolution gets a
  scale of 0.000387, and ORT's own run of its FP8 ResNet-50 agrees with f32's top-1
  class on none of 16 images. A check against ORT's run of such a model
  holds ptxc to a broken reference.
- **Options:** ORT's FP8 scheme with another calibration method (it
  accepts only `Distribution` for FP8); NVIDIA's FP8 recipe, as TensorRT
  Model Optimizer applies it: per-tensor E4M3 scales equal to the tensor's
  absolute maximum over 448, E4M3's largest value.
- **Choice:** `ptxc-baselines quantize --dtype fp8` inserts the QDQ pairs
  itself (`baselines/ptxc_baselines/fp8.py`): only `Conv`, `MatMul` and
  `Gemm` inputs are quantized, each tensor once. A weight is stored in
  E4M3 and dequantized. An activation's maximum comes from ORT's min-max
  calibrator, on D120's calibration data.
- **Reason:** it is the scaling TensorRT's FP8 path expects, so the files
  compare the two compilers fairly, and it keeps the models accurate.
  ORT's run of the FP8 ResNet-50 agrees with f32's top-1 on 13 of 16
  images (int8: 15) and strays 0.198 and 0.896 from f32 (median, p99);
  BERT-base strays 0.023 and 0.111, less than its int8 model, which also
  quantizes the non-products. ptxc strays 0.197 and 0.909, and 0.025 and
  0.112: D121's check passes.
- **Supersedes:** D120's FP8 bullet.

## D123. GPT-2's perplexity is scored on whole 1024-token windows

- **Context:** M6's exit holds GPT-2's perplexity on WikiText-2's test
  split within 0.5% of PyTorch's (#69). Perplexity needs each next token's
  log-probability, and GPT-2's logits over its 50,257-token vocabulary for
  the split's 287,644 tokens are 58 GB in f32, too large a reference to
  cache.
- **Options:**
  - for the windows: Hugging Face's sliding window, which gives each token
    up to 1024 tokens of context and runs the split twice over at a stride
    of 512; or whole windows of GPT-2's context, each scored apart;
  - for the reference: PyTorch's logits, or its log-probabilities.
- **Choice:**
  - `cargo xtask fetch wikitext2` downloads the raw test split from Hugging
    Face's `Salesforce/wikitext` at a pinned revision. `ptxc-baselines
    wikitext --batch 4` joins its rows by blank lines, as Hugging Face's
    perplexity guide does, tokenizes them with GPT-2's tokenizer at the
    model's pinned revision, and cuts the tokens into 280 windows of 1024,
    dropping the last 924. The windows are written in parts of 4, each an
    input set.
  - `reference --tool torch-log-probs` runs the exported module on the GPU
    one window at a time and caches the log-probability of each window's
    every next token, 1,023 a window, as `log-probs-torch-<version>/`:
    computed in f64 and rounded to f32, as ptxc's tensors have no f64.
  - The perplexity is the exponential of the mean negative log-probability
    over the 286,440 predictions.
- **Reason:** whole windows are one shape, so ptxc compiles GPT-2 once, at
  batch 4 and sequence 1024, and scores every token once. A window's
  log-probabilities are 4 KB where its logits are 206 MB, and ptxc's side
  computes the same from its own logits as each part runs. PyTorch scores
  the split at 29.951 in f32 and 29.960 in f16; `ptxc check-model gpt2`
  scores 29.951 (0.000% off) and 29.961 (+0.006%), in about two minutes.

## D124. int8 models are quantized as TensorRT's explicit quantization reads them

- **Supersedes:** D120's int8 settings: ORT's default set of ops, asymmetric
  activations and int32 biases.
- **Context:** M6 times ptxc and TensorRT on the same QDQ files (#68), and
  TensorRT 11.5 cannot build D120's int8 models:
  - it refuses a `DequantizeLinear` of int32, which is how ORT's quantizer
    stores biases;
  - its int8 is symmetric, and min-max calibration gave activations zero
    points such as -128 and -63;
  - it folds quantized constants only into products, so BERT's attention
    scale, quantized as an input of `Mul`, stops the build;
  - it has no int8 kernel for ResNet-50's three-channel stem fused with its
    ReLU and max pool, at any batch size.
- **Options:** a separate file for TensorRT, which breaks BENCHMARKING.md's
  rule that both compilers read the same QDQ model; NVIDIA's Model
  Optimizer, another quantizer with its own calibration; or ORT's
  quantizer configured as TensorRT needs.
- **Choice:** `quantize --dtype int8` keeps ORT's quantizer, weights per
  output channel and min-max calibration on D120's data, and adds:
  - `ActivationSymmetric`, so every zero point is 0;
  - `QuantizeBias` off, so biases stay f32;
  - only `Conv`, `MatMul` and `Gemm` inputs quantized, the products FP8's
    recipe (D122) quantizes;
  - convolutions of a graph input, ResNet-50's stem, left in float.
  ptxc folds a convolution's constant float bias into `QConv`, rounding it
  onto the integer sum's grid as TensorRT does (#312).
- **Reason:** both compilers read one file, made by the quantizer D120
  chose. Symmetric activations waste the sign of ReLU outputs, so the
  models stray further from f32: ResNet-50's logits by 0.172 and 0.815
  (median and p99, from 0.101 and 0.475), BERT-base's hidden states by
  0.078 and 0.327 (from 0.067 and 0.269). ORT's run of the same files
  strays 0.175 and 0.842, and 0.079 and 0.340, so D121's check still
  holds. ptxc compiles ResNet-50 int8 to 58 kernels.

## D125. TensorRT runs from its Python wheel, strongly typed, at optimization level 5

- **Context:** M6 compares ptxc with TensorRT on the same ONNX files, in
  time per run and in build time (#68, #69). TensorRT 11.5 is unfree
  software with no nixpkgs package that downloads without a login, and its
  `trtexec` ships only in NVIDIA's archives, not in its Python wheels.
- **Choice:**
  - `tensorrt-cu13` 11.5.0.63 is a dependency of `baselines/`, locked by
    uv as ONNX Runtime and PyTorch are; engines are built through its
    builder API, which `trtexec` drives.
  - Networks are strongly typed: every tensor keeps the ONNX file's type,
    and a QDQ model's quantization is explicit. TensorRT 11 has no flags
    that lower precision. TF32 is off.
  - Each case's engine is built for its shapes alone, min, opt and max
    equal, as ptxc compiles a model for one batch size and sequence
    length.
  - The builder runs at optimization level 5, its most thorough. Against
    the default level 3, at batch 8 in f16, it builds 3 to 5 times slower
    (ResNet-50 in 40 s, GPT-2 at 512 tokens in 90 s) and runs BERT-base
    4% faster, ResNet-50 and GPT-2 no faster.
  - The engine's `execute_async_v3` is captured in a CUDA graph after a
    first enqueue, as its documentation allows, and the graph replayed on
    PyTorch's stream, so TensorRT is timed as ptxc's and ONNX Runtime's
    graphs are.
- **Reason:** BENCHMARKING.md gives each baseline its best documented
  configuration and times every framework the same way. A build is timed
  from parsing the file to the serialized engine, as `trtexec` reports
  it.

## D126. Quantized rows compare ptxc with TensorRT alone

- **Context:** M6's table has int8 and FP8 rows for ResNet-50 and
  BERT-base, from D124's and D122's QDQ files (#68). PyTorch has no run of
  a QDQ file. ONNX Runtime's CUDA execution provider places some of their
  nodes on the CPU, and then refuses the CUDA graph capture its timing
  needs; timed without graphs, it would time copies to and from the CPU.
  A float baseline is checked elementwise against PyTorch eager, which
  quantized outputs do not meet.
- **Choice:** a quantized case is timed on ptxc and TensorRT only, at
  every batch size of its model. TensorRT's outputs are checked as
  ptxc's are (D121): against PyTorch's f32 model on the same inputs, their
  median and 99th-percentile errors each within 25% of ONNX Runtime's CPU
  run of the same file. The table leaves PyTorch's, torch.compile's and
  ONNX Runtime's cells empty and says why.
- **Reason:** TensorRT's explicit quantization is what the QDQ files were
  made for, and ONNX Runtime's CPU run is the reference D121 already
  holds ptxc to. At batch 8 TensorRT strays 0.189 and 0.821 from f32 on
  ResNet-50 int8 (ONNX Runtime 0.222 and 0.991) and 0.080 and 0.340 on
  BERT-base int8 (0.079 and 0.324). On the suite's synthetic inputs ONNX
  Runtime's CPU run of FP8 ResNet-50 strays 10.9 at the median, though on
  images D122 found it close to ptxc's; TensorRT strays 0.121, within the
  check either way.

## D127. Symmetric quantized products sum plain 8-bit products in i32

- **Context:** `ptxc profile` showed every `QMatMul` and `QConv` of the
  int8 models running one block per output element: BERT-base int8 at
  batch 8 took 3.4 s, ResNet-50 int8 0.65 s, against TensorRT's 2.7 and
  1.1 ms. Both lowered each term as `(a - za) * (b - zb)` in `i64`, a
  body the tensor-core rules do not recognise as the product of two
  loads. `MatMulInteger` multiplies the raw 8-bit values in `i32` and
  corrects for its zero points outside the sum (D61).
- **Options:** D61's corrections for `QMatMul` and `QConv`, which serve
  any zero points but for a convolution must also correct its padding;
  or the plain product where every zero point is 0.
- **Choice:** where every zero point of both operands is 0, and the sum is
  at most 131,072 terms long, so 8-bit products sum exactly in `i32`, a
  quantized product's terms are its operands widened to `i32` and
  multiplied, summed in `i32`. Other zero points keep the exact
  zero-centred `i64` sum.
- **Reason:** TensorRT runs only symmetric int8 (D124), so every model the
  comparison times has zero points of 0, and the plain product is what
  tensor cores compute. BERT-base int8 drops to 11.3 ms and ResNet-50 int8
  to 5.9 ms, summed over `ptxc profile`'s eager steps. D61's corrections
  remain the way to bring asymmetric models onto tensor cores.

## D128. Build time runs from the ONNX file to a model ready to run

- **Context:** M6's exit compares TensorRT's engine build with `ptxc
  compile` (#69). They end in different places: `ptxc compile` writes PTX,
  which the CUDA driver compiles to machine code when a program is
  loaded, while a TensorRT engine holds machine code chosen by timing
  candidate kernels on the GPU. The driver caches the machine code it
  compiles, in `~/.nv/ComputeCache`, so a second load of the same PTX
  takes almost nothing.
- **Choice:** both are timed to a model ready to run. `ptxc-bench build`
  times each case's compilation and its load apart, three times each, and
  refuses to run unless `CUDA_CACHE_DISABLE=1`. `ptxc-baselines
  bench-build` times TensorRT's builder from parsing to the serialized
  engine at optimization levels 3, its default, and 5, the timed engines'
  level (D125), once each, as its builds take tens of seconds.
- **Reason:** compile time alone would flatter ptxc, whose load is most of
  its time: at batch 8 in f16 it compiles ResNet-50 in 0.4 s and loads it
  in 6.3 s, where TensorRT builds it in 13 s at level 3 and 39 s at
  level 5.

## D129. A baseline's series slowed by the power cap is published, marked ‡

- **Context:** at the 2295 MHz lock, TensorRT's f32 engines draw past the
  card's 160 W limit on BERT-base at batch 32 and GPT-2 at 512 tokens
  batch 1 and 128 tokens batch 8. The power cap pulled the SM clock to
  2220 to 2280 MHz during their series, in M6's run and again on a cold
  re-run, so `render_tables.py` refused them as clocks that moved. Their
  medians moved by under 0.5% between the runs. Every other series held,
  ptxc's included.
- **Options:** a lower lock for every framework and a new series; leaving
  those cells empty; or publishing them marked.
- **Choice:** a baseline's series whose clock moved is published when
  `nvidia-smi` gave the power cap as a reason, its cell marked ‡ and the
  lowest clock read at the end of such a series given beneath the table. ptxc's series must hold in
  every case.
- **Reason:** a lower clock can only slow the baseline, so its cell is an
  upper bound and ptxc's ratio against it is conservative, at most by the
  clock's dip; ptxc's own times stay at the lock. A lower lock would slow
  every framework on every case to suit three cells.

## D130. Performance comes before calibration, as M7

- **Context:** M6's table puts ptxc, as a geometric mean over each type's
  cases, at 0.44x TensorRT on f32, 0.45x on f16, 0.26x on int8 and 0.16x
  on FP8, and at 0.70x and 0.92x torch.compile on f32 and f16. Profiles
  at batch 8 find the time in a few places: f32 and FP8 convolutions on
  a CUDA-core kernel at about 2 TFLOPS (98% of f32 ResNet-50's 32.7 ms);
  int8 convolutions slower than f16's; reshapes, splits, transposes and
  GELU's tanh form run as separate kernels (about 15 ms of GPT-2's 57.8
  ms at 512 tokens); transformer GEMMs of under a full wave (70% of
  BERT-base's time); attention at about 5 TFLOPS.
- **Options:** calibration (M7 until now), which changes no time in the
  table; or a milestone on those causes first.
- **Choice:** M7 is performance, with the exit of ROADMAP.md: f32 and f16
  at least 1.0x torch.compile and 0.6x TensorRT, int8 and FP8 at least
  0.5x TensorRT. Calibration becomes M8, unchanged.
- **Reason:** the table measures speed, where ptxc trails most, and every
  cause found is a compiler change rather than a model's. Beating
  torch.compile is the bar for a compiler worth using; 0.6x of TensorRT
  is a target that can be met without promising its hand-tuned kernels'
  parity.

## D131. A reshape between row-major tensors shares its input's buffer

- **Context:** every `Reshape` ran as a kernel copying its input: 132 of
  GPT-2's 389 kernels at batch 8 and 512 tokens and 50 of BERT-base's,
  8.3 ms and 0.5 ms of their time (#331). A reshape between tensors both
  stored in row-major order moves no element.
- **Options:** fold reshapes into their readers' index arithmetic, whose
  floor divisions and remainders tile loads cannot stage; or share the
  buffer, as XLA's buffer assignment shares a bitcast's with its operand.
- **Choice:** a group that is one such reshape lowers to a view, with no
  stages. The emitter gives its output its input's buffer, so each later
  reader extends that buffer's lifetime in the memory plan; where the
  output is a graph output, bound to the caller's memory, one copy fills
  it. A reshape of a tensor stored in another order still runs.
- **Reason:** no kernel, no bytes, and the plan needs nothing new: a
  buffer is live from the first step that touches it to the last. GPT-2
  at batch 8 and 512 tokens drops from 270 to 222 kernels and 46.6 to
  45.2 ms, BERT-base at batch 8 from 268 to 218 and 10.68 to 10.16 ms,
  each arena still at its lower bound.

## D132. The greedy rewrite engine sweeps until nothing changes

- **Context:** the greedy engine swept the graph once in topological
  order, on the grounds that no rule matched at a node another rule's
  template builds. The unflattened-`Gemm` rule builds the reshape that
  merges attention's heads, at which the sequence-major rule (D133)
  matches, so GPT-2's attention was rewritten only by a second pass.
- **Options:** order the rule sets so each pass's rules see finished
  input; visit the nodes each template builds, as MLIR's worklist does;
  or repeat the sweep until one changes nothing, as MLIR's greedy driver
  iterates to convergence.
- **Choice:** the engine repeats its sweep until one applies no rule, up
  to 10 sweeps, MLIR's default; a rule set still rewriting after that
  fails as `NotConverged`, a bug in the set.
- **Reason:** composing rules is what makes small rules worth having; a
  sweep costs a topological walk, and the models settle in two or three.

## D133. Attention transposed from and back to `(batch, sequence, heads, size)` runs in that layout

- **Context:** BERT and GPT-2 split each of Q, K and V into heads as
  `(batch, sequence, heads, size)`, transpose them to ONNX's `(batch,
  heads, sequence, size)`, and transpose the output back: 48 transpose
  kernels in each model, 1.8 ms of GPT-2 at batch 8 and 512 tokens (#331).
- **Options:**
  - inline the transposes into the attention's reads, leaving the output's
    to a kernel or a permuted layout;
  - rewrite the chain to ONNX's packed 3-D layout, whose output merges
    head and element in one axis the tensor-core schedule cannot tile;
  - a third, internal layout, `(batch, sequence, heads, size)`, the one
    FlashAttention's own interface takes, as TensorRT's and ONNX
    Runtime's multi-head attention fusions read the untransposed tensors.
- **Choice:** `AttentionLayout::SequenceMajor`. A rule rewrites attention
  whose operands are transposes from that layout, and whose output only a
  transpose back reads, to attention in it. The type rule, text format,
  interpreter and lowering read each operand and write the output at
  `(batch, position, head, element)`; the FlashAttention rule finds its
  axes by which operands read them, not by position, so either layout
  tiles alike.
- **Reason:** no transpose runs, the reshapes around attention are views
  (D131), and the attention kernel reads 64-element rows as before: BERT-
  base f16 at batch 8 drops 48 kernels and 0.5 ms, GPT-2 48 kernels and
  1.8 ms, attention itself within 2%.

## D134. A CUDA-core convolution stages its weights depth by columns

- **Context:** f32 ResNet-50 at batch 8 spent 32.1 of its 32.7 ms in
  convolutions at about 2 TFLOPS, where ptxc's f32 GEMMs reach 8 to 10
  (#328). The implicit GEMM reindexed its weights, stored KRSC with the
  depth innermost, as rows of output channels by depth, as tensor cores
  load them. On CUDA cores each of a warp's 16 columns of threads then read
  its fragment 32 words after the last, every read a 16-way bank conflict:
  the conflict D97 and D98 remove from a product's transposed right
  operand by staging it depth by columns.
- **Choice:** on CUDA cores a convolution's weights are reindexed as rows
  of depth by output channels whatever they store innermost; where they
  store the depth innermost the fill transposes them and the tile's rows
  are padded by 16 bytes, as a product's transposed right operand is
  (D98). Tensor cores keep the tile as stored.
- **Reason:** f32 ResNet-50 at batch 8 drops from 32.7 to 11.4 ms, against
  PyTorch eager's 10.95 and torch.compile's 10.34.

## D135. A product of whole small tensor-core tiles takes them

- **Context:** the tensor-core rule took its 128 by 128 tile, pipelined
  over two stages, wherever the output held 32 of them (D74), and its 64
  by 64 tile, over four stages, elsewhere. BERT-base's products at batch 8
  (1024 by 768 by 768 and the like) ran at 19 to 27 TFLOPS against
  cuBLAS's 30 to 35, 70% of the model's time (#333).
- **Options:** keep the large tile and split the depth, or choose the
  smaller tile by a model of waves; or measure where each tile wins.
- **Result:** over the f16 GEMM sweep the small tile is faster on every
  output that is whole small tiles, from 3% on 2048³ to 37% on 1024 by 768
  by 768, the same on 4096³ and 2% slower on 8192³; slower only where it
  leaves ragged edges, 7% on 1000³ and 14% on 3000³. Its four stages hide
  the latency of a short depth the large tile's two cannot, and its 64 by
  64 blocks fill the last wave. A third stage gives the large tile nothing,
  as shared memory holds no third.
- **Choice:** a product or convolution whose output is whole small tiles
  takes the small tile; others take the large tile where it fills the GPU
  as before.
- **Reason:** at batch 8 BERT-base drops from 9.60 to 7.82 ms in f16,
  10.73 to 8.76 in int8 and 9.65 to 8.45 in FP8, ResNet-50 from 4.88 to
  4.64 in f16 and 5.43 to 4.94 in int8, GPT-2 at 512 tokens from 43.1 to
  40.8; GPT-2's logits, 50257 wide, keep the large tile.

## D136. FlashAttention-2's steps of keys share one softmax update, in registers

- **Context:** the tensorized softmax sum (D115) ran its online softmax
  every 16 keys, rescaling every output tile each time, and the rule left
  its steps over the depth and the output's elements as loops, so a warp's
  output tiles, indexed by a loop variable, lived in local memory: each
  `P · V` product read and wrote them there. Attention ran at about 5
  TFLOPS, 7.8 ms of GPT-2 at batch 8 and 512 tokens (#334).
- **Choice:** where the innermost step over the keys is unrolled, lowering
  computes every one of its steps' score tiles first, then folds them all
  into one update of the rows' maximum and sum and one rescale of the
  output, as FlashAttention-2 updates once per block of keys; a warp skips
  a block only where all of it lies past its rows, and masks each hidden
  key within one. The rule unrolls that step, the depth's and the
  elements', so every fragment index is a constant and every fragment a
  register (D62). A schedule without the unrolled step lowers as before.
- **Reason:** in f16 at batch 8 attention drops from 7.79 to 4.74 ms on
  GPT-2 at 512 tokens and from 1.21 to 0.71 ms on BERT-base, the models
  to 37.8 and 7.32 ms.

## D137. A tensorized softmax sum's weights use the GPU's approximate exponential

- **Context:** a tensorized softmax sum (D115) computes an exponential for
  every score and every row's rescale, each the math program of D51: about
  twenty instructions on the FMA pipe, against the 64 `mma`s of a step of 64
  keys. FlashAttention-2 computes them with `ex2.approx`, one instruction
  on the special-function units, which run beside the FMA pipe (#334).
- **Options:** keep the exact program; a shorter program for arguments of
  at most 0 rounded to f16, which both executors still run; or the
  hardware instruction, which no host computation reproduces.
- **Choice:** `UnaryOp::FastExp`, `e^x` as `ex2.approx.f32` of `x * log2(e)`,
  within 2^-17 of `e^x` relatively over every f32 from -88 to 88, and exact
  at 0, the infinities, NaN and where `e^x` rounds to 0. The tensorized
  softmax sum's weights and rescale take it; nothing else does, and no
  graph op lowers to it. The loop interpreter computes `e^x` exactly.
- **Reason:** the exact agreement D51 keeps between the executors is what
  makes the interpreter an oracle for codegen, and a tensor-core kernel is
  already compared with it within a tolerance (D60), which an error of
  2^-17 under weights rounded to f16 (2^-11) leaves untouched. In f16 at
  batch 8 attention drops from 4.74 to 4.42 ms on GPT-2 at 512 tokens and
  from 0.71 to 0.66 ms on BERT-base.

## D138. FP8 convolutions fold into float-result `QConv`s on FP8 tensor cores

- **Context:** QDQ folding left FP8 convolutions unfolded: `QConv` took
  FP8 grids but only a quantized result, which no lowering computed for
  them. FP8 ResNet-50 at batch 8 dequantized every input and weight and
  convolved in f32 on CUDA cores: 23.2 ms against TensorRT's 3.1 (#329).
  FP8 products already fold into float-result `QMatMul`s (D72).
- **Choice:** `QConv` takes the output `QMatMul` does, `QuantizedOutput`:
  a quantized result of integer operands, or a float one, the dequantized
  convolution, of integer or FP8 operands, its optional bias of its type
  and added after the scales. A rule folds `conv(dequantize(x),
  dequantize(w)[, b])` of FP8 `x` and `w` into one, leaving the result's
  own quantization; the lowering sums FP8 products in f32, padded by 0,
  which the tensor-core rule takes as an FP8 `mma`, and the interpreter
  computes the exact dequantized convolution. An integer convolution keeps
  the rules quantizing its result, which the sweep reaches after this one.
- **Reason:** FP8 ResNet-50 at batch 8 drops from 23.2 to 7.05 ms, staying
  no further from f32 than ONNX Runtime's FP8 run (D121).

## D139. A thread-per-element kernel fuses its loops in the output's memory order

- **Context:** the elementwise rule and the thread-per-output reduction
  rule fused the spatial loops in the order of the output's axes, so
  consecutive threads wrote consecutive elements of a row-major output.
  A channels-last one (D92) stores the channels innermost, so the threads
  of a warp wrote elements a row of channels apart: on FP8 ResNet-50 at
  batch 8 each standalone quantization ran at about 54 GB/s, 0.6 ms for
  32 MB, and every ResNet-50's max pool took 0.37 to 0.44 ms (#335).
- **Choice:** both rules order the spatial loops as the first output's
  layout stores its axes, slowest first, before fusing them, so a warp's
  threads write one run of memory in any layout. A row-major output's
  order is the nest's, and its kernels are unchanged.
- **Reason:** at batch 8 ResNet-50 drops from 7.05 to 4.23 ms in FP8, 4.94
  to 4.63 in int8, 4.66 to 4.27 in f16 and 11.40 to 11.06 in f32; BERT-base
  and GPT-2, all row-major, are unchanged.

## D140. Quantized epilogues saturate in `i32` and read precomputed multipliers

- **Context:** a requantized output added its zero point and clamped to
  the 8-bit grid in `i64`, which the GPU emulates in several instructions
  each, and divided `a_scale * b_scale / y_scale` per element, though all
  three are constants. Layer by layer, int8 ResNet-50's residual-epilogue
  convolutions ran 1.3 to 1.7 times slower than their f16 ones (#330).
- **Choice:** zero points are `i32`; quantizing converts the rounded f32
  sum to `i32`, saturating, and clamps there, and dequantizing an 8-bit
  tensor centres it in `i32`. When at most one operand's scale varies, the
  host computes each multiplier in f32 in the epilogue's order, so it is
  bit-identical, as a constant or a table along that operand's axis; only
  a matmul scaled per row and per column still divides per element, since
  its table would be the whole output.
- **Reason:** both are exact rewrites of the same arithmetic. Int8
  ResNet-50 at batch 8 drops from 4.63 to 3.94 ms, and int8 BERT-base at
  batch 8, sequence 128 from 8.76 to 8.16 ms.

## D141. A convolution input of sub-word channels is padded to whole words

- **Context:** ResNet-50's stem convolution reads the image's three
  channels. In f16 a position's channels are 6 bytes, which no
  asynchronous copy (4, 8 or 16 bytes, D63) fetches, and the graph input
  stays row-major (D92). So each tile element was a synchronous 2-byte
  load behind four bounds checks and divisions by the window and image
  sizes. At batch 8 the f16 stem took 368 us, 8.6% of the model, and the
  FP8 one 403 us, 9.5% (#336).
- **Choice:** a pass pads such an input's channels with zeros up to whole
  4-byte words (3 to 4 for f16, bf16 and 8-bit types), through a `Pad`
  node, and pads the constant weights to match with zero weights, folded
  at compile time. The layout pass stores a pad that only convolutions
  read channels-last, so the convolution's tiles copy each position's
  channels as one asynchronous run. A quantized convolution is padded only
  where every zero point is 0, as FP8's are, so the added products are
  exactly zero. f32 channels are whole words already and stay as they
  are; padding them gained nothing on the CUDA-core path.
- **Reason:** this is the first-layer treatment cuDNN's and TensorRT's
  NHWC kernels use. At batch 8 the f16 stem drops from 368 to 163 us
  plus a 26 us pad, and ResNet-50 from 4.28 to 4.09 ms; the FP8 stem from
  403 to 143 us plus 25 us, and ResNet-50 from 4.22 to 3.99 ms. f32 and
  int8 ResNet-50, whose stems are f32, are unchanged.

## D142. A chain's stages are computed at a loop of its elementwise root

- **Context:** D40 makes each reduction its own stage and left placing
  stages in one kernel to `compute_at`, which was never built. Layer
  normalisation runs as three kernels (D44): at batch 8 they take
  0.84 ms of BERT-base's 7.29 and 2.16 of GPT-2's 37.4, most of it
  rereading each row from global memory.
- **Options:** fuse each op family by hand into one kernel template; or
  TVM's and Halide's `compute_at`, a stage computed at a loop of its
  consumer over the region one iteration of the loop reads.
- **Choice:** `compute_at`, on a `ComputeChain` of stages:
  - A `ChainSchedule` holds the root's schedule, fixed before any stage
    is placed, and a schedule per attached stage over its region, as
    TVM's stages are scheduled one by one. Readers are placed before
    the stages they read, so a region is what its readers read; it is
    measured as a staged tile is (`cache.rs`).
  - Validation requires every stage to be placed, outside every
    thread-bound or vectorized loop of the root, binding no block axis
    and the root's threads on each axis, as TVM requires. A stage stages
    no input in shared memory yet.
  - Lowering renumbers each attached stage's loop tree after the root's
    (`LoopTree::appended`), so the existing paths lower it unchanged.
    Its region lives in shared memory, indexed from the region's origin,
    and runs at the start of the root's innermost serial loop at or
    outside its loop, followed by a barrier.
  - The root is elementwise. A reduction wraps its inner loops once each
    for its init, update and write-back, so a stage placed there would
    run in each; layer norm's and softmax's roots are elementwise.
  - A chain's schedule prints as a `root` section and a `stage N at
    %loop` section per attached stage, each holding ordinary trace lines.
  - A group's chains are its runs of stages whose every stage but the
    last writes one intermediate that only later stages of the run read,
    so the fused kernel never stores it; that keeps layer norm's
    statistics outputs, when read, on their stages. A chain's default
    schedule gives each row of its root a block of 256 threads, every
    other stage computed at the row across them. A chain that schedule
    does not take runs as its stages, as before.
  - A chain is tuned as one workload: its key hashes each stage's
    definition without its name and the stage or parameter each input
    reads, its one sketch is the row rule with the block's threads as its
    knob, and its records hold its chain trace.
- **Supersedes:** D40's "M3's `compute_at` places stages in one kernel",
  which it builds, and D44's deferral of fusing the statistics stages.
- **Reason:** `compute_at` is the general form the M3 plan named, and it
  reuses each stage's schedule space, default rules and lowering rather
  than a template per op family. Fused kernels are compared bit for bit
  against the stages run apart in the interpreter.

## D143. A reduction shared by whole warps combines by shuffles and one exchange

- **Context:** a block per row with 256 threads combined its partials
  through a shared-memory tree: 256 slots and eight barrier-separated
  halvings. A fused layer norm (D142) pays that twice per row, at
  25.6 us a kernel against the 15.6 us its memory traffic needs.
- **Options:** keep the tree for every lane count but one warp's (D106);
  or, as CUB's `BlockReduce` combines warp reductions, shuffle within
  each warp and exchange one partial per warp through shared memory.
- **Choice:** the second, where the reduction loop is bound to
  `threadIdx.x`, the block's only thread axis, over 2 to 32 whole warps.
  Each warp combines its lanes by five shuffles, as D106's warp does; its
  first lane writes the warp's partial to a slot; after one barrier every
  warp reads the slots into its first lanes, the starting value in the
  rest, and combines them by shuffles over the next power of two of the
  warps. Every warp runs that second round, so no shuffle sits where a
  warp diverges, which the verifier refuses. Other lane counts keep the
  tree.
- **Reason:** one barrier and one slot per warp where the tree takes
  eight barriers and a slot per thread; sums and arg-reductions combine
  as the tree's steps would, positions included.

## D144. Attention reads its operands through slices, splits and reshapes

- **Context:** GPT-2 computes Q, K and V in one product and splits its
  output along the features, each piece reshaped to its heads. The split
  ran as 36 copy kernels, 1.18 ms of 37.0 at batch 8 and 512 tokens in
  f16 (#342), only for attention to read the copies.
- **Options:** a strided view, which buffers do not have; or, as
  transposes inline into products' reads (D94), the data movement inlined
  into attention's.
- **Choice:** `Reshape`, `Slice` and `Split` take a movement role in
  fusion (D82): attention takes them into its reads, and a movement op the
  movement op it reads, so a split piece joins its reshape and both join
  attention. Every other consumer keeps them apart, as before. A reshape
  that splits axes lowers to each input axis read at its output axes'
  row-major position, so attention's operand indices stay affine and its
  tiles copy the head's 16-byte runs where the product wrote them.
- **Reason:** GPT-2 at batch 8 and 512 tokens drops from 36.73 to
  35.62 ms, its 36 split kernels gone and attention within 0.3%; its
  perplexity holds (-0.002%).

## D145. Attention holds Q in registers, steps 32 keys and skips hidden copies

- **Context:** FlashAttention-2's kernel (D115, D136) staged Q, K and V at
  each step of 64 keys over two pipeline stages: 48 KiB of shared memory
  and 128 registers a thread, so two blocks, eight warps, shared an SM.
  Each step copied Q again and each 16 keys loaded its fragments again,
  though a block's queries never change; and causal attention copied K
  and V for steps no row of the block sees (D119). Attention took 4.42
  ms of GPT-2 at batch 8 and 512 tokens and 0.66 ms of BERT-base (#334).
- **Choice:** as FlashAttention-2 does, the rule stages Q once, at a loop
  of one iteration over all the keys outside the pipelined steps, and the
  lowering loads each warp's Q fragments into registers once after that
  fill; the default steps 32 keys rather than 64, which keeps a block's
  tiles in 24 KiB, so four blocks share an SM. A loop's fills may carry a
  guard: a causal softmax sum's steps copy their tiles only where the
  step's first key is visible to the block's last row, which every warp
  that skips the step implies.
- **Reason:** at batch 8 in f16, attention drops from 4.42 to 3.01 ms on
  GPT-2 at 512 tokens and from 0.66 to 0.49 ms on BERT-base, past #334's
  2x; GPT-2's perplexity holds (-0.001%) and BERT-base's outputs stay
  within tolerance.

## D146. f16 products keep accumulating in f32

- **Context:** Ada GeForce parts run tensor-core products of f16 into an
  f32 sum at half the rate of an f16 sum. Measured on the RTX 4060 Ti at a
  locked 2295 MHz, `mma.m16n8k16` reaches 39.9 TFLOPS accumulating in f32
  and 79.9 TFLOPS in f16, exactly 2x. ptxc's f16 products reach about 70%
  of the f32 rate, and they are most of BERT-base's and GPT-2's time.
- **Options:** accumulate f16 products in f16, by default or as an opt-in
  mode; or keep D43's f32 accumulation.
- **Choice:** keep f32. An f16 mode would reach the target's instructions,
  code generation's packed accumulator fragments, the interpreter's and
  verifier's `mma`, and lowering's sums, and it is not built.
- **Reason:** every baseline the results compare against accumulates f16
  products in f32 (D88), so an f16 sum would buy speed by changing what is
  computed, and ONNX Runtime and the GPU libraries accumulate so too (D43).
  An f16 sum's error grows with the reduction, 768 to 3072 long in these
  models, against bounds set for f32 sums (D121). A mode no comparison can
  use honestly is speculative until a user asks for reduced-precision
  sums; #374 records the measurement for that case.

## D148. 8-bit product weights are stored depth-innermost

- **Context:** ONNX's `MatMulInteger` and quantized `MatMul` read their
  weights `[K, N]`, the depth strided. `ldmatrix.trans` moves only 16-bit
  elements (D94), so such 8-bit weights were loaded a byte at a time: 128
  single-byte shared loads a step in every NN int8 and FP8 product, which
  is most of quantized BERT-base's time. #337's published run had int8
  BERT at 0.37 of TensorRT.
- **Options:**
  - a fill that transposes 8-bit tiles in registers as it stages them,
    which D94 left unbuilt;
  - store constant 8-bit weights `[N, K]` at compile time and read them
    through a `Transpose`, which fusion folds into the product, as TVM's
    weight layout transforms and TensorRT's builder pre-arrange weights.
- **Choice:** a graph pass, `StoreWeightsDepthInnermost`, after
  quantization folding and before layout choice. It rewrites a constant
  row-major 8-bit weights operand read only as byte products' weights into
  `Transpose(const [.., N, K])`, the inner transpose of the constant folded.
  Weights that are inputs, or that anything else reads, keep their layout.
- **Reason:** the folded transpose leaves the product reading its stored
  depth innermost, so both operands load through `ldmatrix`, with no new
  fill and no change to code generation. On the RTX 4060 Ti at 2295 MHz,
  median of 50: int8 BERT-base 6.924 → 6.065 ms at batch 8 (−12.4%) and
  25.207 → 21.393 ms at batch 32 (−15.1%); FP8 BERT-base at batch 8
  7.111 → 5.949 ms (−16.3%). ResNet-50 int8, whose products are
  convolutions, is unchanged. Weights computed at run time still take the
  byte-at-a-time path.

## D149. A chain's rows are a warp or more each, several a block

- **Context:** D142's default gives each row of a chain's root a block of
  256 threads. int8 BERT-base's softmax rows are 128 long. Each row's
  block then ran three dependent passes, each pass waiting on its global
  loads one column at a time, with block reductions between them.
  At batch 8 its 12 softmax chains took 0.86 ms of 6.47, 71.7 µs each,
  for 3.2 MB: about 44 GB/s. Keeping the elementwise prefix the passes
  share out of each pass removed only 22% of that, so the cost was the
  kernel's shape, not recomputation.
- **Options:** keep a block per row and tune its threads; give each row
  a warp, as ONNX Runtime's and Apex's softmax and layer norm kernels
  do, with several rows to a block; or stage each row in shared memory
  once and run the passes over it.
- **Choice:** a chain's rows are tiled by two knobs:
  - The row's threads on `threadIdx.x`, by default the fewest whole
    warps that leave each lane eight columns or fewer. Each lane's loop
    over those columns is unrolled, so their loads issue together.
  - The rows a block takes on `threadIdx.y`, split from the innermost row
    axis so a block's rows stay an affine range of one axis. The default
    is two where a row is one warp and two divide that axis, else one.
    `compute_at` refuses a block whose rows would run past the axis, so a
    point that does not divide it is rejected.
  - Each statistic stage binds its rows to the same `threadIdx.y` and
    reduces across its row's lanes: by shuffles alone where a row is one
    warp, with one barrier before the root reads it.
  - The chain sketch's knobs are `threads` and `rows_per_block`.
- **Supersedes:** D142's default block of 256 threads per row and its
  one-knob chain sketch.
- **Reason:** a warp per row leaves a row's reductions to shuffles. Two
  rows a block fill an Ada SM's 1536 threads, which blocks of one warp
  cannot, since an SM holds at most 24 blocks. A sweep of int8 BERT-base
  at batch 8 found 32 threads × 2 rows fastest for its softmax, and 128 ×
  1 for its 768-wide layer norms. Staging rows once would remove the
  remaining recomputation, but it measured as the smaller cost.
  Profile totals on the RTX 4060 Ti at 2295 MHz, the sum of each
  kernel's median, main then this, two interleaved runs agreeing within
  0.1%:
  - BERT-base int8 b8: 6.474 → 5.788 ms (−10.6%);
  - BERT-base FP8 b8: 6.423 → 5.827 ms (−9.3%);
  - BERT-base f32 b8: 21.359 → 20.808 ms (−2.6%);
  - BERT-base f16 b8: 6.706 → 6.621 ms (−1.3%);
  - GPT-2 f16 b8 s512: 33.652 → 33.342 ms (−0.9%);
  - ResNet-50 int8 and f16 b8: unchanged.

## D150. Quantizations move before data movement and cancel on their own grid

- **Context:** a QDQ export quantizes attention's operands after the
  reshape and transpose that split them into heads, and dequantizes its
  output before the transpose and reshape that join them, then quantizes
  it again onto the same grid. In int8 BERT-base, each projection's
  product wrote f32, and 36 kernels transposed and quantized it, 0.50 ms
  of 5.79 at batch 8. The output path ran as a dequantizing transpose and
  a quantization, another 0.26 ms.
- **Options:** fuse each of these chains into the attention kernel to
  come; or move quantizations across data movement, as TensorRT's Q/DQ
  propagation does, so they meet the compute they fold into.
- **Choice:** three `FoldQdq` rules:
  - a per-tensor quantization of a reshape or transpose that only it reads
    is that reshape or transpose of the quantization;
  - a quantization of a dequantization to f32 onto the same grid is the
    dequantization's input. `(x - z) * s` in f32, divided by `s`, lies
    within 2^-21 of `x - z`, so it rounds back exactly, while every
    scale is at least 10^-30 and at most 10^30, keeping the values normal
    and finite. A dequantization to f16 rounds first, so it stays.
  - The guards on grids move to their own `GridGuard`.
- **Reason:** both rewrites are exact. The projections then quantize in
  their epilogue, writing a quarter of the bytes, and the head transposes,
  now of 8-bit values that keep each head's depth innermost, fold into
  the attention products' reads (D94). The output path is one 8-bit
  transpose. On the RTX 4060 Ti at 2295 MHz, the sum of kernel medians,
  main then this, two interleaved runs:
  - BERT-base int8 b8: 5.771 → 5.189 ms (−10.1%), 205 → 157 kernels;
  - BERT-base int8 b1: 1.604 → 1.473 ms (−8.2%);
  - BERT-base FP8 b8: 5.817 → 5.348 ms (−8.1%);
  - ResNet-50 int8 and FP8 b8: unchanged.

## D151. A tensorized product's output drains through shared memory in runs

- **Context:** each lane of a tensorized product stored its fragments'
  elements where they belong, through the output's expression: two
  adjacent columns of 8 rows a warp's store. Stores of single bytes and
  half-words in that pattern ran far below the memory's rate. Timing one
  ResNet-50 int8 convolution, 25088 by 256 by 64, its PTX edited by hand:
  113.7 µs as compiled; 112.3 with every element a constant but stored
  where it belongs; 46.1 with the same bytes stored adjacent across a
  warp's lanes; 15.4 storing one element a thread. With a residual, its
  reads in the same pattern cost about as much again. `ld.global.nc`
  (−2.5%) and the shared-memory carveout (no change) were not the cause.
- **Options:** pack each lane's adjacent pair into one store; exchange
  fragments between a quad's lanes by shuffles to store 8 bytes; or stage
  the accumulators in shared memory and let the block's threads take runs
  of adjacent elements, as CUTLASS's epilogue and TVM's `cache_write` to
  `"shared"` do.
- **Choice:** the last, as a schedule primitive, `stage_output`:
  - Validation finds the tile's columns: the loops of the output's
    innermost stored axis inside the block, a mixed radix from stride 1,
    and refuses an output whose expression gathers, whose columns are not
    adjacent, or whose 16-byte runs divide neither the tile's nor the
    axis's columns.
  - The accumulators go to a shared tile of `i32` or `f32` a chunk at a
    time: all the block's rows of one row of `mma` tiles, or one warp's
    where those do not fit, rows padded by 4 words. The tile lives in the
    largest staged input's bytes, behind `cp.async.wait_group 0` and a
    barrier, where it fits there, as CUTLASS's epilogue reuses its
    mainloop's shared memory, so staging costs no occupancy; else in bytes
    of its own. The verifier checks every such reuse.
  - After a barrier, thread `t` takes run `r = round · T + t`. Its
    accumulators, and its elements of every input the output reads one
    apart along the run (a residual, a per-column bias or scale), are
    copied to registers by vector loads; each element is computed through
    the output's expression with the tile's loop variables substituted at
    once; and the run is stored by one vector access per 16 bytes. A run
    is guarded once, at its first element, as validation found runs never
    straddle the output's edge. A load inside a select's branch, which may
    reach outside its tensor, is read per element as before.
  - Code generation copies a vectorized run out of a register-held array
    as it already copied one into it.
  - The tensor-core rule stages every product whose schedule validates
    staged, so tuning sees it too.
- **Reason:** a run's loads and stores are whole 16-byte vectors across
  adjacent lanes, which the memory system moves at its rate. On the RTX
  4060 Ti at 2295 MHz, the sum of kernel medians, main then this:
  - ResNet-50 int8: b1 1.068 → 0.859 ms (−20%), b8 3.932 → 3.039 (−23%),
    b32 13.074 → 10.081 (−23%);
  - ResNet-50 f16: b1 1.303 → 1.089 (−16%), b8 4.091 → 3.155 (−23%);
  - ResNet-50 FP8 b8: 3.992 → 2.982 (−25%);
  - BERT-base b8: int8 5.214 → 4.052 (−22%), FP8 5.360 → 4.853 (−9%),
    f16 6.623 → 6.258 (−6%);
  - GPT-2 f16: b1 s128 1.910 → 1.795 (−6%), b8 s512 33.346 → 33.233.

## D152. Every tensorized product defaults to the 64 by 64 tile

- **Context:** D74 and D135 gave a product the 128 by 128 tensor-core
  tile where its output was ragged against 64 by 64 tiles and filled 32
  large ones, and the 64 by 64 tile otherwise. ResNet-50's convolutions
  have 25088, 6272, 1568 and 392 rows at batch 8, none whole tiles of 128,
  so most took the large tile: 104 blocks of 128 by 128 for the 1568 by
  1024 ones, two waves on 34 SMs of two blocks each. With the output
  staged (D151) the large tile's longer warp tiles no longer pay for its
  fewer blocks.
- **Options:** keep the rule and tune it; or give every product the 64
  by 64 tile and leave the large one to tuning, whose space holds it.
- **Choice:** the 64 by 64 tile, four warps of 2 by 4 `mma` tiles staged
  two steps deep over four stages, for every product.
- **Reason:** forcing it everywhere, the sum of kernel medians on the
  RTX 4060 Ti at 2295 MHz, with the output staged:
  - ResNet-50 int8: b1 0.863 → 0.862 ms, b8 3.040 → 2.855 (−6.1%), b32
    10.079 → 9.960 (−1.2%);
  - ResNet-50 f16: b8 3.156 → 3.063 (−2.9%), b32 12.232 → 12.097
    (−1.1%);
  - GPT-2 f16 b8 s512: 33.085 → 33.051;
  - BERT-base int8, f16 and FP8, and the MLP, whose products already
    took it, unchanged.
  Forcing the large tile instead made every BERT case slower (int8 b8
  4.05 → 4.62 ms, f16 b8 6.25 → 7.55), its grids of 48 blocks too few.
- **Supersedes:** D74's large tile for outputs it fills and D135's
  condition for the small one.

## D153. ptxc quantizes a float model into a QDQ file of the source model

- **Context:** M8 has ptxc calibrate float models itself (#70), where
  D120 and D124 take quantized models from ONNX Runtime's quantizer. The
  result must be checked against that quantizer's on the same data.
- **Options:**
  - a calibration table, per-tensor ranges keyed by value name, applied at
    compile time, as TensorRT's implicit quantization reads one: no file
    other runtimes run, and a table can drift from its model;
  - ptxc's graph exported as a QDQ model: shapes fixed at import and
    ptxc's ops, not the model's, and an exporter for every op;
  - the source `ModelProto` with QDQ pairs and int8 weights inserted, as
    ONNX Runtime's `quantize_static` writes its file.
- **Choice:** `ptxc-quantize` edits the source model as ONNX Runtime's
  QDQ quantizer does with D124's options:
  - the two multiplied inputs and the output of each `Conv`, `MatMul`
    and `Gemm` are quantized, convolutions of a graph input left in
    float, biases in float;
  - every reader of a quantized tensor reads its dequantized values, and
    a quantized graph output keeps its name, its producer renamed;
  - activations are observed on the GPU: their values, found by their
    ONNX names, which import keeps, become extra graph outputs of the
    imported model, run over the calibration batches;
  - a `Calibrator` turns an activation's values into the threshold of
    its symmetric int8 grid; min-max takes the largest magnitude, and
    the scale is the threshold over 127, in f64 and stored in f32;
  - weights are quantized per output channel on their own largest
    magnitudes, along ONNX Runtime's axes (a convolution's first, a
    `MatMul`'s second, a `Gemm`'s by `transB`), rounded by the
    interpreter's `QuantizeLinear`;
  - a channel's weight scale is raised where its bias, summed on the
    grid of the input's scale times the weights' (D124), would overflow
    int32, as ONNX Runtime raises it: BatchNorm folding leaves ResNet-50
    channels whose weights are near 1e-14.
- **Result:** on D120's calibration data, ptxc's int8 ResNet-50 and
  BERT-base have ONNX Runtime's initializers, names and node counts:
  every int8 weight equal, the scales within 2e-6 of its, the GPU's
  maxima rounding against the CPU's.
- **Reason:** QDQ files are what explicit quantization reads, in TensorRT
  and ONNX Runtime alike; written from the source model, the file keeps
  its symbolic dimensions, ops and metadata, so ptxc's calibration can be
  run, and timed, by every runtime, and compared with ONNX Runtime's on
  the same compiler.

## D154. Histogram calibration bins each batch over a range a min-max pass fixes

- **Context:** percentile and entropy calibration (M8, #70) read a
  histogram of each activation's magnitudes. ONNX Runtime gathers every
  batch's values before binning them between their smallest and largest
  magnitudes; TensorRT's histogram calibrator runs the data twice, first
  for each tensor's range, then binning over `[0, range]`.
- **Options:** hold every batch's activations, which for BERT-base at
  batch 32 is several gigabytes on the host; grow the bins as batches
  exceed them, which makes the edges depend on the batches' order; or
  two passes, as TensorRT.
- **Choice:** two passes. `MinMax` finds each activation's range, and a
  histogram of 2048 equal bins over `[0, range]` counts its magnitudes,
  one batch at a time. Percentile calibration, as ONNX Runtime's default,
  takes the lower edge of the first bin at which the cumulative share of
  magnitudes reaches 99.999%.
- **Reason:** memory stays one batch's activations, and the thresholds do
  not depend on the order of the batches. Where an activation takes zero,
  as nearly all do, the bins are ONNX Runtime's: ptxc's percentile
  ResNet-50 and BERT-base equal its files, every weight exactly and the
  activation scales within 2e-6, while their scales sit a median 34%
  below min-max's.

## D155. Entropy calibration follows TensorRT's, as NVIDIA's ModelOpt computes it

- **Context:** M8's third calibrator (#70). ONNX Runtime's
  `quantize_static` gives its entropy calibrator 128 bins and 128
  levels; the search then has one candidate, the whole range, so it
  calibrates as min-max does, and `quantize_static` exposes neither
  number.
- **Options:** ONNX Runtime's entropy search, on signed histograms with
  symmetric windows; or TensorRT's, as NVIDIA's ModelOpt implements it
  (`_compute_amax_entropy`), on histograms of magnitudes.
- **Choice:** TensorRT's. 2048 bins of magnitudes over the range a
  min-max pass fixes (D154), the first bin given the second's count; for
  each clip of 128 to 2048 bins, the clipped histogram with the tail
  folded into its last bin, against the same squeezed into 128 levels and
  spread back over its nonzero bins, by KL divergence; the threshold is
  the upper edge of the clip of least divergence, the larger where two
  tie. Unit tests pin thresholds ModelOpt's function gives on the same
  histograms.
  - For comparison, `ptxc-baselines quantize --method entropy` runs ONNX
    Runtime's `EntropyCalibrater` with 4096 signed bins and 256 levels,
    TensorRT's resolution for each sign, and hands its ranges to
    `quantize_static` as `TensorQuantOverrides`.
- **Reason:** entropy calibration is TensorRT's method, and ModelOpt is
  NVIDIA's reference for it. On D120's data ptxc's thresholds sit a
  median 37% (ResNet-50) and 14% (BERT-base) below min-max's, and 28% and
  3% from ONNX Runtime's signed search's; M8's exit compares their
  accuracy.

## D156. BERT's int8 accuracy is SST-2's, from a fine-tuned BERT-base

- **Context:** M8's exit puts ptxc's calibration within 0.5 points of
  ONNX Runtime's on BERT's int8 accuracy (#70), but the BERT-base the
  suites run is the encoder alone, with no task to be accurate at; D121
  measures its quantized models only by how far they stray from f32.
- **Options:** keep D121's distance and call it the exit's points; or a
  BERT-base fine-tuned on a task with a validation set and its accuracy.
- **Choice:** `textattack/bert-base-uncased-SST-2`, BERT-base fine-tuned
  on GLUE's SST-2 sentiment task, pinned at its revision, scored on
  SST-2's 872 validation sentences.
  - `cargo xtask fetch sst2` downloads GLUE's validation and training
    splits, pinned and checked.
  - `ptxc-baselines sst2` tokenizes the sentences with the model's
    tokenizer, padded to 128 tokens, in parts of eight with their labels;
    calibration reads 64 evenly spaced training sentences.
  - `ptxc check-model bert-sst2` scores ptxc against PyTorch, within 0.2
    points: one sentence of 872 is 0.115.
- **Reason:** accuracy on held-out sentences is the measure the exit's
  points mean, and SST-2's model is BERT-base itself with a two-class
  head, so it exercises the encoder the suites time. The model scores
  92.43% (806 of 872), its card's figure, in PyTorch and in ptxc in f32
  and f16, which pick the same class for every sentence.

## D157. Calibration takes the least squared error, and entropy may not err more than the range

- **Context:** M8's exit (#70) puts ptxc's calibrations within 0.5 points
  of ONNX Runtime's. Measured once, the bound is finer than the noise: two
  min-max files of the SST-2 BERT-base (D156) equal but for float rounding
  disagree on 29 of 872 sentences in ONNX Runtime and 30 in ptxc. Averaged
  over five calibration sets, entropy calibration (D155) missed it on
  BERT by 3.76 points: 79.11% against 82.87%, and min-max's 89.56%.
- **Cause:** divergence counts how many values a clip moves, not how far.
  It clips some layer norms' and GELUs' outputs to 6 to 9% of their range,
  discarding the few large channels BERT relies on. ptxc's thresholds
  there equal ModelOpt's arithmetic within 1e-6, so the method is at
  fault, not its implementation.
- **Options:** min-max for layer norms and GELUs by name, which fits one
  architecture; ONNX Runtime's signed search, which costs ResNet-50 five
  points; or squared error, which weighs a clipped value by its distance
  and reads the same histogram.
- **Choice:**
  - `--method mse`, the default, takes the clip whose int8 grid has the
    least squared error, after ModelOpt's `_compute_amax_mse`. ptxc tries
    bins' upper edges where ModelOpt tries their centres, so the range is
    a candidate and the threshold never errs more than min-max's.
  - `--method entropy` keeps ModelOpt's clip only where its squared error
    is no more than the whole range's, and otherwise takes the range.
  - The exit averages five disjoint calibration sets of 64 inputs, set 0
    being D120's, and is one-sided: ptxc's mean top-1 may be at most 0.5
    points below ONNX Runtime's. This revises the roadmap's bound, which
    a better calibration would fail.
- **Result:** mean top-1 over the five sets, every file run by ptxc; f32
  scores 76.58% and 92.43%. `mse`, which ONNX Runtime lacks, is set
  against its best method, percentile.

  | Model | Method | ptxc | ONNX Runtime | Gap |
  |---|---|---|---|---|
  | ResNet-50 | min-max | 76.01% | 76.06% | -0.05 |
  | ResNet-50 | percentile | 76.40% | 76.25% | +0.14 |
  | ResNet-50 | entropy | 76.01% | 70.59% | +5.42 |
  | ResNet-50 | mse | 76.18% | 76.25% | -0.07 |
  | BERT-base, SST-2 | min-max | 89.56% | 89.38% | +0.18 |
  | BERT-base, SST-2 | percentile | 90.00% | 90.05% | -0.05 |
  | BERT-base, SST-2 | entropy | 89.45% | 82.87% | +6.58 |
  | BERT-base, SST-2 | mse | 91.31% | 90.05% | +1.26 |

- **Reason:** both changes were chosen on inputs in neither the
  calibration sets nor the graded ones, 320 of SST-2's training sentences
  and 320 of ImageNetV2's images, where `mse` left logits nearer f32's
  than min-max and percentile did on all five sets of both models. The
  graded inputs showed the miss and which tensors caused it; the methods
  that answer it were scored on them once, after the code was final.
- **Supersedes:** D155's entropy threshold, where its clip errs more than
  the range.

## D158. Text generation is compared in bf16, with the fastest engine at each length

- **Context:** M9 sets out to generate text as fast as the engines built
  for it. Its targets were estimates until those engines were measured on
  the RTX 4060 Ti (#390).
- **Measured,** with the SM clock locked at 2295 MHz: Qwen3-0.6B, one
  conversation, prompts of 128, 512 and 2048 tokens and 256 tokens written
  after each, reading the prompt and writing timed apart.

  | Engine | Reading 128 / 512 / 2048, ms | Writing after them, tokens a second |
  |---|---|---|
  | TensorRT-LLM 1.3.0 | 9.3 / 18.4 / 77.8 | 187.8 / 184.7 / 164.8 |
  | vLLM 0.35.0 | 7.9 / 18.8 / 77.9 | 189.9 / 182.5 / 162.1 |
  | llama.cpp 1.0.0 | 8.0 / 23.0 / 97.9 | 189.8 / 184.6 / 164.7 |

- **What bounds writing:** each token reads every weight once, 1.19 GB,
  and the keys and values held so far. The memory moves 280 GB a second at
  the 8751 MHz it runs at under load, which allows at most about 229, 222
  and 194 tokens a second. Three engines built apart stop within 2% of
  each other at 82 to 85% of that.
- **Choice:**
  - **bf16 for every engine.** It is the type Qwen3 is published in, and
    the only 16-bit one TensorRT-LLM's attention kernels take: it reads
    the type from the model's `config.json` whatever its `dtype` argument
    asks, and stops at f16.
  - **The fastest of the three at each length** is what ptxc is held to,
    not TensorRT-LLM alone, which vLLM or llama.cpp passes on short
    prompts. M9 passes at 0.95x writing and 0.8x reading at every length;
    the stretch is to pass them all writing, as 15% of the memory's rate
    is unclaimed.
  - **Caches of earlier prompts are off,** and every request writes all its
    tokens, so each engine does the work it is timed for.
- **How:** `ptxc-baselines bench-generation`, in `nix develop .#generation`.
  Each Python engine has a locked environment of its own in
  `baselines/engines/`, as each pins its own PyTorch, behind one worker;
  llama.cpp is timed by its own `llama-bench`. The engines report usage to
  their makers by default, and run here with `DO_NOT_TRACK=1`.

## D159. Qwen3 runs through general rewrites and fusion, not ops of its own

- **Context:** Transformers exports Qwen3-0.6B to 32 basic ONNX ops. ptxc
  compiled them unmodified and correctly, but slowly: at 128 tokens in bf16
  its kernels summed to 98.8 ms, nearly all of it in key and value heads
  copied for each query head, which hid the attention from its fused kernel
  (#391).
- **Options for the rotary embedding,** the one block left in pieces after
  attention and the norms were recognised, `x * cos + rotate_half(x) * sin`:
  - ONNX's opset-23 `RotaryEmbedding` as an op of ptxc's, with a rule that
    matches the written-out form, as ONNX Runtime fuses it: an op to import,
    interpret and lower for one block of one family of models;
  - letting fusion read through slices and concatenations, as XLA's does,
    so the block's own arithmetic becomes one loop.
- **Choice:**
  - **RMS norms** written out in f32 become ONNX's `RMSNormalization`, which
    already lowers with its mean as one chain (D143).
  - **Repeated heads** go: attention over K and V reshaped, expanded and
    reshaped to one copy a query head is grouped-query attention over the
    heads themselves, as ONNX's `Attention` and ONNX Runtime's
    `GroupQueryAttention` take them.
  - **A slice, or a concatenation of two, fuses into the elementwise loop
    reading it.** Not into a group with an anchor: a product's epilogue
    loads its other operands as whole vectors, which a read at an offset
    would break up. An anchor joins a group before any slice does, so no
    product loses its epilogue to one.
  - **A loop holds at most four of them.** Two slices that read one value
    at different elements evaluate it twice, and a chain of such pairs
    doubles at each link; XLA bounds the same growth by the code it emits.
- **Result:** kernels at 128 tokens sum to 7.7 ms, in 454 kernels where
  there were 848. Logits in bf16 lie 0.050 rms from PyTorch's in f32, where
  PyTorch's own bf16 lies 0.079 away, or 0.058 through its fused attention.
  Of the 14 benchmark programs compared, 13 are unchanged to the byte, and
  f32 GPT-2 at batch 8 and 512 tokens takes the same time in two fewer
  kernels.
- **Reason:** the rotary block runs as one kernel without ptxc knowing its
  name, and so does whatever else slices, joins and computes. A rule matches
  one exporter's spelling; fusion does not depend on it.
- **Supersedes:** D82, where slices and concatenations stayed apart from
  elementwise loops.

## D160. A cache is one tensor kept between runs, and a run writes only its new rows

- **Context:** generating a token reads the keys and values of every token
  before it and adds one row to each. Qwen3-0.6B's cache is 114,688 bytes a
  token in bf16: 264 MB at 2,304 tokens. A program returning the grown cache
  as an output would read and write all of it for every token, about 1.9 ms
  at the 280 GB/s the GPU's memory sustains, against the 5.3 ms a token the
  fastest rival takes in all (#392).
- **Options for the graph:**
  - a stateful op, as ONNX Runtime's `GroupQueryAttention` writing its
    present into its past's buffer: every pass and both interpreters must
    then know that an op writes one of its operands;
  - a pure graph, with a note of which input and output are one tensor, as
    XLA's `input_output_alias` and JAX's donated buffers.
- **Options for the write:**
  - a copy the runtime makes after a kernel has computed the new rows: two
    more steps a layer, whose offsets a CUDA graph would have to be patched
    with before each replay;
  - a kernel whose output goes into part of a larger tensor.
- **Choice:**
  - **The graph stays a function.** `State` pairs an input with an output,
    and ONNX's `TensorScatter` is the update between them.
  - **Lowering proves the update safe, or refuses the model.** One linear
    `TensorScatter` must alone read the input and make the output. Every
    other reader then reads the output, so runs after the write, and none
    can find a row replaced beneath it. The error names what broke this.
  - **An output may have a `Destination`,** a larger tensor it is stored
    into from an offset the kernel loads. The kernel loops over the new rows
    alone, and fusion puts what computes them in the same kernel. The offset
    is an ordinary tensor, so a CUDA graph replays unchanged.
  - **A program names the tensors it keeps,** and a second one loaded beside
    the first keeps the same ones: a prompt and a one-token program take
    turns on one cache.
- **Divergence from XLA:** its `dynamic-update-slice` moves an update that
  would pass the end back inside. ptxc drops the rows that fall outside, as
  its whole-tensor `TensorScatter` does, so both lowerings give one answer.
- **Reason:** the oracle for a stateful program is the same graph run as a
  function by the reference interpreter, threading the cache through by
  hand, so in-place writes are tested against something that has none.

## D161. ptxc derives a decoder's cached form from its plain export

- **Context:** writing a token must compute one position, reading a prompt a
  few hundred, and both must read the keys and values already computed
  (#393). A model exported plainly computes every position of its context at
  once, and nothing in it says which of its values are worth keeping.
- **Options:**
  - export with a cache, as Transformers does and ONNX Runtime GenAI's model
    builder writes: past keys and values in, present ones out. Their lengths
    grow by a token a run, so shapes are dynamic, or each length is a
    program of its own; and each exporter spells it its own way;
  - rewrite known models by name, as `vLLM`, `llama.cpp` and TensorRT-LLM
    do: each model's code is written again with a cache;
  - derive it from the plain export.
- **Choice:** `ptxc_graph_opt::cached(graph, chunk)` gives the graph that
  reads `chunk` tokens from a run-time position on. Applied twice, it gives
  the prompt and the one-token program.
  - **The rows wanted of the output are traced back to the inputs,** op by
    op, as Halide's bounds inference traces a region of a consumer to those
    of its producers. Each op says which rows of its operands its own rows
    need, or that it needs them all.
  - **Causal attention is where the trace may need every row.** Its keys and
    values become states (D160), into which a run writes the rows it
    computes. It is the only op with that exception.
  - **Anything else that reads other positions refuses the model,** by the
    name of the value and what it reads: a mean over the sequence, attention
    that sees ahead, a mask given at run time. So a graph that comes out is
    right by construction, not by recognising the architecture.
  - **What constants alone decide is a table,** computed whole when the
    model compiles and read at the run's positions: rotary angles, learned
    positions.
  - **Only the last token's row is computed after the last attention** that
    needs more, so a prompt run's output layer computes one row of the
    151,936-wide logits instead of all of them.
- **Attention's own limit moves:** `Causality::Trailing` hides keys after
  each query where the queries are the last of `nonpad_lengths` keys. ONNX
  has no such mode; it would take a mask of every query and key.
- **Sharing:** `load_beside` compares constants by their bytes, so the
  weights are on the GPU once, whichever programs hold them.
- **Result:** Qwen3-0.6B's plain export gives both programs in 0.3 s. Read
  through its cache in bf16, in runs of 32, 20 and 1 tokens, it matches
  PyTorch's logits of the whole sequence to the tolerance a whole run does.
- **Evidence for each op's rule:** every op the fuzzer generates, on every
  axis a rule covers, computed on the rows the rule names and compared to
  the bit with those rows of the whole output.

## D162. A few queries' keys are shared between warps, up to a run-time length

- **Context:** writing a token attends with one query a head over the whole
  cache (#394). Tensor cores take 16 queries at a time, so the softmax sum
  fell to a thread per row (D112): 16 threads on the GPU, 4.27 ms a layer of
  Qwen3-0.6B at 512 keys, 119 of the token's 126 ms. And every kernel read
  the cache whole, however little of it was filled.
- **Options:**
  - separate stages, as an eager framework runs it: scores, their softmax,
    and the weighted sum, a GEMV each way. Three launches a layer, with the
    scores written out and read back;
  - one query padded to a tile of 16 on tensor cores: 16 times the work and
    still one warp a head;
  - the one pass of D111 with its keys shared between the warps of a block.
- **Choice:** the last, the rule `key_warps`.
  - **A block a row, a warp a share of its keys** on `threadIdx.y`. The
    softmax sum folds: a warp's keys act as one key of its largest logit,
    weighing their sum of exponentials. So each warp makes the pass over its
    own keys, leaves its maximum, sum and weighted sums in shared memory,
    and the first warp adds them up.
  - **The product's depth and the output's elements take turns on the
    lanes.** `Bind` lets a spatial and a reduction loop of one extent share
    a thread axis, as TVM lets loops beside each other; validation accepts
    it only here, where neither runs inside the other. Every lane needs each
    score, so the lanes combine partial products by butterflies
    (`LanePartner::Across`), which leave the sum in all 32 where D106's
    halving leaves it in one.
  - **Keys are taken in tiles,** as FlashAttention-2 folds a block of keys
    at once: the unrolled key loops innermost. A tile's loads overlap, and
    it rescales the sums once. It holds in every softmax sum's lowering; a
    tile of one key is the pass as it was.
  - **`visible` may be loaded** (D119): `nonpad_lengths` becomes the limit
    rather than a bias on the scores, for full and trailing attention. Every
    lowering then skips the keys past it with their loads. The verifier
    takes a loaded integer to agree between threads as far as its position
    does, since a kernel's inputs do not change while it runs.
- **Measured** on the RTX 4060 Ti at a locked 2295 MHz, a layer's attention
  over a cache of 2,304 keys, 16 heads of 128 reading 8 key heads in bf16:
  11, 17 and 40 us with 128, 512 and 2,048 keys filled. At 2,048 the memory
  alone takes 30. With one key a tile it is 14, 23 and 55; with 16 warps
  rather than 32, nearly twice as long; and with both query heads of a key
  head in one block, which halves the loads but leaves 8 blocks, 65 against
  46.
- **The default** is this rule up to 4,096 rows, from a sweep of f32
  attention at 16 to 2,048 keys: at one row it is 10 to 170 times as fast as
  a thread a row, at 4,096 still 1.1 to 1.6 times, and at 12,288 it is 0.5
  to 0.7 times as fast from 64 keys on. The sweep's best warps a row fell from 32 to 4 as the
  rows grew, about 1,024 over the grid, which the default aims for.
- **Reading a prompt gains too:** 128 tokens into that cache took 12.1 ms
  and take 7.5, the tensor-core kernel no longer staging the empty part.

## D163. A decoder's weights are all stored depth-innermost

- **Context:** a one-token program multiplies one row by every weight
  matrix, 1.19 GB for Qwen3-0.6B. ONNX stores them `[K, N]`, so each
  column's elements lie a row apart, and the kernel for one row that
  matches the vendor BLAS (D107) needs them side by side. Everything but
  attention took 12.5 ms a token.
- **Options:**
  - a kernel for one row over `[K, N]` weights, each block summing scaled
    rows: every block writes the whole output, so the partial sums must be
    merged through memory;
  - store the weights `[N, K]` in the one-token program alone, and keep both
    copies on the GPU, 1.19 GB more of its 8;
  - store them `[N, K]` in both programs.
- **Choice:** the last. D148's pass, `StoreWeightsDepthInnermost`, takes
  every product's constant weights in a graph that keeps states (D160). Both
  of a decoder's programs keep them, so they store the same bytes and
  `load_beside` uploads them once (D161). Products in other graphs keep
  ONNX's order.
- **Result:** everything but attention went from 12.5 to 5.9 ms, and reading
  a prompt takes as long as before: tensor-core tiles load either order at
  one speed in 16-bit types (D94).
- **Transposing on the host:** the interpreter, which folds constants (D12),
  took 7 s a program over the weights. The pass uses the reorder
  channels-last constants already go through, made to walk strides rather
  than multi-indices, and a program compiles in 2 to 3 s. Its tests compare
  the rewritten graph's outputs with the original's.

## D164. A replayed program runs its independent kernels at once

- **Context:** a token of Qwen3-0.6B launches 454 kernels, many of them a
  few microseconds long (#394). The captured graph was one chain, so each
  waited for the one before, though a layer's query, key and value products
  need nothing of each other, nor do the norms and rotary embeddings after
  them.
- **Options:**
  - fuse independent products into one kernel, as XLA's horizontal fusion
    does: it needs one kernel shape for all of them, and a split after;
  - several streams with events between them, for eager runs too;
  - record in the graph what each step really waits for, as XLA records its
    command buffers.
- **Choice:** the last.
  - `Program::dependencies` finds the earlier steps whose bytes a step
    conflicts with. Kernels say which parameters they write, which is
    program format 4. It works from the bytes, so no plan of the arena can
    make a replay race.
  - `GraphCapture::record_after` sets what each step follows with
    `cuStreamUpdateCaptureDependencies`, so launches are recorded as they
    were.
  - **The arena is planned by level.** Reusing the bytes of the last step's
    operand had made 423 levels of the 454 steps. A step's level is one past
    the highest it depends on; steps run in level order, and buffers live at
    one level never share a byte. Reuse then only makes a higher level wait
    for a lower one, which it already runs after, so it never deepens the
    graph: 311 levels.
- **Eager runs** keep one stream, in the same order.
- **Result:** a token after 128, 512 and 2,048 went from 5.34, 5.50 and
  6.15 ms to 5.20, 5.36 and 6.01 on the RTX 4060 Ti at a locked 2295 MHz.
  ResNet-50's, BERT-base's and GPT-2's arenas at a batch of 8 still take no
  more than the most bytes live at once.
- **Other models,** all of #394 against the tree before it: BERT-base is 4
  to 10% faster at a batch of 1, 2 to 3% at 8 and up to 1.5% at 32, ResNet-50
  up to 2% and GPT-2 unchanged. Nothing is slower by more than 0.2%.

## D165. Attention swizzles the tiles it stages

- **Context:** the tensor-core attention kernel (D116) staged Q, K and V
  row-major. The eight rows an `ldmatrix` reads of a 128-deep tile lie 256
  bytes apart, so they fall in the same shared-memory banks and are read one
  after another. The matrix products' tiles have been swizzled since D66.
- **Choice:** the rule swizzles each staged tile by its row length, as
  FlashAttention-2's layouts do, with the products' own helper.
- **Reason:** the rows an `ldmatrix` reads fall in different banks. In
  development timings every shape tried of Qwen3-0.6B, GPT-2 and BERT-base
  was faster at every step of keys and number of stages, long prompts most,
  with the outputs unchanged.

## D166. A pipeline's stages count only the tiles staged at its loop

- **Context:** the stages a pipelined loop gets are as many as fit shared
  memory. The count took every staged tile as one a stage repeats, but
  attention stages Q once, outside the steps over the keys (D145). For heads
  128 wide, whose Q takes 16 KiB and each step of 32 keys as much, it found
  32 KiB a stage and gave the steps one stage, so every step waited for its
  own copies.
- **Choice:** a stage is the tiles staged at the pipelined loop, beside one
  copy of those staged elsewhere. Such heads get their two stages in the 48
  KiB a block may have. Products stage both operands at one loop, so theirs
  are as they were.
- **Reason:** the next step's keys load while this step's multiply. In
  development timings Qwen3-0.6B's attention was faster at every prompt
  length tried. Steps of 64 keys, which fit once, were faster on short
  prompts and slower on long ones, so the default keeps 32.

## D167. Attention's default tiles are the largest that fit shared memory

- **Context:** the default took four warps and 32 keys a step wherever they
  divided the queries and keys (D116). For heads of 256 and wider, Gemma's
  among them, those tiles take 64 KiB of the 48 a block may have, so the
  schedule failed to validate and the model to compile.
- **Options:** opt in to more shared memory, up to 99 KiB a block, for one
  block an SM; or smaller tiles.
- **Choice:** smaller tiles: the most warps, and for them the longest step
  of keys, whose tiles fit. Heads whose smallest tiles do not, those of
  1,024, leave the rule to the ones on CUDA cores.
- **Reason:** in development timings of heads of 256, four warps and 16
  keys, the choice, beat two warps with 16 or 32. Heads of 512 fit one warp
  and 16 keys alone.

## D168. A prompt is read by the cheapest mix of fixed chunks

- **Context:** a prompt program reads a fixed number of tokens a run (D3,
  D161). One of 2,048 computes 1,920 fillers for a prompt of 128; one of 128
  reads a prompt of 2,048 in 16 runs, which keeps fewer blocks on the GPU at
  once and computes an output row in each (#395).
- **Options:**
  - one chunk of a middling size, slow at both ends;
  - a size chosen by the user, who must then know the prompts to come;
  - dynamic shapes, as TensorRT-LLM's one engine takes any length;
  - several programs, each prompt read by a mix of them.
- **Choice:** the last. `Decoder` holds programs of different chunks beside
  each other, one of them a single token's, on one cache and one copy of the
  weights on the GPU.
  - **`decoder_programs` compiles chunks of 1, 128, 512 and 2,048 tokens,**
    those the context has room for. Each prompt chunk is four times the one
    before: closer sizes would waste less filler, but each is one more
    program to compile and hold.
  - **The mix is planned by dynamic programming** over the tokens left:
    each run costs its chunk, filler included, and a fixed overhead of 128
    tokens' worth, which orders the mixes of Qwen3-0.6B tried as their
    timings do. An estimate rather than a timing, so one prompt always takes
    the same runs and gives the same logits.
  - **Only the last run has filler,** since a run short of its chunk ends
    the plan. No run may reach past the context, so near its end shorter
    ones finish.
- **Cost:** a program adds its own kernels and arena on the GPU, and its
  copy of the weights in host memory.

## D169. Programs that share tensors are loaded together, and keep no host copy of them

- **Context:** `load_beside` loaded one program next to another already
  loaded, comparing their constants by their bytes (D161). So each loaded
  program kept its constants in host memory in case another came, and a
  language model's four programs (D168) kept four copies of its weights.
- **Options:**
  - keep a cryptographic hash of each constant rather than its bytes, for
    one more dependency;
  - have the compiler place every program's constants in one shared blob,
    which a program file of its own cannot refer to;
  - load the programs that share tensors in one call, which has all their
    bytes to compare while it runs.
- **Choice:** the last. `load_together` replaces `load_beside`, and every
  loaded program holds a `Program<Detached>`, a type without constants, so
  none can keep them by accident.
- **Cost:** which programs share tensors must be known when the first is
  loaded. Until then each compiled `Program` still holds its own copy.

## D170. A weights-only model keeps its scales per output channel, in its own float type

- **Context:** a language model writes a token by reading every weight once,
  so its speed is set by its weights' bytes. Calibrated int8 (D153) also
  quantizes what the model computes, which costs accuracy and needs
  calibration data. M9 also wants models whose weights alone are quantized.
- **Options, for the scales of int8 weights:**
  - one for each block of 32, as llama.cpp's Q8_0 has, the most accurate,
    whose products must dequantize inside their sums;
  - one for each output channel, which a product can apply to its result.
- **Choice:** per output channel. Int8 has levels to spare for a whole
  channel, and a scale outside the sum leaves the product as it is.
  - **What is quantized:** the matrices `MatMul`s multiply and embeddings, if
    every reader wants scales along the same axis. An embedding that is also
    the output layer does: a token's row is an output channel. Convolutions
    and `Gemm`s stay in float.
  - **Scales are of the weights' type,** since ONNX gives the values
    `DequantizeLinear` reads back its scale's type, so a bf16 model stays in
    bf16. Each is rounded up, so no weight is clipped.
- **Cost:** f16 and bf16 models need opset 19, the first whose
  `DequantizeLinear` takes their scales.

## D171. A product by dequantized int8 weights is scaled after its sums

- **Context:** a weights-only model (D170) reads its int8 weights through a
  `DequantizeLinear`. Run as written, that writes every weight in bf16 to
  memory and reads it again, more traffic than bf16 weights cost.
- **Options:**
  - dequantize each weight as the product loads it;
  - a quantized product of a float operand, a new op in every stage;
  - multiply by the integers and scale each output channel's sum.
- **Choice:** the last, as rewrites into ops ptxc already has:
  `MatMul(x, Cast(w)) * scales`. One multiplication for each sum replaces one
  for each weight, and the scale joins the product's epilogue.
  - **An embedding** gathers its int8 rows and their scales, then multiplies.
    A tied output layer, its transpose, scales each token's sum.
  - **Only f32 and bf16 products** are rewritten. An unscaled sum is up to
    127 weights' scales larger than the product, which f16's range may not
    hold, so an f16 model dequantizes its weights at run time.
- **Cost:** the product is rounded before its scale as well as after it. The
  weights are no longer rounded, as int8 is exact in bf16.

## D172. A staged tile widens its input's bytes as it is filled

- **Context:** a bf16 product by int8 weights (D171) casts each weight to
  bf16 as it loads it. An `mma` takes both operands in one type, and
  `cp.async` and `ldmatrix` move elements without converting them.
- **Options:**
  - a kernel before the product that writes the weights in bf16: the traffic
    D171 avoids;
  - a tile of bytes, converted in registers after each load. `ldmatrix`
    moves 16-bit elements, so the bytes arrive in pairs, in an order the
    stored weights would have to be permuted for;
  - a tile of bf16, converted as it is filled.
- **Choice:** the third, as a schedule step, `Primitive::Widen`. The
  definition keeps its cast; the step says where it happens, as
  `CacheRead` says where a load does.
  - `ComputeDef::widened_dtype` finds the type: every load of the tensor is
    cast to it, and it is a float type, so it holds each byte exactly.
  - A thread fills a widened tile 8 elements at once, or 4: their bytes
    loaded into registers as one access, cast there, and stored as another.
    Codegen casts an 8-bit integer to f16 or bf16 through f32, which holds
    it exactly, where a wider integer is first rounded to odd.
  - The tensor-core rule widens each operand stored narrower than its
    instruction's multiplicands. Swizzles, stages and `ldmatrix` rows are
    those of a bf16 tile.
  - A pipelined step loads the bytes of the step `S - 1` ahead before its
    `mma`s, keeps them in registers, and casts and stores them after. The
    slot they go to is read only past the next barrier, so storing late is
    as safe as storing early, and no thread waits on memory between its
    load and its store. Splitting the fills before the loop the same way
    gained nothing, so they load and store at once.
- **Cost:** a widened tile takes the shared memory of its float type, and a
  register for every 4 bytes a thread carries across a step; a loop that is
  not pipelined still waits for its bytes.

## D173. Quantized Qwen3 is scored against PyTorch's bf16 perplexity

- **Context:** M9's exit holds bf16 Qwen3's perplexity within 0.5% of
  PyTorch's and publishes what int8 and int4 weights lose (#396). PyTorch
  runs no form of ptxc's weights-only files.
- **Options:**
  - for the windows: D123's 1024 tokens; or longer ones, as Qwen3's context
    is 40,960;
  - for a quantized model's reference: ONNX Runtime on the same file, which
    has no bf16 `DequantizeLinear` on the CPU; or PyTorch's bf16 model.
- **Choice:**
  - D123's text and windows, tokenized by Qwen3's own tokenizer: 292 whole
    windows, the last 70 tokens dropped.
  - Every form is scored against the float export it was made from, in
    PyTorch. A weights-only model must stay within 1% of it.
- **Reason:** one reference for all forms makes each difference what
  quantizing cost, the number M9 publishes. That the kernels compute a
  quantized model rightly is checked apart, against its weights dequantized
  first (D171). The 1% catches a quantizer or a rewrite that went wrong; it
  is not a claim about the loss.

## D174. 4-bit integers are a type, and whole-byte storage is another

- **Context:** int4 weights take half the bytes of int8 ones, two elements to
  a byte. Every size in ptxc was a count of elements times whole bytes each.
- **Options:**
  - `i8` tensors of half the length, with the packing known only to the ops
    that read them: no pass, interpreter or importer could check such a
    tensor, and each new reader would learn the packing again;
  - `DType::I4` with sizes rounded up to a byte an element, packed only in
    kernels: the sizes would be wrong wherever memory is planned;
  - `DType::I4` with sizes in bits, and a second type for the elements
    that must fill whole bytes.
- **Choice:** the third.
  - `DType::bits` replaces the size of an element in bytes, and
    `ElementCount::in_bytes` rounds a tensor's packed bits up to a byte, as
    ONNX pads an odd count.
  - `ByteDType` is a `DType` whose elements fill whole bytes, and only it has
    an `element_size`. Buffers, tiles and what a kernel writes are typed by
    it, so code that addresses elements one by one cannot be handed a 4-bit
    type. MLIR's narrow-type emulation and XLA draw the same line, by
    rewriting such accesses late; here the compiler refuses the mistake.
  - A host tensor holds one `I4` a byte, as an XLA literal does, and packs
    them where it meets a file or a device: the first element in the low
    half, as ONNX orders them.
  - A kernel's buffer of them holds the pairs as `i8`s, and lowering turns a
    load into `ValueExpr::Int4`, one half of a loaded pair. Schedules work on
    elements, and the PTX writer on bytes; only lowering knows both. A
    widened tile (D172) takes eight at once: one word loaded, its elements
    unpacked and cast in registers, and one vector stored.
  - 4-bit integers are storage only, as FP8 is: they reach arithmetic through
    `Cast`, and ONNX's arithmetic ops take none either.
- **Limit:** kernels never write 4-bit elements, since two threads would
  share a byte. Lowering refuses a node computing them by its type, as a
  `ComputeDef` does such an output.
- **Supersedes:** D5's rejection of `INT4` at import. `UINT4` is still
  rejected.

## D175. Block scales are a third granularity, in one shared list

- **Context:** a 4-bit grid has 15 steps, too few for one scale to serve a
  whole row of weights. Quantizers give every few dozen neighbours a scale of
  their own, which ONNX writes as `block_size` (opset 21).
- **Options:**
  - blocks of 32, as llama.cpp fixes them;
  - a reshape to `[rows, blocks, 32]` and a scale for each index of the first
    two axes, with ops ptxc already has: it needs the axis to divide evenly,
    and hides from every pass that the result is a dequantized matrix;
  - a granularity of its own, with a block of any size along any axis.
- **Choice:** the third, `Granularity::PerBlock`.
  - Its maps are in ONNX's order: the tensor's shape, with the blocked axis
    counted in blocks and the last block short where the size does not
    divide it. `Granularity::maps_shape` gives that shape to the type rule,
    the importer, the interpreter and lowering.
  - The maps sit behind one `Arc`. Passes clone a node's attributes, and a
    model of 4-bit weights has millions of maps.
  - Lowering reads them as tables (D46), indexed by `floordiv(i, block)`
    along the blocked axis.
- **Limit:** quantized products and convolutions refuse block maps, since a
  scale that changes inside a sum cannot rescale the sum. A rewrite whose op
  the type rule refuses does not apply, so such a product reads its weights
  through the dequantization.
- **Supersedes:** D33's blocked quantization, unsupported at import.

## D176. Int4 weights are rounded by GPTQ, on the scale of least error in each block

- **Context:** int4 has 15 steps, so rounding each weight to the nearest one
  costs a language model far more than int8 does (D170). Qwen3-0.6B's
  perplexity rises 14% with a scale for each 32 weights.
- **Options, by that rise:**
  - a zero point for each block, or a scale chosen by how large each input
    is on calibration data: 7 to 9%;
  - GPTQ: weights rounded one input at a time, those left making up for each
    miss as far as the inputs seen go together: 3 to 4%.
- **Choice:** GPTQ, on symmetric grids with a scale for each 32 inputs of an
  output channel. Zero points gained nothing once GPTQ rounds.
  - **The factor:** the moments `H = xᵀx` are factored as `V Vᵀ` with `V`
    upper triangular. Each weight then has an error term of its own, known as
    soon as it is rounded. GPTQ takes the same steps from a factor of `H`'s
    inverse, whose terms are not the block's error.
  - **Scales:** each block is rounded on nine scales, from the one that clips
    nothing to 0.6 of it, and keeps the one of least error.
  - **Embeddings,** and an output layer that shares the table, stay in int8:
    a lookup multiplies by nothing, so there is nothing to round it for.
- **Limit:** moments must count every token alike, each input over its own
  length. In one of Qwen3's layers the first token of a text is so large that
  it makes up 99.9% of the plain sums, and the matrix is rounded for it
  alone. With plain sums, scales of least error do no better than GPTQ's.
- **Measured:** as means of four roundings with dampings from 0.008 to
  0.0125, since one rounding differs from the next by 0.2 to 0.4%. Negative
  scales, which reach a step further, and 21 scales instead of nine gained
  nothing past that. The windows scored are from the half of WikiText-2's
  test split not calibrated on, so choices were made on the text they are
  reported on.
- **Cost:** a model needs opset 21, and calibration data.

## D177. A widened tile holds what its operand computes

- **Context:** a product by int4 weights multiplies each by its block's scale
  before it sums them. D171 scales the sums instead, which needs one scale
  for a whole column. A widened tile (D172) could only convert its input's
  type as it was filled.
- **Options:**
  - a kernel before the product that writes the weights in bf16: four times
    the traffic of reading them once;
  - sum each block apart in integers or bf16 and scale the partial sums. A
    tensor-core step is 16 deep and a block 32, so every accumulator would be
    scaled and added again every other step;
  - scale each weight as its tile is filled.
- **Choice:** the third. `ComputeDef::widened_read` finds what each element
  of a tensor is read as: the largest expression around its load that has
  one value for each element, so all else in it is placed by the tensor's
  own axes. `Primitive::Widen` makes the tile hold that, as Halide's
  `compute_at` stores a stage's values at the loop that needs them, and
  loads of the rest of the kernel, `ldmatrix` among them, are as they were.
  - A fill loads a run's bytes and, beside them, what else its elements are
    read with: one scale where the run lies in one block, or one for each
    element.
  - A pipelined step loads the scales with the bytes and applies them once
    its `mma`s have run, so no thread waits for either.
  - The rules for products take an operand a tile may hold so as they take a
    plain load. On CUDA cores, whose tiles need no one type, only an operand
    read with another input's elements is widened.
  - The partitioner inlines a dequantize of small integers into a product as
    it does a cast, unless a zero point is not 0. A decoder's weights are
    stored depth innermost with their scales in the same order (D163), so a
    column's weights and its scales are each read in one run.
- **Limit:** the expression must be 0 where everything it loads is, since a
  tile holds zeros where it overhangs its input. A zero point written as a
  constant is not; one read from a table is.
- **Supersedes:** D172's rule that a widened tile holds its input's elements
  cast to a float.

## D178. Block scales are stored in 16 bits where those hold them

- **Context:** a grid's scales and zero points became f32 and `i32` tables
  (D46). For a scale per channel their size is nothing. A scale for every 32
  int4 weights adds 8 bytes of tables to 16 of weights, and a kernel that
  reads each weight once is bound by the bytes it reads.
- **Choice:** the table of a blocked grid is bf16 or f16 if that type holds
  every scale exactly, and f32 otherwise. A grid whose zero points are all 0
  has no table of them, and `DequantizeLinear` subtracts nothing. Int4 then
  takes 4.5 bits a weight.
  - The type follows from the scales, not from the model's: no result
    changes, and a file with f32 scales that bf16 happens to hold gains as
    much. The scales `ptxc quantize` writes for an f16 or bf16 model are ones
    its type holds (D176).
- **Limit:** scales per channel stay f32: their tables are too small for the
  bytes to matter.

## D179. Registers can hold an input that is not staged, as it is read

- **Context:** a product of one row reads each weight once, so staging the
  weights in shared memory only adds a copy (D107). Read one at a time, eight
  int4 weights cost a thread eight loads of a byte, each half unused, and
  eight loads of the one scale they share.
- **Options:** an operation of the kernel that unpacks a word, for this
  product alone; codegen merging adjacent loads into one, as LLVM's
  load-store vectorizer does; or `CacheLocal` (D97) without a shared tile.
- **Choice:** `CacheLocal` also takes an input that is not staged. The copy is
  then from the input itself, in runs of 16, 8 or 4 bytes, and the registers
  hold what each element is read as, by the expression a widened tile holds
  (D177). A run's weights are one load, and so is their scale.
  - A copy whose padding is not 0, or whose runs do not fit the input's rows,
    moves one element at a time and checks each one's bounds.
  - A stage of a chain does not take it, since what it reads may be another
    stage's region, which has no layout to load a run from.
  - Where every read casts an element to `f32`, the registers hold the `f32`,
    of `f16` and `bf16` inputs too. A shared tile holds the narrower type, to
    spend fewer bytes; a register is 32 bits either way, and two elements
    packed into one were unpacked and converted again at each use.
- **Reason:** the schedule says how many elements a thread takes and where, so
  the tuner and the rules can weigh it, and the runs of a widened tile's fill
  are the same code. Merging loads in codegen would have to rediscover that the
  loads are adjacent and aligned after their bounds checks are in place.
- **Divergence:** TVM's `cache_read` copies elements as they are stored. Here
  they are converted once on the way in, so each partial that reads a weight
  does not convert it again.

## D180. A lane of a one-row product reads int4 weights a word at a time

- **Context:** a decoder writing a token multiplies one row by every weight
  it has, so its speed is bound by the bytes read. On `warp_gemv` (D107) each
  lane reads one weight a step, so with int4 two lanes load the same byte and
  every lane loads a scale for each weight.
- **Choice:** where the right operand's elements share bytes, each lane takes
  a 32-bit word of them in a step, eight int4 weights, and holds them in
  registers already scaled (D179). The left operand's eight elements are held
  too, 16 bytes of bf16 in one load. Eight weights then take three loads: the
  word, its scale, and the activations.
  - It applies where the depth is whole words, at least one for each lane. A
    shorter column keeps one element a lane.
  - Other types keep one element a step. Whether they gain from a word a lane
    is a measurement still to make: D107 measured the elements loaded one at a
    time, which `cache_local` no longer needs.
- **Reason:** 32 lanes of consecutive words are one 128-byte cache line, the
  access the hardware merges best, and a block of 32 weights is four lanes.
- **Limit:** the word is not a knob. One more would change the points that
  tuning records hold for this rule, for a choice with one good answer.

## D181. Int4 weights may cost Qwen3 5% of its perplexity

- **Context:** D173 holds a weights-only model within 1% of the float
  model's perplexity, a bound chosen for int8. Int4 costs more however well
  it is rounded (D176).
- **Options:** the 1% of int8, which no int4 rounding tried here meets; no
  bound, only a published number; or a bound of its own.
- **Choice:** 5%, on the text and windows of D173. The weights are rounded
  for 128 windows spread over WikiText-2's training split, so none of the
  text scored is text they were rounded for.
- **Reason:** GPTQ cost 3 to 4% in trials and rounding each weight to its
  nearest step 14%, so 5% catches a quantizer that stopped making up for its
  misses. As in D173, it is not a claim about the loss.

## D182. What int8 weights multiply is quantized by SmoothQuant, a scale for each input

- **Context:** a product by int8 weights alone (D170) computes in bf16. The
  tensor cores multiply int8 by int8 faster, which is what reading a prompt
  is bound by. M8's calibrators give a value one scale (D153). A language
  model's values have a few inputs far larger than the rest, so on one scale
  the rest round to nothing: on a sample of WikiText-2, Qwen3-0.6B's
  perplexity doubles at the range's scale and rises more than a third at the
  scale of least error.
- **Options:**
  - a scale for each token, found as the model runs: another pass over every
    value before it can be rounded, and still a loss of more than 2% on the
    sample;
  - SmoothQuant: each input is divided by a factor its weights are
    multiplied by, so that inputs of all sizes reach about as far.
- **Choice:** SmoothQuant, as `ptxc quantize --method smooth-quant`.
  - **Factors** are `peak^0.8 / weights^0.2`. 0.8 lost least of 0.5 to 0.9.
    Matrices that multiply one value share its factors, so they read one
    int8 copy of it.
  - **No multiplication is added.** SmoothQuant folds its factors into the
    layer before; ptxc quantizes the value on a scale for each input,
    factor and step in one, and reads it back on the one scale the
    factors leave. ONNX says so with a `QuantizeLinear` along an axis and a
    `DequantizeLinear` without one. The rounding joins the kernel that
    computes the value, and QDQ folding makes the product a `QMatMul`.
  - **What is quantized** is the products' inputs. Their results, the
    embeddings and an output layer that shares their table stay as D170 has
    them, and attention in float.
- **Calibration** runs on the GPU as part of the model, twice: for each
  input's largest magnitude, then for what the grids that gives lose (D183).

## D183. A value stays in float where int8 loses more than 0.15% of it

- **Context:** even smoothed (D182), some values do not fit int8. The input
  of each of Qwen3's `down_proj`s, a product of two values, has peaks that
  smoothing leaves far above the rest. In int8 those 28 products cost more
  than 2% of perplexity on the sample, and the other 168 a tenth of one.
- **Options:** name the layers to leave out, as recipes for one family of
  models do; score the model with each one left out, a run of the
  calibration data for every value; or measure each value's own rounding.
- **Choice:** the last. A value's rounding error is measured in the steps its
  weights read it in, as each token's squared error over its squared length,
  the inverse of the signal-to-noise ratio ONNX Runtime's quantization
  debugger reports. It stays in float where the mean over the calibration
  tokens is more than 0.0015, beside weights that are in int8 all the same.
- **Reason:** `down_proj`'s errors were all above the limit on the sample
  and nearly all others below it. Limits from 0.0005 to 0.002 score alike
  there, and at 0.003 the loss begins. Tokens count alike because a text's
  first one can outweigh all the rest (D176), and it is the rest that int8
  rounds away.
- **Accuracy:** the model is held within int8 weights' 1% of the float
  model's perplexity (D173), a bound set before it was measured on the test
  split.

## D184. ptxc reads a model's tokenizer itself, and scans for its pattern

- **Context:** `ptxc chat` turns text into tokens and back. Python lives only
  in `baselines/`, so it cannot be Hugging Face's `tokenizers` for Python.
- **Options:**
  - the `tokenizers` crate: every kind of tokenizer, with a C regex library
    and a large tree of dependencies, for the one kind ptxc's language model
    uses;
  - a tokenizer of ptxc's own, for byte-level BPE.
- **Choice:** the second, as `ptxc-tokenizer`. It reads the `tokenizer.json`
  a model comes with, and refuses a file whose parts are of another kind
  rather than read it nearly right.
  - **Splitting:** the pattern in the file is compared with the one ptxc
    knows, and text is split by a scan that finds the same pieces. A general
    regex engine would have to look ahead for this one pattern.
  - **Unicode's tables,** for NFC and for which characters are letters and
    numbers, come from two small crates.
  - **Added tokens** such as `<|im_end|>` are not looked for in text:
    `tokenizers` finds them, so there a message can end its own turn. The
    code that lays out a conversation asks for them by name.
- **Proof:** the tokens of WikiText-2's test split are Hugging Face's, every
  one, and the text decoded from them is the split's. A small tokenizer cut
  from Qwen3's covers each way the pattern gives way to the next in the
  tests that need no download.

## D185. `ptxc chat` lays out Qwen3's conversations itself and reads each whole

- **Context:** a model's chat format comes as a Jinja template beside its
  tokenizer. Before each reply the conversation has to be in the cache as
  that template writes it, and Qwen3's leaves the thoughts out of past
  replies, so what the cache holds after a reply is not how the next prompt
  goes on.
- **Choice:**
  - **The layout is code,** Qwen3's turns between `<|im_start|>` and
    `<|im_end|>`, not a Jinja interpreter for one template. A model whose
    tokenizer lacks those marks is refused.
  - **Every prompt is the whole conversation.** `Decoder::read_whole` keeps
    the tokens it shares with what the cache holds and reads the rest, as
    llama.cpp's prompt cache does. Dropping thoughts and forgetting old
    messages need no code of their own in the cache.
  - **The oldest exchanges are forgotten** when a prompt would leave a reply
    fewer than 512 positions. The system message never is.

## D186. A greedy token may differ from PyTorch's where bf16's rounding can swap them

- **Context:** Qwen3's greedy replies are checked against PyTorch's in bf16.
  Between 16 and 32, where its highest logits are, bf16's steps are 0.125, so
  the likeliest tokens often tie or nearly do, and two correct programs pick
  different ones. PyTorch's own replies on the CPU and on the GPU part ways in
  half of the eight conversations.
- **Choice:**
  - **PyTorch's reply is read whichever token ptxc finds likeliest,** so every
    token of it is compared, not only those before a first difference.
  - **A difference passes if PyTorch's logits of the two tokens are at most
    two steps of bf16 apart.** Rounding moves each logit by up to half a step,
    and four are compared, two of each program's. That is stricter than bf16's
    relative tolerance, which is about three steps there.
- **Evidence:** of the 461 tokens ptxc finds 458 likeliest, and the others are
  0, 1 and 2 steps below. Against the same model in f32, the errors of ptxc's
  five highest logits average 0.068, and PyTorch's 0.085.
- **Rejected:** requiring equal tokens, which PyTorch does not meet against
  itself; comparing the replies as text up to their first difference, which
  leaves the rest unchecked.

## D187. A lane of shared attention holds its query and loads runs of each key

- **Context:** in `key_warps` (D162) a lane read one element a load, a bf16
  key's depth and value's elements 32 apart, and read its share of the query
  again for every tile of keys. The kernel is bound by its instructions, and
  most of them were those loads, their addresses and their casts.
- **Choice:** a lane's share of the depth and of the elements is adjacent
  elements, copied into registers in loads of up to 16 bytes (D179). For
  Qwen3's heads a share is one load of 8 bytes. The query's is held across
  all the keys.
  - **It applies to attention alone:** a query and a key multiplied over one
    axis, each loaded once, with adjacent elements adjacent in memory. Any
    other softmax sum, or one whose shares are uneven, keeps one element a
    load.
  - **`CacheLocal` is allowed in a softmax sum,** which refused it when
    registers could only hold a shared tile. On tensor cores it stays refused:
    an `mma` reads its fragments from the tile.
- **Limit:** the share is not a knob, for D180's reason: tuning records hold
  this rule's points, and the fewest loads are the good answer.

## D188. A transpose that moves only axes of length 1 shares its input's buffer

- **Context:** a decoder reading one token still ran the transposes that
  split and merge attention's heads. Their sequence axis has length 1 there,
  so each kernel copied its input in the same order.
- **Choice:** a group that is one transpose lowers to a view, as a reshape
  does (D131), where the axes longer than 1 are stored in the same order
  before and after. The order is that of the tensors' layouts, so a
  transpose of a channels-last tensor to its stored order is a view too.
- **Rejected:** rewriting such a transpose to a reshape in the graph, as
  XLA's algebraic simplifier makes it a bitcast. Fusion inlines a transpose
  into the reads of elementwise ops and never a reshape (D82), so the
  rewrite would take apart the groups that hold one.
