# Roadmap

Each milestone ends with a demo that can be run and exit criteria that are
measured, not asserted. README numbers change only at milestones, from
committed code. v0.1.0 followed M6, v0.2.0 M7 and v0.3.0 M8; v0.4.0 will
follow M9.

The percentage targets for M3 to M6 are goals to calibrate against once M2
gives us real measurements. They will be revised in DECISIONS.md, with the
reason, rather than quietly lowered.

## M0: Plan and skeleton (this commit)

- The docs in `docs/`, a workspace of stub crates, lints, toolchain pin,
  flake.
- **Exit:**
  - `cargo build`, `cargo test`, `cargo clippy --all-targets` and
    `cargo doc` pass with zero warnings;
  - the flake provides protoc, uv and ptxas.

## M1: Frontend and reference interpreter

**Demo:** `ptxc conformance --backend interp` runs the ONNX backend node
tests and writes `report.json` and `report.md`. Every test is counted as
passed, failed, or unsupported (with the reason: op, dtype, attribute,
opset, control flow).

**Tasks**

1. **core: types.** `DType`, `Dim`, `Shape`, `Rank`, `Axis`, the size
   newtypes, `define_index!` and `IndexVec`, `HostTensor`, `QuantParams`.
2. **core: float formats.** One `FloatFormat` description and one encoder and
   decoder for f16, bf16, E4M3FN and E5M2, following ONNX's saturating and
   non-saturating cast rules. Exhaustive tests:
   - every encoding decodes and re-encodes to itself;
   - every f32 encodes to the nearest representable value, ties to even
     (all 2³² inputs; a release-mode, `#[ignore]` test).
3. **onnx-proto.** Pin an `onnx.proto` version and write `cargo xtask proto`.
   Commit the generated code. CI fails if regenerating changes it.
4. **xtask fetch.** Download the ONNX node tests at the pinned tag into
   `data/onnx/<tag>/node/`, and check a recorded SHA-256 of the archive.
5. **graph: IR.** Arenas, `Value`/`Node`, `Rewriter`, the verifier, and
   topological traversal.
6. **graph: ops.** The `Op` enum and `TypeRule` for the v0.1.0 op families:
   elementwise, activation, matmul, conv, pool, reduce, norm, shape, gather,
   quant.
7. **graph: text format.** Printer and parser, with round-trip tests.
8. **onnx: import.** Model-level import, tensor import (raw, typed fields,
   external data), the typed attribute reader, opset dispatch, and one
   importer file per family. Typed `ImportError`s.
9. **interp.** One evaluator file per family; the numerics in `numeric.rs`;
   exact quantize and dequantize.
10. **testkit.** `Tolerance` per dtype and the mismatch report, the
    `PTXC_BLESS` golden helper, and the ONNX test-case loader.
11. **cli.** `ptxc conformance` with JSON and Markdown reports.
12. **baselines.** A uv project with `onnxruntime` pinned, and a script that
    caches ORT outputs for any model and input set (used by M2's fuzzer and
    M4's checks).

**Exit criteria**

- Every node test whose ops and dtypes are in the v0.1.0 set passes on the
  interpreter, at the suite's own tolerance (rtol 1e-3, atol 1e-7).
- Every test outside the set is reported as unsupported with a specific
  reason. The list of unsupported tests is reviewed and recorded in
  DECISIONS.md.
- MLP, ResNet-50, BERT-base and GPT-2 (exported by `baselines/`) all import.
  The interpreter's ResNet-50 output matches ORT on 16 images.
- Graph-IR text round-trips for every node test model.

## M2: Naive GPU code generation, correct on everything

**Demo:** `ptxc conformance --backend gpu` passes everything the interpreter
passes, and `ptxc fuzz --backend gpu --cases 10000` finds no mismatch. MLP
runs end to end on the GPU from the CLI.

**Tasks**

1. **target.** `SmVersion`, `PtxIsaVersion`, the limits, an sm_89 preset,
   and the mma table (empty until M3).
2. **cuda.**
   - dlopen loader and function table.
   - `CudaError`.
   - Device, primary context, module, memory, stream, event, launch builder.
   - A GPU smoke test running a hand-written PTX vector add.
3. **loop: expressions.** The hash-consed `ExprArena` and the simplifier,
   with property tests against direct evaluation.
4. **loop: compute and schedule.** `ComputeDef`, then `Schedule<Open>` with
   split, reorder, fuse, bind, unroll and vectorize; `validate`; lowering to
   `LoweredKernel`; the verifier; the text printer.
5. **loop: interpreter.** Lockstep execution between barriers, memory
   spaces, and the race detector.
6. **lower.** One `ComputeDef` per op family. Each op is its own group, from
   a trivial partitioner.
7. **schedule.** Default rules: injective (flatten, then bind to blocks and
   threads) and reduction (one block per output row, tree reduction in shared
   memory).
8. **codegen.** The AST, instruction selection for expressions, memory and
   control flow, and the printer. Every module is checked by ptxas in tests.
9. **program and compiler.** The `Program` format, the
   `Compilation<S>` pipeline with no graph optimisation yet, and a trivial
   memory plan (one allocation per buffer).
10. **runtime.** Load, `Executor<Eager>`, and `Evaluate`.
11. **testkit: generator.** The seeded random graph generator over the v0.1.0 op
    set and the shrinker.
12. **cli.** `ptxc compile`, `ptxc run`, `ptxc fuzz` and
    `ptxc conformance --backend gpu`.
13. **xtask check-deps.** Enforce the dependency rules in ARCHITECTURE.md.

**Exit criteria**

- GPU conformance equals interpreter conformance, test for test.
- 10,000 fuzz cases (seeds recorded) with no mismatch against the
  interpreter, and 1,000 against cached ORT outputs.
- The loop interpreter agrees with the GPU on every conformance kernel.
- ptxas accepts every emitted kernel.
- `cargo test` with no GPU still covers lowering, scheduling and PTX
  printing.

## M3: Tensor-core GEMM and convolution, benchmarked against cuBLAS

**Demo:** `ptxc-bench gemm` produces the GEMM sweep table against cuBLAS,
and the convolution sweep table.

- Shared-memory tiling, `ldmatrix`, `mma.sync` for f16 and bf16 (f32
  accumulate), FP8 E4M3/E5M2 and int8 (i32 accumulate).
- cp.async multi-stage pipelines, XOR swizzles, vectorised global loads,
  split-K for tall-skinny shapes.
- Implicit-GEMM convolution (NHWC).
- The loop interpreter runs warp-level fragment loads and `mma` on logical
  tiles, so tensor-core schedules are verified on the CPU; codegen alone
  maps them to lane layouts (D58).
- **Exit:**
  - every swept shape and dtype is correct against the interpreter;
  - geometric-mean throughput of at least 80% of cuBLAS on f16 GEMMs with
    M, N, K ≥ 1024, using hand-picked tiles before any autotuning;
  - the full table is published, including the shapes where we lose.

## M4: Fusion and memory planning; ResNet-50 and BERT end to end

**Demo:** ResNet-50 and BERT-base compile from ONNX and run, with accuracy
checked against PyTorch and latency compared with PyTorch eager and the ORT
CUDA execution provider.

- The graph passes: CSE, DCE, constant folding, algebraic rewrites, layout,
  QDQ folding.
- The greedy fusion partitioner and epilogue fusion.
- Greedy-by-size and linear-scan memory planners, with the overlap verifier.
- `Executor<Graphed>`.
- **Exit:**
  - ResNet-50 top-1 on the ImageNet validation subset within 0.1 points of
    PyTorch (f16);
  - BERT-base outputs within tolerance;
  - the peak arena is within 10% of the lower bound (the maximum over time of
    the live bytes);
  - the latency table is published against PyTorch eager and ORT.

## M5: Autotuner and cost model

**Demo:** `ptxc tune resnet50` improves end-to-end latency over the default
schedules. The tuning-time comparison with TVM/Ansor is published.

- Sketch generation from the rules, random and evolutionary search, the
  roofline and learned cost models, GPU measurement with correctness checks,
  the task scheduler, the records database.
- **Exit:**
  - the cost model's rank correlation (Kendall τ) on held-out records is
    reported;
  - tuned ResNet-50 and BERT beat the M4 defaults;
  - tuning time and the result are compared with Ansor on the same models.

## M6: Attention fusion, GPT-2, full benchmark table

**Demo:** GPT-2 124M runs with fused attention. The README table covers MLP,
ResNet-50, BERT-base and GPT-2 at several batch sizes against PyTorch eager,
torch.compile, the ORT CUDA EP and TensorRT, with f16, int8 and FP8 rows.

- The attention matcher and a FlashAttention-2-style schedule rule (online
  softmax, K/V tiles streamed through shared memory).
- QDQ int8 models from ONNX Runtime's quantizer and FP8 models scaled as
  NVIDIA's FP8 recipe, compared with TensorRT's explicit-quantization mode
  on the same models.
- **Exit:**
  - GPT-2 perplexity on WikiText-2 within 0.5% of PyTorch;
  - every table cell is reproducible from `bench/results/` with one command;
  - TensorRT's engine build time is compared with `ptxc compile`.

## M7: Performance

**Demo:** the README table, republished, with ptxc faster than
torch.compile on f32 and f16 and the gap to TensorRT at least halved on
int8 and FP8 (D130).

- A register-tiled CUDA-core GEMM and implicit-GEMM convolution, each
  thread computing a block of outputs from shared memory, as CUTLASS's
  SIMT kernels: f32 models, and the float stem of quantized ones.
- FP8 convolutions on tensor cores, their QDQ folded as int8's are.
- int8 tensor-core tiles and pipelines sized for 8-bit operands.
- Reshape, transpose and split as views, or folded into the indexing of
  the kernels beside them, rather than copies.
- GELU's tanh form recognised and fused into its matmul's epilogue.
- GEMM schedules for transformer shapes that fill the GPU by default:
  split-K or smaller tiles where the tiles make less than a full wave.
- Attention with K/V tiles double-buffered through `cp.async`, and larger
  tiles.
- Max pool at memory bandwidth, and the 3-channel stem on tensor cores.
- **Exit,** on a published series of M6's cases, as a geometric mean over
  each type's cases:
  - f32 and f16: at least 1.0x torch.compile and 0.6x TensorRT;
  - int8 and FP8: at least 0.5x TensorRT;
  - every accuracy check of M4 and M6 still passes.

## M8: Calibration (stretch)

- A `Calibrator` trait with min-max, percentile, entropy and least-error
  implementations, so ptxc quantizes float models itself.
- **Exit:** the int8 accuracy of ResNet-50 and of BERT-base on SST-2,
  calibrated by ptxc, is at most 0.5 points below that of ONNX Runtime's
  quantizer, averaged over five calibration sets (D157).

## M9: Text generation

**Demo:** `ptxc chat` streams Qwen3-0.6B's replies in the terminal, and the
README compares its tokens a second with TensorRT-LLM, vLLM and llama.cpp.

1. **Baselines first.** TensorRT-LLM, vLLM and llama.cpp measured on the
   RTX 4060 Ti, prompt and generation apart, before any of ptxc's code. The
   exit's targets are estimates until then, and are revised once, in
   DECISIONS.md, from these numbers.
2. **The model's ops.** RMS normalisation, rotary embeddings, grouped-query
   attention and SiLU, each imported, interpreted and fused; the logits
   equal PyTorch's within tolerance on whole sequences.
3. **A cache that outlives a run.** A program may own state that one run
   writes and the next reads in place: a new kind of buffer, planned,
   verified and checked for aliasing as the arena's are.
4. **Two programs, one cache.** A prompt program reads a fixed chunk of
   tokens and a generation program one, both of static shapes (D3), with
   the tokens held so far a run-time input that limits attention's keys.
   Dynamic shapes stay out of it.
5. **Generation at memory speed.** Products of one row that read weights at
   the memory's bandwidth, and one CUDA graph a token.
6. **Prompts at compute speed.** Each kernel profiled against
   TensorRT-LLM's time on the same chunk, the largest gap first.
7. **int8, then int4 weights,** calibrated by ptxc, SmoothQuant included if
   M8's calibrators lose accuracy without it.
8. **`ptxc chat`:** the tokenizer, sampling and streaming.

**Exit,** on a published series, one conversation at a time:

- generation: at least 0.95x TensorRT-LLM's tokens a second in half
  precision;
- prompts: at least 0.8x TensorRT-LLM's, with 0.95x the stretch;
- both phases reported against all three engines, wins and losses;
- perplexity on WikiText-2 within 0.5% of PyTorch's in half precision, and
  the int8 and int4 models' loss published beside it;
- greedy generation gives PyTorch's tokens on a fixed set of prompts, or
  each difference is explained by a near-tie in the logits.

Serving many conversations at once is not part of it.

## What v1.0.0 means

v1.0.0 is not a milestone's reward. It is tagged when someone else could
rely on ptxc, and when what remains is small or optional. Every line below
holds first:

- **General:** at least ten popular ONNX models that ptxc was never
  developed against, chosen before they are tried, compile unmodified and
  match ONNX Runtime. A model it cannot run fails with the reason.
- **More than one GPU:** two architectures besides sm_89 pass the whole
  test suite on real hardware.
- **Fast without excuses:** at least 0.8x TensorRT in every type of the
  published suite, and no single case below 0.5x.
- **Generates text:** M9's exit holds.
- **Trusted:** no wrong result found by fuzzing, the conformance suites or
  a user for three months of releases.
- **Stable:** the command line, the program format and the library's API
  are documented, with a written promise of what may change and when.
- **Usable:** installed and run on a machine with an NVIDIA driver from the
  guide alone, by someone who has not seen the repository.
- **Finished:** no open issue is a wrong result, a crash or a missing part
  of something ptxc claims to do.

Until then each milestone is a 0.x release, and M9's is v0.4.0.

## Later

Dynamic shapes, ViT, the Stable Diffusion UNet, an e-graph rewrite engine,
more architectures (sm_80, sm_90).
