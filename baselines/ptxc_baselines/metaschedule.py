"""`ptxc-baselines tune-metaschedule`: TVM tuning a case of `bench/models.json`
from the same ONNX file with the trial budget `ptxc tune` takes, then the
tuned model timed as `bench-models` times the others. Ansor's
auto-scheduler is gone from TVM 0.27; MetaSchedule, its successor, tunes
through the passes of TVM's own end-to-end pipeline
(`static_shape_tuning_pipeline`), its search seeded. Each case records
its tuning's wall time and trials beside its timing."""

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bench_models, gpu, models, paths, results
from .bench_models import ModelCase

#: Where CUDA keeps an x86-64 Linux toolkit's per-target headers.
CUDA_TARGET = "x86_64-linux"

#: The variable the dev shell names CUDA's `crt` headers in, of the locked
#: NVRTC's release.
CRT_VARIABLE = "PTXC_CUDA_CRT"

#: The seed MetaSchedule's search starts from, as `ptxc tune`'s does.
SEED = 0

#: The RTX 4060 Ti's target: `sm_89`, and its block and warp limits.
TARGET = {
    "kind": "cuda",
    "arch": "sm_89",
    "max_threads_per_block": 1024,
    "max_shared_memory_per_block": 49152,
    "thread_warp_size": 32,
}


class MissingHeaders(RuntimeError):
    """CUDA headers TVM's compiles need are not where the dev shell puts them."""


@dataclass(frozen=True)
class Tuned:
    """A case's model compiled from its tuning, the trials it measured, and
    the tuning's wall time."""

    vm: object
    trials: int
    seconds: float


def crt_headers() -> Path:
    """CUDA's `crt` headers, from the dev shell."""
    found = os.environ.get(CRT_VARIABLE)
    if found is None or not (Path(found) / "mma.h").is_file():
        raise MissingHeaders(f"no CUDA crt headers at ${CRT_VARIABLE}: run inside `nix develop`")
    return Path(found)


def cuda_root(work: Path, crt: Path) -> Path:
    """A CUDA root under `work` laid out as TVM's NVRTC compile looks for one:
    the pip CUDA packages' headers as `include`, and beside them in the
    per-target directory their CCCL and the `crt` headers at `crt`."""
    # NOTE: TVM finds headers through `CUDA_PATH`, or else beside `nvcc`,
    # and CCCL only under `targets/<triple>/include`. Nix keeps neither
    # beside its `nvcc`, so the pip packages' headers, of the CUDA the
    # locked runtime is, stand in, linked into that layout. No pip package
    # ships that release's `crt`, so the dev shell's comes in beside them.
    import nvidia

    headers = Path(next(iter(nvidia.__path__))) / "cu13" / "include"
    root = work / "cuda"
    per_target = root / "targets" / CUDA_TARGET / "include"
    per_target.mkdir(parents=True, exist_ok=True)
    links = {
        root / "include": headers,
        per_target / "cccl": headers / "cccl",
        per_target / "crt": crt,
    }
    for link, target in links.items():
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
    return root


def static_shapes(model, arrays: list[np.ndarray]):
    """`model` with each input's dimensions those of its array, and the shapes
    that follow inferred through it, as TVM's importer needs them known."""
    # NOTE: TVM's ONNX importer cannot reshape a tensor of unknown shape, as
    # BERT's attention does, so the case's sizes are fixed in the graph, and
    # ONNX's shape inference and onnxscript's optimizer fold the shapes the
    # export computes into constants first.
    import onnx

    for node, array in zip(model.graph.input, arrays, strict=True):
        dims = node.type.tensor_type.shape.dim
        for dim, size in zip(dims, array.shape, strict=True):
            dim.Clear()
            dim.dim_value = size
    import onnxscript.optimizer

    inferred = onnx.shape_inference.infer_shapes(model, data_prop=True)
    return onnxscript.optimizer.optimize(inferred)


def imported(case: ModelCase, arrays: list[np.ndarray]):
    """The case's exported file as a Relax module of static shapes."""
    import onnx
    from tvm.relax.frontend.onnx import from_onnx

    path = paths.model_path(models.dtype_suffixed(case.model, case.dtype))
    model = static_shapes(onnx.load(str(path)), arrays)
    shapes = {
        node.name: list(array.shape) for node, array in zip(model.graph.input, arrays, strict=True)
    }
    dtypes = {
        node.name: str(array.dtype) for node, array in zip(model.graph.input, arrays, strict=True)
    }
    return from_onnx(model, shape_dict=shapes, dtype_dict=dtypes)


def tune(case: ModelCase, arrays: list[np.ndarray], trials: int, work: Path) -> Tuned:
    """The case tuned by MetaSchedule for `trials` trials in all, compiled,
    and loaded on GPU 0."""
    import tvm
    from tvm import relax

    module = imported(case, arrays)
    target = tvm.target.Target(TARGET)
    start = time.monotonic()
    with target:
        tuned = seeded_tuning(module, target, trials, work / "logs")
    seconds = time.monotonic() - start
    executable = tvm.compile(tuned, target=target)
    vm = relax.VirtualMachine(executable, tvm.cuda(0))
    return Tuned(vm, measured_trials(work / "logs"), seconds)


def seeded_tuning(module, target, trials: int, logs: Path):
    """`module` through the passes of TVM's `static_shape_tuning_pipeline`,
    MetaSchedule's search seeded with `SEED`, its records kept in `logs`."""
    # NOTE: TVM's pipeline tunes through `MetaScheduleTuneIRMod`, which seeds
    # its search at random and takes no seed. On f16 ResNet-50 at batch 1 its
    # tensor-core rule fails a compute-at for some seeds while generating a
    # design space, and the error stops the run (#285), so the same passes
    # run here with `tune_relax` seeded, as `ptxc tune` seeds its search.
    import tvm
    from tvm import relax
    from tvm.s_tir import meta_schedule

    lowered = tvm.transform.Sequential(
        [
            relax.transform.DecomposeOpsForInference(),
            relax.transform.CanonicalizeBindings(),
            relax.pipeline.zero_pipeline(),
        ]
    )(module)
    meta_schedule.relax_integration.tune_relax(
        lowered, {}, target, str(logs), max_trials_global=trials, seed=SEED
    )
    return relax.transform.MetaScheduleApplyDatabase(str(logs))(lowered)


def measured_trials(logs: Path) -> int:
    """The trials MetaSchedule measured, one tuning record each: it rounds
    the budget up to whole rounds."""
    records = logs / "database_tuning_record.json"
    return sum(1 for line in records.read_text().splitlines() if line.strip())


def tvm_run(tuned: Tuned, arrays: list[np.ndarray]):
    """The tuned model's launch on the device, from inputs already there, and
    its outputs."""
    import tvm

    device = tvm.cuda(0)
    tensors = [tvm.runtime.tensor(array, device) for array in arrays]
    main = tuned.vm["main"]

    def launch():
        return main(*tensors)

    found = launch()
    outputs = list(found) if isinstance(found, tvm.ir.Array | list | tuple) else [found]
    return launch, [output.numpy().astype(np.float32) for output in outputs]


def run_case(case: ModelCase, trials: int, work: Path) -> dict | str:
    """The case tuned, checked against PyTorch's outputs and timed; or how its
    outputs differ from PyTorch's."""
    bench_models.configure_for_timing()
    spec = models.in_dtype(models.MODELS[case.model](), case.dtype)
    arrays = bench_models.case_inputs(case, spec)
    _, expected = bench_models.torch_run(case, spec, arrays)
    tuned = tune(case, arrays, trials, work)
    launch, actual = tvm_run(tuned, arrays)
    for index, (ours, theirs) in enumerate(zip(actual, expected, strict=True)):
        if not bench_models.within_tolerance(ours, theirs, case):
            gap = float(np.abs(ours - theirs).max())
            return f"TVM's output {index} is {gap} from PyTorch's"
    entry = bench_models.timed(case, launch)
    tuning = {"trials": tuned.trials, "trial_budget": trials, "tuning_seconds": tuned.seconds}
    entry["params"] = {**entry["params"], **tuning}
    return entry


def run(out: Path, only: str | None, trials: int) -> list[str]:
    """Tunes and times every selected case, writing the results under `out`
    after each, so a run that stops keeps the cases before it, and each
    case's tuning logs beside them; the checks that failed."""
    gpu.ensure_idle()
    crt = crt_headers()
    import torch

    # PyTorch's CUDA runtime is the one TVM's CUDA module links against.
    torch.cuda.init()

    selected = [case for case in bench_models.cases() if only is None or only in case.id]
    entries, failed = [], []
    for index, case in enumerate(selected):
        print(f"[{index + 1}/{len(selected)}] {case.id}", flush=True)
        work = out / "metaschedule" / case.id.replace("/", "-")
        os.environ["CUDA_PATH"] = str(cuda_root(work, crt))
        ran = run_case(case, trials, work)
        if isinstance(ran, str):
            failed.append(f"{case.id}: {ran}")
            continue
        entries.append(ran)
        write(out, entries)
    return failed


def write(out: Path, entries: list[dict]) -> None:
    """The cases tuned so far written under `out`, with the harness's commit
    as it is now."""
    import tvm

    framework = results.framework("tvm-metaschedule", tvm.__version__, paths.ROOT)
    environment = gpu.identity()
    results.write(out / "models-tvm-metaschedule.json", "models", framework, environment, entries)
