"""`ptxc-baselines`: exports the target models, makes input sets, and caches
ONNX Runtime's and PyTorch's reference outputs."""

import argparse
import sys
from pathlib import Path

from . import conv_bench, inputs, models, paths, reference, render_tables, torch_reference

#: Each image source: its directory, the set name's prefix, and how to get it.
IMAGE_SOURCES = {
    "imagenetv2": (paths.IMAGENET_V2, "imagenetv2", "run `cargo xtask fetch imagenetv2`"),
    "imagenet": (
        paths.IMAGENET_VAL,
        "imagenet-val",
        "download ILSVRC2012_img_val.tar and extract it there (D25)",
    ),
}


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ptxc-baselines", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export a target model to data/models/<name>/")
    export.add_argument("--model", required=True, choices=sorted(models.MODELS))
    export.add_argument("--dtype", default="f32", choices=sorted(models.DTYPES))
    images = commands.add_parser(
        "images", help="make an input set of preprocessed images for ResNet-50"
    )
    images.add_argument("--source", required=True, choices=sorted(IMAGE_SOURCES))
    images.add_argument("--count", type=int, default=16)
    images.add_argument("--dtype", default="f32", choices=sorted(models.DTYPES))
    random = commands.add_parser("random", help="make a seeded random input set for a target model")
    random.add_argument("--model", required=True, choices=sorted(models.MODELS))
    random.add_argument("--batch", type=int, default=1)
    random.add_argument("--sequence", type=int, default=128)
    random.add_argument("--seed", type=int, default=0)
    ort = commands.add_parser("reference", help="cache a tool's outputs for a model and input set")
    ort.add_argument(
        "--model",
        required=True,
        help="an exported model's name, or for ONNX Runtime an ONNX file",
    )
    ort.add_argument(
        "--inputs", required=True, help="an input set's name in data/inputs/, or a directory"
    )
    ort.add_argument(
        "--tool",
        default="ort",
        choices=["ort", "torch"],
        help="ONNX Runtime on the CPU, or PyTorch on the GPU running the exported module",
    )
    fuzz = commands.add_parser(
        "fuzz-reference",
        help="cache ONNX Runtime's outputs for every case `ptxc fuzz-export` wrote",
    )
    fuzz.add_argument("--dir", default=str(paths.DATA / "fuzz-ort"), help="the exported cases")
    conv = commands.add_parser(
        "bench-conv", help="time PyTorch with cuDNN on the layers of bench/conv.json"
    )
    conv.add_argument("--out", default=str(paths.ROOT / "bench" / "results" / "scratch"))
    conv.add_argument("--only", help="only the problems whose names contain this")
    render = commands.add_parser(
        "render", help="rewrite the README's result tables from one run's results"
    )
    render.add_argument("--results", required=True, help="the run's directory in bench/results/")
    render.add_argument("--readme", default=str(paths.ROOT / "README.md"))
    return parser.parse_args(argv)


def run_export(args: argparse.Namespace) -> Path:
    path = paths.model_path(models.dtype_suffixed(args.model, args.dtype))
    models.export(models.in_dtype(models.MODELS[args.model](), args.dtype), path)
    return path


def select_images(source: str, directory: Path, count: int) -> list[str]:
    """ImageNetV2's evenly spaced images (D35), or the first of D25's list."""
    if source == "imagenetv2":
        return inputs.imagenet_v2_names(directory, count)
    return paths.IMAGENET_LIST.read_text().split()[:count]


def run_images(args: argparse.Namespace) -> Path:
    directory, prefix, fetch = IMAGE_SOURCES[args.source]
    if not directory.is_dir():
        sys.exit(f"{directory} does not exist: {fetch}")
    names = select_images(args.source, directory, args.count)
    out = paths.INPUTS / models.dtype_suffixed(f"{prefix}-{args.count}", args.dtype)
    description = {
        "kind": args.source,
        "images": names,
        "preprocessing": "ResNet50_Weights.IMAGENET1K_V1",
        "dtype": args.dtype,
    }
    images = inputs.imagenet_inputs(directory, names).astype(inputs.NUMPY_DTYPES[args.dtype])
    inputs.write_set(out, [images], description)
    return out


def run_random(args: argparse.Namespace) -> Path:
    out = paths.INPUTS / f"{args.model}-batch{args.batch}-sequence{args.sequence}-seed{args.seed}"
    tensors = inputs.random_inputs(args.model, args.batch, args.sequence, args.seed)
    description = {
        "kind": "random",
        "model": args.model,
        "batch": args.batch,
        "sequence": args.sequence,
        "seed": args.seed,
    }
    inputs.write_set(out, tensors, description)
    return out


def run_reference(args: argparse.Namespace) -> Path:
    inputs_dir = Path(args.inputs) if Path(args.inputs).is_dir() else paths.INPUTS / args.inputs
    if args.tool == "torch":
        return torch_reference.cache(args.model, inputs_dir)
    model = paths.model_path(args.model) if models.target_of(args.model) else Path(args.model)
    return reference.cache(model, inputs_dir)


def run_fuzz_reference(args: argparse.Namespace) -> Path:
    directory = Path(args.dir)
    cached, without_kernel = reference.cache_cases(directory)
    for reason in without_kernel:
        print(f"no ONNX Runtime kernel: {reason}", file=sys.stderr)
    print(f"cached {cached} cases; {len(without_kernel)} without an ONNX Runtime kernel")
    return directory


def run_bench_conv(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    failed = conv_bench.run(out, args.only)
    if failed:
        sys.exit(f"{len(failed)} results failed their checks:\n" + "\n".join(failed))
    return out


def run_render(args: argparse.Namespace) -> Path:
    readme = Path(args.readme)
    try:
        rendered = render_tables.render(Path(args.results), readme)
    except render_tables.RenderError as error:
        sys.exit(str(error))
    print(f"rendered {', '.join(rendered) or 'no suites'}")
    return readme


COMMANDS = {
    "export": run_export,
    "images": run_images,
    "random": run_random,
    "reference": run_reference,
    "fuzz-reference": run_fuzz_reference,
    "bench-conv": run_bench_conv,
    "render": run_render,
}


def main(argv: list[str] | None = None) -> None:
    args = parse(sys.argv[1:] if argv is None else argv)
    print(COMMANDS[args.command](args))
