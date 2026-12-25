"""`ptxc-baselines`: exports the target models, makes input sets, and caches
ONNX Runtime's and PyTorch's reference outputs."""

import argparse
import sys
from pathlib import Path

from . import (
    bench_build,
    bench_models,
    conv_bench,
    conversations,
    generation,
    imagenet,
    inputs,
    metaschedule,
    models,
    paths,
    quantize,
    reference,
    render_tables,
    sst2,
    tokenizer,
    torch_reference,
    wikitext,
)

#: What `reference` has PyTorch compute, by the tool that names it.
TORCH_REFERENCES = {
    "torch": torch_reference.cache,
    "torch-log-probs": torch_reference.cache_log_probs,
    "torch-greedy": torch_reference.cache_greedy,
}

#: The help of the option choosing one of M8's interleaved calibration sets.
CALIBRATION_SET_HELP = (
    "which interleaved calibration set of --count each to take (D157); 0, D120's, by default"
)

#: Each WikiText-2 split's parquet file.
WIKITEXT_2_SPLITS = {"test": paths.WIKITEXT_2_TEST, "train": paths.WIKITEXT_2_TRAIN}

#: Each image source: its directory, the set name's prefix, and how to get it.
IMAGE_SOURCES = {
    "imagenetv2": (paths.IMAGENET_V2, "imagenetv2", "run `cargo xtask fetch imagenetv2`"),
    "imagenet": (
        paths.IMAGENET_VAL,
        "imagenet-val",
        "run `ptxc-baselines imagenet-val` (D89)",
    ),
}


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="ptxc-baselines", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="export a target model to data/models/<name>/")
    export.add_argument("--model", required=True, choices=sorted(models.MODELS))
    export.add_argument("--dtype", default="f32", choices=sorted(models.DTYPES))
    quantized = commands.add_parser(
        "quantize",
        help="quantize an exported model to QDQ, as data/models/<model>-<dtype>/",
    )
    quantized.add_argument("--model", required=True, choices=quantize.QUANTIZABLE)
    quantized.add_argument("--dtype", required=True, choices=sorted(quantize.KINDS))
    quantized.add_argument(
        "--method",
        default=quantize.DEFAULT_METHOD,
        choices=sorted(quantize.METHODS),
        help="ONNX Runtime's int8 calibration; others write <model>-int8-<method>/",
    )
    quantized.add_argument("--calibration-set", type=int, default=0, help=CALIBRATION_SET_HELP)
    images = commands.add_parser(
        "images", help="make an input set of preprocessed images for ResNet-50"
    )
    images.add_argument("--source", required=True, choices=sorted(IMAGE_SOURCES))
    images.add_argument("--count", type=int, default=16)
    images.add_argument("--dtype", default="f32", choices=sorted(models.DTYPES))
    images.add_argument(
        "--batch", type=int, help="make the set in parts of this many images, each a set of its own"
    )
    images.add_argument("--calibration-set", type=int, default=0, help=CALIBRATION_SET_HELP)
    val = commands.add_parser(
        "imagenet-val", help="extract D25's validation images from the Hugging Face shards"
    )
    val.add_argument("--snapshot", default=str(paths.IMAGENET_1K), help="the downloaded shards")
    text = commands.add_parser(
        "wikitext",
        help="make a language model's perplexity or calibration set from WikiText-2, in parts",
    )
    text.add_argument("--model", default="gpt2", choices=sorted(wikitext.CHECKPOINTS))
    text.add_argument("--split", default="test", choices=sorted(WIKITEXT_2_SPLITS))
    text.add_argument(
        "--count", type=int, help="evenly spaced windows to take; all of them by default"
    )
    text.add_argument("--batch", type=int, default=4, help="the windows in each part")
    reader = commands.add_parser(
        "tokenizer",
        help="write a language model's tokenizer, and WikiText-2's test split as it reads it",
    )
    reader.add_argument("--model", default="qwen3", choices=["qwen3"])
    commands.add_parser(
        "tokenizer-golden",
        help="rewrite the small tokenizer, and the cases `ptxc-tokenizer` and `ptxc chat` test",
    )
    talk = commands.add_parser(
        "conversations", help="make an input set of conversations for a chat model, in parts"
    )
    talk.add_argument("--model", default="qwen3", choices=["qwen3"])
    sentiment = commands.add_parser(
        "sst2", help="make an input set of SST-2's sentences for the fine-tuned BERT, in parts"
    )
    sentiment.add_argument("--split", required=True, choices=["validation", "train"])
    sentiment.add_argument(
        "--count", type=int, help="evenly spaced sentences to take; all of them by default"
    )
    sentiment.add_argument("--batch", type=int, default=8, help="the sentences in each part")
    sentiment.add_argument("--calibration-set", type=int, default=0, help=CALIBRATION_SET_HELP)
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
        choices=["ort", *TORCH_REFERENCES],
        help="ONNX Runtime on the CPU, PyTorch on the GPU running the exported module, "
        "PyTorch's log-probability of each next token, for a language model's perplexity, or "
        "PyTorch's greedy reply, for a chat model",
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
    whole = commands.add_parser(
        "bench-models",
        help="time PyTorch eager, torch.compile, ONNX Runtime and TensorRT on bench/models.json",
    )
    whole.add_argument("--out", default=str(paths.ROOT / "bench" / "results" / "scratch"))
    whole.add_argument("--only", help="only the cases whose ids contain this")
    build = commands.add_parser(
        "bench-build", help="time TensorRT's engine builds of bench/models.json's cases"
    )
    build.add_argument("--out", default=str(paths.ROOT / "bench" / "results" / "scratch"))
    build.add_argument("--only", help="only the cases whose ids contain this")
    writing = commands.add_parser(
        "bench-generation",
        help="time vLLM, TensorRT-LLM and llama.cpp generating text, in `nix develop .#generation`",
    )
    writing.add_argument("--out", default=str(paths.ROOT / "bench" / "results" / "scratch"))
    writing.add_argument("--engine", choices=generation.ENGINES, help="only this engine")
    tuned = commands.add_parser(
        "tune-metaschedule",
        help="tune bench/models.json's models with TVM's MetaSchedule, then time them",
    )
    tuned.add_argument("--out", default=str(paths.ROOT / "bench" / "results" / "scratch"))
    tuned.add_argument("--only", help="only the cases whose ids contain this")
    tuned.add_argument("--trials", type=int, required=True, help="the trials each case tunes for")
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


def run_quantize(args: argparse.Namespace) -> Path:
    if not paths.model_path(args.model).exists():
        sys.exit(f"export {args.model} first: `ptxc-baselines export --model {args.model}`")
    if args.dtype == "fp8" and (args.method != quantize.DEFAULT_METHOD or args.calibration_set):
        sys.exit("--method and --calibration-set apply to int8 (D122)")
    try:
        return quantize.quantize(args.model, args.dtype, args.method, args.calibration_set)
    except ValueError as error:
        sys.exit(str(error))


def select_images(source: str, directory: Path, count: int, calibration: int) -> list[str]:
    """ImageNetV2's evenly spaced images (D35), in calibration set
    `calibration`, or the first of D25's list."""
    if source == "imagenetv2":
        spread = inputs.imagenet_v2_names(directory, count * inputs.CALIBRATION_SETS)
        return inputs.calibration_set(spread, calibration)
    if calibration != 0:
        raise ValueError("--calibration-set picks among ImageNetV2's images")
    return paths.IMAGENET_LIST.read_text().split()[:count]


def image_classes(source: str, directory: Path, names: list[str]) -> list[int]:
    """Each image's true class: from the labels `imagenet-val` wrote, or for
    ImageNetV2 the class directory it is in."""
    if source == "imagenetv2":
        return [int(name.split("/")[0]) for name in names]
    labels = imagenet.labels(directory)
    return [labels[name] for name in names]


def write_images(out: Path, args: argparse.Namespace, names: list[str]) -> None:
    """The images `names` of `args.source` as one set in `out`, preprocessed
    in f32 and stored in `args.dtype`, with their classes."""
    directory = IMAGE_SOURCES[args.source][0]
    description = {
        "kind": args.source,
        "images": names,
        "preprocessing": "ResNet50_Weights.IMAGENET1K_V1",
        "dtype": args.dtype,
    }
    images = inputs.imagenet_inputs(directory, names).astype(inputs.NUMPY_DTYPES[args.dtype])
    inputs.write_set(out, [images], description)
    inputs.write_labels(out, image_classes(args.source, directory, names))


def run_images(args: argparse.Namespace) -> Path:
    directory, prefix, fetch = IMAGE_SOURCES[args.source]
    if not directory.is_dir():
        sys.exit(f"{directory} does not exist: {fetch}")
    try:
        names = select_images(args.source, directory, args.count, args.calibration_set)
    except ValueError as error:
        sys.exit(str(error))
    if args.batch is None:
        name = inputs.set_suffixed(f"{prefix}-{args.count}", args.calibration_set)
        out = paths.INPUTS / models.dtype_suffixed(name, args.dtype)
        write_images(out, args, names)
        return out
    if args.batch <= 0 or args.count % args.batch:
        sys.exit(f"--batch {args.batch} does not divide --count {args.count} into whole parts")
    name = inputs.set_suffixed(f"{prefix}-{args.count}-batch{args.batch}", args.calibration_set)
    out = paths.INPUTS / models.dtype_suffixed(name, args.dtype)
    for part, start in enumerate(range(0, args.count, args.batch)):
        write_images(out / f"part-{part:03}", args, names[start : start + args.batch])
    return out


def run_imagenet_val(args: argparse.Namespace) -> Path:
    shards = imagenet.verified_shards(Path(args.snapshot))
    names = paths.IMAGENET_LIST.read_text().split()
    imagenet.extract(shards, names, paths.IMAGENET_VAL)
    return paths.IMAGENET_VAL


#: Each SST-2 split's parquet file.
SST2_SPLITS = {"validation": paths.SST2_VALIDATION, "train": paths.SST2_TRAIN}


def run_sst2(args: argparse.Namespace) -> Path:
    parquet = SST2_SPLITS[args.split]
    if not parquet.is_file():
        sys.exit(f"{parquet} does not exist: run `cargo xtask fetch sst2`")
    texts, labels = sst2.sentences(parquet)
    count = len(texts) if args.count is None else args.count
    try:
        chosen = sst2.calibration_choice(count, len(texts), args.calibration_set)
        name = f"sst2-{args.split}-{count}-batch{args.batch}"
        out = paths.INPUTS / inputs.set_suffixed(name, args.calibration_set)
        texts, labels = [texts[i] for i in chosen], [labels[i] for i in chosen]
        sst2.write_parts(out, args.split, texts, sst2.tokenized(texts), labels, args.batch)
    except ValueError as error:
        sys.exit(str(error))
    return out


def run_wikitext(args: argparse.Namespace) -> Path:
    parquet = WIKITEXT_2_SPLITS[args.split]
    if not parquet.is_file():
        sys.exit(f"{parquet} does not exist: run `cargo xtask fetch wikitext2`")
    ids = wikitext.token_ids(wikitext.joined_text(parquet), args.model)
    rows = wikitext.windows(ids, wikitext.WINDOW)
    out = paths.INPUTS / wikitext.set_name(args.model, args.split, args.count, args.batch)
    count = len(rows) if args.count is None else args.count
    try:
        chosen = inputs.evenly_spaced(count, len(rows))
        wikitext.write_parts(out, args.split, rows, chosen, args.batch)
    except ValueError as error:
        sys.exit(str(error))
    return out


def run_tokenizer(args: argparse.Namespace) -> Path:
    parquet = paths.WIKITEXT_2_TEST
    if not parquet.is_file():
        sys.exit(f"{parquet} does not exist: run `cargo xtask fetch wikitext2`")
    return tokenizer.write_whole(args.model, parquet)


def run_tokenizer_golden(_: argparse.Namespace) -> Path:
    small = tokenizer.write_golden(paths.TOKENIZER_GOLDEN)
    cases = conversations.cases(small, conversations.rendered("qwen3"))
    tokenizer.write_json(paths.CONVERSATIONS_GOLDEN, cases)
    return paths.TOKENIZER_GOLDEN


def run_conversations(args: argparse.Namespace) -> Path:
    out = paths.INPUTS / f"conversations-{args.model}"
    conversations.write_parts(out, args.model)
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
    """Caches the tool's outputs for each set in `args.inputs`, one per part
    of a set made in parts, and returns where the last were cached."""
    inputs_dir = Path(args.inputs) if Path(args.inputs).is_dir() else paths.INPUTS / args.inputs
    exported = models.target_of(args.model) or quantize.is_quantized(args.model)
    model = paths.model_path(args.model) if exported else Path(args.model)

    def cache(part: Path) -> Path:
        if args.tool == "ort":
            return reference.cache(model, part)
        return TORCH_REFERENCES[args.tool](args.model, part)

    return [cache(part) for part in inputs.parts(inputs_dir)][-1]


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


def run_bench_models(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    failed = bench_models.run(out, args.only)
    if failed:
        sys.exit(f"{len(failed)} cases failed their checks:\n" + "\n".join(failed))
    return out


def run_bench_generation(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    generation.run(out, [args.engine] if args.engine else list(generation.ENGINES))
    return out


def run_bench_build(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    failed = bench_build.run(out, args.only)
    if failed:
        sys.exit(f"{len(failed)} cases TensorRT could not build:\n" + "\n".join(failed))
    return out


def run_tune_metaschedule(args: argparse.Namespace) -> Path:
    out = Path(args.out)
    try:
        failed = metaschedule.run(out, args.only, args.trials)
    except metaschedule.MissingHeaders as error:
        sys.exit(str(error))
    if failed:
        sys.exit(f"{len(failed)} cases failed their checks:\n" + "\n".join(failed))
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
    "quantize": run_quantize,
    "images": run_images,
    "imagenet-val": run_imagenet_val,
    "sst2": run_sst2,
    "wikitext": run_wikitext,
    "tokenizer": run_tokenizer,
    "tokenizer-golden": run_tokenizer_golden,
    "conversations": run_conversations,
    "random": run_random,
    "reference": run_reference,
    "fuzz-reference": run_fuzz_reference,
    "bench-conv": run_bench_conv,
    "bench-models": run_bench_models,
    "bench-build": run_bench_build,
    "bench-generation": run_bench_generation,
    "tune-metaschedule": run_tune_metaschedule,
    "render": run_render,
}


def main(argv: list[str] | None = None) -> None:
    args = parse(sys.argv[1:] if argv is None else argv)
    print(COMMANDS[args.command](args))
