"""Where ptxc keeps models, input sets and reference outputs (TESTING.md)."""

from pathlib import Path

#: The repository root: this package lives in `baselines/ptxc_baselines/`.
ROOT = Path(__file__).resolve().parents[2]

#: Downloaded and generated data, gitignored.
DATA = ROOT / "data"

#: Exported ONNX models, one directory per model.
MODELS = DATA / "models"

#: Input sets, one directory of `input_k.pb` files each.
INPUTS = DATA / "inputs"

#: Cached reference outputs, keyed by model, input set and tool.
REFERENCE = DATA / "reference"

#: Language models' tokenizers, each with a text it read and its tokens.
TOKENIZERS = DATA / "tokenizers"

#: The small tokenizer and the cases `ptxc-tokenizer`'s tests keep.
TOKENIZER_GOLDEN = ROOT / "crates" / "tokenizer" / "tests" / "golden"

#: Conversations in that tokenizer's tokens, which `ptxc chat`'s tests keep.
CONVERSATIONS_GOLDEN = ROOT / "crates" / "cli" / "tests" / "golden" / "conversations.json"

#: The ImageNet validation images D25 lists, under their original names,
#: which `ptxc-baselines imagenet-val` extracts from `IMAGENET_1K` (D89).
IMAGENET_VAL = DATA / "datasets" / "imagenet-val"

#: Hugging Face's `ILSVRC/imagenet-1k` validation split, downloaded by hand
#: after accepting ImageNet's terms: `data/*.parquet`, `SHA256SUMS` and the
#: dataset's `REVISION` (D89).
IMAGENET_1K = DATA / "datasets" / "imagenet-1k"

#: ImageNetV2's matched-frequency images, an interim stand-in (D35), which
#: `cargo xtask fetch imagenetv2` downloads: `<class>/<name>.jpeg`.
IMAGENET_V2 = DATA / "datasets" / "imagenetv2"

#: WikiText-2's raw splits, which `cargo xtask fetch wikitext2` downloads.
WIKITEXT_2_TEST = DATA / "datasets" / "wikitext-2" / "test.parquet"
WIKITEXT_2_TRAIN = DATA / "datasets" / "wikitext-2-train" / "train.parquet"

#: GLUE's SST-2 splits, which `cargo xtask fetch sst2` downloads (D156).
SST2_VALIDATION = DATA / "datasets" / "sst2-validation" / "validation.parquet"
SST2_TRAIN = DATA / "datasets" / "sst2-train" / "train.parquet"

#: The 5,000 validation file names used (D25): every tenth image.
IMAGENET_LIST = Path(__file__).resolve().parent / "imagenet_val_5000.txt"


def model_path(name: str) -> Path:
    """The ONNX file of the exported model `name`."""
    return MODELS / name / "model.onnx"
