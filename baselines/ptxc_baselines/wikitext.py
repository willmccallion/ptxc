"""WikiText-2's test split as a language model's perplexity data (D123,
D173): the split's rows joined by blank lines, as Hugging Face's perplexity
guide joins them, tokenized by the model's own tokenizer, and cut into
windows of GPT-2's context, each scored apart. The tokens past the last
whole window are dropped."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import inputs, models

#: GPT-2's context, the tokens of each window.
WINDOW = 1024

#: The checkpoint whose tokenizer reads the text for each language model.
CHECKPOINTS = {"gpt2": models.GPT2, "qwen3": models.QWEN3}


def set_name(model: str, batch: int) -> str:
    """The name of the input set `model` reads in parts of `batch` windows;
    GPT-2's, the first made, does not name it."""
    reader = "" if model == "gpt2" else f"{model}-"
    return f"wikitext-2-test-{reader}window{WINDOW}-batch{batch}"


def joined_text(parquet: Path) -> str:
    """The rows of the split in `parquet`, joined by blank lines."""
    return "\n\n".join(pq.read_table(parquet, columns=["text"])["text"].to_pylist())


def token_ids(text: str, model: str) -> np.ndarray:
    """`text` as the token ids of `model`, one of `CHECKPOINTS`, from its
    tokenizer at the pinned revision."""
    from transformers import AutoTokenizer

    name, revision = CHECKPOINTS[model]
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    # The windows cut the text, which is far longer than a model's context.
    return np.array(tokenizer(text, verbose=False)["input_ids"], dtype=np.int64)


def windows(ids: np.ndarray, window: int) -> np.ndarray:
    """`ids` in rows of `window` tokens, the tokens past the last whole row
    dropped."""
    count = len(ids) // window
    return ids[: count * window].reshape(count, window)


def write_parts(out: Path, rows: np.ndarray, batch: int) -> None:
    """`rows` as input sets of `batch` windows each, `out/part-<k>`."""
    if batch <= 0 or len(rows) % batch:
        raise ValueError(f"a batch of {batch} does not divide {len(rows)} windows into whole parts")
    for part, start in enumerate(range(0, len(rows), batch)):
        description = {
            "kind": "wikitext-2",
            "split": "test",
            "window": rows.shape[1],
            "windows": list(range(start, start + batch)),
        }
        inputs.write_set(out / f"part-{part:03}", [rows[start : start + batch]], description)
