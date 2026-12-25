"""WikiText-2 as a language model's perplexity data (D123, D173), its test
split, and as the text its int4 weights are rounded for (D176), windows of
its training split. A split's rows are joined by blank lines, as Hugging
Face's perplexity guide joins them, tokenized by the model's own tokenizer,
and cut into windows of GPT-2's context, each read apart. The tokens past
the last whole window are dropped."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import inputs, models

#: GPT-2's context, the tokens of each window.
WINDOW = 1024

#: The checkpoint whose tokenizer reads the text for each language model.
CHECKPOINTS = {"gpt2": models.GPT2, "qwen3": models.QWEN3}


def set_name(model: str, split: str, count: int | None, batch: int) -> str:
    """The name of the input set of `count` windows of `split`, or of them
    all, that `model` reads in parts of `batch`; GPT-2's, the first made, does
    not name it."""
    reader = "" if model == "gpt2" else f"{model}-"
    chosen = "" if count is None else f"-{count}"
    return f"wikitext-2-{split}-{reader}window{WINDOW}{chosen}-batch{batch}"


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


def write_parts(out: Path, split: str, rows: np.ndarray, chosen: list[int], batch: int) -> None:
    """The windows `chosen` of `rows`, those of `split`, as input sets of
    `batch` each, `out/part-<k>`."""
    if batch <= 0 or len(chosen) % batch:
        raise ValueError(
            f"a batch of {batch} does not divide {len(chosen)} windows into whole parts"
        )
    for part, start in enumerate(range(0, len(chosen), batch)):
        of_part = chosen[start : start + batch]
        description = {
            "kind": "wikitext-2",
            "split": split,
            "window": rows.shape[1],
            "windows": of_part,
        }
        inputs.write_set(out / f"part-{part:03}", [rows[of_part]], description)
