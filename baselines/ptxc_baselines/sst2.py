"""GLUE's SST-2 sentences as BERT inputs (D156): each sentence tokenized by
the fine-tuned model's tokenizer and padded to a fixed sequence, in parts,
each with its sentences' sentiment labels."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import inputs, models

#: The tokens each sentence is padded to: SST-2's longest takes 66.
SEQUENCE = 128

#: The training sentences calibration reads, evenly spaced, none of them
#: validation sentences.
CALIBRATION_SENTENCES = 64


def sentences(parquet: Path) -> tuple[list[str], list[int]]:
    """The split's sentences and their labels, 0 negative and 1 positive."""
    table = pq.read_table(parquet, columns=["sentence", "label"])
    return table["sentence"].to_pylist(), table["label"].to_pylist()


def evenly_spaced(count: int, total: int) -> list[int]:
    """`count` indices spread evenly over `total`, as ImageNetV2's are."""
    if total < count:
        raise ValueError(f"{total} sentences are fewer than {count}")
    return [i * total // count for i in range(count)]


def calibration_choice(count: int, total: int, calibration: int) -> list[int]:
    """`count` of `total` sentences in calibration set `calibration` (D157):
    set 0 is `count` evenly spaced, which every set of five times as many
    also starts with, so a split too small for five, such as the
    validation split taken whole, still has it."""
    if calibration == 0:
        return evenly_spaced(count, total)
    return inputs.calibration_set(
        evenly_spaced(count * inputs.CALIBRATION_SETS, total), calibration
    )


def tokenized(texts: list[str]) -> list[np.ndarray]:
    """`texts` as the model's three inputs, `[len(texts), SEQUENCE]` each:
    token ids, attention mask and token types."""
    from transformers import AutoTokenizer

    name, revision = models.BERT_SST2
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    encoded = tokenizer(
        texts, padding="max_length", max_length=SEQUENCE, truncation=True, return_tensors="np"
    )
    if int(encoded["attention_mask"][:, -1].max()) != 0:
        raise ValueError(f"a sentence fills all {SEQUENCE} tokens and may have been cut")
    keys = ("input_ids", "attention_mask", "token_type_ids")
    return [encoded[key].astype(np.int64) for key in keys]


def write_parts(
    out: Path,
    split: str,
    texts: list[str],
    tensors: list[np.ndarray],
    labels: list[int],
    batch: int,
) -> None:
    """The sentences `texts`, tokenized as `tensors`, as input sets of
    `batch` each, `out/part-<k>`, each with its labels."""
    if batch <= 0 or len(texts) % batch:
        raise ValueError(
            f"a batch of {batch} does not divide {len(texts)} sentences into whole parts"
        )
    for part, start in enumerate(range(0, len(texts), batch)):
        rows = slice(start, start + batch)
        directory = out / f"part-{part:03}"
        description = {
            "kind": "sst2",
            "split": split,
            "sentences": texts[rows],
            "sequence": SEQUENCE,
        }
        inputs.write_set(directory, [tensor[rows] for tensor in tensors], description)
        inputs.write_labels(directory, labels[rows])
