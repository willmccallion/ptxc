"""The ImageNet validation images D25 lists, taken out of Hugging Face's
`ILSVRC/imagenet-1k` parquet shards under their original names, with each
image's class (D89)."""

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pyarrow.parquet as pq

#: The shards' checksums, as `sha256sum` writes them, beside the shards.
CHECKSUMS = "SHA256SUMS"

#: The file each extracted image's class is written to, beside the images.
LABELS = "labels.json"

#: A shard's name for an image: its original name with its synset appended.
SUFFIXED = re.compile(r"(?P<stem>ILSVRC2012_val_\d{8})_(?P<synset>n\d{8})\.JPEG")

#: How many bytes of a shard are hashed at a time.
HASH_CHUNK = 1 << 24


def original_name(path: str) -> tuple[str, str]:
    """A shard's image name as its original file name and its synset:
    `ILSVRC2012_val_00000001_n01751748.JPEG` is `ILSVRC2012_val_00000001.JPEG`,
    of synset `n01751748`."""
    match = SUFFIXED.fullmatch(path)
    if match is None:
        raise ValueError(f"{path!r} is not a validation image's suffixed name")
    return f"{match['stem']}.JPEG", match["synset"]


def sha256(path: Path) -> str:
    """The file's SHA-256, in hex."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_shards(snapshot: Path) -> list[Path]:
    """The shards `snapshot/SHA256SUMS` lists, each checked against its
    checksum."""
    shards = []
    for line in (snapshot / CHECKSUMS).read_text().splitlines():
        expected, name = line.split()
        shard = snapshot / name
        if sha256(shard) != expected:
            raise ValueError(f"{shard} does not match its checksum in {CHECKSUMS}")
        shards.append(shard)
    return shards


def rows(shards: Iterable[Path]) -> Iterator[tuple[str, bytes, int]]:
    """Every image in `shards`: its suffixed name, its JPEG bytes and its
    class."""
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(columns=["image", "label"]):
            images = batch.column("image")
            yield from zip(
                images.field("path").to_pylist(),
                images.field("bytes").to_pylist(),
                batch.column("label").to_pylist(),
                strict=True,
            )


def check_class_order(classes: dict[str, int]) -> None:
    """Checks that each synset's class is its position among the synsets in
    sorted order, as torchvision numbers ImageNet's classes."""
    expected = {synset: index for index, synset in enumerate(sorted(classes))}
    if classes != expected:
        raise ValueError("the shards' classes are not their synsets' positions in sorted order")


def extract(shards: Iterable[Path], names: list[str], out: Path) -> dict[str, int]:
    """Writes each of `names` from `shards` into `out` under its original
    name, byte for byte, and each one's class to `out/labels.json`, in the
    order of `names`. Returns the classes."""
    wanted = set(names)
    labels: dict[str, int] = {}
    classes: dict[str, int] = {}
    out.mkdir(parents=True, exist_ok=True)
    for path, data, label in rows(shards):
        name, synset = original_name(path)
        if classes.setdefault(synset, label) != label:
            raise ValueError(f"{synset} is both class {classes[synset]} and class {label}")
        if name not in wanted:
            continue
        if name in labels:
            raise ValueError(f"{name} appears in the shards twice")
        (out / name).write_bytes(data)
        labels[name] = label
    check_class_order(classes)
    if missing := wanted - labels.keys():
        example = min(missing)
        raise ValueError(f"{len(missing)} listed images are not in the shards, such as {example}")
    ordered = {name: labels[name] for name in names}
    (out / LABELS).write_text(json.dumps(ordered, indent=2) + "\n")
    return ordered


def labels(directory: Path) -> dict[str, int]:
    """The classes `extract` wrote for the images in `directory`."""
    return json.loads((directory / LABELS).read_text())
