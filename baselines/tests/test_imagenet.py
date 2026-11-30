"""Taking the listed validation images out of the parquet shards."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ptxc_baselines import imagenet

#: Three images of two synsets, as the shards store them.
ROWS = [
    ("ILSVRC2012_val_00000002_n01440764.JPEG", b"tench", 0),
    ("ILSVRC2012_val_00000001_n01443537.JPEG", b"goldfish", 1),
    ("ILSVRC2012_val_00000003_n01440764.JPEG", b"another tench", 0),
]


def write_snapshot(directory, rows=ROWS):
    """`rows` as one shard in `directory/data/`, with its checksum."""
    images = pa.array(
        [{"bytes": data, "path": path} for path, data, _ in rows],
        type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
    )
    table = pa.table({"image": images, "label": pa.array([label for *_, label in rows])})
    (directory / "data").mkdir()
    shard = directory / "data" / "validation-00000-of-00001.parquet"
    pq.write_table(table, shard)
    checksum = imagenet.sha256(shard)
    (directory / imagenet.CHECKSUMS).write_text(f"{checksum} data/{shard.name}\n")
    return directory


def test_a_suffixed_name_gives_the_original_name_and_its_synset():
    name = imagenet.original_name("ILSVRC2012_val_00000001_n01751748.JPEG")

    assert name == ("ILSVRC2012_val_00000001.JPEG", "n01751748")


def test_a_name_without_a_synset_is_rejected():
    with pytest.raises(ValueError, match="not a validation image's suffixed name"):
        imagenet.original_name("ILSVRC2012_val_00000001.JPEG")


def test_shards_matching_their_checksums_are_listed(tmp_path):
    snapshot = write_snapshot(tmp_path)

    shards = imagenet.verified_shards(snapshot)

    assert [shard.name for shard in shards] == ["validation-00000-of-00001.parquet"]


def test_a_shard_that_differs_from_its_checksum_is_rejected(tmp_path):
    snapshot = write_snapshot(tmp_path)
    wrong = "0" * 64
    (snapshot / imagenet.CHECKSUMS).write_text(f"{wrong} data/validation-00000-of-00001.parquet\n")

    with pytest.raises(ValueError, match="does not match its checksum"):
        imagenet.verified_shards(snapshot)


def test_listed_images_are_written_byte_for_byte_with_their_classes_in_list_order(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    shards = imagenet.verified_shards(write_snapshot(snapshot))
    out = tmp_path / "imagenet-val"
    names = ["ILSVRC2012_val_00000003.JPEG", "ILSVRC2012_val_00000001.JPEG"]

    classes = imagenet.extract(shards, names, out)

    assert classes == {"ILSVRC2012_val_00000003.JPEG": 0, "ILSVRC2012_val_00000001.JPEG": 1}
    assert (out / "ILSVRC2012_val_00000003.JPEG").read_bytes() == b"another tench"
    assert (out / "ILSVRC2012_val_00000001.JPEG").read_bytes() == b"goldfish"
    assert not (out / "ILSVRC2012_val_00000002.JPEG").exists()
    assert list(json.loads((out / imagenet.LABELS).read_text())) == names
    assert imagenet.labels(out) == classes


def test_a_listed_image_missing_from_the_shards_is_an_error(tmp_path):
    shards = imagenet.verified_shards(write_snapshot(tmp_path))

    with pytest.raises(ValueError, match="1 listed images are not in the shards"):
        imagenet.extract(shards, ["ILSVRC2012_val_00000009.JPEG"], tmp_path / "out")


def test_classes_out_of_their_synsets_sorted_order_are_an_error(tmp_path):
    swapped = [(path, data, 1 - label) for path, data, label in ROWS]
    shards = imagenet.verified_shards(write_snapshot(tmp_path, swapped))

    with pytest.raises(ValueError, match="not their synsets' positions in sorted order"):
        imagenet.extract(shards, ["ILSVRC2012_val_00000001.JPEG"], tmp_path / "out")


def test_a_synset_with_two_classes_is_an_error(tmp_path):
    clashing = [*ROWS[:2], ("ILSVRC2012_val_00000003_n01440764.JPEG", b"tench", 1)]
    shards = imagenet.verified_shards(write_snapshot(tmp_path, clashing))

    with pytest.raises(ValueError, match="n01440764 is both class 0 and class 1"):
        imagenet.extract(shards, ["ILSVRC2012_val_00000001.JPEG"], tmp_path / "out")
