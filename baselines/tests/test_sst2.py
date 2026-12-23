"""SST-2's sentences as input sets, without the tokenizer."""

import json

import numpy as np
import onnx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from onnx import numpy_helper

from ptxc_baselines import sst2


def test_sentences_and_labels_are_read_from_the_split(tmp_path):
    parquet = tmp_path / "validation.parquet"
    table = pa.table({"sentence": ["good ", "bad "], "label": [1, 0], "idx": [0, 1]})
    pq.write_table(table, parquet)

    assert sst2.sentences(parquet) == (["good ", "bad "], [1, 0])


def test_sentences_are_spread_evenly():
    assert sst2.evenly_spaced(4, 10) == [0, 2, 5, 7]
    with pytest.raises(ValueError, match="fewer"):
        sst2.evenly_spaced(11, 10)


def test_parts_hold_a_batch_of_sentences_with_their_labels(tmp_path):
    texts = ["a", "b", "c", "d"]
    ids = np.arange(4 * sst2.SEQUENCE, dtype=np.int64).reshape(4, sst2.SEQUENCE)
    tensors = [ids, np.ones_like(ids), np.zeros_like(ids)]

    sst2.write_parts(tmp_path, "validation", texts, tensors, [1, 0, 0, 1], batch=2)

    second = tmp_path / "part-001"
    labels = numpy_helper.to_array(onnx.load_tensor(str(second / "label_0.pb")))
    first_ids = numpy_helper.to_array(onnx.load_tensor(str(second / "input_0.pb")))
    assert labels.tolist() == [0, 1]
    assert first_ids.tolist() == ids[2:].tolist()
    assert json.loads((second / "input_set.json").read_text())["sentences"] == ["c", "d"]


def test_a_batch_that_does_not_divide_the_sentences_is_refused(tmp_path):
    with pytest.raises(ValueError, match="does not divide"):
        sst2.write_parts(tmp_path, "train", ["a", "b", "c"], [], [0, 1, 0], batch=2)


def test_calibration_set_0_is_the_evenly_spaced_choice_and_sets_are_disjoint():
    sets = [sst2.calibration_choice(64, 67_349, k) for k in range(5)]

    assert sets[0] == sst2.evenly_spaced(64, 67_349)
    assert all(len(chosen) == 64 for chosen in sets)
    assert len({index for chosen in sets for index in chosen}) == 5 * 64
    assert sst2.calibration_choice(872, 872, 0) == list(range(872))
