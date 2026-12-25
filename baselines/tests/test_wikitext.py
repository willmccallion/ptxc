"""WikiText-2's rows joined, windowed, in parts."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ptxc_baselines import inputs, wikitext


def test_rows_are_joined_by_blank_lines(tmp_path):
    parquet = tmp_path / "test.parquet"
    pq.write_table(pa.table({"text": ["", " = Title = \n", " A line .\n"]}), parquet)

    assert wikitext.joined_text(parquet) == "\n\n = Title = \n\n\n A line .\n"


def test_only_gpt2_s_set_leaves_its_model_out_of_its_name():
    names = [wikitext.set_name(model, "test", None, 4) for model in ("gpt2", "qwen3")]

    assert names == [
        "wikitext-2-test-window1024-batch4",
        "wikitext-2-test-qwen3-window1024-batch4",
    ]


def test_a_set_of_some_of_a_split_s_windows_names_how_many():
    name = wikitext.set_name("qwen3", "train", 128, 1)

    assert name == "wikitext-2-train-qwen3-window1024-128-batch1"


def test_windows_keep_the_tokens_in_order_and_drop_the_last_partial_one():
    rows = wikitext.windows(np.arange(10, dtype=np.int64), 4)

    np.testing.assert_array_equal(rows, [[0, 1, 2, 3], [4, 5, 6, 7]])


def test_parts_hold_a_batch_of_the_chosen_windows_each_and_name_them(tmp_path):
    rows = np.arange(40, dtype=np.int64).reshape(10, 4)

    wikitext.write_parts(tmp_path, "train", rows, [0, 1, 3, 5, 6, 8], 2)

    parts = inputs.parts(tmp_path)
    assert [part.name for part in parts] == ["part-000", "part-001", "part-002"]
    np.testing.assert_array_equal(inputs.read_set(parts[1])[0], rows[[3, 5]])
    description = json.loads((parts[2] / inputs.DESCRIPTION).read_text())
    assert description["split"] == "train"
    assert (description["window"], description["windows"]) == (4, [6, 8])


def test_a_batch_that_does_not_divide_the_windows_is_refused(tmp_path):
    with pytest.raises(ValueError, match="a batch of 4 does not divide 6 windows"):
        wikitext.write_parts(tmp_path, "test", np.zeros((9, 4), dtype=np.int64), list(range(6)), 4)
