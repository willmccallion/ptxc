"""Perplexity data: WikiText-2's rows joined, windowed, in parts."""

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
    names = [wikitext.set_name(model, 4) for model in ("gpt2", "qwen3")]

    assert names == [
        "wikitext-2-test-window1024-batch4",
        "wikitext-2-test-qwen3-window1024-batch4",
    ]


def test_windows_keep_the_tokens_in_order_and_drop_the_last_partial_one():
    rows = wikitext.windows(np.arange(10, dtype=np.int64), 4)

    np.testing.assert_array_equal(rows, [[0, 1, 2, 3], [4, 5, 6, 7]])


def test_parts_hold_a_batch_of_windows_each_and_name_them(tmp_path):
    rows = np.arange(24, dtype=np.int64).reshape(6, 4)

    wikitext.write_parts(tmp_path, rows, 2)

    parts = inputs.parts(tmp_path)
    assert [part.name for part in parts] == ["part-000", "part-001", "part-002"]
    np.testing.assert_array_equal(inputs.read_set(parts[1])[0], rows[2:4])
    description = json.loads((parts[2] / inputs.DESCRIPTION).read_text())
    assert (description["window"], description["windows"]) == (4, [4, 5])


def test_a_batch_that_does_not_divide_the_windows_is_refused(tmp_path):
    with pytest.raises(ValueError, match="a batch of 4 does not divide 6 windows"):
        wikitext.write_parts(tmp_path, np.zeros((6, 4), dtype=np.int64), 4)
