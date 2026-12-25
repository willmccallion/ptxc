"""The small tokenizer `ptxc-tokenizer` tests with, cut from a whole one."""

import json

import pytest

from ptxc_baselines import tokenizer

MERGES = [["a", "b"], ["ab", "c"], ["c", "a"]]


@pytest.fixture
def whole():
    characters = tokenizer.byte_characters().values()
    vocab = [*characters, *("".join(merge) for merge in MERGES)]
    return {
        "added_tokens": [
            {
                "id": len(vocab),
                "content": "<|end|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": r"\p{L}+|\p{N}"},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "vocab": {token: number for number, token in enumerate(vocab)},
            "merges": MERGES,
        },
    }


def test_a_cut_tokenizer_keeps_the_first_merges_and_numbers_its_tokens_afresh(whole):
    small = tokenizer.cut(whole, 1)

    assert small["model"]["merges"] == [["a", "b"]]
    assert sorted(small["model"]["vocab"].values()) == list(range(257))
    assert small["added_tokens"][0]["id"] == 257
    assert tokenizer.loaded(small).encode("abc").tokens == ["ab", "c"]


def test_a_text_that_is_not_split_where_it_was_has_other_tokens_once_glued(whole):
    glued = tokenizer.glued(tokenizer.cut(whole, 3), ["abc1"])

    assert glued["model"]["merges"][-1] == ["abc", "1"]
    assert glued["added_tokens"][0]["id"] == len(glued["model"]["vocab"])
    assert tokenizer.loaded(glued).encode("abc1").tokens == ["abc", "1"]
    unsplit = {**glued, "pre_tokenizer": glued["pre_tokenizer"]["pretokenizers"][1]}
    assert tokenizer.loaded(unsplit).encode("abc1").tokens == ["abc1"]


def test_the_golden_files_hold_every_text_and_the_bytes_no_text_ends_in(
    whole, tmp_path, monkeypatch
):
    monkeypatch.setattr(tokenizer, "read", lambda _: whole)

    tokenizer.write_golden(tmp_path)

    cases = json.loads((tmp_path / "cases.json").read_text())
    assert [case["text"] for case in cases["encoded"]] == tokenizer.TEXTS
    assert cases["decoded"][1]["text"] == "\ufffd"
