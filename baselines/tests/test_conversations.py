"""The conversations `ptxc chat` is checked on."""

import pytest

from ptxc_baselines import conversations, tokenizer


@pytest.fixture
def bytewise():
    """A tokenizer of single bytes, and a mark it finds in a text."""
    vocab = {character: at for at, character in enumerate(tokenizer.byte_characters().values())}
    mark = {"id": len(vocab), "content": "<|mark|>", "special": True}
    flags = dict.fromkeys(["single_word", "lstrip", "rstrip", "normalized"], False)
    return {
        "added_tokens": [mark | flags],
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }


TEXTS = [f"<|mark|>{at}" for at in range(len(conversations.CONVERSATIONS))]


def test_a_case_holds_a_conversation_and_the_tokens_it_is_written_in(bytewise):
    cases = conversations.cases(bytewise, TEXTS)

    assert [case["thinking"] for case in cases].count(True) == 2
    assert cases[2]["messages"][0]["role"] == "system"
    assert [len(case["tokens"]) for case in cases] == [2] * len(TEXTS)
    assert cases[0]["tokens"][0] == 256
