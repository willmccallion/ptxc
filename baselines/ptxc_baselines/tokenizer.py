"""What `ptxc-tokenizer` is checked against: Hugging Face's `tokenizers`, on a
small tokenizer cut from Qwen3's that its tests keep, and on WikiText-2 with
the whole one."""

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from . import paths, wikitext

#: How many of Qwen3's merges the small tokenizer keeps, the first ones.
KEPT_MERGES = 1000

#: Texts the small tokenizer splits, chosen for the pattern's alternatives,
#: how each gives way to the next, and Unicode's composed characters.
TEXTS = [
    "",
    "Hello, world! The quick brown fox jumps over the lazy dog.",
    "it's we'RE I'LL he'd they've I'm don't it'S 'tis 'x '",
    "y'tisn't rock'n'roll o'clock's'st WE'LLS x'vex'dd it'\u017ft",
    "it'\u017f the long s, and 'l is no ending; 'r nor 'v",
    " 's !'s ''s",
    "in 2024, 3.14 and \u0661\u0662\u0663 or 1\u00bd\u00b2\u2167",
    "  two spaces,   three    four ",
    "a line\nanother\n\n  indented\r\n\r\n\tby a tab \n \t end\n",
    " \n ",
    "\n\n",
    "   ",
    "\t",
    "\tword \u3000!\u3000word\u00a0word\u0085word\u20281",
    "#include <stdio.h>\nint main(void) { return 0; } // done!!!\n\n\n",
    "!\r\n?\n x",
    " ?!  ?! \t?!",
    "caf\u00e9 cafe\u0301 \u1e69 s\u0323\u0307 \u212b \uac01 \u1100\u1161\u11a8",
    "\u0301a x\u0338y \u0915\u094d\u0937\u093f",
    "\u4f60\u597d\uff0c\u4e16\u754c\u3002\u3053\u3093\u306b\u3061\u306f",
    "\u0417\u0434\u0440\u0430\u0432\u0441\u0442\u0432\u0443\u0439 \u043c\u0438\u0440",
    "\u0627\u0644\u0633\u0644\u0627\u0645",
    "\U0001f600\U0001f469\u200d\U0001f680 \U0001f1e8\U0001f1e6!",
    "\u0000\u007f\u00ad\u00a1\u00ff\ufeff\ufffd",
    "aaaaaaaaaaaaaaa hhhehhehe tttthethe",
]

#: Bytes that are not the whole of a text, as tokens can leave them.
BYTES = [
    b"\xf0\x9f\x98\x80",
    b"\xf0\x9f\x98",
    b"\xf0\x9fa",
    b"\xe2\x82\xe2\x82\xac",
    b"\x80\xffb\xc3",
    b"\xed\xa0\x80\xc0\xaf",
]

#: The WikiText-2 text and its tokens, beside the tokenizer that read it.
WIKITEXT, WIKITEXT_TOKENS = "wikitext-2-test.txt", "wikitext-2-test.tokens.json"

Description = dict[str, Any]


def read(model: str) -> Description:
    """The `tokenizer.json` of `model`'s checkpoint, at the pinned revision."""
    from huggingface_hub import hf_hub_download

    name, revision = wikitext.CHECKPOINTS[model]
    return json.loads(Path(hf_hub_download(name, "tokenizer.json", revision=revision)).read_text())


def loaded(description: Description) -> Tokenizer:
    return Tokenizer.from_str(json.dumps(description))


def cut(whole: Description, merges: int) -> Description:
    """`whole` with only its first merges, and its added tokens after them."""
    kept = whole["model"]["merges"][:merges]
    joined = {first + second for first, second in kept}
    singles = [token for token in whole["model"]["vocab"] if len(token) == 1]
    vocab = {token: number for number, token in enumerate([*singles, *sorted(joined)])}
    added = [{**token, "id": len(vocab) + at} for at, token in enumerate(whole["added_tokens"])]
    return {
        **whole,
        "added_tokens": added,
        "model": {**whole["model"], "vocab": vocab, "merges": kept},
    }


def pieces(tokenizer: Tokenizer, text: str) -> list[list[str]]:
    """The tokens of each piece `text` is split into."""
    normalized = tokenizer.normalizer.normalize_str(text)
    split = tokenizer.pre_tokenizer.pre_tokenize_str(normalized)
    return [[token.value for token in tokenizer.model.tokenize(piece)] for piece, _ in split]


def glued(small: Description, texts: list[str]) -> Description:
    """`small` with a merge across each place `texts` are split, after its
    own: a text split anywhere else then has other tokens."""
    tokenizer = loaded(small)
    vocab, merges = dict(small["model"]["vocab"]), list(small["model"]["merges"])
    for text in texts:
        split = pieces(tokenizer, text)
        for before, after in pairwise(split):
            merge = [before[-1], after[0]]
            if merge not in merges:
                merges.append(merge)
                vocab.setdefault("".join(merge), len(vocab))
    first_added = small["added_tokens"][0]["id"]
    added = [
        {**token, "id": token["id"] - first_added + len(vocab)} for token in small["added_tokens"]
    ]
    model = {**small["model"], "vocab": vocab, "merges": merges}
    return {**small, "added_tokens": added, "model": model}


def cases(description: Description) -> Description:
    """What `tokenizers` makes of `TEXTS` and `BYTES` by `description`, whose
    added tokens it does not look for."""
    tokenizer = loaded({**description, "added_tokens": []})
    of_byte = {
        byte: tokenizer.token_to_id(character) for byte, character in byte_characters().items()
    }
    tokens = [[of_byte[byte] for byte in text] for text in BYTES]
    return {
        "encoded": [{"text": text, "tokens": tokenizer.encode(text).ids} for text in TEXTS],
        "decoded": [{"tokens": ids, "text": tokenizer.decode(ids)} for ids in tokens],
    }


def byte_characters() -> dict[int, str]:
    """GPT-2's character for each byte."""
    from transformers.convert_slow_tokenizer import bytes_to_unicode

    return bytes_to_unicode()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=True, indent=0) + "\n")


def write_golden(out: Path) -> Description:
    """Writes the small tokenizer and its cases in `out`, and returns it."""
    small = glued(cut(read("qwen3"), KEPT_MERGES), TEXTS)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "tokenizer.json", small)
    write_json(out / "cases.json", cases(small))
    return small


def write_whole(model: str, parquet: Path) -> Path:
    """`model`'s tokenizer, the text of `parquet` and its tokens, in
    `data/tokenizers/<model>/`, which it returns."""
    description = read(model)
    text = wikitext.joined_text(parquet)
    out = paths.TOKENIZERS / model
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "tokenizer.json", description)
    (out / WIKITEXT).write_text(text)
    write_json(out / WIKITEXT_TOKENS, loaded(description).encode(text).ids)
    return out
