"""The conversations `ptxc chat` is checked on: laid out by the chat template
that comes with Qwen3, whose tokens ptxc's own layout must equal (D185), and
replied to greedily by PyTorch, whose tokens ptxc's model must pick."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import inputs, tokenizer, wikitext

#: A passage longer than the shortest prompt program reads at once.
PASSAGE = (
    "The lighthouse at the end of the harbour was built in 1871, after three ships were lost "
    "on the rocks in a single winter. Its first keeper, a retired sailor, lived there for "
    "thirty years with his family and kept a diary of every storm he saw. In 1902 the oil lamp "
    "was replaced by an electric one, and the tower was raised by six metres so that its light "
    "could be seen from farther away. During the war the light was put out, and the tower was "
    "used to watch for aircraft. It was lit again in 1946, ran without a keeper from 1983, and "
    "was turned off for good in 2009, when ships no longer needed it. The town bought it for "
    "one pound, repaired the stairs and the glass, and opened it as a small museum, where the "
    "keeper's diary is the first thing a visitor sees."
)


@dataclass(frozen=True)
class Conversation:
    """What has been said, and whether the model is to think before it
    replies."""

    messages: list[tuple[str, str]]
    thinking: bool = False

    def as_messages(self) -> list[dict[str, str]]:
        return [{"role": role, "content": content} for role, content in self.messages]


#: Chosen for what they ask for (facts, reasoning, code, another language,
#: a list, a passage's summary) and for each part of the layout.
CONVERSATIONS = [
    Conversation([("user", "What is the capital of France, and what is it known for?")]),
    Conversation(
        [("user", "A train leaves at 9:40 and takes 2 hours 35 minutes. When does it arrive?")],
        thinking=True,
    ),
    Conversation(
        [
            ("system", "You are a careful programmer. Answer with code only."),
            ("user", "Write a Python function that reverses the words of a sentence."),
        ]
    ),
    Conversation([("user", "\u8bf7\u7528\u4e2d\u6587\u4ecb\u7ecd\u4e00\u4e0b\u957f\u57ce\u3002")]),
    Conversation(
        [
            ("user", "My name is Ada and I live in Lisbon."),
            ("assistant", "Nice to meet you, Ada! How can I help you today?"),
            ("user", "Suggest three things I could do in my city this weekend."),
        ]
    ),
    Conversation([("user", f"Summarize this in two sentences.\n\n{PASSAGE}")]),
    Conversation(
        [
            ("system", "Be brief."),
            ("user", "Is 91 a prime number?"),
            ("assistant", "No: 91 = 7 \u00d7 13."),
            ("user", "And 97?"),
        ],
        thinking=True,
    ),
    Conversation([("user", "Tell me a short story about a fox who learns to swim.")]),
]


def rendered(model: str) -> list[str]:
    """`CONVERSATIONS` up to where `model` replies, as its own chat template
    writes them."""
    from transformers import AutoTokenizer

    name, revision = wikitext.CHECKPOINTS[model]
    reader = AutoTokenizer.from_pretrained(name, revision=revision)
    return [
        reader.apply_chat_template(
            conversation.as_messages(),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=conversation.thinking,
        )
        for conversation in CONVERSATIONS
    ]


def write_parts(out: Path, model: str) -> None:
    """`model`'s tokens for each conversation, as input sets of one sequence
    each, `out/part-<k>`."""
    reader = tokenizer.loaded(tokenizer.read(model))
    for part, text in enumerate(rendered(model)):
        ids = np.array([reader.encode(text).ids], dtype=np.int64)
        description = {"kind": "conversation", "model": model, "text": text}
        inputs.write_set(out / f"part-{part:03}", [ids], description)


def cases(small: tokenizer.Description, texts: list[str]) -> list[dict[str, Any]]:
    """Each conversation, with the tokens `texts`, what it is written as, are
    in the tokenizer `small`."""
    reader = tokenizer.loaded(small)
    return [
        {
            "messages": conversation.as_messages(),
            "thinking": conversation.thinking,
            "tokens": reader.encode(text).ids,
        }
        for conversation, text in zip(CONVERSATIONS, texts, strict=True)
    ]
