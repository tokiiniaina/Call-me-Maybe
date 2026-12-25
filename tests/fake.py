"""A fake SDK so that tests run without the real model.

One token is one byte: token id == byte value.
"""

import json
from pathlib import Path

from pydantic import BaseModel

from src.vocabulary import byte_table


class Ids(BaseModel):
    """Imitate the 2D tensor returned by the SDK."""

    data: list[int]

    def tolist(self) -> list[list[int]]:
        """Return a batch of one list."""
        return [self.data]


class FakeSDK(BaseModel):
    """Always 'wants' to write the next byte of the current answer."""

    answers: list[bytes]
    vocab: str
    prefix: int = -1

    def encode(self, text: str) -> Ids:
        """Encode text as bytes."""
        return Ids(data=list(text.encode()))

    def get_logits_from_input_ids(self, ids: list[int]) -> list[float]:
        """Give the best score to the next byte of the answer.

        A value starts after '"' or a space; bytes written since then
        are counted to find the position in the answer.
        """
        if self.prefix < 0 or len(ids) < self.prefix:
            self.prefix = len(ids)
        done = len(ids) - self.prefix
        answer = self.answers[0]
        scores = [0.0] * 256
        scores[answer[done]] = 1.0
        if done == len(answer) - 1:
            self.answers.pop(0)
            self.prefix = -1
        return scores

    def get_path_to_vocab_file(self) -> str:
        """Return the fake vocabulary file."""
        return self.vocab


def make_vocab(folder: Path) -> str:
    """Write a vocabulary with one token per byte."""
    chars = {byte: char for char, byte in byte_table().items()}
    path = folder / "vocab.json"
    path.write_text(json.dumps({chars[i]: i for i in range(256)}))
    return str(path)


FUNCTIONS = [
    {"name": "fn_add", "description": "Add.",
     "parameters": {"a": {"type": "number"}, "b": {"type": "integer"}},
     "returns": {"type": "number"}},
    {"name": "fn_add_all", "description": "Flags.",
     "parameters": {"text": {"type": "string"},
                    "flag": {"type": "boolean"}}},
]
