"""Map token ids to the bytes they produce."""

from pydantic import BaseModel

from .json_io import load_json


def byte_table() -> dict[str, int]:
    """Return the character to byte table used by BPE vocabularies.

    Printable bytes are written as themselves. The other bytes are
    written with characters starting at code 256 (a space is 'Ġ').
    """
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    table = {chr(byte): byte for byte in printable}
    others = [byte for byte in range(256) if byte not in printable]
    for index, byte in enumerate(others):
        table[chr(256 + index)] = byte
    return table


class Vocabulary(BaseModel):
    """Bytes of every usable token."""

    tokens: dict[int, bytes]

    @classmethod
    def from_file(cls, path: str) -> "Vocabulary":
        """Load a vocabulary file of the form {token: id}.

        Special tokens such as <|im_end|> are ignored.

        Raises:
            ValueError: If the file is unreadable or badly formed.
        """
        data = load_json(path)
        if not isinstance(data, dict):
            raise ValueError("the vocabulary must be a JSON object")
        table = byte_table()
        tokens: dict[int, bytes] = {}
        for text, index in data.items():
            special = text.startswith("<|") and text.endswith("|>")
            if not special and all(char in table for char in text):
                tokens[index] = bytes(table[char] for char in text)
        return cls(tokens=tokens)

    def get(self, index: int) -> bytes:
        """Return the bytes of a token, or b'' if it is not usable."""
        return self.tokens.get(index, b"")
