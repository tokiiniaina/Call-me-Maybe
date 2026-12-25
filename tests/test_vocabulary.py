"""Tests of vocabulary."""

import json
from pathlib import Path

import pytest

from src.vocabulary import Vocabulary, byte_table


def test_byte_table() -> None:
    table = byte_table()
    assert sorted(table.values()) == list(range(256))
    assert table["Ġ"] == ord(" ")
    assert table["Ċ"] == ord("\n")


def test_load(tmp_path: Path) -> None:
    path = tmp_path / "v.json"
    data = {"Ġhi": 0, "Ã©": 1, "<|im_end|>": 2, "€": 3}
    path.write_text(json.dumps(data), encoding="utf-8")
    vocab = Vocabulary.from_file(str(path))
    assert vocab.get(0) == b" hi"
    assert vocab.get(1) == "é".encode()
    assert vocab.get(2) == vocab.get(3) == vocab.get(99) == b""


def test_bad_format(tmp_path: Path) -> None:
    path = tmp_path / "v.json"
    path.write_text("[]")
    with pytest.raises(ValueError):
        Vocabulary.from_file(str(path))
