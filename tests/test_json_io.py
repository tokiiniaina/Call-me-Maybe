"""Tests of json_io."""

from pathlib import Path

import pytest

from src.json_io import load_json, save_json


def test_round_trip_creates_folders(tmp_path: Path) -> None:
    path = str(tmp_path / "a" / "b.json")
    save_json(path, [{"text": "é \"x\""}])
    assert load_json(path) == [{"text": "é \"x\""}]


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot read"):
        load_json(str(tmp_path / "none.json"))


@pytest.mark.parametrize("content", [b"", b"[1,]", b"\xff", b"[" * 100000])
def test_invalid_json(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(content)
    with pytest.raises(ValueError, match="invalid JSON"):
        load_json(str(path))


def test_cannot_write(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="cannot write"):
        save_json(str(tmp_path), [])
