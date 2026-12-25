"""Tests of the command line program."""

import json
from pathlib import Path

import pytest

from src.__main__ import main, parse_args
from src.llm import LLM
from tests.fake import FUNCTIONS, FakeSDK, make_vocab


def arguments(folder: Path, prompts: object) -> list[str]:
    functions = folder / "functions.json"
    functions.write_text(json.dumps(FUNCTIONS))
    inputs = folder / "input.json"
    inputs.write_text(json.dumps(prompts))
    return ["--functions_definition", str(functions),
            "--input", str(inputs), "--output", str(folder / "out.json")]


def use_fake(monkeypatch: pytest.MonkeyPatch, sdk: FakeSDK) -> None:
    monkeypatch.setattr(LLM, "load", classmethod(lambda cls: cls(sdk=sdk)))


def test_defaults() -> None:
    args = parse_args([])
    assert args.output == "data/output/function_calling_results.json"


def test_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = FakeSDK(answers=[b'fn_add"', b"2,", b"3}"],
                  vocab=make_vocab(tmp_path))
    use_fake(monkeypatch, sdk)
    assert main(arguments(tmp_path, [{"prompt": "2+3"}])) == 0
    assert json.loads((tmp_path / "out.json").read_text()) == [
        {"prompt": "2+3", "name": "fn_add", "parameters": {"a": 2.0, "b": 3}}]


def test_failed_prompt_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake(monkeypatch, FakeSDK(answers=[], vocab=make_vocab(tmp_path)))
    assert main(arguments(tmp_path, [{"prompt": "x"}])) == 1
    assert json.loads((tmp_path / "out.json").read_text()) == []


def test_bad_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(arguments(tmp_path, {"wrong": 1})) == 1
    assert "Error:" in capsys.readouterr().err
