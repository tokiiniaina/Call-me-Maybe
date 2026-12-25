"""Tests of prompt."""

from src.models import Function, parse_functions
from src.prompt import build_prompt, describe
from tests.fake import FUNCTIONS


def test_describe() -> None:
    functions = parse_functions(FUNCTIONS)
    assert describe(functions[0]) == "- fn_add(a: number, b: integer): Add."
    assert describe(Function(name="f")) == "- f(): "


def test_prompt_contains_everything() -> None:
    text = build_prompt("Add 1 and 2", parse_functions(FUNCTIONS))
    assert "fn_add_all(text: string, flag: boolean)" in text
    assert "<|im_start|>user\nAdd 1 and 2<|im_end|>" in text
    assert text.endswith("</think>\n\n")
