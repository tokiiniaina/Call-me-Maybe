"""Tests for regex instructions in the prompt."""

from src.prompt import build_prompt, load_instructions
from src.models import parse_functions
from tests.fake import FUNCTIONS


def test_prompt_explains_regex_patterns() -> None:
    assert r"\\d+" in load_instructions()
    assert "not an English description" in load_instructions()
    assert "plain text; copy it exactly, adding nothing" in load_instructions()


def test_built_prompt_contains_regex_instructions() -> None:
    prompt = build_prompt(
        "Replace every dot in 'file.txt' with an underscore.",
        parse_functions(FUNCTIONS),
    )

    assert r"\\d+" in prompt
    assert "file.txt" in prompt
