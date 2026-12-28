"""Tests for regex instructions in the prompt."""

from src.prompt import INSTRUCTIONS, build_prompt
from src.models import parse_functions
from tests.fake import FUNCTIONS


def test_prompt_explains_regex_patterns() -> None:
    assert r"\\d+" in INSTRUCTIONS
    assert "not an English description" in INSTRUCTIONS
    assert "plain text; copy it exactly, adding nothing" in INSTRUCTIONS


def test_built_prompt_contains_regex_instructions() -> None:
    prompt = build_prompt(
        "Replace every dot in 'file.txt' with an underscore.",
        parse_functions(FUNCTIONS),
    )

    assert r"\\d+" in prompt
    assert "file.txt" in prompt
