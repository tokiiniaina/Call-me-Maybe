"""Tests of models."""

from typing import Any

import pytest

from src.models import (FunctionCall, Value, parse_functions,
                        parse_prompts)
from tests.fake import FUNCTIONS


def test_valid_inputs() -> None:
    assert len(parse_functions(FUNCTIONS)) == 2
    assert parse_prompts([{"prompt": "a"}])[0].prompt == "a"


@pytest.mark.parametrize("data", [
    [], {}, None, [{"name": ""}], [{"description": "x"}],
    [{"name": "f", "parameters": {"a": {"type": "array"}}}],
    [{"name": "f"}, {"name": "f"}],
])
def test_bad_functions(data: Any) -> None:
    with pytest.raises(ValueError):
        parse_functions(data)


@pytest.mark.parametrize("data", [{}, [{}], [{"prompt": 3}], ["hi"]])
def test_bad_prompts(data: Any) -> None:
    with pytest.raises(ValueError):
        parse_prompts(data)


@pytest.mark.parametrize("data", [[], [{"prompt": ""}]])
def test_empty_prompts_are_rejected(data: Any) -> None:
    with pytest.raises(ValueError):
        parse_prompts(data)


def test_result_keeps_types() -> None:
    values: dict[str, Value] = {"a": 2.0, "b": 3, "c": True, "d": "4"}
    call = FunctionCall(prompt="p", name="f", parameters=values)
    assert [type(v) for v in call.parameters.values()] == [
        float, int, bool, str]
