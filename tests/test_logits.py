"""Tests of logits."""

import pytest

from src.logits import select_token


def test_best_allowed_token() -> None:
    result = select_token([9.0, 1.0, 5.0], lambda i: "ok" if i else None)
    assert result == (2, "ok")


def test_nan_is_ignored() -> None:
    assert select_token([float("nan"), 1.0], lambda i: i)[0] == 1


@pytest.mark.parametrize("logits", [[], [1.0, 2.0], [float("-inf")]])
def test_nothing_allowed(logits: list[float]) -> None:
    with pytest.raises(ValueError):
        select_token(logits, lambda i: None)
