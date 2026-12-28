"""Tests for JSON numbers and scientific notation."""

import pytest

from src.constraints import parse_value, value_constraint, NumberConstraint


@pytest.mark.parametrize(
    "value, expected",
    [
        ("1.5e-4", 0.00015),
        ("-2.0e3", -2000.0),
        ("3E+5", 300000.0),
        ("-4.25E-2", -0.0425),
        ("12", 12.0),
        ("-3.75", -3.75),
        ("0", 0.0),
    ],
)
def test_parse_scientific_numbers(value: str, expected: float) -> None:
    assert parse_value("number", value) == pytest.approx(expected)


@pytest.mark.parametrize(
    "value",
    [
        b"1.5e-4",
        b"-2.0e3",
        b"3E+5",
        b"-4.25E-2",
        b"12",
        b"-3.75",
        b"0",
    ],
)
def test_scientific_numbers_are_complete(value: bytes) -> None:
    constraint = value_constraint("number")
    assert constraint.is_complete(value)


@pytest.mark.parametrize(
    "value",
    [
        b"",
        b"-",
        b"1.",
        b"1e",
        b"1e-",
        b"1e+",
        b"1.5e",
        b"1.5e-",
    ],
)
def test_incomplete_numbers_are_valid_prefixes(value: bytes) -> None:
    constraint = value_constraint("number")
    assert constraint.is_partial(value)
    assert not constraint.is_complete(value)


@pytest.mark.parametrize(
    "value",
    [
        b"01",
        b"-01",
        b"1.",
        b".5",
        b"1e",
        b"1e-",
        b"1e+",
        b"1e2e3",
        b"--2",
        b"NaN",
        b"Infinity",
    ],
)
def test_invalid_complete_numbers_are_rejected(value: bytes) -> None:
    constraint = value_constraint("number")
    assert not constraint.is_complete(value)


def test_scientific_number_can_be_finished_by_terminator() -> None:
    constraint = value_constraint("number")

    result = constraint.feed(b"", b"-2.0e3}")

    assert result == (b"-2.0e3", True)


def test_scientific_number_can_be_generated_in_multiple_tokens() -> None:
    constraint = value_constraint("number")

    first = constraint.feed(b"", b"1.5")
    assert first == (b"1.5", False)

    second = constraint.feed(b"1.5", b"e-")
    assert second == (b"1.5e-", False)

    third = constraint.feed(b"1.5e-", b"4}")
    assert third == (b"1.5e-4", True)


def test_integer_constraint_does_not_accept_exponent() -> None:
    constraint = value_constraint("integer")

    assert constraint.is_complete(b"42")
    assert not constraint.is_complete(b"4.2")
    assert not constraint.is_complete(b"4e2")


def test_overflow_is_rejected() -> None:
    with pytest.raises(ValueError, match="too large"):
        parse_value("number", "1e999")


def test_number_constraint_rejects_float_overflow() -> None:
    constraint = NumberConstraint(
        integer=False,
        terminators=b",}",
    )

    assert not constraint.is_complete(b"1e309")
    assert not constraint.is_complete(b"31e+1556545369807148123788017")


def test_large_number_with_negative_exponent_is_valid() -> None:
    constraint = NumberConstraint(
        integer=False,
        terminators=b",}",
    )

    assert constraint.is_complete(
        b"999999999999999999999e-100"
    )


def test_integer_constraint_accepts_large_integer() -> None:
    constraint = NumberConstraint(
        integer=True,
        terminators=b",}",
    )

    assert constraint.is_complete(b"999999999999999999999999999999")
