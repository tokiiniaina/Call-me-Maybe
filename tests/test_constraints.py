"""Tests of constraints."""

import pytest

from src.constraints import name_constraint, parse_value, value_constraint
from src.models import ParamType


@pytest.mark.parametrize("kind, token, value", [
    ("number", b"-2.5}", b"-2.5"),
    ("number", b"0,", b"0"),
    ("integer", b"42}}", b"42"),
    ("boolean", b"false}", b"false"),
    ("string", b'a \\" b"}', b'a \\" b'),
    ("string", b'\\\\"', b"\\\\"),
    ("string", b'"', b""),
])
def test_finished(kind: ParamType, token: bytes, value: bytes) -> None:
    assert value_constraint(kind).feed(b"", token) == (value, True)


@pytest.mark.parametrize("kind", ["number", "integer"])
def test_number_with_one_leading_space(kind: ParamType) -> None:
    assert value_constraint(kind).feed(b"", b" 42}") == (b" 42", True)


@pytest.mark.parametrize("kind, token", [
    ("number", b"a"), ("number", b"01"), ("number", b"1.}"),
    ("number", b"}"), ("number", b"  1"), ("integer", b"1.5"),
    ("boolean", b"True"), ("string", b"\n"), ("string", b"\\x"),
    ("string", b"\\b"), ("string", b"\\u00e9"), ("string", b"\xed\xa0"),
    ("string", b"\xff"), ("string", b"\xc3\""), ("string", b""),
])
def test_forbidden(kind: ParamType, token: bytes) -> None:
    assert value_constraint(kind).feed(b"", token) is None


def test_multi_byte_character_split_in_two_tokens() -> None:
    rule = value_constraint("string")
    assert rule.feed(b"", b"\xc3") == (b"\xc3", False)
    assert rule.feed(b"\xc3", b"\xa9") == ("é".encode(), False)


def test_name_that_prefixes_another() -> None:
    rule = name_constraint(["fn_add", "fn_add_all"])
    assert rule.feed(b"fn_add", b'"') == (b"fn_add", True)
    assert rule.feed(b"fn_add", b"_all") == (b"fn_add_all", False)
    assert rule.feed(b"fn_", b'"') is None


def test_parse_value() -> None:
    assert parse_value("number", "2") == 2.0
    assert isinstance(parse_value("number", "2"), float)
    assert parse_value("integer", "-7") == -7
    assert parse_value("boolean", "false") is False
    assert parse_value("string", "a\\nb") == "a\nb"
    with pytest.raises(ValueError):
        parse_value("number", "9" * 400)
