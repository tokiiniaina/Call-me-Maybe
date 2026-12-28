"""Rules that say which bytes can form each JSON value."""

import codecs
import json
import math
import re

from pydantic import BaseModel

from .models import ParamType, Value

INTEGER = rb"-?(0|[1-9][0-9]*)"
NUMBER = (
    rb"-?(?:0|[1-9][0-9]*)"
    rb"(?:\.[0-9]+)?"
    rb"(?:[eE][+-]?[0-9]+)?"
)
NUMBER_START = (
    rb"-?(?:"
    rb"(?:0|[1-9][0-9]*)"
    rb"(?:\.[0-9]+)?"
    rb"(?:[eE][+-]?[0-9]*)?"
    rb"|"
    rb"(?:0|[1-9][0-9]*)\.[0-9]*"
    rb")?"
)
CHARS = rb'([^"\\\x00-\x1f]|\\["\\/fnrt])*'
ESCAPE_START = rb"\\?"
SURROGATE = rb"\xed[\xa0-\xbf]"


def is_utf8(data: bytes, final: bool) -> bool:
    """Check UTF-8. If not final, the last character may be cut."""
    if re.search(SURROGATE, data):
        return False
    try:
        codecs.getincrementaldecoder("utf-8")().decode(data, final)
    except UnicodeDecodeError:
        return False
    return True


class Constraint(BaseModel):
    """Base rule. A value ends when one of the terminators follows it."""

    terminators: bytes

    def is_partial(self, value: bytes) -> bool:
        """Tell if the bytes can be the beginning of a valid value."""
        raise NotImplementedError

    def is_complete(self, value: bytes) -> bool:
        """Tell if the bytes are a whole valid value."""
        raise NotImplementedError

    def forced(self, value: bytes) -> bytes | None:
        """Return a value if generation can be skipped, else None."""
        return None

    def feed(self, value: bytes, token: bytes) -> tuple[bytes, bool] | None:
        """Add a token to the value being generated.

        Returns:
            None if the token is forbidden, else the new value and
            True if the value is finished. Bytes after the terminator
            are dropped.
        """
        if not token:
            return None
        data = value + token
        for i in range(len(value), len(data)):
            if data[i] in self.terminators and self.is_complete(data[:i]):
                return data[:i], True
            if not self.is_partial(data[:i + 1]):
                return None
        return data, False


class ChoiceConstraint(Constraint):
    """The value is one of a fixed list."""

    choices: list[bytes]

    def is_partial(self, value: bytes) -> bool:
        """Tell if one choice starts with these bytes."""
        return any(choice.startswith(value) for choice in self.choices)

    def is_complete(self, value: bytes) -> bool:
        """Tell if the bytes are exactly one choice."""
        return value in self.choices

    def forced(self, value: bytes) -> bytes | None:
        """Return the only choice that starts with value, if there is one."""
        matching = [
            choice for choice in self.choices
            if choice.startswith(value)
        ]
        return matching[0] if len(matching) == 1 else None


class NumberConstraint(Constraint):
    """The value is a JSON number, or only an integer."""

    integer: bool = False

    def is_partial(self, value: bytes) -> bool:
        """Tell if the bytes can become a number."""
        value = value.removeprefix(b" ")
        if self.integer:
            pattern = rb"-?|" + INTEGER
        else:
            pattern = NUMBER_START

        return re.fullmatch(pattern, value) is not None

    def is_complete(self, value: bytes) -> bool:
        """Tell if the bytes form a valid, representable number."""
        value = value.removeprefix(b" ")
        if self.integer:
            return re.fullmatch(INTEGER, value) is not None

        if re.fullmatch(NUMBER, value) is None:
            return False

        try:
            return math.isfinite(float(value))
        except (ValueError, OverflowError):
            return False


class StringConstraint(Constraint):
    """The value is the content of a JSON string (without quotes)."""

    terminators: bytes = b'"'

    def is_partial(self, value: bytes) -> bool:
        """Tell if the bytes can continue a JSON string."""
        matched = re.fullmatch(CHARS + ESCAPE_START, value) is not None
        return matched and is_utf8(value, final=False)

    def is_complete(self, value: bytes) -> bool:
        """Tell if the string can be closed here."""
        matched = re.fullmatch(CHARS, value) is not None
        return matched and is_utf8(value, final=True)


def name_constraint(names: list[str]) -> Constraint:
    """Allow only the given names, escaped as in a JSON string."""
    choices = [
        json.dumps(name, ensure_ascii=False)[1:-1].encode() for name in names
    ]
    return ChoiceConstraint(terminators=b'"', choices=choices)


def value_constraint(kind: ParamType) -> Constraint:
    """Return the rule matching a parameter type."""
    if kind == "string":
        return StringConstraint()
    if kind == "boolean":
        return ChoiceConstraint(terminators=b",}", choices=[b"true", b"false"])
    return NumberConstraint(terminators=b",}", integer=kind == "integer")


def parse_value(kind: ParamType, text: str) -> Value:
    """Convert the generated text to the Python type of the parameter.

    Raises:
        ValueError: If the number is too large.
    """
    if kind == "string":
        return str(json.loads(f'"{text}"'))
    if kind == "boolean":
        return text == "true"
    if kind == "integer":
        return int(text)
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("number is too large")
    return number
