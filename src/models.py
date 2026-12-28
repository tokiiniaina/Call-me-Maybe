"""Pydantic models for the input and output data."""

from typing import Any, Literal

from pydantic import (BaseModel, Field, StrictBool, StrictFloat, StrictInt,
                      StrictStr, TypeAdapter, ConfigDict)

ParamType = Literal["number", "integer", "string", "boolean"]
Value = StrictBool | StrictInt | StrictFloat | StrictStr


class Parameter(BaseModel):
    """Type of one function parameter."""

    type: ParamType


class Function(BaseModel):
    """Definition of a function the model can call."""
    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1)
    description: str = ""
    parameters: dict[str, Parameter] = Field(default_factory=dict)
    returns: dict[str, Any] | None = None


class Prompt(BaseModel):
    """One natural language request."""

    model_config = ConfigDict(str_strip_whitespace=True)

    prompt: str = Field(min_length=1)


class FunctionCall(BaseModel):
    """One result written to the output file."""

    prompt: str
    name: str
    parameters: dict[str, Value]


def parse_functions(data: Any) -> list[Function]:
    """Validate the function definitions.

    Raises:
        ValueError: If the data is invalid, empty or has duplicate names.
    """
    functions = TypeAdapter(list[Function]).validate_python(data)
    if not functions:
        raise ValueError("no function is defined")
    names = [function.name for function in functions]
    if len(names) != len(set(names)):
        raise ValueError("function names must be unique")
    return functions


def parse_prompts(data: Any) -> list[Prompt]:
    """Validate the list of prompts."""
    prompts = TypeAdapter(list[Prompt]).validate_python(data)
    if not prompts:
        raise ValueError("no prompt provided")
    return prompts
