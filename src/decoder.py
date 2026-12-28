"""Generate a function call token by token."""

import json

from pydantic import BaseModel

from .constraints import (Constraint, name_constraint, parse_value,
                          value_constraint)
from .llm import LLM
from .logits import select_token
from .models import Function, FunctionCall, Value
from .prompt import build_prompt
from .vocabulary import Vocabulary


class Decoder(BaseModel):
    """Constrained decoding of one request.

    The fixed parts of the JSON are written by the program. The model
    only chooses the function name and the parameter values.
    """

    llm: LLM
    vocab: Vocabulary
    max_tokens: int = 200

    def generate(self, text: str, constraint: Constraint) -> str:
        """Generate one value following the constraint.

        Args:
            text: Everything written before the value.
            constraint: Rule that the value must respect.

        Raises:
            ValueError: If no valid value can be produced.
        """
        ids = self.llm.encode(text)
        value = b""
        complete: bytes | None = None
        for _ in range(self.max_tokens):
            forced = constraint.forced(value)
            if forced is not None:
                return forced.decode()
            token, (value, done) = select_token(
                self.llm.logits(ids),
                lambda i: constraint.feed(value, self.vocab.get(i)),
            )
            if done:
                return value.decode()
            ids.append(token)
            if constraint.is_complete(value):
                complete = value
        if complete is not None:
            return complete.decode()
        raise ValueError("the value is too long")

    def decode(self, request: str, functions: list[Function]) -> FunctionCall:
        """Return the function call that matches the request."""
        text = build_prompt(request, functions) + '{"name": "'
        names = [function.name for function in functions]
        raw_name = self.generate(text, name_constraint(names))
        name = str(json.loads(f'"{raw_name}"'))
        function = functions[names.index(name)]
        text += raw_name + '", "parameters": {'
        parameters: dict[str, Value] = {}
        for key, param in function.parameters.items():
            quote = '"' if param.type == "string" else ""
            separator = ", " if parameters else ""
            number = param.type in ("number", "integer")
            space = "" if number else " "
            text += f"{separator}{json.dumps(key)}:{space}{quote}"
            raw = self.generate(text, value_constraint(param.type))
            parameters[key] = parse_value(param.type, raw)
            text += raw + quote
        return FunctionCall(prompt=request, name=name, parameters=parameters)
