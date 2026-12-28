"""Build the text sent to the model."""

import json
from pathlib import Path

from .models import Function


INSTRUCTIONS_FILE = Path(__file__).with_name(
    "prompt_instructions.json"
)


def load_instructions() -> str:
    """Load and format the prompt instructions."""
    with INSTRUCTIONS_FILE.open(encoding="utf-8") as file:
        data = json.load(file)

    sections = []

    for section in data["sections"]:
        title = section["title"]
        rules = section["rules"]

        content = "\n".join(f"- {rule}" for rule in rules)
        sections.append(f"{title}:\n{content}")

    return "\n\n".join(sections)


INSTRUCTIONS = load_instructions()


def describe(function: Function) -> str:
    """Describe one function on one line."""
    params = ", ".join(
        f"{name}: {param.type}"
        for name, param in function.parameters.items()
    )
    return f"- {function.name}({params}): {function.description}"


def build_prompt(request: str, functions: list[Function]) -> str:
    """Build a chat prompt in the Qwen format."""
    listing = "\n".join(describe(function) for function in functions)

    return (
        f"<|im_start|>system\n{INSTRUCTIONS}\n\n"
        f"Functions:\n{listing}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
