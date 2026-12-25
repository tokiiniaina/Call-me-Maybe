"""Build the text sent to the model."""

from .models import Function

INSTRUCTIONS = (
    "You translate the user request into one function call. "
    "Choose the best function and take the argument values from the "
    "request. Keep the minus sign of negative numbers. "
    "Copy strings exactly. When an argument is a regular "
    "expression, write the pattern."
)


def describe(function: Function) -> str:
    """Describe one function on one line."""
    params = ", ".join(
        f"{name}: {param.type}"
        for name, param in function.parameters.items()
    )
    return f"- {function.name}({params}): {function.description}"


def build_prompt(request: str, functions: list[Function]) -> str:
    """Build a chat prompt in the Qwen format.

    The empty think block tells Qwen3 to answer directly.
    """
    listing = "\n".join(describe(function) for function in functions)
    return (
        f"<|im_start|>system\n{INSTRUCTIONS}\n\n"
        f"Functions:\n{listing}<|im_end|>\n"
        f"<|im_start|>user\n{request}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )