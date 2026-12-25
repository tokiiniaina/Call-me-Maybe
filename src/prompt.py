
"""Build the text sent to the model."""

from .models import Function

INSTRUCTIONS = """
You translate the user's request into exactly one function call.

GENERAL RULES:
- Choose the function that best matches the user's intent.
- Extract every argument from the user's request.
- Preserve strings exactly, including accents, spaces, punctuation,
  capitalization, and empty strings.
- Never invent, paraphrase, or translate argument values.
- Return the actual value requested, not a description of that value.

NUMBER RULES:
- Read numbers carefully, including negative signs and decimal points.
- Scientific notation must be interpreted correctly.
- In scientific notation, e or E means "times ten to the power of".
- Preserve the complete exponent, including its sign and all digits.
- Examples:
  1.5e-4 = 0.00015
  -2.0e3 = -2000
  3E+5 = 300000
  -4.25E-2 = -0.0425
- Never drop or alter digits from a number.

REGULAR EXPRESSION RULES:
- When a request asks for a regex, provide a valid regular expression
  pattern, not an English description.
- Convert the requested matching behavior into regex syntax.
- Escape special regex characters when they must be matched literally.
- Examples:
  "every dot" or "literal dot" -> \\\\.
  "all digits" or "every digit" -> \\\\d+
  "one or more digits" -> \\\\d+
  "the word cat" -> cat
  "uppercase vowels" -> [AEIOU]
- Remember that a dot (.) normally matches any character.
  To match an actual dot, use \\\\.
- Remember that \\\\d matches a digit.
  Do not use words such as "digits" or "numbers" as regex patterns.

REPLACEMENT RULES:
- The replacement argument is the exact replacement text requested.
- Copy symbols and punctuation literally.
- Never convert a symbol into its English name.
- Examples:
  "replace with an underscore" -> _
  "replace with an asterisk" -> *
  "replace with the word NUMBER" -> NUMBER
  "replace with X" -> X
- Do not confuse the regex pattern with the replacement text.
- Do not add regex syntax to the replacement unless explicitly requested.

OUTPUT RULES:
- Generate only the function call data required by the schema.
- Use the exact function name and parameter names provided.
- Do not add explanations or extra fields.
"""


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
