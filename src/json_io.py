"""Read and write JSON files."""

import json
from pathlib import Path
from typing import Any

MAX_SIZE = 10 * 1024 * 1024


def load_json(path: str) -> Any:
    """Return the content of a JSON file.

    Raises:
        ValueError: If the file cannot be read or is not valid JSON.
    """
    file_path = Path(path)
    if file_path.exists() and not file_path.is_file():
        raise ValueError(f"cannot read '{path}': not a regular file")
    if file_path.is_file() and file_path.stat().st_size > MAX_SIZE:
        raise ValueError(f"cannot read '{path}': file is too big")
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except OSError as error:
        raise ValueError(f"cannot read '{path}': {error.strerror}") from error
    except (ValueError, RecursionError) as error:
        raise ValueError(f"invalid JSON in '{path}': {error}") from error


def save_json(path: str, data: Any) -> None:
    """Write data to a JSON file, creating parent folders if needed.

    Raises:
        ValueError: If the file cannot be written.
    """
    text = json.dumps(data, indent=4, ensure_ascii=False, allow_nan=False)
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text + "\n")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"cannot write '{path}': {error}") from error


def check_output(path: str, inputs: list[str]) -> None:
    """Refuse an output that cannot or must not be written.

    Raises:
        ValueError: If it is not a regular file or is an input file.
    """
    output = Path(path)
    if not output.exists():
        return
    if not output.is_file():
        raise ValueError(f"cannot write '{path}': not a regular file")
    for name in inputs:
        if Path(name).exists() and output.samefile(name):
            raise ValueError(f"output '{path}' would overwrite an input")
