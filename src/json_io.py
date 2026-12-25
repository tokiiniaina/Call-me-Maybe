"""Read and write JSON files."""

import json
from pathlib import Path
from typing import Any


def load_json(path: str) -> Any:
    """Return the content of a JSON file.

    Raises:
        ValueError: If the file cannot be read or is not valid JSON.
    """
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
