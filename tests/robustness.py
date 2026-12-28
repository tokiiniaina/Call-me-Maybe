"""Stress tests of the error handling.

Fast tests:          uv run python -m tests.robustness
With the real model: uv run python -m tests.robustness --model
"""

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable

from src.decoder import Decoder
from src.llm import LLM
from src.vocabulary import Vocabulary
from tests.fake import FUNCTIONS, FakeSDK, make_vocab

ROOT = Path(__file__).resolve().parent.parent
GOOD_PROMPTS = json.dumps([{"prompt": "What is 2 plus 3?"}])
GOOD_FUNCTIONS = json.dumps(FUNCTIONS)


def report(ok: bool, name: str, detail: str = "") -> None:
    """Print the result of one test."""
    print(f"{'OK ' if ok else 'KO '} {name}" + ("" if ok else f": {detail}"))


def limit_memory() -> None:
    """Stop a child process before it fills the whole RAM."""
    size = 2 * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_AS, (size, size))


def run(
    args: list[str], timeout: int, cwd: Path = ROOT, limit: bool = True
) -> tuple[int, str]:
    """Run the program. The code is -1 if it did not stop in time."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "src", *args], cwd=cwd, timeout=timeout,
            capture_output=True, text=True, errors="replace",
            preexec_fn=limit_memory if limit else None,
        )
    except subprocess.TimeoutExpired:
        return -1, f"still running after {timeout}s"
    return done.returncode, done.stderr


def check_cli(
    name: str, folder: Path, expected: int = 1,
    prompts: str | bytes = GOOD_PROMPTS, functions: str = GOOD_FUNCTIONS,
    input_path: str = "", output_path: str = "",
    extra: tuple[str, ...] = (), cwd: Path = ROOT,
    timeout: int = 60, limit: bool = True,
) -> None:
    """Expect a given exit code and no traceback."""
    inputs = folder / "input.json"
    if isinstance(prompts, str):
        prompts = prompts.encode()
    inputs.write_bytes(prompts)
    definitions = folder / "functions.json"
    definitions.write_text(functions)
    code, errors = run(
        ["--input", input_path or str(inputs),
         "--functions_definition", str(definitions),
         "--output", output_path or str(folder / "out.json"), *extra],
        timeout, cwd, limit,
    )
    ok = code == expected and "Traceback" not in errors
    lines = errors.strip().splitlines() or ["no message"]
    report(ok, name, f"code {code}, {lines[-1][:150]}")


def function(name: str = "fn", kind: str = "string") -> dict[str, object]:
    """Build one function definition."""
    return {"name": name, "parameters": {"a": {"type": kind}}}


def file_tests(folder: Path) -> None:
    """Bad paths and bad files. They stop before the model is loaded."""
    check_cli("missing input", folder, input_path=str(folder / "none"))
    check_cli("input is a folder", folder, input_path=str(folder))
    check_cli("endless input /dev/zero", folder, input_path="/dev/zero")
    pipe = folder / "pipe"
    os.mkfifo(pipe)
    check_cli("input is a pipe nobody writes", folder,
              input_path=str(pipe), timeout=10)
    check_cli("empty file", folder, prompts="")
    check_cli("trailing comma", folder, prompts='[{"prompt": "a"},]')
    check_cli("binary file", folder, prompts=b"\xff\xfe\x00\x81")
    check_cli("100000 nested lists", folder, prompts="[" * 100000)
    check_cli("object instead of list", folder, prompts='{"prompt": "a"}')
    check_cli("prompt is a number", folder, prompts='[{"prompt": 3}]')
    check_cli("prompt key missing", folder, prompts='[{"text": "a"}]')
    check_cli("no function", folder, functions="[]")
    check_cli("duplicate names", folder,
              functions=json.dumps([function(), function()]))
    check_cli("empty function name", folder,
              functions=json.dumps([function("")]))
    check_cli("unsupported type", folder,
              functions=json.dumps([function(kind="array")]))
    check_cli("unknown option", folder, expected=2, extra=("--wrong",))
    copy = folder / "copy"
    shutil.copytree(ROOT / "src", copy / "src")
    (copy / "src" / "prompt_instructions.json").unlink()
    check_cli("prompt_instructions.json missing", folder, cwd=copy)


def fake_decoder(folder: Path, answer: bytes) -> Decoder:
    """Build a decoder whose model always wants to write `answer`."""
    sdk = FakeSDK(answers=[answer], vocab=make_vocab(folder))
    return Decoder(llm=LLM(sdk=sdk),
                   vocab=Vocabulary.from_file(sdk.vocab))


def check_refused(name: str, action: Callable[[], object]) -> None:
    """Expect a ValueError instead of a result."""
    try:
        result = action()
    except ValueError:
        report(True, name)
    except Exception as error:
        report(False, name, f"unexpected {type(error).__name__}")
    else:
        report(False, name, f"accepted {str(result)[:40]!r}...")


def decoder_tests(folder: Path) -> None:
    """A model that never stops must not give a truncated value."""
    from src.constraints import StringConstraint, value_constraint

    endless = fake_decoder(folder, b"a" * 500)
    check_refused("string that never ends",
                  lambda: endless.generate("x", StringConstraint()))
    digits = fake_decoder(folder, b"9" * 500)
    check_refused("number that never ends",
                  lambda: digits.generate("x", value_constraint("number")))


def model_tests(folder: Path) -> None:
    """Extreme inputs with the real model (slow)."""
    cases = {
        "empty prompt list": [],
        "empty prompt": [""],
        "huge number": ["Add " + "9" * 400 + " and 1."],
        "prompt of 20000 words": ["hello " * 20000],
        "invalid unicode": ["Greet \ud800"],
    }
    for name, texts in cases.items():
        prompts = json.dumps([{"prompt": text} for text in texts])
        inputs = folder / "input.json"
        inputs.write_text(prompts)
        code, errors = run(
            ["--input", str(inputs), "--output", str(folder / "out.json")],
            300, limit=False,
        )
        report(code in (0, 1) and "Traceback" not in errors, name,
               f"code {code}, {errors[-150:]}")
    check_cli("output is a folder", folder, output_path=str(folder),
              timeout=300, limit=False)


def main() -> None:
    """Run the fast tests, then the slow ones if --model is given."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        file_tests(folder)
        decoder_tests(folder)
        if "--model" in sys.argv:
            model_tests(folder)


if __name__ == "__main__":
    main()
