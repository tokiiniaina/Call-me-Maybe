"""More extreme cases: uv run python -m tests.extreme (loads the model)."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.robustness import GOOD_FUNCTIONS, GOOD_PROMPTS, ROOT, report


def launch(
    args: list[str], env: dict[str, str] | None = None
) -> tuple[int, str]:
    """Run the program. The code is -1 if it did not stop in time."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "src", *args], cwd=ROOT, timeout=300,
            capture_output=True, text=True, errors="replace",
            env={**os.environ, **(env or {})},
        )
    except subprocess.TimeoutExpired:
        return -1, "still running after 300s"
    return done.returncode, done.stderr


def check(
    name: str, folder: Path, prompts: str = GOOD_PROMPTS,
    functions: str = GOOD_FUNCTIONS, output: str = "",
    env: dict[str, str] | None = None,
) -> None:
    """A test passes if the program stops without a traceback."""
    inputs = folder / "input.json"
    inputs.write_text(prompts)
    definitions = folder / "functions.json"
    definitions.write_text(functions)
    code, errors = launch(
        ["--input", str(inputs),
         "--functions_definition", str(definitions),
         "--output", output or str(folder / "out.json")], env)
    ok = code in (0, 1) and "Traceback" not in errors
    report(ok, name, f"code {code}, {errors.strip()[-200:]}")


def main() -> None:
    """Run every case."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        pipe = folder / "pipe"
        os.mkfifo(pipe)
        read_only = folder / "read_only"
        read_only.mkdir(mode=0o500)
        many = [{"name": f"fn_{i}"} for i in range(2000)]
        accents = json.dumps([{"prompt": "Greet Zoë 🎉"}])

        check("name too long for output", folder, output="a" * 5000)
        check("output in read-only folder", folder,
              output=str(read_only / "out.json"))
        check("output parent is a file", folder,
              output=str(folder / "input.json" / "out.json"))
        check("output on a full disk", folder, output="/dev/full")
        check("output is a pipe", folder, output=str(pipe))
        check("ascii terminal with accents", folder, prompts=accents,
              env={"PYTHONIOENCODING": "ascii"})
        check("2000 functions", folder, functions=json.dumps(many))
        check("model not downloaded, offline", folder,
              env={"HF_HOME": str(folder / "hf"), "HF_HUB_OFFLINE": "1"})

        same = folder / "input.json"
        same.write_text(GOOD_PROMPTS)
        launch(["--input", str(same), "--output", str(same)])
        report(same.read_text() == GOOD_PROMPTS,
               "input not overwritten by output", "the input was replaced")

        old = folder / "old.json"
        old.write_text("old results")
        check("invalid unicode prompt", folder, output=str(old),
              prompts='[{"prompt": "\\ud800"}]')
        report(old.stat().st_size > 0, "old output not emptied", "0 bytes")


if __name__ == "__main__":
    main()
