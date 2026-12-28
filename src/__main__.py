"""Command line entry point: uv run python -m src."""

import argparse
import sys
import time

from .decoder import Decoder
from .json_io import check_output, load_json, save_json
from .llm import LLM
from .models import Function, Prompt, parse_functions, parse_prompts
from .prompt import load_instructions
from .vocabulary import Vocabulary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(prog="src", description=__doc__)
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_calling_results.json")
    return parser.parse_args(argv)


def log(message: str, error: bool = False) -> None:
    """Print a message. A broken terminal must not stop the program."""
    try:
        print(message, file=sys.stderr if error else sys.stdout, flush=True)
    except (OSError, ValueError):
        pass


def process(
    decoder: Decoder, prompts: list[Prompt], functions: list[Function]
) -> list[dict[str, object]]:
    """Decode every prompt. A failed prompt is reported and skipped."""
    results: list[dict[str, object]] = []
    for number, item in enumerate(prompts, start=1):
        log(f"[{number}/{len(prompts)}] {item.prompt!r}")
        try:
            call = decoder.decode(item.prompt, functions)
        except Exception as error:
            log(f"  Error: {error}", error=True)
            continue
        log(f"  -> {call.name} {call.parameters}")
        results.append(call.model_dump())
    return results


def run(args: argparse.Namespace) -> int:
    """Load the inputs, run the model and save the results.

    Returns:
        0 on success, 1 if at least one prompt failed.
    """
    check_output(args.output, [args.input, args.functions_definition])
    functions = parse_functions(load_json(args.functions_definition))
    prompts = parse_prompts(load_json(args.input))

    load_instructions()  # fail before the slow model loading

    start = time.perf_counter()
    llm = LLM.load()
    log(f"Model loading: {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    vocab = Vocabulary.from_file(llm.vocab_path())
    log(f"Vocabulary loading: {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    results = process(Decoder(llm=llm, vocab=vocab), prompts, functions)
    log(f"Generation: {time.perf_counter() - start:.2f}s")

    save_json(args.output, results)
    log(f"Saved {len(results)} result(s) to {args.output}")
    return 0 if len(results) == len(prompts) else 1


def main(argv: list[str] | None = None) -> int:
    """Run the program and turn every error into a clear message."""
    args = parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        log("Interrupted.", error=True)
    except Exception as error:
        log(f"Error: {error}", error=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
