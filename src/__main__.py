"""Command line entry point: uv run python -m src."""

import argparse
import sys
import time

from .decoder import Decoder
from .json_io import load_json, save_json
from .llm import LLM
from .models import Function, Prompt, parse_functions, parse_prompts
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


def process(
    decoder: Decoder, prompts: list[Prompt], functions: list[Function]
) -> list[dict[str, object]]:
    """Decode every prompt. A failed prompt is reported and skipped."""
    results: list[dict[str, object]] = []
    for number, item in enumerate(prompts, start=1):
        print(f"[{number}/{len(prompts)}] {item.prompt!r}")
        try:
            call = decoder.decode(item.prompt, functions)
        except Exception as error:
            print(f"  Error: {error}", file=sys.stderr)
            continue
        print(f"  -> {call.name} {call.parameters}")
        results.append(call.model_dump())
    return results


def run(args: argparse.Namespace) -> int:
    """Load the inputs, run the model and save the results.

    Returns:
        0 on success, 1 if at least one prompt failed.
    """
    functions = parse_functions(load_json(args.functions_definition))
    prompts = parse_prompts(load_json(args.input))

    start = time.perf_counter()
    llm = LLM.load()
    print(f"Model loading: {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    vocab = Vocabulary.from_file(llm.vocab_path())
    print(f"Vocabulary loading: {time.perf_counter() - start:.2f}s")

    start = time.perf_counter()
    results = process(Decoder(llm=llm, vocab=vocab), prompts, functions)
    print(f"Generation: {time.perf_counter() - start:.2f}s")

    save_json(args.output, results)
    print(f"Saved {len(results)} result(s) to {args.output}")
    return 0 if len(results) == len(prompts) else 1


def main(argv: list[str] | None = None) -> int:
    """Run the program and turn every error into a clear message."""
    args = parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
