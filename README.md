*This project has been created as part of the 42 curriculum by <login>.*

# Call Me Maybe

## Description

This program turns a natural language request into a function call written
in JSON. It does not run the function: `What is the sum of 2 and 3?` gives
`{"name": "fn_add_numbers", "parameters": {"a": 2.0, "b": 3.0}}`.

It uses the small model `Qwen/Qwen3-0.6B` and **constrained decoding**, so
the model cannot write invalid JSON or a wrong type.

## Instructions

Requirements: Python 3.10+, `uv`, and the provided `llm_sdk/` folder copied
at the root of the repository (next to `src/`).

```bash
make install      # uv sync
make run          # uv run python -m src
make debug        # run with pdb
make lint         # flake8 and mypy
make lint-strict  # flake8 and mypy --strict
make test         # pytest
make clean        # remove caches
```

## Example usage

```bash
uv run python -m src
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

Output file:

```json
[
    {
        "prompt": "Greet john",
        "name": "fn_greet",
        "parameters": {"name": "john"}
    }
]
```

The exit code is 0 if every prompt succeeded, 1 otherwise.

## Algorithm explanation

A language model reads token ids and returns one score (logit) per token.
We choose the next token ourselves, so we can forbid some of them.

1. The program writes the fixed JSON text: `{"name": "`.
2. The model is asked for the next token.
3. We take the token with the best score and check it. If it breaks the
   rule, its score becomes `-inf` and we try the next one. The result is the
   same as masking every invalid token, but only a few tokens are checked.
4. The token is added to the context. We repeat until the value is closed by
   its delimiter (`"` for a string or a name, `,` or `}` for the others).
5. The program writes the next fixed part, such as `, "b": `, and the model
   generates the next value.

Tokens are compared **byte by byte**. The vocabulary file stores bytes as
characters (`Ġ` is a space), so `vocabulary.py` converts them back. A token
can contain only half of a character such as `é`, and this works because the
rules accept an unfinished UTF-8 sequence.

| Value | Allowed content |
|-------|-----------------|
| function name | exactly one of the defined names |
| `number` | `-?(0\|[1-9][0-9]*)(\.[0-9]+)?` |
| `integer` | `-?(0\|[1-9][0-9]*)` |
| `boolean` | `true` or `false` |
| `string` | valid JSON string content, valid UTF-8 |

A value is limited to 200 tokens. At the limit, the last complete value is
kept. If there is none, the prompt is reported and left out of the output.

## Design decisions

| File | Role |
|------|------|
| `json_io.py` | read and write JSON files, clear file errors |
| `models.py` | pydantic models and input validation |
| `llm.py` | the only file that talks to `llm_sdk` (public methods) |
| `prompt.py` | text sent to the model |
| `vocabulary.py` | token id to bytes |
| `logits.py` | best allowed token |
| `constraints.py` | rules for each kind of value |
| `decoder.py` | generation loop and JSON structure |
| `__main__.py` | arguments, errors, program flow |

- The model only chooses the name and the values. The rest of the JSON has
  only one possible form, so asking the model would waste time.
- The function is always chosen by the model. There are no keyword rules.
- `number` values are written as floats (`2.0`), `integer` values as ints.
- Only `number`, `integer`, `string` and `boolean` parameters are supported.
  Nested types are part of the bonus.
- Numbers cannot use the exponent form (`1e5`).
- Very large `number` values lose precision, as any Python float does.

## Performance analysis

- **Reliability:** the structure and types are guaranteed by construction.
  Tests with a random model check this.
- **Accuracy:** depends on the model and the prompt. It has **not been
  measured** with Qwen3 yet. Target: 90%.
- **Speed:** the model is called only for names and values. The SDK
  recomputes the whole context at each call, so time grows with the number of
  functions. It has **not been measured** yet. Target: under 5 minutes.

## Challenges faced

- Tokens do not match JSON characters: one token can be `",` or `}}`. The
  value stops at the delimiter and the rest of the token is dropped.
- A function name can be the start of another (`fn_add`, `fn_add_all`): a
  name ends only when the model chooses `"`.
- Some byte sequences can start but never finish (UTF-16 surrogates), which
  blocked generation. They are now rejected.
- Special tokens such as `<|im_end|>` must not appear inside a string, so
  they are removed from the vocabulary.

## Testing strategy

One test file per module in `tests/`. A fake SDK with one token per byte
replaces the model, so tests are fast. `test_decoder.py` also runs the
decoder with random scores to check that the output stays valid.
These tests do not check the real model or its accuracy.

## Resources

- [JSON specification](https://www.json.org/json-en.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [BPE tokenization](https://huggingface.co/learn/llm-course/chapter6/5)
- [Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702)

**AI usage:** Claude (Anthropic) generated the source code, the tests, the
project configuration and this README from the subject and the project plan.
