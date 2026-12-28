"""Tests of decoder, with all modules working together."""

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

from src.constraints import value_constraint
from src.decoder import Decoder
from src.llm import LLM
from src.models import parse_functions
from src.vocabulary import Vocabulary
from tests.fake import FUNCTIONS, FakeSDK, make_vocab


def make_decoder(folder: Path, sdk: object, limit: int = 200) -> Decoder:
    vocab = Vocabulary.from_file(make_vocab(folder))
    return Decoder(llm=LLM(sdk=sdk), vocab=vocab, max_tokens=limit)


def test_full_call(tmp_path: Path) -> None:
    sdk = FakeSDK(answers=[b'fn_add_', 'é \\"x\\""'.encode(), b"true}"],
                  vocab="")
    decoder = make_decoder(tmp_path, sdk)
    call = decoder.decode("p", parse_functions(FUNCTIONS))
    assert call.name == "fn_add_all"
    assert call.parameters == {"text": 'é "x"', "flag": True}


def test_no_parameters(tmp_path: Path) -> None:
    sdk = FakeSDK(answers=[b'go"'], vocab="")
    functions = parse_functions([{"name": "go"}])
    call = make_decoder(tmp_path, sdk).decode("p", functions)
    assert call.parameters == {}


def test_value_cut_at_limit(tmp_path: Path) -> None:
    sdk = FakeSDK(answers=[b"abc"], vocab="")
    decoder = make_decoder(tmp_path, sdk, limit=2)
    with pytest.raises(ValueError, match="too long"):
        decoder.generate("x", value_constraint("string"))


def test_unfinished_value_fails(tmp_path: Path) -> None:
    sdk = FakeSDK(answers=[b"-"], vocab="")
    decoder = make_decoder(tmp_path, sdk, limit=1)
    with pytest.raises(ValueError, match="too long"):
        decoder.generate("x", value_constraint("number"))


class RandomSDK(BaseModel):
    """A model that gives random scores."""

    seed: int

    def encode(self, text: str) -> np.ndarray:
        """Encode text as bytes."""
        return np.array([list(text.encode())])

    def get_logits_from_input_ids(self, ids: list[int]) -> list[float]:
        """Return random but reproducible scores."""
        rng = np.random.default_rng(self.seed + len(ids))
        scores: list[float] = rng.random(256).tolist()
        return scores


@pytest.mark.parametrize("seed", range(30))
def test_always_valid_with_random_model(tmp_path: Path, seed: int) -> None:
    decoder = make_decoder(tmp_path, RandomSDK(seed=seed), limit=2000)
    call = decoder.decode("p", parse_functions(FUNCTIONS))
    data = json.loads(json.dumps(call.model_dump(), allow_nan=False))
    types = {"fn_add": [float, int], "fn_add_all": [str, bool]}
    assert [type(v) for v in data["parameters"].values()] == types[call.name]
