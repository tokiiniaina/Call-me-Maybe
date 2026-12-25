"""Tests of llm."""

import sys
from types import SimpleNamespace

import pytest

from src.llm import LLM
from tests.fake import FakeSDK


def test_wrapper() -> None:
    llm = LLM(sdk=FakeSDK(answers=[b"a"], vocab="v.json"))
    assert llm.encode("ab") == [97, 98]
    assert llm.encode("") == []
    assert llm.logits([1])[97] == 1.0
    assert llm.vocab_path() == "v.json"


def test_load_uses_the_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    module = SimpleNamespace(Small_LLM_Model=lambda: "model")
    monkeypatch.setitem(sys.modules, "llm_sdk", module)
    assert LLM.load().sdk == "model"
