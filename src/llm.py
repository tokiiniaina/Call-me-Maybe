"""Thin wrapper around the public methods of llm_sdk."""

from typing import Any

from pydantic import BaseModel


class LLM(BaseModel):
    """Access to the language model."""

    sdk: Any

    @classmethod
    def load(cls) -> "LLM":
        """Load the default model of the SDK (Qwen/Qwen3-0.6B)."""
        from llm_sdk import Small_LLM_Model

        return cls(sdk=Small_LLM_Model())

    def encode(self, text: str) -> list[int]:
        """Turn a text into a flat list of token ids."""
        ids = self.sdk.encode(text).tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(i) for i in ids]

    def logits(self, ids: list[int]) -> list[float]:
        """Return one score per token for the next position."""
        scores: list[float] = self.sdk.get_logits_from_input_ids(ids)
        return scores

    def vocab_path(self) -> str:
        """Return the path of the vocabulary file."""
        return str(self.sdk.get_path_to_vocab_file())
