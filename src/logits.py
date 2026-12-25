"""Select the best token that respects the constraints."""

from typing import Callable, TypeVar

import numpy as np

Result = TypeVar("Result")


def select_token(
    logits: list[float],
    check: Callable[[int], Result | None],
) -> tuple[int, Result]:
    """Return the allowed token with the highest score.

    A rejected token gets a score of -inf, then the next best one is
    tried. This gives the same token as masking the whole vocabulary,
    but only a few tokens are checked.

    Args:
        logits: One score per token.
        check: Returns None if the token is forbidden.

    Raises:
        ValueError: If no token is allowed.
    """
    scores = np.array(logits, dtype=float)
    scores[np.isnan(scores)] = -np.inf
    while scores.size:
        best = int(np.argmax(scores))
        if scores[best] == -np.inf:
            break
        result = check(best)
        if result is not None:
            return best, result
        scores[best] = -np.inf
    raise ValueError("no token satisfies the constraints")
