"""Ship deck pose as a function of time.

Phase 2 adds wave-driven motion. The physics already takes any pose function.
"""

from typing import NamedTuple

import numpy as np

from sim import quat


class DeckPose(NamedTuple):
    pos: np.ndarray    # (N, 3) world, deck origin
    quat: np.ndarray   # (N, 4) deck to world
    vel: np.ndarray    # (N, 3) world
    omega: np.ndarray  # (N, 3) world


def still(t: np.ndarray) -> DeckPose:
    n = t.shape[0]
    zero = np.zeros((n, 3))
    return DeckPose(zero, quat.identity(n), zero, zero)
