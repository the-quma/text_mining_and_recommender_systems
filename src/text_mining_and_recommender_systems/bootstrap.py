"""Bootstrap train/test splits.

One bootstrap draws n products *with replacement* out of n. About 63% of the distinct
products end up in that draw (the training set); the ~37% that were never drawn form the
out-of-sample test set. Everything is evaluated on the test set only.
"""

import numpy as np


def bootstrap_split(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(train, test) row positions: the distinct drawn products and the never-drawn ones."""
    drawn = rng.integers(0, n, size=n)
    in_train = np.zeros(n, dtype=bool)
    in_train[drawn] = True
    return np.flatnonzero(in_train), np.flatnonzero(~in_train)
