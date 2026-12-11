from collections import defaultdict
from itertools import combinations

import numpy as np

from text_mining_and_recommender_systems.minhash import EMPTY

Pair = tuple[int, int]


def band_configs(n_hashes: int) -> list[tuple[int, int]]:
    """All (bands, rows) with bands * rows == n_hashes, from strict (few bands) to loose."""
    return [(n_hashes // r, r) for r in range(n_hashes, 0, -1) if n_hashes % r == 0]


def candidate_pairs(sig: np.ndarray, bands: int, rows: int) -> set[Pair]:
    """Pairs (i, j), i < j, whose signatures are identical in at least one band.

    Each band of `rows` signature values is used directly as the bucket key, so two products
    only share a bucket when that band matches exactly (no accidental hash collisions).
    Products without tokens (all-EMPTY signature) never become candidates.
    """
    n_hashes, n_products = sig.shape
    if bands * rows != n_hashes:
        raise ValueError(f"bands * rows = {bands * rows}, but signature has {n_hashes} rows")

    valid = [j for j in range(n_products) if sig[0, j] != EMPTY]
    pairs: set[Pair] = set()
    for band in range(bands):
        block = sig[band * rows : (band + 1) * rows]
        buckets: defaultdict[bytes, list[int]] = defaultdict(list)
        for j in valid:
            buckets[block[:, j].tobytes()].append(j)
        for members in buckets.values():
            pairs.update(combinations(members, 2))  # members are in increasing order
    return pairs
