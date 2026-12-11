from itertools import combinations

import numpy as np

from text_mining_and_recommender_systems.lsh import Pair


def true_pairs(model_ids: list[str]) -> set[Pair]:
    """All position pairs (i, j), i < j, that share a model ID: the gold-standard duplicates."""
    groups: dict[str, list[int]] = {}
    for i, model_id in enumerate(model_ids):
        groups.setdefault(model_id, []).append(i)
    return {pair for members in groups.values() for pair in combinations(members, 2)}


def mean_jaccard(sets: list[set[str]], model_ids: list[str]) -> dict[str, float]:
    """Average Jaccard similarity of the duplicate pairs and of all other pairs."""
    duplicates = true_pairs(model_ids)
    dup, other = [], []
    for i, j in combinations(range(len(sets)), 2):
        union = len(sets[i] | sets[j])
        jaccard = len(sets[i] & sets[j]) / union if union else 0.0
        (dup if (i, j) in duplicates else other).append(jaccard)
    return {"duplicates": float(np.mean(dup)), "non_duplicates": float(np.mean(other))}
