"""Decide which LSH candidate pairs are real duplicates.

A candidate pair is a duplicate when both of these hold:
1. The products come from different shops and do not have different brands. (A shop does not
   list the same TV twice; the brand rule is also used by MSM, MSMP and MSMP+.) A brand that
   only one of the two products states does not rule the pair out.
2. The Jaccard similarity of their token sets, without common tokens, is at least a threshold.
   The threshold is chosen on the training set.
Every token is treated the same way: no token (such as a word from the title) gets a rule of
its own.
"""

from dataclasses import dataclass

import numpy as np

from text_mining_and_recommender_systems.lsh import Pair

THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


@dataclass(frozen=True)
class Product:
    shop: str
    brands: frozenset[str]


def describe(full_sets: list[set[str]], shops: list[str]) -> list[Product]:
    """Per product: its shop and its brand tokens, which the hard rules look at."""
    return [
        Product(shop=shop, brands=frozenset(t for t in tokens if t.startswith("brand:")))
        for tokens, shop in zip(full_sets, shops, strict=True)
    ]


def ruled_out(a: Product, b: Product) -> bool:
    """Same shop, or both state a brand and the brands differ."""
    return a.shop == b.shop or bool(a.brands and b.brands and not (a.brands & b.brands))


@dataclass(frozen=True)
class PairFeatures:
    allowed: np.ndarray  # passes the hard rules
    jaccard: np.ndarray


def pair_features(
    pairs: list[Pair], products: list[Product], rare_sets: list[set[str]]
) -> PairFeatures:
    allowed, jaccard = [], []
    for i, j in pairs:
        allowed.append(not ruled_out(products[i], products[j]))
        union = len(rare_sets[i] | rare_sets[j])
        jaccard.append(len(rare_sets[i] & rare_sets[j]) / union if union else 0.0)
    return PairFeatures(np.array(allowed, dtype=bool), np.array(jaccard, dtype=float))


def predict(features: PairFeatures, threshold: float) -> np.ndarray:
    """Boolean per candidate pair: predicted duplicate or not."""
    return features.allowed & (features.jaccard >= threshold)


def f1_score(
    predicted: np.ndarray, is_duplicate: np.ndarray, n_duplicates: int
) -> dict[str, float]:
    """Precision, recall and F1 over *all* pairs.

    Pairs LSH did not propose count as predicted non-duplicates, so a duplicate missed by LSH
    is a false negative: recall is divided by every true duplicate pair, not only candidates.
    """
    tp = int((predicted & is_duplicate).sum())
    n_predicted = int(predicted.sum())
    precision = tp / n_predicted if n_predicted else 0.0
    recall = tp / n_duplicates if n_duplicates else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def tune_threshold(
    features: PairFeatures, is_duplicate: np.ndarray, n_duplicates: int
) -> tuple[float, float]:
    """(threshold, F1) with the highest F1 on these (training) pairs."""
    best = (float(THRESHOLDS[0]), -1.0)
    for t in THRESHOLDS:
        f1 = f1_score(predict(features, t), is_duplicate, n_duplicates)["f1"]
        if f1 > best[1]:
            best = (float(t), f1)
    return best
