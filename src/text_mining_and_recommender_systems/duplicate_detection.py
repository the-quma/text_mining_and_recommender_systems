"""The full method on one bootstrap: tune on the training products, evaluate on the test products.

Tuned on the training set, separately for every LSH setting (bands, rows):
- max_df: which tokens count as "common" and are left out of the LSH token sets, and
- the Jaccard threshold of the classifier.
The test set is then processed with exactly those choices, and nothing about it (labels or
token counts) is used for choosing them.

To compare LSH representations, `lsh_sets` can replace the token sets LSH hashes (e.g. the
MSMP or MSMP+ model words). The classifier then still works on our own token sets, so the
only difference between runs is which candidate pairs LSH proposes. Those sets are hashed
as given, without removing common tokens.
"""

from itertools import combinations

import numpy as np

from text_mining_and_recommender_systems.classify import (
    describe,
    f1_score,
    pair_features,
    predict,
    tune_threshold,
)
from text_mining_and_recommender_systems.evaluation import true_pairs
from text_mining_and_recommender_systems.lsh import Pair, band_configs, candidate_pairs
from text_mining_and_recommender_systems.minhash import signatures
from text_mining_and_recommender_systems.tokens import common_tokens

N_HASHES = 600
MAX_DFS = (0.05, 0.1, 0.2)
# Settings with more than 20 rows per band find almost nothing, so they are skipped.
# None means "no LSH": every pair is a candidate (the reference point at fraction 1).
SETTINGS: list[tuple[int, int] | None] = [
    (b, r) for b, r in band_configs(N_HASHES) if 2 <= r <= 20
] + [None]


class Subset:
    """The products of a train or test set, with everything the method needs about them."""

    def __init__(
        self,
        positions: np.ndarray,
        full_sets: list[set[str]],
        shops: list[str],
        model_ids: list[str],
        lsh_sets: list[set[str]] | None = None,
    ) -> None:
        self.full_sets = [full_sets[i] for i in positions]
        self.lsh_sets = [lsh_sets[i] for i in positions] if lsh_sets is not None else None
        self.products = describe(self.full_sets, [shops[i] for i in positions])
        self.duplicates = true_pairs([model_ids[i] for i in positions])
        self.n_pairs = len(positions) * (len(positions) - 1) // 2
        self._all_pairs: list[Pair] | None = None
        self._signatures: dict[float | str, np.ndarray] = {}

    def rare_sets(self, common: set[str]) -> list[set[str]]:
        return [tokens - common for tokens in self.full_sets]

    def candidates(
        self, setting: tuple[int, int] | None, rare_sets: list[set[str]], max_df: float, seed: int
    ) -> list[Pair]:
        """LSH candidates: from `lsh_sets` if given, else from our rare-token sets."""
        if setting is None:
            if self._all_pairs is None:
                self._all_pairs = list(combinations(range(len(self.full_sets)), 2))
            return self._all_pairs
        sets, key = (rare_sets, max_df) if self.lsh_sets is None else (self.lsh_sets, "given")
        if key not in self._signatures:
            self._signatures[key] = signatures(sets, N_HASHES, seed=seed)
        return sorted(candidate_pairs(self._signatures[key], *setting))

    def labels(self, pairs: list[Pair]) -> np.ndarray:
        return np.fromiter((p in self.duplicates for p in pairs), dtype=bool, count=len(pairs))


def run_bootstrap(
    train_positions: np.ndarray,
    test_positions: np.ndarray,
    full_sets: list[set[str]],
    shops: list[str],
    model_ids: list[str],
    seed: int,
    lsh_sets: list[set[str]] | None = None,
) -> list[dict[str, float | int | None]]:
    """One row of scores per LSH setting, measured on the test set."""
    train = Subset(train_positions, full_sets, shops, model_ids, lsh_sets)
    test = Subset(test_positions, full_sets, shops, model_ids, lsh_sets)

    # --- tune on the training set -------------------------------------------------------
    common = {max_df: common_tokens(train.full_sets, max_df) for max_df in MAX_DFS}
    train_rare = {max_df: train.rare_sets(common[max_df]) for max_df in MAX_DFS}
    chosen: dict[tuple[int, int] | None, tuple[float, float, float]] = {}
    for max_df in MAX_DFS:
        for setting in SETTINGS:
            pairs = train.candidates(setting, train_rare[max_df], max_df, seed)
            features = pair_features(pairs, train.products, train_rare[max_df])
            threshold, f1 = tune_threshold(features, train.labels(pairs), len(train.duplicates))
            if setting not in chosen or f1 > chosen[setting][2]:
                chosen[setting] = (max_df, threshold, f1)

    # --- apply to the test set ------------------------------------------------------------
    # Common tokens come from the training counts, so the test set is processed blind.
    test_rare = {max_df: test.rare_sets(common[max_df]) for max_df in MAX_DFS}
    rows = []
    for setting in SETTINGS:
        max_df, threshold, train_f1 = chosen[setting]
        pairs = test.candidates(setting, test_rare[max_df], max_df, seed + 1)
        is_dup = test.labels(pairs)
        predicted = predict(pair_features(pairs, test.products, test_rare[max_df]), threshold)

        found = int(is_dup.sum())
        pc = found / len(test.duplicates)
        pq = found / len(pairs) if pairs else 0.0
        rows.append(
            {
                "bands": setting[0] if setting else None,
                "rows": setting[1] if setting else None,
                "max_df": max_df,
                "threshold": threshold,
                "train_f1": train_f1,
                "n_candidates": len(pairs),
                "fraction_of_comparisons": len(pairs) / test.n_pairs,
                "pair_completeness": pc,
                "pair_quality": pq,
                "f1_star": 2 * pc * pq / (pc + pq) if pc + pq else 0.0,
                **f1_score(predicted, is_dup, len(test.duplicates)),
            }
        )
    return rows
