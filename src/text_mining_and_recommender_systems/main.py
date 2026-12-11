"""Run every experiment of the paper and write the results to results/ (about 15 minutes).

All runs use the full method (LSH + classifier) on the same 10 bootstraps:
1. Our representation (parsed title tokens), and the alternatives we tested: key-value
   tokens only, and key-value + title tokens.
2. The LSH input of MSMP and MSMP+, with our classifier on our title tokens (Fig. 1).
It also writes the token statistics quoted in the paper. `paper_figures` makes the figure.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from text_mining_and_recommender_systems.baselines import msmp_plus_sets, msmp_sets
from text_mining_and_recommender_systems.bootstrap import bootstrap_split
from text_mining_and_recommender_systems.data import load_data
from text_mining_and_recommender_systems.duplicate_detection import run_bootstrap
from text_mining_and_recommender_systems.evaluation import mean_jaccard
from text_mining_and_recommender_systems.tokens import drop_common_tokens, token_sets

N_BOOTSTRAPS = 10
COMMON = 0.05  # token-statistics cut-off; the value tuned on every training set
RESULTS_DIR = Path("results")

# Output file -> (use_title, use_features). The first is our method.
REPRESENTATIONS = {
    "runs_title.csv": (True, False),
    "runs_features.csv": (False, True),
    "runs_features_title.csv": (True, True),
}


def run_full_method(
    df: pd.DataFrame,
    full_sets: list[set[str]],
    lsh_sets: list[set[str]] | None = None,
) -> pd.DataFrame:
    """LSH + classifier over N_BOOTSTRAPS bootstraps. The splits are the same for every call."""
    rng = np.random.default_rng(0)
    rows = []
    for b in range(N_BOOTSTRAPS):
        train, test = bootstrap_split(len(df), rng)
        runs = run_bootstrap(
            train,
            test,
            full_sets,
            df.shop.tolist(),
            df.index.tolist(),
            seed=b,
            lsh_sets=lsh_sets,
        )
        rows += [{**row, "bootstrap": b} for row in runs]
    return pd.DataFrame(rows)


def token_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Per representation: tokens per product and mean Jaccard, before/after removing common."""
    rows = []
    for file, (use_title, use_features) in REPRESENTATIONS.items():
        sets = token_sets(df, use_title, use_features)
        rare = drop_common_tokens(sets, COMMON)
        before, after = (mean_jaccard(x, df.index.tolist()) for x in (sets, rare))
        rows.append(
            {
                "representation": file.removeprefix("runs_").removesuffix(".csv"),
                "tokens_per_product": np.mean([len(x) for x in sets]),
                "rare_tokens_per_product": np.mean([len(x) for x in rare]),
                "distinct_rare_tokens": len(set().union(*rare)),
                "jaccard_duplicates": before["duplicates"],
                "jaccard_non_duplicates": before["non_duplicates"],
                "rare_jaccard_duplicates": after["duplicates"],
                "rare_jaccard_non_duplicates": after["non_duplicates"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df = load_data()
    RESULTS_DIR.mkdir(exist_ok=True)
    token_statistics(df).to_csv(RESULTS_DIR / "token_statistics.csv", index=False)

    for file, (use_title, use_features) in REPRESENTATIONS.items():
        run_full_method(df, token_sets(df, use_title, use_features)).to_csv(
            RESULTS_DIR / file, index=False
        )
        print(f"done: {file}")

    title_sets = token_sets(df)
    for file, lsh_sets in (
        ("runs_msmp.csv", msmp_sets(df)),
        ("runs_msmp_plus.csv", msmp_plus_sets(df)),
    ):
        run_full_method(df, title_sets, lsh_sets).to_csv(RESULTS_DIR / file, index=False)
        print(f"done: {file}")


if __name__ == "__main__":
    main()
