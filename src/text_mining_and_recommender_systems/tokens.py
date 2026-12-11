from collections import Counter

import pandas as pd

from text_mining_and_recommender_systems.constants import FEATURE_MAP
from text_mining_and_recommender_systems.title_parser import title_tokens


def product_tokens(row: pd.Series, use_title: bool = True, use_features: bool = False) -> set[str]:
    """Tokens of one product: from its title (our method) and/or its key-value pairs.

    The key-value tokens are an alternative we tested; they made the results worse.
    """
    tokens: set[str] = set()
    if use_title:
        tokens.update(title_tokens(row["title"]))
    if use_features:
        tokens.update(t for key, parse in FEATURE_MAP.items() if parse for t in parse(row[key]))
    return tokens


def common_tokens(sets: list[set[str]], max_df: float) -> set[str]:
    """Tokens that occur in more than a `max_df` fraction of the products in `sets`."""
    counts = Counter(token for tokens in sets for token in tokens)
    return {token for token, n in counts.items() if n / len(sets) > max_df}


def drop_common_tokens(sets: list[set[str]], max_df: float) -> list[set[str]]:
    """Remove tokens that occur in more than a `max_df` fraction of the products.

    Tokens almost every TV has ('vres:1080', 'display:led') make unrelated products look alike
    and say nothing about which products are the same. Uses no labels, only token counts.
    """
    common = common_tokens(sets, max_df)
    return [tokens - common for tokens in sets]


def token_sets(
    df: pd.DataFrame,
    use_title: bool = True,
    use_features: bool = False,
    max_df: float = 1.0,
) -> list[set[str]]:
    """One token set per row, in row order (index i of the result is row i of df)."""
    sets = [product_tokens(row, use_title, use_features) for _, row in df.iterrows()]
    return drop_common_tokens(sets, max_df) if max_df < 1 else sets
