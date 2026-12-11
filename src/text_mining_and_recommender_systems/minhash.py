import numpy as np

# Mersenne prime 2^31 - 1: a * x + b stays below 2^62, so int64 never overflows.
PRIME = (1 << 31) - 1
EMPTY = PRIME  # signature value for products without tokens (larger than any real hash)


def token_index(sets: list[set[str]]) -> dict[str, int]:
    """Map every distinct token to an integer row index of the (implicit) characteristic matrix."""
    return {token: i for i, token in enumerate(sorted(set().union(*sets)))}


def signatures(sets: list[set[str]], n_hashes: int, seed: int = 0) -> np.ndarray:
    """MinHash signature matrix of shape (n_hashes, n_products).

    Each random permutation of the token rows is approximated by h(x) = (a * x + b) mod p.
    The signature value of a product for hash function k is the minimum h_k over its tokens,
    i.e. its first token in that permuted order.
    """
    index = token_index(sets)
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=n_hashes, dtype=np.int64)
    b = rng.integers(0, PRIME, size=n_hashes, dtype=np.int64)

    sig = np.full((n_hashes, len(sets)), EMPTY, dtype=np.int64)
    for j, tokens in enumerate(sets):
        if not tokens:
            continue
        x = np.fromiter((index[t] for t in tokens), dtype=np.int64, count=len(tokens))
        hashes = (a[:, None] * x[None, :] + b[:, None]) % PRIME  # (n_hashes, n_tokens)
        sig[:, j] = hashes.min(axis=1)
    return sig
