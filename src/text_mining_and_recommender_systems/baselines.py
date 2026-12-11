"""The LSH input representations of MSMP [6] and MSMP+ [7], re-implemented for comparison.

Only the token sets that go into MinHash/LSH are taken from the papers. MinHash, LSH, the
bootstrap and the classifier are our own and identical for every representation, so the
comparison isolates the representation. (The papers feed their candidates to MSM instead.)

MSMP [6], Sect. 4: the model words of the product title, defined by the regex below.

MSMP+ [7], Sect. 3.1-3.2:
1. Data cleaning: lowercase, and normalise the units inch and hertz (their Table 1), removing
   spaces and non-alphanumerics in front of the unit: '23 Inch' -> '23inch', '120 Hz' -> '120hz'.
2. Title model words (same regex as MSMP).
3. Value model words: in the values of the key-value pairs, decimal numbers that stand alone or
   carry a unit ('20.8', '20.8lbs'); the unit is removed, so both become '20.8'.
4. A product also gets every title model word (of any product) that occurs in its own values.
   [7] says a value "contains" the model word; we match whole words of the values, because
   substring matching would turn '27inch' into the model word '7inch' as well.
"""

import re

import pandas as pd

# Columns of load_data() that are not key-value pairs.
NON_FEATURE_COLUMNS = {"shop", "url", "modelID", "title"}

# [6] and [7]: words with at least two of: alphanumerics, digits, special characters.
TITLE_MODEL_WORD = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
# [7]: a decimal number, optionally followed by letters (applied to each word of a value).
VALUE_MODEL_WORD = re.compile(r"^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$")

# [7] Table 1: 'Inch', 'inches', '"', '-inch', ' inch', 'inch' -> 'inch' and
# 'Hertz', 'hertz', 'Hz', 'HZ', ' hz', '-hz', 'hz' -> 'hz' (after lowercasing).
_INCH = re.compile(r"[\s\-]*(inches|inch|\"|”)")
_HERTZ = re.compile(r"[\s\-]*(hertz|hz)\b")


def title_model_words(title: str) -> set[str]:
    return {m.group(0) for m in TITLE_MODEL_WORD.finditer(title)}


def clean(text: str) -> str:
    """[7] Sect. 3.1: lowercase and normalise the inch and hertz units."""
    text = text.lower()
    text = _INCH.sub("inch", text)
    return _HERTZ.sub("hz", text)


def value_model_words(value: str) -> set[str]:
    """Numbers in a value, with their unit removed: '20.8lbs' and '20.8' both give '20.8'."""
    words = set()
    for word in value.split():
        if VALUE_MODEL_WORD.match(word):
            words.add(re.sub(r"[a-zA-Z]+$", "", word))
    return words


def _values(row: pd.Series) -> list[str]:
    return [v for key, v in row.items() if key not in NON_FEATURE_COLUMNS and isinstance(v, str)]


def msmp_sets(df: pd.DataFrame) -> list[set[str]]:
    """MSMP [6]: one set of title model words per product (row order of df)."""
    return [title_model_words(title) for title in df["title"]]


def msmp_plus_sets(df: pd.DataFrame) -> list[set[str]]:
    """MSMP+ [7]: title model words, value model words, and title model words found in values.

    Step 4 needs the title model words of all products ([7] Algorithm 1, MW_title). They are
    collected from the titles of every product in df; no labels are used. Title and value model
    words cannot collide: the former always mix digits with other characters, the latter are
    plain numbers.
    """
    titles = [clean(t) for t in df["title"]]
    values = [[clean(v) for v in _values(row)] for _, row in df.iterrows()]
    own_title_words = [title_model_words(t) for t in titles]
    all_title_words = set().union(*own_title_words)

    sets = []
    for title_words, product_values in zip(own_title_words, values, strict=True):
        tokens = set(title_words)
        tokens |= {w for v in product_values for w in value_model_words(v)}
        words = {w.strip(",;()") for v in product_values for w in v.split()}
        tokens |= words & all_title_words
        sets.append(tokens)
    return sets
