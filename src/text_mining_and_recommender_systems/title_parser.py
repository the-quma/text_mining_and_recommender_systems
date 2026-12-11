"""Turn a product title into the same prefixed tokens that FEATURE_MAP produces.

Titles mostly repeat facts that shops also list as features (brand, size, resolution,
refresh rate, panel type), but for products with few or no usable features the title is
the only source. Emitting the facts under the existing prefixes ("size:46", "vres:1080")
lets a fact from one shop's title match the same fact from another shop's features.

The remaining words that mix letters and digits and are not a unit become "title:..." tokens, e.g. "title:un46es6580". They are ordinary tokens like all
others: nothing downstream treats them differently.
"""

import html
import re

from text_mining_and_recommender_systems.feature_parsers import brand, resolution, size

# Shop boilerplate that is not about the product.
_NOISE = re.compile(
    "|".join(
        [
            r"newegg\.com\s*-\s*",
            r"-\s*newegg\.com",
            r"\brefurbished\b:?",
            r"open box:",
            r"\(factory re-certified\)",
            r"- best buy",
            r"- lcd tvs - .*$",  # TheNerds category trail
            r"[(\[]\d{4} model[)\]]",
        ]
    )
)
_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:\"|”|''|-?\s*inch\b|-?\s*in\b)")
_REFRESH = re.compile(r"\b(\d{2,3})\s*hz\b")
_RESOLUTION = re.compile(r"\b\d{3,4}[pi]\b|\b4k\b|ultra ?hd")
_NAMED_SERIES = {"aquos", "bravia", "viera", "infinia", "quattron", "regza", "xbr", "razor"}
# Brands of titles that do not start with the brand ('42" Class ... the LG EZSign TV').
_KNOWN_BRANDS = {
    "coby", "dynex", "haier", "hisense", "insignia", "jvc", "lg", "magnavox", "mitsubishi",
    "naxa", "panasonic", "philips", "proscan", "rca", "samsung", "sansui", "sanyo", "sceptre",
    "seiki", "sharp", "sony", "sunbritetv", "supersonic", "tcl", "toshiba", "viewsonic", "vizio",
    "westinghouse",
}  # fmt: skip
_UNIT_LIKE = re.compile(r"^(\d+(\.\d+)?(p|i|hz|k|d|in|inch)|\d+x\d+|\d+:\d+)$")


def clean_title(title: str) -> str:
    text = html.unescape(title).lower()
    text = text.replace("\x99", "").replace("™", "").replace("®", "")
    text = _NOISE.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip(" -,")


def title_words(text: str) -> list[str]:
    """Words mixing letters and digits that are not a unit ('1080p', '120hz', '3d'), e.g.
    'un46es6580', 'tc-p50gt25' -> 'tcp50gt25'. Hyphens, dots and slashes inside are dropped."""
    words = []
    for raw in text.split():
        word = re.sub(r"[^a-z0-9]", "", raw)
        if (
            len(word) >= 5
            and re.search(r"[a-z]", word)
            and re.search(r"\d", word)
            and not _UNIT_LIKE.match(word)
        ):
            words.append(word)
    return words


def _title_brand(text: str, words: list[str]) -> list[str]:
    """The first word, unless the title starts with a number; then any known brand in it."""
    if words and not words[0][0].isdigit():
        return brand(text.split()[0].strip(","))
    known = [w for w in words if w in _KNOWN_BRANDS]
    return [f"brand:{known[0]}"] if known else []


def _title_display(words: list[str]) -> list[str]:
    for keywords, label in (
        ({"oled"}, "oled"),
        ({"plasma"}, "plasma"),
        ({"led", "ledlcd"}, "led"),  # LED-LCD and D-LED split into separate words
        ({"lcd"}, "lcd"),
    ):
        if keywords.intersection(words):
            return [f"display:{label}"]
    return []


def title_tokens(title: object) -> list[str]:
    if not isinstance(title, str):
        return []
    text = clean_title(title)
    words = re.findall(r"[a-z0-9]+", text)
    tokens = _title_brand(text, words) + _title_display(words)

    if m := _SIZE.search(text):  # the first size is the class size ("46" Class (45.9" Diag.)")
        if 5 <= float(m[1]) <= 120:
            tokens += size(m[1])
    if m := _RESOLUTION.search(text):
        tokens += resolution(m[0].replace("ultra hd", "4k").replace("ultrahd", "4k"))
    if m := _REFRESH.search(text):
        tokens.append(f"refresh:{int(m[1])}")
    if "3d" in words:
        tokens.append("3d:yes")
    if "smart" in words:
        tokens.append("smart:yes")
    tokens += [f"series:{w}" for w in words if w in _NAMED_SERIES]
    if m := re.search(r"\b(\d{3,4}) series\b", text):
        tokens.append(f"series:{m[1]}")

    tokens += [f"title:{w}" for w in title_words(text)]
    return list(dict.fromkeys(tokens))
