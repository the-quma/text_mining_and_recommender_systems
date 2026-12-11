"""Parsers that turn raw feature values into prefixed tokens.

Every parser takes one raw feature value and returns a list of tokens of the
form "<prefix>:<value>"; an empty list means the value carries nothing usable.
Keys that describe the same property in different shops share a prefix (e.g.
"HDMI", "HDMI Inputs" and "Number of HDMI Ports:" all produce "hdmi:..."
tokens), so their tokens can match across shops.

Numbers are normalised (units, fractions, thousands separators) and rounded
where shops report them with different precision, e.g. 24-7/8" and 24.9" both
become 25.
"""

import html
import math
import re
from collections.abc import Callable

Parser = Callable[[object], list[str]]

_NUMBER = re.compile(r"\d*\.?\d+")
_UNKNOWN = {"unknown", "not specified", "n/a"}


# --- helpers -----------------------------------------------------------------


def _clean(value: object) -> str | None:
    """Lowercase, decode HTML entities and collapse whitespace; None if empty."""
    if not isinstance(value, str):
        return None
    text = html.unescape(value).replace("Â", "")
    text = re.sub(r"\s+", " ", text).strip().lower()
    return None if not text or text in _UNKNOWN else text


def _parser(fn: Callable[[str], list[str]]) -> Parser:
    """Run fn on the cleaned value; skip missing values, drop duplicate tokens."""

    def parse(value: object) -> list[str]:
        text = _clean(value)
        return [] if text is None else list(dict.fromkeys(fn(text)))

    return parse


def _round(x: float) -> int:
    """Round half up (Python's round() rounds 24.5 down to 24)."""
    return int(math.floor(x + 0.5))


def _fmt(x: float) -> str:
    x = round(x, 2)
    return str(int(x)) if x == int(x) else f"{x:g}"


def _slug(text: str) -> str:
    return "_".join(re.findall(r"[a-z0-9]+", text))


def _strip_parens(text: str) -> str:
    """Remove (possibly nested) parenthesised parts."""
    while (stripped := re.sub(r"\([^()]*\)", " ", text)) != text:
        text = stripped
    return text


def _numbers(text: str) -> list[float]:
    return [float(n) for n in _NUMBER.findall(text.replace(",", ""))]


def _bool(text: str) -> bool | None:
    if re.match(r"(yes|true|enabled)\b", text):
        return True
    if text in {"no", "false", "none", "0"}:
        return False
    return None


# Matches 3/8, 31-1/2, 51 1/5, 13.3 and 55 (fraction alternative first, so
# "3/8" is not read as 3 and 8).
_INCH_NUMBER = re.compile(r"(?<![\d.])(\d+)/(\d+)(?!\d)|(\d*\.?\d+)(?:(?:\s*-\s*|\s+)(\d+)/(\d+))?")


def _inch_numbers(text: str) -> list[float]:
    values = []
    for m in _INCH_NUMBER.finditer(text):
        if m[1]:
            values.append(int(m[1]) / int(m[2]))
        else:
            value = float(m[3])
            if m[4]:
                value += int(m[4]) / int(m[5])
            values.append(value)
    return values


# Integers that are not part of a decimal ("2.0"), a word ("RJ45") or a range.
_COUNT_INT = re.compile(r"(?<![\w./-])\d+(?![\d.])")


def _count(text: str) -> int | None:
    """Number of ports in values like '3 In', 'USB 2.0 x 3', '3 (rear), 1 (side)'."""
    m = re.search(r"\bx\s*(\d+)\b", text)  # "RCA x 1", "USB 2.0 x 3", "(x2)"
    if m and int(m[1]) < 20:  # not "D-Sub 15pin, 1360 x 768"
        return int(m[1])
    # Parentheses hold details ("3 (2 Rear, 1 Side)"), not extra ports.
    text = re.sub(r"\d+\s*-?\s*pin\b", " ", _strip_parens(text))  # "15-pin D-Sub"
    counts = [int(n) for n in _COUNT_INT.findall(text)]
    # Several numbers outside parentheses are separate groups: "3 rear, 1 side" = 4.
    return sum(counts) if counts else None


# --- generic parser factories -------------------------------------------------


def combine(*parsers: Parser) -> Parser:
    def parse(value: object) -> list[str]:
        return list(dict.fromkeys(t for p in parsers for t in p(value)))

    return parse


def const(*tokens: str) -> Parser:
    """Emit fixed tokens whenever the key is present (e.g. 'Plasma Panel')."""

    @_parser
    def parse(text: str) -> list[str]:
        return list(tokens)

    return parse


def flag(token: str) -> Parser:
    """Emit token for 'Yes'-like values, nothing otherwise."""

    @_parser
    def parse(text: str) -> list[str]:
        return [token] if _bool(text) else []

    return parse


def yes_no(prefix: str, other: str | None = None) -> Parser:
    """prefix:yes / prefix:no; any other value gives prefix:<other> if set."""

    @_parser
    def parse(text: str) -> list[str]:
        b = _bool(text)
        if b is None:
            return [f"{prefix}:{other}"] if other else []
        return [f"{prefix}:{'yes' if b else 'no'}"]

    return parse


def count(prefix: str) -> Parser:
    """Port counts that mix numbers, Yes/No and free text.

    Always emits presence (prefix:yes / prefix:no) and adds prefix:<n> when the
    number is known, so a bare "Yes" in one shop still matches "3 In" in another.
    """

    @_parser
    def parse(text: str) -> list[str]:
        if _bool(text) is False:
            return [f"{prefix}:no"]
        n = _count(text)
        if n == 0:
            return [f"{prefix}:no"]
        return [f"{prefix}:yes"] + ([f"{prefix}:{n}"] if n else [])

    return parse


def inches(prefix: str) -> Parser:
    """Every inch value in the text, rounded to whole inches."""

    @_parser
    def parse(text: str) -> list[str]:
        return [f"{prefix}:{_round(n)}" for n in _inch_numbers(text)]

    return parse


def first_number(prefix: str, fmt: Callable[[float], object] = _fmt) -> Parser:
    @_parser
    def parse(text: str) -> list[str]:
        numbers = _numbers(_strip_parens(text))
        return [f"{prefix}:{fmt(numbers[0])}"] if numbers else []

    return parse


def power(standby: bool = False) -> Parser:
    """Power draw in watts; segments mentioning standby go to power_standby."""
    watt = re.compile(r"(\d*\.?\d+)\s*(m?)w(?:atts?)?\b")

    @_parser
    def parse(text: str) -> list[str]:
        tokens = []
        for segment in re.split(r"[,;/]", text):
            if re.search(r"\dwh|kwh", segment):  # energy, not power
                continue
            is_standby = standby or "stand" in segment  # also catches typo "standy"
            values = [float(n) / (1000 if milli else 1) for n, milli in watt.findall(segment)]
            if not values:  # bare numbers: "Less than 115", "0.25 (120V)"
                values = _numbers(_strip_parens(segment))
            # No TV draws under 2 W when on: "... (in Standby): 0.25W (120V) / 0.35W (240V)"
            tokens += [
                f"power_standby:{_fmt(v)}" if is_standby or v < 2 else f"power:{_round(v)}"
                for v in values
            ]
        return tokens

    return parse


# --- single-purpose parsers ---------------------------------------------------

size = inches("size")  # class and measured diagonal both round to the class: 54.6" -> 55


@_parser
def dimensions(text: str) -> list[str]:
    """'W x H x D' triples. Orders differ per shop (W x D x H, H x W x D), so the
    sides are assigned by size: a TV is always wider than tall than deep."""
    if re.search(r"\d\s*(?:lbs?|pounds?)\b", text):  # weight in a dimensions field
        return weight(text)
    text = _strip_parens(text)  # drops "(800mm x 528mm x 220mm)" and "(W x H x D)"
    text = re.sub(r"(\d)\. (\d)", r"\1.\2", text)  # typo "23. 4""
    numbers = _inch_numbers(text)
    if len(numbers) == 1 and "height" in text:  # "Height: 26.3""
        return [f"height:{_round(numbers[0])}"]
    tokens = []
    for i in range(0, len(numbers) - 2, 3):  # some values hold with- and without-stand
        width, height, depth = sorted(numbers[i : i + 3], reverse=True)
        tokens += [f"width:{_round(width)}", f"height:{_round(height)}", f"depth:{_round(depth)}"]
    return tokens


@_parser
def weight(text: str) -> list[str]:
    """All weights in lbs ('83.1 lbs. with stand (76.1 lbs. without)' gives both)."""
    found = [
        float(n) for n in re.findall(r"(\d*\.?\d+)\s*(?:lbs?|ibs|pounds?)\b", text)
    ]  # "Ibs" typo
    if not found:
        found = [float(n) * 2.20462 for n in re.findall(r"(\d*\.?\d+)\s*kg\b", text)]
    if not found and '"' in text:  # dimensions in a weight field
        return dimensions(text)
    if not found and _NUMBER.fullmatch(text):
        found = [float(text)]
    return [f"weight:{_round(n)}" for n in found]


@_parser
def dimensions_and_weight(text: str) -> list[str]:
    """Amazon: '13.3 x 54.6 x 36.1 inches ; 88.2 pounds'."""
    dims, _, rest = text.partition(";")
    return dimensions(dims) + weight(rest)


_VRES = {768: 720}  # 1366x768 and 1024x768 panels are sold as 720p


@_parser
def resolution(text: str) -> list[str]:
    text = text.replace(",", "")
    if m := re.search(r"(\d{3,4})\s*x\s*(\d{3,4})", text):
        h = int(m[2])
        return [f"resolution:{int(m[1])}x{h}", f"vres:{_VRES.get(h, h)}"]
    if m := re.search(r"(\d{3,4})\s*[pi]\b", text):  # "1080p", "2160p (4K)", "480i"
        return [f"vres:{int(m[1])}"]
    if "4k" in text:
        return ["vres:2160"]
    return []


@_parser
def aspect(text: str) -> list[str]:
    """'16:9', '4:3, 14:9 and 16:9', Amazon's '16:09' and Excel-mangled '1899-12-31T16:09'."""
    tokens = []
    for a, b in re.findall(r"(\d+)\s*:\s*0*(\d+)", text):
        a, b = int(a), int(b)
        if 0 < a <= 21 and 0 < b <= 16:  # drops '0:0' and contrast-like '40000:1'
            tokens.append(f"aspect:{a}:{b}")
    return tokens


@_parser
def refresh(text: str) -> list[str]:
    """'120Hz', 'TruMotion 120hz', 'Clear Motion Rate 120', '600Hz (Sub-field Drive)'."""
    numbers = _numbers(_strip_parens(text))
    return [f"refresh:{_round(numbers[0])}"] if numbers else []


_BRAND_NOISE = r"\b(inc|electronics|corporation|corp|co|ltd|technology|audio|america|tv)\b"
_BRAND_ALIASES = {"pansonic": "panasonic"}


@_parser
def brand(text: str) -> list[str]:
    """'Vizio, Inc' -> vizio, 'LG Electronics' -> lg, 'JVC TV' -> jvc."""
    name = _slug(re.sub(_BRAND_NOISE, " ", re.sub(r"[.,]", " ", text)))
    name = _BRAND_ALIASES.get(name, name)
    return [f"brand:{name}"] if name else []


@_parser
def display(text: str) -> list[str]:
    """Panel technology. LED-LCD counts as led (an LED-backlit LCD)."""
    for keyword, label in (
        ("oled", "oled"),  # before "led"
        ("plasma", "plasma"),
        ("dlp", "dlp"),
        ("project", "projection"),
        ("led", "led"),
        ("lcd", "lcd"),
        ("ccfl", "lcd"),
    ):
        if keyword in text:
            return [f"display:{label}"]
    return []


@_parser
def led_type(text: str) -> list[str]:
    if "edge" in text or "razor" in text:  # Vizio "Razor LED" is edge-lit
        return ["led_type:edge"]
    if "direct" in text or "full" in text:
        return ["led_type:direct"]
    return []


@_parser
def combo(text: str) -> list[str]:
    tokens = []
    if "dvd" in text:
        tokens.append("combo:dvd")
    if "blu" in text:
        tokens.append("combo:bluray")
    return tokens


_COLORS = {"black", "white", "silver", "gray", "grey", "brown", "red", "blue", "gold", "purple"}


@_parser
def color(text: str) -> list[str]:
    """Base colours only: 'High Gloss Black' -> black."""
    return [
        f"color:{'gray' if c == 'grey' else c}" for c in sorted(_COLORS) if c in text
    ]  # also "PianoBlack"


@_parser
def energy_star(text: str) -> list[str]:
    """Yes/No plus version: 'Energy Star 5.3', 'Yes (Exceeds v4.1)', '6.0', 'V5.3 & V6'."""
    if _bool(text) is False:
        return ["energy_star:no"]
    versions = [
        f"{a}.{b or 0}" for a, b in re.findall(r"(?<![\d.])([3-6])(?:\.(\d))?(?![\d.])", text)
    ]
    if not (_bool(text) or versions or "energ" in text or "star" in text):
        return []  # "CEC", "RoHS": other certificates
    return ["energy_star:yes"] + [f"energy_star_version:{v}" for v in versions]


_SURROUND_TECH = ("srs", "infinite", "virtual", "dts", "dolby", "s-force", "v-audio")


@_parser
def surround(text: str) -> list[str]:
    if _bool(text) is False:
        return ["surround:no"]
    return ["surround:yes"] + [
        f"surround_tech:{t.replace('-', '')}" for t in _SURROUND_TECH if t in text
    ]


_REMOTE_TYPES = {
    "magic": r"\bmagic\b|\bmr\b",  # LG Magic (Motion) Remote, "MR 3 Mode"
    "standard": r"\bstandard\b",
    "universal": r"\buniversal\b",
    "qwerty": r"qwerty|keyboard",
    "backlit": r"backlit|illuminated",
    "smart_touch": r"smart touch",
    "unified": r"\bunified\b",
    "multifunction": r"multi-?function",
    "full_function": r"full[- ]function",
    "ir": r"\bir\b",
}


@_parser
def remote(text: str) -> list[str]:
    """Remote type keywords; a bare 'Yes' says nothing (every TV has a remote)."""
    return [f"remote:{name}" for name, pattern in _REMOTE_TYPES.items() if re.search(pattern, text)]


_SPEAKER_LOCATIONS = {
    "bottom": r"bottom|down",
    "front": r"front",
    "rear": r"rear",
    "side": r"side|left and right",
}


@_parser
def speaker_location(text: str) -> list[str]:
    return [
        f"speaker_location:{loc}"
        for loc, pattern in _SPEAKER_LOCATIONS.items()
        if re.search(pattern, text)
    ]


_SPEAKER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "dual": 2}


@_parser
def speakers(text: str) -> list[str]:
    """Speaker count: '2', '10W x 2', '1 Way 2 Speakers', 'Two Invisible Speakers', 'Yes'."""
    n = None
    if m := re.match(r"(one|two|three|four|dual)\b", text):
        n = _SPEAKER_WORDS[m[1]]
    elif (m := re.search(r"(\d+)\s*(?:stereo |invisible )?speakers?\b", text)) or (
        m := re.search(r"\bx\s*(\d+)\b", text)
    ):
        n = int(m[1])
    elif text.isdigit():
        n = int(text)
    elif _bool(text) is False:
        return ["speakers:no"]
    if n == 0:
        return ["speakers:no"]
    return ["speakers:yes"] + ([f"speakers:{n}"] if n else [])


def _watt_terms(text: str) -> list[tuple[float, int]]:
    """'2 x 8W + 10W woofer' -> [(8, 2), (10, 1)]  as (watts, number of channels)."""
    terms = []
    for part in text.split("+"):
        if m := re.search(r"(\d*\.?\d+)\s*w(?:atts?)?\s*x\s*(\d+)", part):  # 10W x 2, 15Wx2
            terms.append((float(m[1]), int(m[2])))
        elif m := re.search(r"(\d+)\s*x\s*(\d*\.?\d+)\s*w", part):  # 2 x 10W
            terms.append((float(m[2]), int(m[1])))
        elif m := _NUMBER.search(part):
            terms.append((float(m[0]), 1))
    return terms


@_parser
def audio_power(text: str) -> list[str]:
    """Total audio power, plus per-channel power when the value shows it.

    '10W + 10W' -> 20 total, 10 per channel; '20W (10W x 2)' -> 20 and 10;
    '45W (15Wx2 + 15W woofer)' -> 45 and 15.
    """
    if "consumption" in text:  # "200W On Mode Power Consumption" is in the wrong field
        return []
    outer = _watt_terms(_strip_parens(text))
    if not outer:
        return []
    tokens = [f"audio_power:{_fmt(sum(w * n for w, n in outer))}"]
    if len(outer) > 1 or outer[0][1] > 1:
        tokens.append(f"audio_channel_power:{_fmt(outer[0][0])}")
    elif inner := [t for group in re.findall(r"\(([^()]*)\)", text) for t in _watt_terms(group)]:
        tokens.append(f"audio_channel_power:{_fmt(inner[0][0])}")
    return tokens


@_parser
def watts_per_channel(text: str) -> list[str]:
    """Best Buy 'Watts/Channel': '10' (per channel) or '10 + 10 + 15' (all channels)."""
    terms = _watt_terms(text)
    if not terms:
        return []
    tokens = [f"audio_channel_power:{_fmt(terms[0][0])}"]
    if len(terms) > 1:
        tokens.append(f"audio_power:{_fmt(sum(w * n for w, n in terms))}")
    return tokens


@_parser
def analog_audio_out(text: str) -> list[str]:
    """Newegg 'Analog Audio': '1 Out', '2 In / 1 Out' -> outputs only."""
    m = re.search(r"(\d+)\s+(?:[a-z ]*?)\bout\b", text)
    return ["audio_out:yes", f"audio_out:{m[1]}"] if m else []


_digital_audio_count = count("digital_audio_out")


@_parser
def digital_audio(text: str) -> list[str]:
    if re.search(r"tuner|antenna|hdmi", text):  # values that belong to another field
        return []
    return _digital_audio_count(text)


@_parser
def kwh(text: str) -> list[str]:
    """Yearly energy use in kWh; TheNerds reports kJ ('187200 kJ' = 52 kWh)."""
    numbers = _numbers(text)
    if not numbers:
        return []
    value = numbers[0] / 3600 if "kj" in text else numbers[0]
    return [f"kwh:{_round(value)}"]


brightness = first_number("brightness", _round)  # cd/m2 and nit are the same unit
response_time = first_number("response_time")


@_parser
def contrast(text: str) -> list[str]:
    """'4,000,000:1', '3500~5000:1', '35000:1 (w/DBC)', '2600'."""
    text = text.replace(",", "")
    values = [
        n for pair in re.findall(r"(\d+)(?:\s*~\s*(\d+))?\s*:\s*1\b", text) for n in pair if n
    ]
    if not values and text.isdigit():
        values = [text]
    return [f"contrast:{int(v)}" for v in values]


@_parser
def viewing_angle(text: str) -> list[str]:
    """'178°(H) / 178°(V)', '178/170', '178º/178º'."""
    numbers = _numbers(_strip_parens(text))
    if len(numbers) < 2:
        return []
    return [f"view_h:{_round(numbers[0])}", f"view_v:{_round(numbers[1])}"]


@_parser
def vesa(text: str) -> list[str]:
    """Mount pattern in mm: '400mm x 400mm', '400X400', '15.7" x 15.7"' (-> 400x400)."""
    tokens = []
    for a, b in re.findall(r"(\d*\.?\d+)\s*(?:mm|\")?\s*x\s*(\d*\.?\d+)", text):
        a, b = float(a), float(b)
        if '"' in text:  # inches: convert and snap to the 25 mm grid VESA uses
            a, b = (_round(x * 25.4 / 25) * 25 for x in (a, b))
        tokens.append(f"vesa:{_round(a)}x{_round(b)}")
    if not tokens and (
        m := re.fullmatch(r"(?:vesa )?(\d{2,3}) ?(?:mm)?", text)
    ):  # "400mm", "Vesa 100"
        tokens.append(f"vesa:{m[1]}x{m[1]}")
    return tokens  # bracket model numbers like "TY-WK5P1RW" give nothing


@_parser
def tuner(text: str) -> list[str]:
    tokens = []
    if "atsc" in text:
        tokens.append("tuner:atsc")
    if "ntsc" in text or "analog" in text:  # analog TV in the US is NTSC
        tokens.append("tuner:ntsc")
    if "qam" in text:
        tokens.append("tuner:qam")
    return tokens


@_parser
def wifi(text: str) -> list[str]:
    if _bool(text) is False:
        return ["wifi:no"]
    if "control" in text:  # "Wireless Control: 1 (Rear)" is an IR/RF port
        return []
    if "ready" in text or "adapter" in text:
        return ["wifi:ready"]
    return ["wifi:builtin"]  # "Wi-Fi", "Built-in WiFi", "802.11 a/b/g/n", "Yes"


@_parser
def three_d(text: str) -> list[str]:
    if _bool(text) is False:
        return ["3d:no"]
    tokens = ["3d:yes"]
    if re.search(r"passive|polariz|cinema 3d", text):  # FPR / LG Cinema 3D are passive
        tokens.append("3d_type:passive")
    elif re.search(r"active|shutter", text):
        tokens.append("3d_type:active")
    return tokens


@_parser
def apps(text: str) -> list[str]:
    """'Netflix, Hulu Plus and YouTube' / 'HuluPlus|Netflix' -> app:netflix, app:huluplus, ..."""
    names = (re.sub(r"[^a-z0-9]", "", n) for n in re.split(r"[,|;]|\band\b", text))
    return [f"app:{n}" for n in names if n and n != "more"]


_FEATURE_ALIASES = {
    "noise_reducing": "noise_reduction",
    "digital_noise_reduction": "noise_reduction",
    "auto_off": "auto_power_off",
}


@_parser
def feature_list(text: str) -> list[str]:
    """Comma-separated feature lists -> feature:<name>. Yes/No keys for the same
    features use the same names, e.g. 'Sleep Timer: Yes' -> feature:sleep_timer."""
    tokens = []
    for item in re.split(r"[,|;]", text):
        name = _slug(_strip_parens(item).split(":")[0])
        if not name:
            continue
        if "3d" in name:  # Amazon's "3D Compatiblity"
            tokens.append("3d:yes")
        else:
            tokens.append(f"feature:{_FEATURE_ALIASES.get(name, name)}")
    return tokens


_INPUT_NAMES = {
    "vga": r"vga|pc input",
    "composite": r"composite",
    "component": r"component",
    "usb": r"usb",
    "hdmi": r"hdmi",
}


@_parser
def input_list(text: str) -> list[str]:
    """Free-text input lists: 'DVI, VGA', 'VGA, Composite Video'."""
    return [f"{p}:yes" for p, pattern in _INPUT_NAMES.items() if re.search(pattern, text)]


@_parser
def rf_input(text: str) -> list[str]:
    """Newegg 'Other Connectors': 'RF In (Antenna/Cable) x 1 (rear)', ..."""
    return ["rf_in:yes"] if re.search(r"\brf\b|antenna|terrestrial|cable input", text) else []


@_parser
def series(text: str) -> list[str]:
    return [f"series:{w}" for w in re.findall(r"[a-z0-9]+", text) if w not in {"series", "class"}]
