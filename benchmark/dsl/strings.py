"""Family 3: deterministic string transformations."""

from __future__ import annotations

import random
import string
from typing import Any, Callable

from benchmark.dsl.base import DSL, PrimitiveError

MAX_LEN = 48
ALPHABET_ID = string.ascii_lowercase + string.digits + " -_"
VOWELS = set("aeiouAEIOU")


def _require_str(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise PrimitiveError(f"{name} expects a string, got {type(value)!r}")
    if len(value) > MAX_LEN * 2:
        raise PrimitiveError(f"{name} input exceeds length cap")
    return value


def _cap(s: str) -> str:
    return s[:MAX_LEN]


def p_reverse(x: Any) -> str:
    return _require_str("reverse", x)[::-1]


def p_upper(x: Any) -> str:
    return _require_str("upper", x).upper()


def p_lower(x: Any) -> str:
    return _require_str("lower", x).lower()


def p_strip(x: Any) -> str:
    return _require_str("strip", x).strip()


def p_drop_first(x: Any) -> str:
    return _require_str("drop_first", x)[1:]


def p_drop_last(x: Any) -> str:
    return _require_str("drop_last", x)[:-1]


def p_duplicate(x: Any) -> str:
    return _cap(_require_str("duplicate", x) * 2)


def p_rotate_left(x: Any) -> str:
    s = _require_str("rotate_left", x)
    return s[1:] + s[:1] if s else s


def p_rotate_right(x: Any) -> str:
    s = _require_str("rotate_right", x)
    return s[-1:] + s[:-1] if s else s


def p_filter_vowels(x: Any) -> str:
    return "".join(ch for ch in _require_str("filter_vowels", x) if ch in VOWELS)


def p_filter_digits(x: Any) -> str:
    return "".join(ch for ch in _require_str("filter_digits", x) if ch.isdigit())


def p_filter_alpha(x: Any) -> str:
    return "".join(ch for ch in _require_str("filter_alpha", x) if ch.isalpha())


def p_prefix_x(x: Any) -> str:
    return _cap("x" + _require_str("prefix_x", x))


def p_suffix_z(x: Any) -> str:
    return _cap(_require_str("suffix_z", x) + "z")


def p_dedup_adjacent(x: Any) -> str:
    s = _require_str("dedup_adjacent", x)
    out: list[str] = []
    for ch in s:
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def p_replace_ae(x: Any) -> str:
    return _require_str("replace_ae", x).replace("a", "e")


def p_swapcase(x: Any) -> str:
    return _require_str("swapcase", x).swapcase()


def p_take_half(x: Any) -> str:
    s = _require_str("take_half", x)
    return s[: max(len(s) // 2, 0)]


PRIMITIVES: dict[str, Callable[[Any], str]] = {
    "reverse": p_reverse,
    "upper": p_upper,
    "lower": p_lower,
    "strip": p_strip,
    "drop_first": p_drop_first,
    "drop_last": p_drop_last,
    "duplicate": p_duplicate,
    "rotate_left": p_rotate_left,
    "rotate_right": p_rotate_right,
    "filter_vowels": p_filter_vowels,
    "filter_digits": p_filter_digits,
    "filter_alpha": p_filter_alpha,
    "prefix_x": p_prefix_x,
    "suffix_z": p_suffix_z,
    "dedup_adjacent": p_dedup_adjacent,
    "replace_ae": p_replace_ae,
    "swapcase": p_swapcase,
    "take_half": p_take_half,
}

PRIMITIVE_DOCS = {
    "reverse": "Reverse the string.",
    "upper": "Uppercase every character.",
    "lower": "Lowercase every character.",
    "strip": "Strip leading and trailing whitespace.",
    "drop_first": "Drop the first character. Empty stays empty.",
    "drop_last": "Drop the last character. Empty stays empty.",
    "duplicate": "Concatenate the string with itself, capped at 48 characters.",
    "rotate_left": "Rotate left by one character.",
    "rotate_right": "Rotate right by one character.",
    "filter_vowels": "Keep vowels only.",
    "filter_digits": "Keep decimal digits only.",
    "filter_alpha": "Keep alphabetic characters only.",
    "prefix_x": "Prefix the character x, capped at 48.",
    "suffix_z": "Suffix the character z, capped at 48.",
    "dedup_adjacent": "Drop consecutive duplicate characters.",
    "replace_ae": "Replace every 'a' with 'e'.",
    "swapcase": "Swap the case of every character.",
    "take_half": "Keep the first half of the string.",
}

IDIOMS = (
    ("lower", "reverse"),
    ("filter_alpha", "upper"),
    ("strip", "dedup_adjacent"),
    ("rotate_left", "drop_last"),
    ("duplicate", "take_half"),
    ("prefix_x", "suffix_z"),
    ("filter_vowels", "upper"),
    ("replace_ae", "reverse"),
)


class StringsDSL(DSL):
    name = "strings"
    family = "strings"
    value_kind = "string"
    value_cap = MAX_LEN
    composition_rules = (
        "Values are Unicode strings. Every primitive maps a string to a string. "
        "Length-increasing ops are capped at 48 characters so composition stays bounded. "
        "Filters may return the empty string; task generation rejects empty outputs. "
        "Depth is the number of primitive applications."
    )

    @property
    def primitive_names(self) -> tuple[str, ...]:
        return tuple(PRIMITIVES.keys())

    @property
    def primitive_docs(self) -> dict[str, str]:
        return dict(PRIMITIVE_DOCS)

    @property
    def idioms(self) -> tuple[tuple[str, str], ...]:
        return IDIOMS

    def apply(self, name: str, value: Any) -> Any:
        if name not in PRIMITIVES:
            raise PrimitiveError(f"unknown primitive {name!r}")
        return PRIMITIVES[name](value)

    def validate(self, value: Any) -> Any:
        return _require_str("strings", value)

    def sample_input(
        self,
        rng: random.Random,
        length_range: tuple[int, int],
        value_range: int,
    ) -> Any:
        length = rng.randint(*length_range)
        alphabet = ALPHABET_ID[: max(4, min(len(ALPHABET_ID), 8 + value_range))]
        if value_range >= 20:
            alphabet = string.ascii_letters + string.digits + " -_#"
        chars = [rng.choice(alphabet) for _ in range(length)]
        if length >= 3 and rng.random() < 0.4:
            chars[0] = " "
            chars[-1] = " "
        return "".join(chars)

    def is_acceptable_output(self, value: Any) -> bool:
        return isinstance(value, str) and 0 < len(value) <= MAX_LEN

    def probes(self) -> list[Any]:
        return [
            "abc",
            "Hello",
            "  xy  ",
            "aabbc",
            "a1b2c3",
            "xyzzy",
            "AEIOU",
            "test-1",
            "rotate",
            "mississippi",
            "AbC dEf",
            "999aaa",
        ]

    def clone(self, value: Any) -> Any:
        return self.validate(value)
