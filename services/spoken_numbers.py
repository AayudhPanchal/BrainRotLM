"""
Numbers written out the way they are said, before a line is voiced.

Given digits, the voice model guesses how to read them and sometimes garbles them: an IP address
like 142.250.179.174 came out as noise in a Dwight line. Written out as words, every digit is a word
the model must say and Whisper must hear, so the speech check catches a garbled number (as one
"word", a whole IP address barely moved the share of words heard).

    142.250.179.174  ->  one four two dot two five zero dot one seven nine dot one seven four
    10,000           ->  ten thousand
    3.5              ->  three point five
    50%              ->  fifty percent

The aligner reads Whisper's digits through the same function (services/word_aligner.py), so a
correctly spoken number still matches. On-screen cards keep the digits.
"""

import re

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
         "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = [(1_000_000_000, "billion"), (1_000_000, "million"), (1000, "thousand")]

_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_NUMBER = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(%?)(?![\w])")


def say_numbers(text: str) -> str:
    """`text` with every IP address and number written out as spoken words."""
    text = _IPV4.sub(lambda m: " dot ".join(_digits(octet) for octet in m.group(0).split(".")), text)
    return _NUMBER.sub(_say_number, text)


def cardinal(n: int) -> str:
    """1234 -> 'one thousand two hundred thirty-four'."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else "")
    if n < 1000:
        return f"{_ONES[n // 100]} hundred" + (f" {cardinal(n % 100)}" if n % 100 else "")
    for size, name in _SCALES:
        if n >= size:
            return f"{cardinal(n // size)} {name}" + (f" {cardinal(n % size)}" if n % size else "")
    raise AssertionError("unreachable")


def _say_number(match: re.Match) -> str:
    whole, fraction, percent = match.group(1), match.group(2), match.group(3)
    words = cardinal(int(whole.replace(",", "")))
    if fraction:
        words += " point " + _digits(fraction)
    return words + (" percent" if percent else "")


def _digits(number: str) -> str:
    return " ".join(_ONES[int(d)] for d in number)
