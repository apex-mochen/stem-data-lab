"""Exact rational matching with a separate, explicit format diagnostic."""

from fractions import Fraction
import re

NUMBER = r"[+-]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:/\d+)?"
EXPLICIT_AUX = re.compile(
    rf"\s*(?:\*\*)?(?:####\s*\$?({NUMBER})\$?|\\boxed\{{({NUMBER})\}}|"
    rf"(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)\s*\$?({NUMBER})\$?)"
    r"\s*\.?(?:\*\*)?\s*", re.IGNORECASE,
)


def parsed_answer(text):
    for line in reversed(text.strip().splitlines()):
        match = re.fullmatch(rf"\s*####\s*({NUMBER})\s*\.?\s*", line)
        if match:
            break
    else:
        match = re.fullmatch(rf"\s*({NUMBER})\s*\.?\s*", text)
    if match:
        try:
            return str(Fraction(match[1].replace(",", "")))
        except (ValueError, ZeroDivisionError):
            pass
    return None


def auxiliary_answer(completion):
    lines = completion.strip().splitlines()
    if not lines:
        return None
    match = EXPLICIT_AUX.fullmatch(lines[-1])
    if match is None:
        return None
    numeric = next(group for group in match.groups() if group is not None)
    try:
        return str(Fraction(numeric.replace(",", "")))
    except (ValueError, ZeroDivisionError):
        return None
