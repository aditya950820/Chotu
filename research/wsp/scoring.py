"""Scoring for the Phase 0 repair prompts. Pure functions, no model.

Each family answers one plain question:
- counting: did the reply list exactly the asked-for numbers, in order, and stop?
- parallel: did the reply make the right calls (BFCL re-implementation), and if not,
  was the *shape* right (number of calls) even when the arguments were wrong?
- arithmetic guard: is the right answer in the reply, without a runaway list of numbers?
- chat guard: did the reply end its turn, and did it avoid looping?
"""
import re

from chotu.chat_format import parse_tool_calls
from chotu.tool_eval import bfcl_call_matches, bfcl_score

ENUMERATOR = re.compile(r"^\s*\d+[.)]\s+", re.MULTILINE)


def integers(text):
    """Whole numbers in reading order, with their sign.

    A decimal such as '3.5' is skipped, not split. A minus counts only when it isn't
    joining two numbers, so "-3" is -3 but the range "5-10" reads as 5 and 10.
    """
    return [int(sign + digits) for sign, digits in re.findall(r"(?<![\w.])(-?)(\d+(?:\.\d+)?)", text)
            if "." not in digits]


MAX_PREFACE_NUMBERS = 2


def _sequence_at_end(found, expected):
    """True if `expected` occurs contiguously and nothing numeric follows it.

    Up to two numbers may come before it, so a preface that repeats the range
    ("Counting from 5 to 10: 5, 6, ...") passes. But those numbers must not lead
    into the list: "1, 2, 3, ..., 8" or "3, 4, 5, 6, 7, 8" for 5..8 fail.
    """
    start = len(found) - len(expected)
    if not (0 <= start <= MAX_PREFACE_NUMBERS and found[start:] == expected):
        return False
    step = expected[1] - expected[0] if len(expected) > 1 else 1
    return start == 0 or found[start - 1] != expected[0] - step


def counting_score(text, expected, ended):
    """strict: right sequence, nothing numeric after it, and the turn ended.

    A correctly numbered list ("1. 5\\n2. 6") also passes: line enumerators are removed
    in a second reading. lenient: the sequence appears anywhere.
    """
    readings = [integers(text), integers(ENUMERATOR.sub("", text))]
    strict = ended and any(_sequence_at_end(r, expected) for r in readings)
    n = len(expected)
    lenient = any(r[i:i + n] == expected for r in readings for i in range(len(r) - n + 1))
    return {"strict": bool(strict), "lenient": bool(lenient), "ended": bool(ended)}


def longest_consecutive_run(values):
    best = run = 1 if values else 0
    for a, b in zip(values, values[1:]):
        run = run + 1 if abs(b - a) == 1 else 1
        best = max(best, run)
    return best


def arithmetic_score(text, answer, ended):
    found = integers(text)
    return {"correct": answer in found, "no_runaway": longest_consecutive_run(found) < 4,
            "ended": bool(ended)}


def has_loop(token_ids, n=8, repeats=3):
    """A loop: some n-token chunk appears at least `repeats` times."""
    seen = {}
    for i in range(len(token_ids) - n + 1):
        key = tuple(token_ids[i:i + n])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] >= repeats:
            return True
    return False


def chat_score(token_ids, ended):
    return {"ended": bool(ended), "no_loop": not has_loop(token_ids)}


def parallel_score(text, gold, functions):
    """BFCL accuracy plus the shape of the failure.

    shape: correct, bad_format (invalid JSON or prose around the calls), too_few,
    too_many, or wrong_args (right number of calls, some argument wrong).
    calls_matched: share of gold calls that some produced call satisfies.
    """
    base = bfcl_score(text, gold, functions)
    calls, errors = parse_tool_calls(text, allow_text=False)
    if base["accuracy"]:
        shape = "correct"
    elif errors or not calls:
        shape = "bad_format"
    elif len(calls) < len(gold):
        shape = "too_few"
    elif len(calls) > len(gold):
        shape = "too_many"
    else:
        shape = "wrong_args"
    matched = sum(any(bfcl_call_matches(c, g, functions) for c in calls) for g in gold) if calls and not errors else 0
    return {"accuracy": base["accuracy"], "json_valid": base["json_valid"],
            "right_count": bool(calls) and not errors and len(calls) == len(gold),
            "calls_matched": matched / len(gold), "shape": shape}
