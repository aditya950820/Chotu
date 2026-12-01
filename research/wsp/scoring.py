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


NUMBER = re.compile(r"(?<![\w.])(-?)(\d+(?:\.\d+)?)")


def _number_spans(text):
    """(value, start, end) for each whole number, with its sign.

    A decimal such as '3.5' is skipped, not split. A minus counts only when it isn't
    joining two numbers, so "-3" is -3 but the range "5-10" reads as 5 and 10.
    """
    return [(int(m.group(1) + m.group(2)), m.start(), m.end()) for m in NUMBER.finditer(text)
            if "." not in m.group(2)]


def integers(text):
    """Whole numbers in reading order, with their sign."""
    return [value for value, _, _ in _number_spans(text)]


MAX_PREFACE_NUMBERS = 2


def _sequence_at_end(text, expected):
    """True if `expected` occurs contiguously and nothing numeric follows it.

    A short preface may come first, but only as words: at most two numbers, each one
    of the range's own ends, not a repeat of the list's first item, and separated from
    the list by a colon or by words other than a list joiner ("and", "or", "then"). So
    "Counting from 5 to 10: 5, 6, ..." passes, while "3, 5, 6, 7, 8" and
    "5, 5, 6, 7, 8" for 5..8 fail.
    """
    spans = _number_spans(text)
    found = [value for value, _, _ in spans]
    start = len(found) - len(expected)
    if not (0 <= start <= MAX_PREFACE_NUMBERS and found[start:] == expected):
        return False
    if start == 0:
        return True
    gap = text[spans[start - 1][2]:spans[start][1]]
    words = set(re.findall(r"[A-Za-z]+", gap.lower())) - {"and", "or", "then"}
    return (set(found[:start]) <= {expected[0], expected[-1]}
            and found[start - 1] != expected[0]  # "5 and 5, 6, 7, 8" repeats the list's first item
            and (":" in gap or bool(words)))


def counting_score(text, expected, ended):
    """strict: right sequence, nothing numeric after it, and the turn ended.

    A correctly numbered list ("1. 5\\n2. 6") also passes: line enumerators are removed
    in a second reading. lenient: the sequence appears anywhere.
    """
    texts = [text, ENUMERATOR.sub("", text)]
    readings = [integers(t) for t in texts]
    strict = ended and any(_sequence_at_end(t, expected) for t in texts)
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
