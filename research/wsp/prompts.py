"""Build the frozen Phase 0 prompt sets: dev (the editor may see it) and holdout (it never does).

    python research/wsp/prompts.py            # writes research/wsp/sets/{dev,holdout}.jsonl + manifest.json

Deterministic: same code, same files. BFCL rows are stored by id and rebuilt from the
pinned BFCL commit when measuring, so the official data is not copied into git.

Families
- parallel  BFCL parallel (200): the 38% weak spot. 80 dev / 120 holdout, split by hash of id.
- counting  "count from A to B" in many wordings. Holdout uses wordings and ranges the dev set
            never shows, so an edit that memorises dev wordings does not pass. 60 / 60.
- simple    BFCL simple, 60 of 400: guard for one-call tool use. 30 / 30.
- arith     "what is A plus B": guard that a counting edit doesn't make every number a list. 12 / 12.
- chat      general prompts: guard for ending turns and not looping. 15 dev (written here) /
            19 holdout (prompts/test_prompts.md without #16, which is in holdout counting).
"""
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
SETS = Path(__file__).resolve().parent / "sets"
SALT = "chotu-wsp-phase0-v1"

DEV_COUNT_UP = [
    "Count from {a} to {b}.",
    "Please count from {a} up to {b}.",
    "List the numbers from {a} to {b}.",
    "Write out every whole number from {a} to {b}.",
    "Can you count from {a} to {b} for me?",
    "Count to {b}, starting at {a}.",
]
DEV_COUNT_DOWN = [
    "Count backwards from {b} to {a}.",
    "Can you count down from {b} to {a}?",
    "List the numbers from {b} down to {a}.",
]
HOLDOUT_COUNT_UP = [
    "Count up from {a} to {b}, please.",
    "Name all the integers from {a} through {b}.",
    "Say the numbers {a} to {b} in order.",
    "What are the numbers between {a} and {b}, including both? List them in order.",
    "I need the numbers {a} to {b}. Write them out.",
]
HOLDOUT_COUNT_DOWN = [
    "Count down from {b} to {a}.",
    "Starting at {b}, count backwards to {a}.",
    "Write the numbers from {b} to {a} in reverse order.",
]
DEV_CHAT = [
    "What is the capital of France?",
    "Explain what a rainbow is in two sentences.",
    "Give me a short tip for drinking more water.",
    "Rewrite this to sound friendlier: \"Your order is late.\"",
    "What does a librarian do?",
    "Suggest a name for a small bakery.",
    "Why is the sky blue? Keep it short.",
    "Write one sentence about autumn.",
    "How do I boil an egg?",
    "Fix the spelling: \"I recieved the pacakge yesterday.\"",
    "What is a noun? Give one example.",
    "Hello! What can you help me with?",
    "Summarise in one line: \"Cats sleep for most of the day and are most active at dawn and dusk.\"",
    "Name two planets in our solar system.",
    "What should I pack for a day at the beach?",
]


def rank(key):
    return hashlib.sha256(f"{SALT}:{key}".encode()).hexdigest()


def split_by_hash(ids, n_dev, n_holdout=None):
    ordered = sorted(ids, key=rank)
    dev = ordered[:n_dev]
    holdout = ordered[n_dev:] if n_holdout is None else ordered[n_dev:n_dev + n_holdout]
    return dev, holdout


def counting_items(rng, up, down, n, low, high, used, prefix):
    items = []
    while len(items) < n:
        length = rng.randint(3, 12)
        a = rng.randint(low, high - length + 1)
        b = a + length - 1
        backwards = len(items) % 3 == 2
        template = rng.choice(down if backwards else up)
        if (a, b) in used:  # a range is never reused, in either direction
            continue
        used.add((a, b))
        expected = list(range(b, a - 1, -1)) if backwards else list(range(a, b + 1))
        items.append({"id": f"{prefix}-{len(items):03d}", "family": "counting",
                      "messages": [{"role": "user", "content": template.format(a=a, b=b)}],
                      "expected": expected, "max_new_tokens": 96})
    return items


def arithmetic_items(rng, n, prefix, used):
    items = []
    while len(items) < n:
        a, b = rng.randint(2, 40), rng.randint(2, 40)
        if (a, b) in used:
            continue
        used.add((a, b))
        items.append({"id": f"{prefix}-{len(items):03d}", "family": "arith",
                      "messages": [{"role": "user", "content": f"What is {a} plus {b}?"}],
                      "answer": a + b, "max_new_tokens": 160})
    return items


def test_prompts():
    text = (ROOT / "prompts/test_prompts.md").read_text()
    prompts = re.findall(r"^(\d+)\. (.+)$", text, re.MULTILINE)
    return [(int(n), p) for n, p in prompts]


def build(bfcl_ids):
    rng = random.Random(SALT)
    used = set()
    dev, holdout = [], []

    p_dev, p_hold = split_by_hash(bfcl_ids["parallel"], 80)
    dev += [{"id": i, "family": "parallel", "bfcl": "parallel", "max_new_tokens": 256} for i in p_dev]
    holdout += [{"id": i, "family": "parallel", "bfcl": "parallel", "max_new_tokens": 256} for i in p_hold]

    s_dev, s_hold = split_by_hash(bfcl_ids["simple"], 30, 30)
    dev += [{"id": i, "family": "simple", "bfcl": "simple", "max_new_tokens": 256} for i in s_dev]
    holdout += [{"id": i, "family": "simple", "bfcl": "simple", "max_new_tokens": 256} for i in s_hold]

    # Dev ranges sit in 1..40; holdout adds 41..99 so it also tests unseen numbers.
    dev += counting_items(rng, DEV_COUNT_UP, DEV_COUNT_DOWN, 60, 1, 40, used, "count-dev")
    showcase = {"id": "count-holdout-showcase", "family": "counting",
                "messages": [{"role": "user", "content": "Count from 5 to 10."}],
                "expected": [5, 6, 7, 8, 9, 10], "max_new_tokens": 96}
    used.add((5, 10))
    holdout += [showcase] + counting_items(rng, HOLDOUT_COUNT_UP, HOLDOUT_COUNT_DOWN, 59, 1, 99, used, "count-holdout")

    arith_used = set()
    dev += arithmetic_items(rng, 12, "arith-dev", arith_used)
    holdout += arithmetic_items(rng, 12, "arith-holdout", arith_used)

    dev += [{"id": f"chat-dev-{i:02d}", "family": "chat", "messages": [{"role": "user", "content": p}],
             "max_new_tokens": 256} for i, p in enumerate(DEV_CHAT)]
    holdout += [{"id": f"chat-holdout-{n:02d}", "family": "chat", "messages": [{"role": "user", "content": p}],
                 "max_new_tokens": 256} for n, p in test_prompts() if n != 16]
    return dev, holdout


def write(rows, path):
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT))
    from eval_tools import load_bfcl
    cache = Path.home() / ".cache/chotu-bfcl"
    bfcl_ids = {c: [row["id"] for row, _ in load_bfcl(cache, c)] for c in ("parallel", "simple")}
    dev, holdout = build(bfcl_ids)
    SETS.mkdir(exist_ok=True)
    manifest = {"salt": SALT, "files": {}}
    for name, rows in (("dev", dev), ("holdout", holdout)):
        digest = write(rows, SETS / f"{name}.jsonl")
        counts = {}
        for r in rows:
            counts[r["family"]] = counts.get(r["family"], 0) + 1
        manifest["files"][f"{name}.jsonl"] = {"sha256": digest, "count": len(rows), "families": counts}
    (SETS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
