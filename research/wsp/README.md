# Weight-space repair of chotu-v1 (Phase 0 harness)

Research code for the weight-space programming plan (PR #5, order changed in PR #6: **repair first**).
It lives here, not in `scripts/` or `chotu/`, and it never changes the model files on Hugging Face.

The question for Phase 1: can an editor (a separate, sandboxed Claude session) fix a measured weak spot in
chat-tuned `magnateadi/chotu-v1` by editing weights directly, with no gradients, better than same-budget
baselines, on prompts it has never seen?

## Files

| File | What it does |
|---|---|
| `prompts.py` | Builds the frozen prompt sets in `sets/` (dev the editor may see, holdout it never sees) |
| `sets/manifest.json` | SHA-256 of each set; `tests/test_wsp.py` fails if a set changes |
| `scoring.py` | Scores replies: counting, parallel tool calls (with failure shape), guards |
| `measure.py` | Runs a model, optionally plus an edit, on dev or holdout; writes `results.json` + `report.md` |
| `edits.py` | The rules an edit must pass, and how to apply one |
| `workbench.py` | The editor's only access to the model: free weight reading, budgeted forward passes, logged |
| `PHASE0_REPORT.md` | chotu-v1's baseline numbers and the recommended Phase 1 target |

## The prompt sets (frozen 2026-12-01)

| Family | Dev | Holdout | Role | Scored by |
|---|---|---|---|---|
| parallel | 80 | 120 | target | BFCL parallel, same checker as `scripts/eval_tools.py`, plus failure shape |
| counting | 60 | 60 | target | exact numbers in order, nothing after, turn ended |
| simple | 30 | 30 | guard | BFCL simple (one call) |
| arith | 12 | 12 | guard | "What is A plus B?": right answer, no runaway list of numbers |
| chat | 15 | 19 | guard | ends its turn, no loop (an 8-token chunk repeated 3 times) |
| val bits-per-byte | 65,536 tokens of `val_000.bin` | | guard | general language modelling |

Holdout counting uses wordings and number ranges the dev set never shows, and includes "Count from 5 to 10."
BFCL rows are stored by id and rebuilt from the pinned BFCL commit.

## Running

```bash
python research/wsp/prompts.py      # only to rebuild; the tests check the files didn't change
python research/wsp/measure.py --model ~/hf/v1 --split holdout --out runs/v1-holdout --bpb-shard ~/data/val_000.bin
python research/wsp/measure.py --model ~/hf/v1 --edit runs/editor1/final --split holdout --out runs/editor1-holdout --bpb-shard ~/data/val_000.bin
python -m pytest -q tests/test_wsp.py
```

`~/hf/v1` is a download of `magnateadi/chotu-v1` (needs a read token); `val_000.bin` is from the private
shard dataset. Neither goes in git. A full holdout measurement takes about 15 minutes on 4 CPU cores.

## Phase 1 protocol (proposal; agree before the first editor run)

1. **Target:** counting (chosen by pranay, 2026-12-01, from `PHASE0_REPORT.md`).
2. **Editor:** a fresh Claude session in a sandbox holding only this folder's `workbench.py`, `edits.py`,
   `scoring.py`, `measure.py`, `sets/dev.jsonl` and the model. No holdout file, no repo, no internet.
3. **Budgets:** 0 and 25 forward passes, 3 runs each, every run capped at 4 hours. Reading weights is free.
4. **Edit rules** (`edits.py`): no token embedding / output head, no final norm, no whole-tensor scaling,
   at most 904,625 weights changed (0.5%).
5. **Baselines, same dev data and same size limit:** a steering direction (difference of means) written into
   the weights, LoRA, and an edit of exactly the editor's shape fitted by gradient descent. Plus a random edit
   of the same size as a control.
6. **Judging:** holdout only, measured by us, not the editor. An edit "wins" if it beats the best baseline on the
   target metric and every guard stays within its ±95% range of chotu-v1 (bits-per-byte within 0.01).
   A person also reads the holdout counting replies of any edit that wins, because the strict counting
   scorer is a rule of thumb and can misjudge unusual wording.
7. **Stop rule:** if 3 runs don't beat the baselines, stop and write it up as a negative result. Report every run.
