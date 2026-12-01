# Phase 0 report: chotu-v1 baseline and the Phase 1 target

2026-12-01 · pranay (with Claude) · CPU only, no paid resources.

## What was built

- **438 frozen prompts** (`sets/`): 197 dev that the editor may see, 241 holdout it never sees. The SHA-256 of each set is in `sets/manifest.json`, and `tests/test_wsp.py` fails if a set changes.
- **Scoring** for counting, parallel tool calls (with the shape of each failure) and four guards (`scoring.py`).
- **A measuring script** for a model, with or without an edit (`measure.py`).
- **Edit rules** (`edits.py`), the same refusals as the original post: no embedding/output head, no final norm, no whole-tensor scaling, at most 0.5% of weights.
- **The editor's workbench** (`workbench.py`): free weight reading; budgeted, logged forward passes on dev prompts only.
- Tests: `tests/test_wsp.py`, 30 passed. The model size test (180,925,056) passes.

## Check: the CPU harness reproduces the GPU numbers

All 260 BFCL prompts (parallel + simple) gave **the same reply, character for character**, as the H200 run in `reports/final-tools.samples.json`. Parallel over all 200 is 76/200 = **38.0%**, exactly the chain's number. So later CPU measurements compare directly with the chain's.

## chotu-v1 baseline

Greedy decoding, fp32, no repetition penalty. ±95% is a rough range from the number of prompts.

| Family | Role | Dev | Holdout (±95%) |
|---|---|---|---|
| Parallel tool calls: accuracy | target candidate | 33.8% (n=80) | **40.8%** ± 8.8 (n=120) |
| Parallel: right number of calls | target candidate | 73.8% | 71.7% |
| Counting: exact | target candidate | 5.0% (n=60) | **3.3%** ± 4.5 (n=60) |
| Counting: right numbers anywhere | | 11.7% | 13.3% |
| Simple tool calls: accuracy | guard | 53.3% (n=30) | 70.0% ± 16.4 (n=30) |
| "A plus B": no runaway number list | guard | 100% | 100% |
| "A plus B": right answer | (info) | 8.3% | 16.7% |
| Chat: no loop | guard | 100% (n=15) | 84.2% (n=19) |
| Chat: ended its turn | guard | 86.7% | 73.7% |
| Validation bits-per-byte (65,536 tokens) | guard | 1.1333 | 1.1333 |

"Count from 5 to 10." (holdout) still gets **"5 to 10"**.

## Why the failures matter for the target

**Parallel tool calls (holdout, 71 failures):** 37 had the right number of calls but a wrong argument, 23 too few calls, 5 too many, 6 badly formatted. So most of the 38% is an argument-copying weakness shared with simple calls, not a parallel-structure problem. Only "too few calls" (about 1 in 5 prompts) is specific to parallel calls.

**Counting (both splits, 115 failures out of 120):** the model mostly treats "count from A to B" as an arithmetic problem: it subtracts, finds the LCM, or "uses the formula". Other failures echo the range ("5 to 10"), ask a question back, or start right and then run on. It almost never lists the numbers. This is one narrow, recognisable mistake: the instruction is read as the wrong task.

## Recommendation for Phase 1

**Target: counting.** Reasons:
1. The failure is narrow and structural (wrong task chosen), which is the kind of fault weight edits have fixed before. Argument copying is a broad skill, and edits have struggled with broad skills.
2. Lots of room: 3% now, so a real fix shows up far outside the noise (±4.5 points at 3%, about ±13 at 50%).
3. The holdout uses wordings and number ranges the dev set never shows, so a memorised fix fails.
4. Cheap to measure: the 60 holdout counting prompts take about 3 minutes on CPU.

**Backup target:** the "too few calls" part of parallel tool calls (holdout right-count 71.7%), judged on right-count rather than full accuracy.

**Guards an edit must keep:** simple tool calls, arithmetic no-runaway, chat no-loop and ended, and bits-per-byte within 0.01. Arithmetic accuracy is too low (8–17%) to work as a guard.

## Caveats

- Holdout simple calls (70%) are above dev (53%) and the full 400 (55%): 30 prompts is a small sample. Treat guard changes under about 16 points as noise.
- Holdout chat loops (3 of 19) come from greedy decoding without a repetition penalty. The test-prompt replies in project files used a penalty of 1.1, so they look cleaner.
- The editor sandbox (a separate Claude session with only the workbench) is not built yet; it's the first step of Phase 1. The baselines (steering direction, LoRA, same-shape gradient fit, random edit) aren't built either.
- `wsr` (PR #5, Phase 0) was not tried. A thin harness built for our prompts and rules took about 300 lines, and it is easier to audit.

- The strict counting scorer is a rule of thumb. It allows a short preface that repeats the range, and rejects other numbers before the list. Unusual wording can fool it either way, so a person reads the holdout replies of any edit that wins.

## Reproduce

```bash
python research/wsp/measure.py --model <chotu-v1 folder> --split holdout --out runs/v1-holdout --bpb-shard <val_000.bin>
```
Full results with every reply: `results/phase0/v1-{dev,holdout}.json`. The holdout file holds holdout replies, so keep it out of the editor sandbox.
