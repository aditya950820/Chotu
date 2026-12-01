# Progress and handover

The single place that says where the project stands. Read it before starting; update it before you stop.
Newest entries go at the top of the log. Never rewrite someone else's entry; add a new one.

## Now

- **Current session:** weight-space repair of chotu-v1, Phase 0 done (harness + baseline, `research/wsp/PHASE0_REPORT.md`). Phase 1 target: counting (pranay, 2026-12-01). Next: Adi agrees the Phase 1 protocol (`research/wsp/README.md`), then build the editor sandbox and baselines. Session 7 is still open.
- **Who's on what:**
  - Adi: —
  - Partner (pranay): weight-space repair, Phase 1 (editor sandbox + baselines)
- **Blocked on:** nothing. Adi confirmed the repair-first plan (via pranay, 2026-12-01).
- **Paid resources running:** none known. pranay confirmed on 2026-12-01 that the H200 was paused and removed. The GCP/Nebius launchers added since have not been checked here; check their consoles before assuming nothing bills.

## Next up

1. Session 1, remaining human steps:
   - [x] Hugging Face token and W&B key work (checked by `scripts/check_setup.py`)
   - [x] Model config + size test: 180,925,056 params, tests pass
   - [ ] Both: rewrite `prompts/test_prompts.md` in your own words
   - [ ] Provider: Jarvis Labs agreed (`docs/JARVIS.md`); run its first-time setup and `stop_machine.py --dry-run`
   - [ ] Partner: get collaborator access, clone, make own `.env`, run `python scripts/check_setup.py`
   - [ ] Partner: set up Colab per `docs/COLAB.md` and run `notebooks/colab_setup.ipynb` (Adi: done, 4/4 checks OK)
   - [x] Partner: Colab decisions agreed 2026-11-19; Aditya confirmed
2. Session 2 gate: both read the 10 samples in `reports/data_report.md` (in the private HF dataset `magnateadi/chotu-fineweb-edu-10bt-tokens`). Don't start another data run; the shards are done. Then Session 3.
3. Follow `RUNBOOK.md` on a cheap GPU: verify the persistent mount, CUDA throughput, real W&B, private upload permissions and actual automatic pause. The 8k/tool decisions are agreed; inspect rehearsal reports before the full H100 chain. CPU plumbing success is not a quality or GPU-performance gate.

## Open questions

- No decision approvals pending: Aditya confirmed both people's agreement on 2026-11-19. Remaining GPU/quality/data checks are gates, not pending design approval.

## Log

### 2026-12-01 · pranay · Weight-space repair, Phase 0: harness and chotu-v1 baseline
- Did: `research/wsp/` (prompt sets, scoring, measure script, edit rules, budgeted editor workbench, README with the Phase 1 protocol) and `tests/test_wsp.py`. 438 frozen prompts: 197 dev (the editor may see), 241 holdout (it never sees); SHA-256 in `sets/manifest.json`, checked by the tests. Holdout counting uses wordings and ranges dev never shows, and includes "Count from 5 to 10." CPU only.
- Results: CPU replies match the H200 run character for character on all 260 BFCL prompts (parallel 76/200 = 38.0%). Holdout: parallel 40.8% (right number of calls 71.7%), counting exact 3.3% (2/60), simple 70%, chat no-loop 84%, val BPB 1.1333. Parallel failures are mostly wrong arguments (37 of 71), not too few calls (23). Counting fails by treating "count from A to B" as arithmetic (subtract, LCM, "formula"). `pytest tests/test_wsp.py` 30 passed; size test passes.
- Decided (pranay, 2026-12-01): Phase 1 target is **counting** (backup: parallel "too few calls").
- Next: Adi agrees the protocol in `research/wsp/README.md`, then build the editor sandbox and the baselines (steering direction, LoRA, same-shape gradient fit, random edit).
- Notes for the other person: `research/wsp/results/phase0/v1-holdout.json` contains holdout replies, so never copy it into the editor's sandbox. A model download and `val_000.bin` are needed to rerun (not in git).

### 2026-12-01 · pranay · PROGRESS corrected; weight-space programming review
- Did: corrected "Now": the H200 is paused and removed (pranay), the chain finished and chotu-v1 is on HF. Reviewed PR #5 (weight-space programming roadmap).
- Results: no frozen decision is affected. Concerns raised: (1) the chat markers never appeared in pretraining, so their tied embedding rows in base Chotu are untrained, but the harness forbids editing the embedding; (2) Claude time is not budgeted (the original runs took 8 to 20 h each); (3) Session 7 is still open.
- Decided (pranay, 2026-12-01): both, repair first. Phase 1 repairs one measured weak spot in chat-tuned chotu-v1 (e.g. parallel tool calls at 38%, or counting); the base-to-chat blind test runs only if the repair beats the baselines. Claude-time budget: Phase 0 about 1 day; Phase 1 is 6 editor runs capped at 4 h each (about 24 h); stop if 3 runs beat no baseline.
- Next: Adi confirms this change of order to PR #5, then Phase 0 (harness and ~300-prompt measurement of chotu-v1, on CPU).
- Notes for the other person: pranay wants to go ahead with this; please read PR #5 sections 5 to 8 and the concerns above.

### 2026-11-25 · Adi · H200 run resumed
- Did: resumed the paused instance after the top-up (balance ₹1,560). The first wait loop crashed on a Mac network drop, so it was rewritten to survive one. Two resumes came up but could not be reached: the Mac's Wi-Fi blocked outgoing SSH to unknown hosts (GitHub was allowed) and intercepted port 80. Both machines were paused again (about ₹100 lost). After a Wi-Fi switch, the third resume worked: instance 587426.
- Results: `RESUME step=14318 stage=short`; loss continuous (3.04 at 14,317 → 2.96–3.05 at 14,369–14,372), 185k tok/s, MFU 29.7%, grad norm ~0.07. Dashboard 200 with key, 404 without. Watchdog hold file removed; watchdog sees 587426.
- Next: decay from step 15,095 (~35 min after resume), 8k switch at 17,648, pretraining done ≈ 3.5 h after resume, then chat/evals/export/upload ≈ 2.6 h, then automatic pause.
- Notes for the other person: before resuming, test that SSH gets out (`nc -z test.rebex.net 22`); some Wi-Fi networks block it, and the watchdog's relaunch needs SSH too. The no-code-changes rule still holds until the run ends.

### 2026-11-24 · Adi · H200 run: LR test done, pretraining 76% done, paused overnight
- Did: launched the full chain on a Jarvis H200 Spot (150 GB). Fixed on the way: template Python 3.10 → Python 3.12 venv on the volume (template torch 2.11 cu130); pause script follows Jarvis's new machine id after each resume; gradient pre-check before the sweep; shard check allows a literal `<|endoftext|>` inside 2 documents (SHA-256 of all shards matched); restore never overwrites a live volume. Added `tools/watchdog.py` (Mac: auto-resume after Spot interruptions, never after deliberate stops, low-balance alert) and `tools/live_dashboard.py` (interactive, validation loss in nats, LR panel, phases, balance; classic page at `/classic`).
- Results: speed 190,611 tok/s, MFU 30.6% (65k microbatch, max-autotune-no-cudagraphs). LR test (0.5B tokens each): **3e-3 chosen**, final val BPB 1.1425 vs 1.1556 (ahead at every eval, both stable). Pretraining (lr 3e-3, 18,868 steps): stopped politely at **step 14,318**, loss 2.95, stable (grad norm ~0.09). Validation set = 4.586 bytes/token, so val nats = BPB × 3.1788. The 131k microbatch gave a NaN gradient in the sweep (65k is clean); the first machine also gave one NaN at 65k, cause not reproduced.
- State now: instance **586332 Paused** (storage kept, ~₹2/h). Checkpoint `checkpoint-00014318.pt` on the volume **and** in private HF `magnateadi/chotu-run-backup` (with all logs, metrics, stage markers, LR-trial exports). Watchdog hold file `~/.chotu-watchdog-hold` is set so nothing resumes on its own. Jarvis balance ₹735.
- Next: top up Jarvis (remaining ≈ 6.4 h ≈ ₹1,400), then resume: `rm ~/.chotu-watchdog-hold` with the watchdog running, or ask Claude. About 3.6 h pretraining left (decay from step 15,095, 8k switch at 17,648), then chat tuning, evals, export, upload (~2.6 h).
- Notes for the other person: do NOT change `scripts/*.py`, `chotu/*.py` or `requirements.txt` until the run ends; the chain refuses to resume on changed code. Dashboard link and key are in `<storage>/dashboard/key` (ask Adi). Pause by hand only with the hold file first, or the watchdog resumes it.

### 2026-11-24 · Adi · Live dashboard, HF backups, storage fix
- Decided: keep the LR test (frozen decision unchanged). W&B not used.
- Did: `scripts/dashboard.py` (standard library only, started at second 1 by `gpu_up.sh`, port 6006 published by Jarvis, key-protected; live charts/tables from the real run files; logs GPU/CPU/RAM/disk to `logs/system.jsonl` every 30 s). `scripts/backup.py` (private HF repo `<user>/chotu-run-backup`: logs every 10 min, newest checkpoint of the running stage every 60 min, full copy before each pause; `--restore` on a new instance + original shard mtimes so training resumes). Fixed disk checks (preflight demanded ~81 GiB *free* after the 20 GB of shards were already on disk, so 100 GB failed); HF/inductor/triton caches moved to the volume.
- Result: `pytest -q` 87 passed (eval tests excluded locally); size gate OK; dashboard checked in a browser (404 without the key). Not yet run on a real H200 or against real HF.
- Next: rotate HF + Jarvis keys and put them in the Mac `.env`; top up Jarvis to ≥ ₹4,200; rent H200 Spot, PyTorch template, 150 GB; send SSH + machine ID.

### 2026-11-24 · Adi · W&B made optional, on-machine status
- Did: W&B no longer required (`launch.sh`, `gpu_up.sh`, `check_setup.py` skip it when `WANDB_API_KEY` is empty; training and chain already logged to W&B only if a key exists). New `scripts/status.py` runs on the GPU machine (Jarvis web terminal), so progress can be checked with the Mac closed: stages, step/total, loss, tok/s, MFU, BPB, time and ₹ left, GPU use. `train.py` writes `plan.json` (total steps) per run; recipe unchanged.
- Result: `pytest -q` 83 passed (eval tests excluded locally: no lm_eval); size gate OK.
- Next: Adi puts `HF_TOKEN` + `JL_API_KEY` in the Mac `.env` (rotate both: they were pasted in chat), decides the LR test with partner, rents H200 Spot (PyTorch template) and hands over SSH + machine ID.
- Notes for the other person: without W&B there are no phone alerts; a failure pauses the machine, visible in the Jarvis dashboard.

<!-- Template:
### YYYY-MM-DD · Name · Session N
- Did:
- Result / numbers:
- Next:
- Notes for the other person:
-->

### 2026-11-22 · Adi · One-command H200 launch
- Did: `scripts/launch.sh` (Mac: copies code + .env + chat data, starts tmux) and `scripts/gpu_up.sh` (H200: parallel installs/shard download/chat copy/llama.cpp prebuild, speed sweep as soon as first shards land, go/no-go ≥180k tok/s else pause, then full chain + CPU rehearsal of later stages on spare cores). Sweep tuned for H200 (65k/131k/262k microbatch, stops at out of memory). `export_gguf.py --prebuild`. Checklist rewritten for H200 only.
- Result: `pytest -q` 115 passed (lm_eval missing locally); shell syntax checked; go/no-go gate tested with fake reports. Not yet run on a real machine.
- Next: add JL_API_KEY to Mac .env, rent H200 Spot (PyTorch template), run `launch.sh`. Decide on the LR test with partner.

### 2026-11-22 · Adi · Chat data prepared on the Mac (free)
- Did: ran `prepare_chat.py --storage ~/chotu-chat` on the Mac (~15 min). Output `~/chotu-chat/chat/` (1.2 GB) + `reports/chat_report.md`; copy both to the GPU volume so the chain's chat_data stage skips.
- Result: smol-smoltalk 456,925 kept of 460,341 (3,297 over 8,192 tokens, 119 duplicates) → 452,365 train / 4,560 val, 298M assistant tokens. APIGen 82,920 kept of 83,144 → 82,109 train / 811 val, 130,219 tool calls, all valid. Tool chats ≈ 15% of conversations, 2% of assistant tokens.
- Next: A100 test per `docs/LAUNCH_CHECKLIST.md`.

### 2026-11-22 · Adi · Speed fixes for the 5% MFU H100 test
- Did: fixed six speed problems in `train.py` (main one: liger-kernel was never installed on the GPU, so the loss ran as 256 tiny checkpointed chunks per microbatch; also per-microbatch GPU syncs, no data prefetch, MFU formula missing attention). Added `scripts/speed_sweep.py` (15-min GPU check, pauses machine) and `docs/SPEED.md`. Chain auto-uses the sweep's fastest settings. Recipe unchanged.
- Result: `pytest -q` 115 passed, size gate OK; 1 local-only failure (lm_eval not installed on the Mac). Real GPU speed not measured yet.
- Next: rent H200 Spot ~15 min, run `speed_sweep.py`; go for full 10B on the ₹3,600 budget only if ≥ ~180k tok/s.
- Notes for the other person: MFU numbers now count attention and use the card's own peak, so they are not comparable to older logs (old 5% ≈ 7% new). PROGRESS lists a Jarvis instance started 2026-10-24 as possibly running; please check it isn't billing.

### 2026-11-19 · Adi · Decisions agreed and tool parser hardened
- Agreement: Aditya confirmed partner agreement on 2026-11-19. All seven formerly proposed decision entries are now AGREED, including 8k context, tool calling, SFT/dependency pins, eval/export pins and provider/Colab choices. Updated frozen values and current guides; historical log entries retain their original proposal status as history.
- Parser: decode JSON before checking closing tags, preserving literal opening/closing tags inside argument strings. Reject nested NaN/Infinity/-Infinity on parsing and rendering, including tools JSON. Catch excessive-nesting RecursionError and retain later valid calls. Tool scoring uses the same JSON-aware boundaries instead of a delimiter regex; APIGen list-in-one-tag normalization remains intact.
- Merge status: live GitHub checks show PR #2 open against main and PR #3 open against the PR #2 branch. Neither has merged into main yet; no merge performed here. Merge PR #2 first, then integrate PR #3 into main after review. This corrects the requested merged-status wording to match observed state.
- Verification: Python 3.13 `python -m pytest -q` → **114 passed in 13.86s**; focused chat-format/evaluation/chat-training tests → **64 passed in 7.00s**. Exact **180,925,056** model-size gate passes. New regressions cover literal tags/escaped strings, APIGen source-list conversion, nested nonfinite values, deep nesting recovery, missing closers and strict scorer text handling. The first nesting fixture did not trigger Python 3.13's C decoder guard because it accepts nesting beyond the Python recursion limit; the corrected fixture uses 100,000 levels and passes. Grep finds no remaining uppercase PROPOSED entries; historical proposal wording is retained only as history.
- Paid resources: none started; inherited Jarvis status above remains unverified. No GPU, upload or pause calls needed for this patch.

### 2026-11-19 · Adi · One-command chain, step 4
- Did: `run_all.sh` preserves the template torch build using a pip constraint, installs requirements/Jarvis SDK and transfers shutdown ownership to readable `run_chain.py`. Stages: preflight, verified resumable shards, chat prep, speed, frozen LR trial, pretrain, base evals/BPB, chat, final evals/tools/BPB, Q8 export, private upload and final report. Atomic stage markers skip done work; code/settings signatures and output checks guard resume. Training exit 1/SIGKILL retries up to two times; exits 20–23 do not retry. Every shutdown-capable child gets `--no-auto-stop`; the chain owns pause in `finally` with SIGINT/SIGTERM handling and a local `--no-stop` escape. Shutdown still attempts the API if log storage fails. Rehearsal W&B uses a separate project. Added CPU/local preflight options to `check_setup.py`, a fresh-instance RUNBOOK and links.
- Checks: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python -m pytest -q` → **105 passed in 13.71s**; exact **180,925,056** size gate passes. Orchestration tests cover order/skip, manual controls/config guards, retry/no-retry, mocked stop on success/failure/exception/signal, pause failure/full-log-volume fallback, dry-run estimates, shard integrity, LR settings/choice, separate rehearsal upload/project and child shutdown ownership. `bash -n scripts/run_all.sh` and staged whitespace checks passed.
- Final-code CPU rehearsal: fresh `/home/ubuntu/chotu-chain-final/rehearsal`, private train_013 + all 14 val shards; SHA/size/EOT/document counts checked against revision **b7575cfca0033585475fff88dcecab40d994b5ff** and `.done`. **190,573,056 train / 50,147,762 val tokens**, **181,219 / 48,403 documents**. Shared HF/llama build caches reused; all stage outputs generated afresh. Command: `python scripts/run_chain.py --storage /home/ubuntu/chotu-chain-final --cache-dir /home/ubuntu/chotu-smoke --rehearsal --rehearsal-tokens 262144 --no-stop --skip-upload --device cpu --shards-subset --retries 0`.
- Resume proof: SIGKILLed pretrain child at update 12 with retries explicitly off; chain exited 1 without writing that stage marker. Same command skipped the five completed stages, dispatched `RESUME step=10 stage=short`; replay losses 11/12 identical (**8.140087127685547 / 8.01860523223877**). `SWITCH step=24 seq_len=8192 theta=500000.0`; **31 unique updates**, loss **10.836890 → 7.554592**, best BPB **2.43219204**. Document-aligned packing left 8,192 tokens unused (31/32 planned updates), as already documented for pretraining.
- Pipeline results: tiny speed **1,573 tok/s**, H100-equivalent MFU **0.00006756**; toy LR trials chose **0.003** (BPB **2.788737** vs **3.032097**). Eight chat updates: loss **8.322084 → 7.797956**, best val loss **7.797294**. Base/final BPB **2.432192 / 2.437280**. HellaSwag/ARC-Easy limit 2: base and final acc/acc_norm **0/1.0**, **0.5/0.5**; GPT-2 and SmolLM2 **0/0.5**, **0/0.5**; strict GPT-2 gate not met, smoke-only. APIGen limit 2 exact/name **50%** (one gold no-call), JSON **0%**; BFCL simple/multiple/parallel limit 2 accuracy/JSON **0%**; proposed tool gate failed nonfatally. Q8_0 checks context **8192**, vocabulary **49152**, theta **500000**, ChatML metadata; llama.cpp decoded **8** tokens, exit **0**. All 12 stage markers exist; upload is explicitly skipped and no HF repo was created/uploaded.
- Outputs: `reports/final_report.md`, per-stage `logs/`, `runs/` and `export/` under the fresh rehearsal directory above. Launcher evidence: `/home/ubuntu/chotu-smoke/chain-final-first.log`, `chain-final-resume.log`, `chain-dry-run.txt`, `step4-pytest.log`. Earlier development rehearsal also exercised actual SIGTERM handling (exit 143); final-code signal/pause paths are mocked in tests.
- Full H100 dry plan: speed 26,214,400 + LR 2×500M + main ~10B tokens; at 74k–150k tok/s **20.42–41.39** short-window compute hours, conservative planning **22.42–66.08 hours / ₹7,398–₹21,808** at ₹330/h, excluding storage/retries; not a spending guarantee. Preflight computes disk from shard metadata, five runs' checkpoints/exports, scratch/data/build/cache and 20% margin.
- Unverified / next: no GPU, full-data/full-size run, live W&B/Jarvis pause, actual private upload or Ollama runtime; installation wrapper syntax/dry-run verified, real CUDA-template installation not executed. Rehearsal scores are not quality results. No paid resources started; inherited Jarvis status above remains unverified. Use RUNBOOK on the cheap GPU first and confirm the machine really pauses.

### 2026-11-19 · Adi · Evals, export and upload, chain step 3
- Did: `eval_lm.py` runs the five frozen harness tasks and cached GPT-2 / SmolLM2 baselines under identical zero-shot settings, comparison/gate table and optional trainer BPB. `eval_tools.py` runs greedy ChatML calls on held-out APIGen and pinned official BFCL Python simple/multiple/parallel, reporting JSON validity, exact/allowed-value matching, failure examples and nonfatal proposed gates. `export_gguf.py` converts Q8_0, writes an explicit Ollama ChatML/tools Modelfile, checks GGUF metadata and runs real llama.cpp CPU generation. `upload.py` validates local artifacts, guards private visibility (including recheck after creation), and submits a model/card/reports commit only on explicit invocation. Usage/details: `EVALUATION_EXPORT.md`.
- Pins/source: `lm_eval[hf]==0.4.13`, `sentencepiece==0.2.3`, `cmake==4.4.5`; llama.cpp **`9a080f44b503c64f66c84a6274b9d9ee5d5b09d5`**, bundled `gguf-py` 0.19.0. BFCL official `ShishirPatil/gorilla` **`6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`**, `bfcl_eval/data/BFCL_v4_{simple_python,multiple,parallel}.json` + matching `possible_answer/` (400/200/200 examples). All 800 function-doc rows convert to JSON schemas. This is a JSON-format re-implementation of the relevant AST rules, not the official BFCL harness or a claim of full leaderboard comparability.
- LM CPU smoke: step-2 tiny `best/`, HellaSwag and ARC-Easy, limit 2/task; acc/acc_norm: tiny **0/1.0**, **0.5/0.5**; GPT-2 **0/0.5**, **0/0.5**; SmolLM2-135M **0/0.5**, **0/0.5**. Strict GPT-2 acc_norm gate not met (ARC tie); explicitly smoke-only. Three model-specific cache files written. Tiny fixed-set validation BPB **2.35225417** on 2,048 target tokens. These minuscule samples have no quality significance. Settings: raw prompts, no chat template, fp32, max context 1,024 for every model, seed 1234.
- Tool CPU smoke: 10 held-out APIGen + 10 official BFCL simple, greedy max 64 new tokens. APIGen exact-call/name accuracy and JSON validity **0%**; BFCL simple accuracy/JSON validity **0%**. Proposed simple >=50% / JSON >=95% gate **failed**, nonfatal as intended. Generated outputs/failures stored with reports; no calls executed. Empty/plain text cannot count as valid JSON; gold no-call refusals are excluded from the JSON denominator and still scored for correct no-call prediction.
- Export CPU smoke: actual tiny Q8_0 file (~8.9 MiB), qwen3, context **8,192**, vocab **49,152**, tokenizer BPE model `gpt2`, EOS 0, unchanged ChatML IDs, theta **500,000**, file type 7/Q8_0. `llama-simple` decoded **8 tokens**, exit **0** (newlines from this tiny model, not useful chat). At this pin `llama-cli` needs server enabled, so built the allowed `llama-simple` equivalent. Corrected its positional-prompt invocation and verified decoded-token count rather than trusting echoed prompt text.
- Checks: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python -m pytest -q` → **78 passed in 15.46s**, including allowed/optional/wrong-type/parallel BFCL matching (nested wrong-type values return false, not a crash), APIGen scoring, LM cache/settings/verdict, Modelfile content and fully mocked upload privacy/create/recheck guards. Existing exact parameter-size gate passes. A mock exception fixture initially needed the installed HF API's required response argument; fixed it without network calls.
- Artifacts: `/home/ubuntu/chotu-smoke/{lm-eval.json,lm-eval.md,lm-eval.log,tool-eval.json,tool-eval.samples.json,tool-eval.log,export.log}` and `export/{chotu-q8_0.gguf,Modelfile,export-report.json,llama-generation.log}`. All datasets/models/builds/cache remain outside git on persistent storage.
- Unverified / next: full five-task runs, full BFCL scores, 181M export/parity/quality, Ollama runtime, CUDA/W&B/Jarvis, real upload permissions and visibility race behavior. No HF repos created and nothing uploaded (tests use mocked HfApi); no paid resources started, inherited paid-resource status not checked. `git pull --rebase` could not run because this local branch has no upstream; tracking unchanged. Next: step-4 orchestration and independent shutdown ownership. No push requested/performed.

### 2026-11-19 · Adi · Chat preparation and tuning, chain step 2
- Did: `prepare_chat.py` streams revision-pinned train sources into uint16 IDs / uint8 assistant masks / int64 offsets; SHA-256 ~1% holdouts, counted conversion drops, raw APIGen eval JSONL and marked-token report. Shared `train.py --stage chat` adds padded length buckets, token-weighted assistant loss, two-epoch SFT, held-out selection, atomic HF `best/`, resumable checkpoints and done marker. Pretraining now exports HF `final/`; validation defaults to 1,048,576 fixed tokens evaluated within the microbatch budget. `--no-auto-stop` explicitly transfers shutdown ownership. Usage: `CHAT_TUNING.md` / `PRETRAINING.md`.
- Schema: inspected the real 83,144-row APIGen train parquet. System text contains `<tools>[{"type":"function","function":{...}}]</tools>`; assistant emits one `<tool_call>[{"name":...,"arguments":{...}}, ...]</tool_call>`. Only system/user/assistant roles, no tool results. Preserve refusals; replace incompatible source formatting instruction and render one call per tag. A raw positive-call example and real smoltalk example are captured in `tests/chat_fixtures.json`; positive fixture matches the actual parquet row exactly.
- Preparation CPU smoke: 2,000 rows/source; smol 2,000 converted, 1,984 kept (16 over 8k), 1,963 train / 21 val; APIGen 2,000 converted/kept, 1,981 train / 19 val. No other drops in this limited sample. Conversation shares 49.80% / 50.20%; assistant-token shares 89.97% / 10.03% (1,303,396 / 145,254 assistant tokens). Length p50/p90/p99/max: smol 909.5/1,360/1,773.58/8,018; APIGen 452/799.5/1,141.05/1,834. Gold JSON roundtrip **3,156/3,156 = 100%**. Report has five marked-loss samples per source, and held-out raw JSONL has 19 rows. Arrays occupy 7,942,408 bytes.
- Full source metadata: smol train **460,341 rows / 922,475,727 parquet bytes**, revision `f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc`; APIGen train **83,144 rows / 49,798,856 bytes**, revision `5feaf2fd3ffca7c237fc38d1861bc30365d48ffa`. Limited processing times 4.49s + 2.96s project to **17.2 + 2.0 ≈ 19.3 minutes** for full preparation, excluding setup/cold-download overhead. First-2k composition and network variability make this approximate; full preparation was not run. Natural full-source proportions differ from this equal-count smoke.
- Tests: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python -m pytest -q` → **43 passed in 12.08s**, including real fixture conversion, stored masks, padding/buckets, exact chat crash/resume weights/losses, best selection through a validation regression, epoch-end evaluation and no-auto-stop. Existing size gate remains 180,925,056. An additional one-update real-shard tiny run published `final/`; `AutoModelForCausalLM` and tokenizer loaded with vocabulary 49,152.
- Chat CPU smoke: initialized tiny from step-1 checkpoint 58, SIGKILL after update 22, resumed checkpoint 20; replay losses 21–22 identical. Completed 40 unique updates, loss **8.2334 → 7.2814**; held-out loss at updates 10/20/30/40 **7.6260 / 7.5756 / 7.5532 / 7.5383**. Last checkpoints 35 and 40, done marker present. `AutoModelForCausalLM.from_pretrained(best)` and tokenizer load: context 8,192 / theta 500,000 / vocab 49,152. Logs: `chat-before-kill.log`, `chat-resume.log`. The chat done-metric key was corrected after the smoke process started; tests cover it and checkpoint-40 finalization is rechecked separately without extra training updates.
- Choices: proposed SFT peak LR 3e-4, 20-update warmup then linear decay, at most two epochs, 32,768 padded-token updates / 8,192-token microbatches; no source resampling. Best uses token-weighted held-out assistant CE. Pretraining quality/throughput/spike thresholds do not apply to SFT; nonfinite loss/gradient stops do. HF `best/` and `final/` are atomic relative symlinks under the run's `hf/`; retain targets or copy dereferencing links.
- Notes for the other person: preparation report at `/home/ubuntu/chotu-chat-smoke/reports/chat_report.md`, raw heldout at `chat/apigen-heldout.jsonl`; CPU logs under `/home/ubuntu/chotu-smoke/`. No paid resources started. Full-data SFT, CUDA/compile/Liger, live W&B/Jarvis and tool/chat quality remain unverified; proposals still need agreement. Next: step 3 evaluations, then export/orchestration. Do not push this branch yet.

### 2026-11-19 · Adi · Pretraining chain, step 1
- Did: memmapped deterministic single-pass batches, long-document tail indexing, a readable pretraining loop, WSD, exact decoded-target UTF-8 BPB, atomic/resumable checkpoints, optional W&B, kill-rule exit codes and standalone Jarvis shutdown. Usage and choices: `PRETRAINING.md`. No chat/eval/export/orchestrator work yet.
- Tests: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q` → **32 passed in 8.91s**, including exact synthetic CPU weights/loss after resume before and after the rotary/8k switch. The 180,925,056 size gate passes unchanged.
- Real data: ran public `prepare_data.py --max-docs 2000 --max-files 2` (existing first-row-group mode returned 1,000 docs/file). Then downloaded only private `train_013.bin` (381,146,112 bytes) and all 14 val shards to `/home/ubuntu/chotu-smoke`; no large train shards downloaded and no credentials saved in git.
- Final smoke (private shards): 60 planned / **58 actual** updates, batch=micro=8,192, LR .003, warmup 5, long fraction .15, decay .2. SIGKILL after update 27; automatic resume from 25 replayed updates 26/27 with identical losses. Switch after update 51: 2,048/theta 10,000 → 8,192/theta 500,000. Loss 10.83689 → 7.40003; final/best validation BPB 2.355529. Exit 0, done marker and exactly the last two checkpoints (55,58), 58 unique metric rows. Logs: `/home/ubuntu/chotu-smoke/private-before-kill.log`, `private-resume.log`; run: `runs/private-resume-60` under the same storage.
- Full train_013 tail stats (seed 42, batch 524,288, long fraction .08): 190,573,056 train tokens; short prefix 175,112,192; tail 15,460,863 tokens / 14,640 complete docs. ≥2,048: 1,390 docs / 6,161,799 tokens. ≥8,192: 138 docs / 1,949,912 tokens. Counts include EOT. Doc-start alignment/whole batches yield 357 of 363 planned updates, 3,402,239 unused tokens, 241 preferred starts. JSON: `/home/ubuntu/chotu-smoke/train-013-tail-stats.json`.
- Choices / caveats: every long window starts at a document boundary; prefer ≥4,096-token docs within a 4,096-token lookahead. No repeated targets, but alignment scraps lower the realized long fraction/token count (reported, not hidden). Decay matrices except embeddings; no decay norms/vectors. Unrecovered 200-update spikes alert and stop (23). Standalone CUDA jobs pause Jarvis in `finally`; later chain driver must explicitly take over shutdown ownership. CUDA/compile/Liger, live W&B and real Jarvis pause are untested here. Synthetic tests mock the shutdown call. No claim of trained 8k quality.
- Next: review, then step 2 chat tuning. Use the existing Python 3.13 `~/chotu-venv`. Commit locally only; no push requested. Frozen 8k/tool decisions still need partner agreement.

### 2026-11-19 · Adi · Proposal: 8k context + tool calling
- Did: proposed both frozen-decision changes; added staged context config, plain-text ChatML tool formatting/parsing, assistant-only masks, and tests. No training scripts or paid runs.
- Result / numbers: main baseline: 7 passed in 9.94s. Proposal: 18 passed in 4.71s (`PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 pytest -q --durations=3`); CPU 8k tiny forward 0.62s. Both stage configs: exactly 180,925,056 parameters.
- Environment: default Python 3.10 could not install pinned NumPy; used an isolated Python 3.13 environment with unchanged requirements via uv. New test collection needs repo root on `PYTHONPATH` (or `python -m pytest`). Transformers 5.20.2 uses `rope_parameters`; config sets that and exposes the requested theta alias.
- Next: partner review, then rehearse long-context stage and tool data/evals in Sessions 3–4. Session 2 sample-reading gate still applies.
- Notes for the other person: proposals are not approvals. Work committed locally only, no push access. Paid-resource status above is inherited and was not checked in this session.

### 2026-10-31 · Adi · Learning: lesson 4 (batch size lab)
- Did: lesson 4. `learning/batch_size/compass.py` measures how much gradient directions from 1–256 windows agree (at the random start and after 256 strides); race of 4 batch sizes on the same 2,048 windows. Page "Ask the Crowd" built by `learning/batch_size/build.py`; logs in `learning/batch_size/runs/`.
- Results: miss angle falls from ~75° (1 window) to ~15° (256); small crowds get noisier after training; race winner 8/stride (6.56), 128/stride lost with only 16 strides (7.52).
- Code: `learning/nudge_size/experiment.py` gained `--micro` (gradient accumulation; the 128-window run ran out of memory without it), `--eval-every-windows` and `--save`. This is the same accumulation the H100 run needs (32 × 8).
- Next: lesson 5 (train vs validation, bits-per-byte); Session 2 gate; choose where Session 3 runs.

### 2026-10-30 · Adi · Learning: lesson 3 (learning rate lab)
- Did: lesson 3 of the pretraining course. Wrote `learning/nudge_size/experiment.py` (tiny-twin CPU training at a chosen learning rate, logs loss, gradient size, update size, exam every 25 steps) and ran 8 runs (~1 h on 2 CPU cores). Logs in `learning/nudge_size/runs/`, page built by `build.py`.
- Results: best exam 3e-3 (6.56); U-shape on both sides; too-big strides show up as gradient clipping and wobble long before NaN. The experiment script is a first draft of the Session 3 training loop (AdamW 0.9/0.95, wd 0.1, clip 1.0, warm-up/hold/slow-down).
- Next: answer the lesson 3 questions in `docs/LEARNING.md`; lesson 4 (batch); Session 2 gate; choose where Session 3 runs.

### 2026-10-28 · Adi · Learning: pretraining (no training run)
- Did: started a "pretraining flight school" (8 lessons, Socratic) to prepare for watching the real run; lessons 1–2 done (loss = average surprise; three phases of a healthy loss curve and the sick shapes). Built two learning pages and `learning/guessing_game/` (scripts that rebuild the Guessing Game from our real val shards).
- Results: on 16,384 held-out tokens, untrained Chotu 10.91, common-words-only 7.53, SmolLM2-135M 2.77. So the "below ~6 by step 300" kill rule means Chotu must already use context, not just word frequency.
- Next: answer the open questions in `docs/LEARNING.md`; lessons 3–8; Session 2 gate (read the 10 samples); choose where Session 3 runs (Jarvis L4 or Colab).
- Notes for Pranay: ask Adi to share the "Guessing Game" page with you, or rebuild it with the commands in `learning/guessing_game/build.py`.

### 2026-10-24 · Adi · EDA notebook
- Did: `notebooks/eda_data.ipynb`, an end-to-end EDA on live data (our HF shards + 42k sampled source documents), with explainers and questions in 7 parts: totals and split, document quality/sources/years/length, text→tokens and the 2,048 window, vocabulary, junk check, train vs val, training implications.
- Results (ran end to end, 0 errors): 4.54 bytes/token (needed for bits-per-byte); median doc 630 tokens; **9.4% of docs exceed 2,048 tokens but hold 41.5% of tokens**; 474 vocab ids unseen in 300M tokens; chat markers absent (good); exact duplicates 0.03%; boilerplate lines exist (e.g. "1 Answer | Add Yours") but are rare; val matches train (median 633 vs 630 tokens); 19,181 steps for one pass; 56 tokens/param.
- Next: both read the notebook and answer the questions in `docs/LEARNING.md`; Session 2 gate (read the 10 samples), then Session 3.

### 2026-10-24 · pranay · Session 2 data done on a rented CPU VM
- Did: ran `scripts/prepare_data.py` on a rented 8 vCPU / 32 GB CPU VM (₹17/hr, no GPU) in tmux, without an HF token. Live W&B dashboard (`scripts/watch_data.py`, PR #1) plus Adi's Jarvis notebook in Jupyter, both reading the same run.
- Result: 14/14 files, 9,672,101 docs, **10,056,669,371 train tokens**, 50,147,762 val tokens (0.50%), 20.21 GB of shards, all tokenizer checks OK. Took 50.6 min (~3.3M tok/s, much faster than the ~0.1M tok/s per core estimate).
- Backup: uploaded to the **private** HF dataset `magnateadi/chotu-fineweb-edu-10bt-tokens` and checked (14 train + 14 val shards, 20.21 GB, matches local). Later machines download from there.
- Next: both read the 10 samples in `reports/data_report.md` (the gate); delete the VM; Session 3.
- Notes for Adi: your Mac run for Session 2 isn't needed any more, so you can stop it. Provider and H100 choice are still open (see thread notes: H100 ₹330/hr recommended, A100-80GB as fallback, L4 for rehearsals). The W&B key used on the VM was shared in chat, so please rotate it.

### 2026-10-24 · Adi · Live notebook for Jarvis
- Did: `notebooks/session2_jarvis_live.ipynb`: setup (keys typed in hidden fields into .env), data run in the background (won't start twice), live monitor (files, tokens, speed, ETA, CPU, disk, chart), learning cells on the newest finished shard, gate, push, pause.
- Tested: monitor and learning cells against test shards; all cells parse.

### 2026-10-24 · Adi · Jarvis Labs
- Did: `docs/JARVIS.md` (prices, pause rules, first-time setup, Session 2 on Jarvis), `scripts/stop_machine.py` (pauses the instance via the Jarvis SDK; `--dry-run`, `--list`), `.env.example` gains JL_API_KEY / JL_MACHINE_ID.
- Note: the Mac data run is still going (download ~6 MB/s). Running Session 2 on Jarvis instead puts the shards next to the GPU and avoids a 20 GB upload later.

### 2026-10-24 · Adi · X-ray 01 (learning visuals)
- Did: `chotu/xray.py` (tokenizer lens, shard microscope, token frequency, parameter map, forward-pass X-ray: attention per head, logit lens, per-layer signal) + `notebooks/xray_01_data_and_model.ipynb` with think-about-it questions. Reads real tokenizer/shards/model, never changes them; reusable on checkpoints after Session 3.
- Result: runs end to end (0 errors). Untrained model's top next-token guess ≈0.014% (chance is 0.002%); top 10 tokens cover ~24% of real text; params: MLP 60.9%, attention 21.7%, embeddings 17.4%.
- Also: Session 2 full run started natively on the Mac (12 cores, ~2 h estimate, data in `~/chotu-data`). The earlier sandbox run had died before writing data.
- Next: run Session 2 cell 3 (quick test), open X-ray 01, then cell 4 (full run). Answers to the questions → `docs/LEARNING.md`.

### 2026-10-24 · Adi · Session 2 started on Mac (Claude's sandbox)
- Did: cloned repo to `~/apps/Chotu`, Python 3.12 env in the Claude app's Linux sandbox (4 cores, 3 GB RAM, no torch needed), test mode passed (7/7 tokenizer checks OK), launched full run in background → `~/apps/chotu-data` (log: `~/apps/chotu-data/run.log`).
- Status: Mac disconnected right after launch; unknown whether the run is still going. Sandbox speed ~0.1–0.3M tok/s, so 10–25 h there; running natively on the Mac (`notebooks/session2_data_local.ipynb`) is several times faster. Resumable either way.

### 2026-10-24 · Adi · Mac option for Session 2
- Did: `scripts/setup_mac.sh` (venv, packages, Jupyter kernel, tests) and `notebooks/session2_data_local.ipynb` (shards to `~/chotu-data`, `caffeinate` keeps the Mac awake, resumable).
- Why: Colab gave only 2 CPU cores (~14 h); the Mac has more.
- Note: shards on the Mac must be uploaded to a private HF dataset before Session 5.

### 2026-10-24 · Adi · Fix Colab notebooks
- Problem: `can't open file '/content/scripts/prepare_data.py'`. Installing pinned numpy/pyarrow made Colab restart the session, which reset the folder to /content and cleared the settings.
- Fix: notebooks keep Colab's own torch/numpy/pyarrow, and every cell uses full paths (`cd /content/Chotu`, `--storage /content/drive/MyDrive/chotu`). After any restart, just rerun cell 1.

### 2026-10-23 · Adi · Session 2 code
- Did: `scripts/prepare_data.py` (tokenizer checks, uint16 shards with end-of-text per doc, deterministic 0.5% val split by doc id, one train+val shard per source file, resumable via .done markers, Drive space check, report with 10 samples), `tests/test_data.py`, `notebooks/session2_data.ipynb`.
- Result: test mode (2 files × 1,000 docs) passed: all tokenizer checks OK, 2.18M tokens, samples clean. 4/4 tests pass. Speed ~0.1M tok/s per CPU core, so the full run takes a few hours depending on Colab's cores.
- Next: run the notebook on Colab; gate = ~10B train tokens + samples read clean.
- Notes for the other person: two new proposals in DECISIONS.md (Colab for data, H100 provider postponed); please agree or object.

### 2026-10-23 · Adi · Colab setup
- Did: added `notebooks/colab_setup.ipynb` (GPU/bf16 check, keys from Colab Secrets, Drive storage, pulls latest code, runs setup check, pushes notes) and `docs/COLAB.md` (incl. optional Colab MCP for Claude on your Mac).
- Next: each of us runs the notebook once; partner reviews the Colab decision.

### 2026-10-23 · Adi · Session 1 (part)
- Did: model config (`chotu/config.py`), size test, pinned requirements, `scripts/check_setup.py`, draft prompts, `.env.example`.
- Result: 180,925,056 params (embeddings 31.46M shared, 32 layers × 4.67M); tiny rehearsal model 7.08M. HF user magnateadi (fine-grained token, read + write own repos); W&B entity adityaagrawal-student.
- Next: human steps under "Next up", then Session 2.
- Notes for the other person: keys live only in each person's local `.env`; copy `.env.example` and use your own keys. Use W&B entity adityaagrawal-student so runs land in one place (ask Adi to invite you).

### 2026-10-23 · Adi · Session 0
- Did: created repo, CLAUDE.md, shared-context docs and Claude Project setup.
- Next: Session 1.
