# Phase 0 measurement: v1-holdout

Split **holdout**, model `magnateadi/chotu-v1`. Greedy, fp32, CPU. 241 prompts in 19.3 min.

| Family | n | Main metric | Value | ±95% | Other |
|---|---|---|---|---|---|
| parallel | 120 | accuracy | 0.408 | 0.088 | json_valid 0.95, right_count 0.72, calls_matched 0.53; shapes bad_format 6, correct 49, too_few 23, too_many 5, wrong_args 37 |
| simple | 30 | accuracy | 0.700 | 0.164 | json_valid 1.00 |
| counting | 60 | strict | 0.033 | 0.045 | lenient 0.13, ended 0.48 |
| arith | 12 | correct | 0.167 | 0.211 | no_runaway 1.00, ended 0.33 |
| chat | 19 | no_loop | 0.842 | 0.164 | ended 0.74 |

Validation bits-per-byte (first 65,536 tokens of `val_000.bin`): **1.1333**
