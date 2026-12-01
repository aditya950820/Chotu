# Phase 0 measurement: v1-dev

Split **dev**, model `magnateadi/chotu-v1`. Greedy, fp32, CPU. 197 prompts in 14.1 min.

| Family | n | Main metric | Value | ±95% | Other |
|---|---|---|---|---|---|
| parallel | 80 | accuracy | 0.338 | 0.104 | json_valid 0.94, right_count 0.74, calls_matched 0.50; shapes bad_format 5, correct 27, too_few 14, too_many 2, wrong_args 32 |
| simple | 30 | accuracy | 0.533 | 0.179 | json_valid 1.00 |
| counting | 60 | strict | 0.050 | 0.055 | lenient 0.12, ended 0.43 |
| arith | 12 | correct | 0.083 | 0.156 | no_runaway 1.00, ended 0.08 |
| chat | 15 | no_loop | 1.000 | 0.000 | ended 0.87 |

Validation bits-per-byte (first 65,536 tokens of `val_000.bin`): **1.1333**
