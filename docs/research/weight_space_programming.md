# Weight-space programming on Chotu: research roadmap

**Status:** proposal, 2026-11-30. Not agreed yet: both of us agree before Phase 0 starts. It changes no frozen decision, and nothing starts until the H200 chain has finished and nothing is billing.

**The question:** can an LLM write chat tuning into base Chotu with no gradients, and how much of our real chat tuning (SFT) does it recover?

**Is it a breakthrough?** If it works, it would be new as far as the sources below show. So far the language-model wins either remove an obstacle (Qwen's thinking loops) or make narrow changes (word aliases, recoding). None of them writes a broad behaviour like chat into a base model. It will more likely fall short of SFT than match it, so the plan is built so that a partial or negative result is still worth publishing.

## 1. What weight-space programming is

On 2 Nov 2026, Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab (MIT CSAIL) published "Sparks of Weight-Space Programming" [1]. The idea: an LLM reads a network's weights to work out what it computes, then edits or writes them directly, instead of leaving every change to an optimiser. Their experiments forbid gradients, to show what reasoning alone can do. The editor was OpenAI's GPT-6 Astra (`gpt-6-astra`) [2].

| Experiment | Network | Result [1] |
|---|---|---|
| Name the game a policy was trained on | MLP, 17,253 weights | Right for all four games, no tools |
| Fix a failing car-on-ramp policy | MLP, 171,664 weights | 3.5% of weights edited in one try; 1,024/1,024 episodes succeed (was 0%) |
| Write game policies from all-zero weights | MinAtar MLPs | Beat PPO trained for 100M steps in all three games |
| Write a 9×9 Go network from zero | 1,480,274 weights | With 50 forward passes, beat an equal-size PPO net trained on 20M games |
| Find which Gemma 3 270M copy is sycophantic | Two fine-tunes | Failed from weights alone; worked with an attention-pattern tool |
| Improve Qwen3.5-0.8B at maths | 0.8B | 131,072 weights (0.016%) edited; MATH-500 7.9% → 48.1% |
| Improve Gemma 3 270M at maths (follow-up) | 270M | No real gain (best 6.8% → 7.7%) |

## 2. Where the field stands (30 Nov 2026)

The authors say they know of more than a hundred follow-up works [1]. The most relevant:

- **Writing from scratch works only when a known algorithm exists.** Networks written for unpublished games are sparse and program-like: 93% of parameters are zero, and 90% of the rest are small integers or powers of two. They're fragile: PPO fine-tuning removes most of their success, and no combination with PPO worked [3]. Language modelling has no such algorithm, so writing a language model from scratch without training is out of reach. That's why this plan edits a trained Chotu.
- **Reading is shallower than it looks.** In a test of Claude Opus 5.5 reading ~125k-parameter image classifiers, zero-shot reading was better described as local arithmetic plus dataset priors than as tracing the computation. The sessions read the first and last layers closely and only sampled the middle [4]. A laptop replication with a 27B open model named 3 of 4 games, one run each, 45–65 minutes per answer [5].
- **Editing language models is unreliable.**
  - WeightBench (42 tasks, networks from 2k parameters to 7B language models): frontier agents read small networks and write control policies, but cannot yet patch language models [6].
  - IWIBench (editors change Gemma 3 4B IT): alias acquisition and recoding were the most amenable; structured response resisted every attempt; answer-length control had one success; success on one task family predicted little about the others [7].
  - Hu et al. ran 16 editing trajectories on Qwen3.5-0.8B and 9B. Six kept the original weights because no candidate could be reliably validated [8].
- **Installing new skills works outside language models.** WeightCode (programs written by Claude Opus 5.5) installed new capabilities in vision networks, a SCAN transformer and a BabyAI policy. It modified no language model, and it lists building representations a network lacks as future work. Its key finding: re-running the *program* on five independently trained ViTs kept 83–110% of the gain on average, while copying the fixed weight edit gave −1.42 to +0.01 points [9].
- **Claude is a capable editor.** On WeightBench, Claude Opus 5.5 scores 0.535 across all 42 tasks, and 0.546 against GPT-6.1-sol's 0.568 on a 38-task subset [6].
- **Critics' main points** [10]:
  - the Qwen gain is a loop fix, and a commenter reports about 52% just by turning thinking off (not verified);
  - the edit is close to known direction removal, "abliteration" [11];
  - reading raw weights only worked on networks of 17k–172k weights;
  - in one replication, language-task edits drifted into fitting the evaluation data;
  - in a clinical-network audit, simple statistics and black-box tests found the flaws as well or faster, and only one of three hidden triggers was caught.

## 3. What the Qwen result actually was (from the released logs)

From `exp8_math/` in the logs repo [2]:

- **One run per budget.** Each budget was a single run, and each found a different edit, so "more passes help" rests on one run per budget.

  | Budget | Edit found | MATH-500 |
  |---|---|---|
  | 10 passes | Removed a "loop" direction from 30 output matrices in layers 8–22 | 12.3% |
  | 25 passes | Switched off attention head 7 in layer 15 | 14.1% |
  | 50 passes | Subtracted the loop direction from 64 MLP output columns in each of layers 15 and 19 | 48.1% |

- **A known recipe, applied hard.** The direction came from contrasting matched productive and repetitive contexts, the standard recipe for directional ablation [11]. The final edit is `W = W0 − 6·u(uᵀW0)` on the selected columns. A factor of 6 doesn't just remove the direction; it writes it in negative.
- **It's a loop fix.** On Astra's own 1,152 held-out practice problems (10.6% → 60.4%), 576 of the 579 rescued answers had originally been cut off at the 32,768-token limit. Accuracy on answers that had finished was unchanged.
- **Evaluation settings:** thinking on, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5. Critics note the model card recommends temperature 1.0 for thinking mode [10].
- **Good practice to copy:** a dev/holdout split fixed before editing, dose-response tests, single-layer isolation tests, and a norm-matched random control (which gained +1.56 points, SE 3.52).
- **Cost:** 74–158 turns and 8.5–20.3 hours per run (one run includes a 4.7-hour outage wait). The harness code (sandbox, forward-pass server) isn't released.

## 4. Six ways to improve the method

1. **The LLM chooses the structure; a search sets the numbers.** LLM-written weights are rounded and program-like [3][12], and reading is accurate on local arithmetic but weak on meaning [4]. So the LLM picks where to edit and what shape the edit takes (which layer, which neurons, which feature switches it on), and evolution strategies (ES) tune the few magnitudes using forward passes only. That stays gradient-free; ES now works for full-parameter fine-tuning at billion-parameter scale [13].
2. **Compare every edit with a gradient-fitted edit of the same shape.** Fit the same shape by gradient descent on the same dev data, as a measurement only. The gap shows whether the LLM is weak at choosing the place or at choosing the values. None of the sources above reports this.
3. **Programs, not patches.** The editor writes a script that computes the edit from any model's weights and examples, so it can be re-run on other models [9].
4. **Tools that read weights directly, especially in the middle layers.** For example: which tokens each MLP neuron writes (its output column through the unembedding), each attention head's read/write circuits, the SVD of each matrix, a breakdown of how the chat weights differ from base, and activation statistics on practice prompts. Two research lines to borrow from: parameter decomposition, which splits a network into components in weight space [14], and crosscoders, built to show what chat tuning changed [15]. Activations matter: the sycophancy task needed them [1].
5. **Rigour by default.** Several runs per condition, a holdout the editor never sees, and baselines with the same budget. The `wsr` toolkit already uses 5 base seeds and a Welch test at p < 0.01 [16].
6. **Test whether readable architectures help.** Weight-sparse transformers give circuits about 16 times smaller [17], and 17–35% of their nonzero weights are interpretable, against 5–9% in dense models [18]. Bilinear MLPs can be read straight from their weights [19]. A weight-sparse 7M twin next to the dense twin tests whether readability is the bottleneck. This would be a separate research model; Chotu's frozen architecture doesn't change.

## 5. The research question, and why Chotu

**Question:** can an LLM write chat tuning into base Chotu with no gradients, and how much of our real chat tuning (SFT) does it recover?

**Why it's plausible:**
- Alignment tuning mostly shifts stylistic tokens; base and aligned models decode almost identically at most positions [20].
- Steering vectors built from activation differences improve instruction following, and vectors from instruction-tuned models transfer to base models [21].
- Per-layer steering vectors (trained with gradients) made a frozen Qwen3-4B base model behave like an assistant, including ending its turns properly [22].
- Adding a "chat vector" (chat weights minus base weights) to a continually pretrained model gave it chat ability with no further training [23].

So chat behaviour probably lives in a small part of weight space. Whether an LLM can *write* it is open, and IWIBench's structured-response failures say it's hard [7].

**Why Chotu is a better test model than Qwen or Gemma:**
- **Answer key:** we ran the chat tuning ourselves, so we have the exact data, the exact recipe and the exact weight change it produced.
- **Cheap:** 181M parameters, so forward passes run on a laptop CPU.
- **Fast copy:** the 7M twin has the same layout.
- **Siblings:** models from the same start weights (the LR-test exports, if they kept their weights, plus base and chat) for testing whether a program transfers.
- **Small enough to read whole:** 32 layers × 1,792 MLP neurons = 57,344 neurons.

**Design constraints from our config:**
- **No biases:** a constant steering vector can't be written in directly. Edits must be rank-1 writes that fire on some feature, ideally "inside an assistant turn", which also keeps them quiet outside chat.
- **Tied embeddings:** the output head is the embedding matrix. Forbid editing it, as the post's harness did (it also refused edits to the final norm and edits that only scale a whole tensor).
- **Checkpoints:** `scripts/train.py` keeps only the last two checkpoints, so there's no fine-grained training history. Keep the checkpoints from any chat-tuning reruns done for baselines.

## 6. Roadmap

| Phase | Weeks | Question | Gate to continue |
|---|---|---|---|
| 0. Setup | 1 | Harness, frozen splits, baseline numbers | A 0-pass and a 10-pass session run end to end |
| 1. Replicate a repair | 2–3 | Can Claude fix a real Chotu failure (likely loops, or not ending turns) better than same-budget baselines? | Editing beats the best baseline on holdout, across 3 runs |
| 2. Chat tuning with no gradients (main bet) | 4–7 | How much of the SFT gap can a written edit close? | ≥30% of the gap closed; guard benchmarks within 1 point |
| 3. Transfer and hybrid | 8–9 | Does the program transfer to the siblings and the twin? Does the written edit speed up SFT? | Either positive result is publishable |
| 4. Stretch | Later | Find a planted mechanism by reading; sparse vs dense twin | Only if Phase 2 shows signal |

Weeks assume part-time work. The 30% bar is a proposal; agree it before Phase 2 starts.

### Phase 0: setup

- Confirm the H200 chain finished, nothing is billing, and base and chat Chotu exist as Hugging Face safetensors.
- Try `wsr` first [16]. It supports Claude and any decoder-only safetensors checkpoint, but it's early (9 commits). If it doesn't fit, build a thin harness modelled on the post's: a Python kernel over the weights, a forward-pass tool with a budget, and a `save_edit` that refuses the embedding/head, the final norm and whole-tensor scaling.
- Harness code lives in a new folder (for example `research/wsp/`), never in `scripts/` or `chotu/`.
- **The editor is a separate, sandboxed Claude session** with only the harness tools. It never sees holdout data or eval code, and it isn't the session that builds the harness.
- Freeze the dev and holdout splits before any edit: dev from the chat training split, holdout from the chat validation split. The validation split already picked SFT's best checkpoint, which slightly favours SFT, so the comparison stays conservative.
- Measure base and chat Chotu (section 7).

### Phase 1: replicate a repair

- Target: the clearest failure Phase 0 finds, likely repetition loops or never ending a turn.
- Budgets of 0 and 25 forward passes, 3 runs each.
- Same-budget baselines: difference-of-means direction removal [11], repetition-neuron ablation [24], LASER rank reduction [25], a repetition penalty at decoding time, and a random edit of the same size.
- This mostly shakes out the harness. A multi-run replication with full baselines, on a model whose training data is fully known, is useful on its own.

### Phase 2: chat tuning with no gradients

- **Blind condition:** the editor gets base Chotu, the chat format and dev conversations, but not the chat model. The edit is capped at about 0.5% of weights (~0.9M).
- **Answer-key condition:** the editor may read how SFT changed the weights and must compress that change into a small, explained program. It has to beat a truncated SVD of the same change at the same size; otherwise understanding added nothing beyond linear algebra.
- Let the editor try several sites: where a behaviour shows up isn't necessarily the best place to edit it [26].

### Phase 3: transfer and hybrid

- Re-run the Phase 2 program (not its weights) on the sibling models and the twin, and measure how much of the gain it keeps [9].
- Start SFT from the written edit and count the steps it needs to reach the chat model's held-out loss. The post's authors name lower optimisation cost through one-shot initialisation as a future direction [1].
- The LLM picks the structure and ES tunes the magnitudes (section 4, idea 1).

### Phase 4: stretch

- Plant a known mechanism in the twin (a trigger phrase added by fine-tuning, or a module compiled with Tracr [27]) and test whether reading finds it.
- Train a weight-sparse 7M twin and compare editing success with the dense twin.

## 7. Metrics and baselines

Measured on base and chat Chotu in Phase 0, then on every edit:

- loop rate (greedy and sampled)
- share of turns that end with `<|im_end|>`
- share of replies that answer rather than continue the prompt [28]
- held-out loss on assistant tokens, with content tokens and chat-marker tokens scored separately (pretraining never saw the markers)
- guard benchmarks: HellaSwag, ARC-Easy, ARC-Challenge, validation bits-per-byte and BFCL JSON validity, using the existing `scripts/eval_lm.py` and `scripts/eval_tools.py`

**Phase 2 main metric**, on held-out assistant loss:

```
gap closed = (base loss − edited loss) ÷ (base loss − chat-model loss)
```

Also tracked: end-of-turn rate, answer rate, and win rate against the chat model on about 200 prompts.

**Phase 2 baselines, cheapest first:**

| Baseline | What it tells us |
|---|---|
| Prompt only (URIAL-style in-context examples) [20] | What base Chotu does with no weight change |
| Activation-difference steering direction written into the weights [21] | The simplest gradient-free edit |
| Gradient-fitted edit of the same shape as the LLM's | Whether the LLM's weakness is the place or the values |
| LoRA with the same parameter count | What gradients get with the same budget |
| Truncated SVD of the SFT change (answer-key condition only) | Whether understanding beats linear algebra |
| Full SFT (our chat model) | The ceiling |

## 8. Risks and stop rules

- **Most likely failure:** Phase 2 closes under 10% of the gap after 3 runs. Then stop writing edits, and write it up as a careful negative result with the baselines and the same-shape comparison.
- **Fitting the dev set:** a frozen holdout the editor never sees; report every run, including failures.
- **Speed of the field:** more than a hundred follow-ups within a month of the post. Keep the scope narrow and publish full logs, as the post did.
- **Cost:** compute is small (a laptop CPU, plus a cheap GPU for the LoRA and SFT baselines). The real cost is Claude time: the Qwen runs took 8–20 hours each. Budget for many long sessions before starting.
- **Timing:** nothing starts until the H200 chain has finished.

## 9. Proposed roles

- Pranay: baselines (LoRA, steering, direction removal, ES).
- Adi: gates, and reading the editor logs.
- Claude: builds the harness and runs the editor sessions, in a separate sandbox.

## 10. First steps

1. Confirm chat-tuned Chotu exists and nothing is billing.
2. Run base and chat Chotu on about 300 prompts and measure the section 7 numbers. That picks the Phase 1 target.
3. Spend a day trying `wsr` on Chotu.

## References

1. Takehi, Teoh, Zhang, Khattab (MIT CSAIL). *Sparks of Weight-Space Programming*. Blog post, 2 Nov 2026 (responses to comments added 12 Nov). https://rikiyat.github.io/blog/weight-space-programming/
2. Logs for [1]: prompts, replies, code, evaluations and edits. https://github.com/RikiyaT/lm_understand-logs (see `exp8_math/README.md`, `exp8_math/runs/p50c/work_notes/final_report.md` and `exp8_math/gemma_followup/README.md`)
3. Lehmann. *Compiling Known Rules into Compact Neural Agents: Weight-Space Programming on Unseen Games*. arXiv:2611.16981
4. Ahmed. *Can an LLM Actually Reason and Program about Neural Network's Weights or is it just memorization on steroids? Exploring "Weight-Space Programming"*. arXiv:2611.08070
5. Willison. Replication of experiment 1 with Qwen 3.8 27B on a laptop, 3 Nov 2026. https://simonwillison.net/2026/Nov/3/qwen-can-interpret-model-weights/
6. Marasini, Khadka et al. *WeightBench: Evaluating Language Models as Weight-Space Programmers*. arXiv:2611.18553
7. von Csefalvay et al. *IWIBench: Evaluating Gradient-Free Model Driven Intra-weight Injection*. arXiv:2611.08647
8. Hu et al. *Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations*. arXiv:2611.09382
9. Li et al. *WeightCode: Installing New Capabilities into Neural Networks via Weight-Space Programming*. arXiv:2611.25476
10. *A Skeptical Look at Weight-Space Programming*, 8 Nov 2026. https://brainwagon.org/blog/2026-11-08-a-skeptical-look-at-weight-space-programming.html
11. Arditi et al. *Refusal in Language Models Is Mediated by a Single Direction*. NeurIPS 2024. arXiv:2406.11717
12. *Weight-Space Programming for Medical Imaging: Do We Still Need Training Data?* arXiv:2611.12066
13. Qiu et al. *Evolution Strategies at Scale: LLM Fine-Tuning Beyond Reinforcement Learning*. ICML 2026. arXiv:2509.24372
14. Bushnaq, Braun, Sharkey. *Stochastic Parameter Decomposition*. arXiv:2506.20790
15. Minder, Dumas et al. *Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning*. NeurIPS 2025. arXiv:2504.02922
16. `wsr`: a toolkit for weight-space reading and programming. https://github.com/suayptalha/wsr
17. Gao et al. *Weight-sparse transformers have interpretable circuits*. ICML 2026. arXiv:2511.13653
18. *The parameters in weight-sparse transformers are interpretable*. ICML 2026. https://icml.cc/virtual/2026/79445
19. Pearce, Dooms et al. *Bilinear MLPs enable weight-based mechanistic interpretability*. ICLR 2025. arXiv:2410.08417
20. Lin et al. *The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning* (URIAL). ICLR 2024. arXiv:2312.01552
21. Stolfo et al. *Improving Instruction-Following in Language Models through Activation Steering*. ICLR 2025. arXiv:2410.12877
22. *Post-training is not necessary for consistent assistant behavior from base models*. LessWrong. https://www.lesswrong.com/posts/kyWCXaw4tPtcZkrSK/instruct-vectors-base-models-can-be-instruct-with-activation
23. Huang et al. *Chat Vector: A Simple Approach to Equip LLMs with Instruction Following and Model Alignment in New Languages*. ACL 2024. arXiv:2310.04799
24. Hiraoka, Inui. *Repetition Neurons: How Do Language Models Produce Repetitions?* NAACL 2025. arXiv:2410.13497
25. Sharma, Ash, Misra. *The Truth is in There: Improving Reasoning in Language Models with Layer-Selective Rank Reduction* (LASER). ICLR 2024. arXiv:2312.13558
26. Hase et al. *Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models*. NeurIPS 2023. arXiv:2301.04213
27. Lindner et al. *Tracr: Compiled Transformers as a Laboratory for Interpretability*. NeurIPS 2023. arXiv:2301.05062
28. *Becoming self-instruct: introducing early stopping criteria for minimal instruct tuning* (Instruction Following Score). arXiv:2307.03692
