# Shorter Lean 4 proof repairs with Inkling-2-Mini

Team lead: @ethduke

White Circle Halo Competition, track `ft-inkling`, model `thinkingmachines/Inkling-2-Mini`.

## Summary

- **Task.** The model gets a broken Lean 4 proof and Lean's error. It must return a proof that Lean accepts. If the answer fails, the model gets the new error and tries again, up to three rounds.
- **Result.** A LoRA adapter trained with Halo's DPO trainer repairs 129 of 192 item-runs within three rounds. The untuned model repairs 124. The difference is not significant (McNemar p = 0.51). The adapter generates 25.6% fewer tokens (4,244.7 against 5,705.8 per item).
- **Held out.** On 64 real breaks from a Lean version port, in 4 repositories the adapter never saw, it repairs 51 against 52 with 31% fewer tokens (3,052 against 4,416 per item).
- **Limit.** The adapter does not make the model more accurate. After one round alone, it is behind: 70 against 82.
- **Also here.** Twenty scored training runs. Most of them failed. For each one, we give the reason as far as we could measure it.

## What this is good for

Use the adapter as a cheaper first pass inside a loop that checks each answer with Lean for up to three rounds. In that loop it repairs as many proofs as untuned Mini, with fewer tokens. It is not more accurate, and with one attempt only it is weaker than the untuned model. On 64 real breaks from a Lean version port, in repositories it never saw, it repaired as many proofs as the untuned model (51 against 52) with 31% fewer tokens.

## Why this task

Mini reasons before it answers. At `reasoning_effort` low and a limit of 4,096 new tokens, the limit cuts 50 of its 192 first answers before any proof appears. A cut answer costs the full limit and repairs nothing. The feedback rounds are worse: the limit cuts 46 of 110 second answers and 41 of 83 third answers.

### Why 4,096 tokens

We keep the limit at 4,096 new tokens because of cost, training memory and use:

- **Cost.** Generation time sets the price of a repair, and a cut answer costs the full limit. At 4,096, one seed of three rounds takes about two hours on one H200.
- **Training memory.** On one H200, DPO training fits a prompt and an answer of 7,168 tokens together, with a peak of 141.9 of 143.8 GiB. Halo does not split Inkling-2-Mini across GPUs for a longer context. Thus we could not train on answers near 16,000 tokens.
- **Use.** A repair step in CI has a fixed token budget for each attempt. The eval asks how many proofs the model repairs inside that budget.

The limit is not a ceiling on the model. For the training data, we sampled Mini at a limit of 16,384 tokens, and its answers longer than 4,096 tokens became the rejected side of the pairs. We did not score either model at a higher limit.

## Method

1. **Sample.** Mini answered about 2,000 training prompts eight times each. Inkling-2-Small answered the same prompts once.
2. **Check.** Every answer went through a strict check on Lean 4.33.1 with Mathlib `0df444a`. The answer must compile, use no `sorry`, use no axiom other than `propext`, `Classical.choice` and `Quot.sound`, and keep the statement.
3. **Pair.** For each prompt, the chosen answer is a passing answer of at most 3,000 tokens: Mini's shortest pass (389 pairs), or Small's pass where Mini has none (204 pairs). The rejected answer is Mini's own answer to the same prompt that was longer than 4,096 tokens. This gives 593 pairs.
4. **Train.** Halo's DPO trainer, sigmoid loss, beta 0.1, learning rate 5e-5 with cosine decay, one pass of 75 steps of 8 pairs, LoRA of rank 16 on the attention projections. Training took 3,677.9 seconds on one H200. Recipe: `scripts/training/lean_repair/dpo_mixed_short_long.yaml`.

In 301 of the 593 pairs, the rejected answer also passes Lean. Thus the pairs teach length, not correctness. The result agrees with this.

## Results

64 fresh items, seeds 1 to 3 (192 item-runs), `reasoning_effort` low, temperature 0.6, top_p 0.95, at most 4,096 new tokens per answer, one H200.

| | Untuned Mini | With the adapter |
|---|---|---|
| Repaired within 1 round | 82 | 70 |
| Repaired within 2 rounds | 109 | 113 |
| Repaired within 3 rounds | 124 | 129 |
| Per seed, within 3 rounds (of 64) | 40, 40, 44 | 40, 45, 44 |
| Mean generated tokens per item, all rounds | 5,705.8 | 4,244.7 |
| Round-1 answers cut at the limit | 50 of 192 | 24 of 192 |
| Round-2 answers cut at the limit | 46 of 110 | 20 of 122 |
| Round-3 answers cut at the limit | 41 of 83 | 15 of 79 |

- Within three rounds, 21 item-runs pass only with the adapter and 16 pass only without it (McNemar p = 0.51).
- Within one round, 16 pass only with the adapter and 28 only without it (p = 0.096).
- On APRIL-194 (194 APRIL test items, Lean 4.22.0-rc4, one seed), the adapter repairs 78 / 105 / 118 within 1 / 2 / 3 rounds, against 75 / 99 / 110 (p = 0.215 within 3 rounds). We selected the checkpoint on 64 of these items.
- A GSM8K check of 100 items found no regression: 100 for the untuned model and 100 for the adapter.

How the failures change (192 item-runs, sums over the three seeds' score files):

| Failure | Untuned Mini | With the adapter |
|---|---|---|
| Round 1: no proof in the answer | 50 | 24 |
| Round 1: proof given, does not compile | 60 | 98 |
| After 3 rounds: no proof in the last answer | 41 | 16 |
| After 3 rounds: proof given, does not compile | 27 | 47 |
| Mean round-1 tokens per item | 2,556.5 | 1,857.1 |

In round 1, the answers with no proof are exactly the answers cut at the 4,096-token limit, for both models. With the adapter, fewer answers are cut, but more finished answers do not compile. This is the measured change behind the round-1 drop. We did not measure why the finished answers are wrong more often.

The numbers support a token saving at equal three-round accuracy. For a single round, use the untuned model.

### Held-out eval on real version breaks

On real breaks from a Lean version port, in 4 repositories the adapter never saw, the adapter repairs as many proofs as untuned Mini with 31% fewer tokens. Its answers seldom reach the length limit: 5 cut answers against 30. A cut answer uses the full 4,096 tokens and repairs nothing, so the adapter spends far fewer tokens on answers that give no result. It still repairs as many proofs, which suggests that most of the untuned model's extra length was not needed for the repair. We did not measure which parts of the reasoning are needed.

The items are proofs from 4 AxiomMath repositories (CycleCutoff, LogNarayana, PartitionZheng, RiemannJensen) that fail after a port from Lean 4.36 to 4.33.1. We wrote the sample rule before any result: 64 of the 80 items that pass every check, 22, 18, 14 and 10 per repository. We scored all 64 in two halves fixed in advance. Seed 1, three rounds, the same settings as above.

| | Untuned Mini | With the adapter |
|---|---|---|
| Repaired within 3 rounds (of 64) | 52 | 51 |
| Repaired within 2 rounds | 50 | 46 |
| Repaired within 1 round | 39 | 34 |
| Mean generated tokens per item, all rounds | 4,416 | 3,052 |
| Answers cut at 4,096 tokens, all rounds | 30 | 5 |

- Equal repair rate. 46 items are repaired by both models. Within three rounds, 5 pass only with the adapter and 6 only without it (McNemar p = 1.0). Within one round the split is 6 against 11 (p = 0.33), within two rounds 4 against 8 (p = 0.39).
- Fewer tokens. The mean paired saving is 1,364 tokens per item (95% interval 708 to 2,020). The adapter uses fewer tokens on 48 of 64 items.
- The saving holds in every repository. Tokens per item, untuned against adapter: CycleCutoff 3,859 against 2,458, LogNarayana 6,030 against 4,646, RiemannJensen 5,495 against 3,372, PartitionZheng 1,228 against 1,044.
- Repairs within three rounds per repository, untuned against adapter: CycleCutoff 20 against 18 (of 22), LogNarayana 13 against 14 (of 18), RiemannJensen 9 against 9 (of 14), PartitionZheng 10 against 10 (of 10).
- Both halves show the same result: 25 against 25 repairs in the first, 27 against 26 in the second, and a token saving in each.
- The cut answers hold more than the whole token gap. The answers that were not cut used 159,772 tokens for the untuned model and 174,867 for the adapter.
- The saving is shown at the 4,096-token limit only. The training pairs reject answers of 4,096 tokens or more, so this is also the adapter's training criterion. We did not run the untuned model at a higher limit.
- GPU time did not fall. With static batching, a batch runs until its longest answer stops. Generation took 7,809 s with the adapter and 7,699 s without it: $0.336 against $0.331 per repair at $6.48 per H200-hour. With continuous batching, the cost should follow the tokens, but we did not measure it.
- No eval item overlaps the training data: no exact match and no 5-gram containment of 0.8 or more in any of the training rows on our disk. The repository names, the file paths and the repository-specific declaration names appear in no training row.
- The scored adapter file has SHA-256 `a94b8c44580b08548883d7dff15a8aff7010ae7b63e3f75c9d239935264ff9a9`. The eval cost $45.46 on Brev (25,255 s in the run ledger, checks of the items included).

### An untested hybrid

The idea is to answer round 1 with the untuned model and rounds 2 and 3 with the adapter. We did not run it. The logs of the two runs above give this evidence:

- Both models failed round 1 on 94 item-runs. In rounds 2 and 3, the adapter repaired 37 of them and the untuned model 31 (16 against 10 item-runs that only one model repaired, McNemar p = 0.33).
- Part of the adapter's larger round-2 gain (43 against 27) comes from easier items. 28 of its round-1 failures were items that the untuned model repaired in round 1. The adapter repaired 22 of these 28 later.
- 43 of the untuned model's 110 round-1 failures are cut at the limit with no answer text. The next round receives only the answer text, so a hybrid would start these items again.

A hybrid is thus unlikely to beat either model on this eval. Our estimate, which we did not measure, is about 128 of 192 within three rounds (123 to 132). A three-seed run costs about 4.2 H200 hours (about $27) and would detect only a net gain of 12 or more over the untuned model. We also chose the idea after we saw these items.

## What we tried and what failed

All adapters are LoRA of rank 16 on attention. Scores are passes of 64 on a development set in one round, unless the row says otherwise. The untuned model scores 28 on that set.

| Run | Data | Result | Reading |
|---|---|---|---|
| SFT on known-correct repairs, 749 rows | Proof-only answers | 26 | The model stops reasoning |
| SFT, 4,209 rows (correct repairs plus 586 own answers), two variants | Mixed | 24 and 22 | Same |
| SFT on Mini's own passing answers, 586 to 2,635 rows, five variants | Own answers with reasoning | Level with or slightly below untuned | The rows hold what the model already does |
| SFT on Small's and Mini's passes, 1,251 rows | Mixed teacher text | 23 | Worse |
| DPO, short pass against long answer, 389 pairs | Mini only | 31; cut answers 17 to 4 | Shorter, not more accurate |
| **DPO, 593 pairs (submitted)** | Mini and Small chosen sides | 32; cut answers 17 to 5 | Shorter, not more accurate |
| DPO with an SFT anchor term, 532 pairs | Same pairs | 32 | No change |
| DPO on length-matched pass against fail, 1,296 pairs | Same-length pairs | Chance on held-out pairs; 24 | Learned nothing about correctness |
| DPO on pairs whose rejected side failed, 259 pairs | Subset | 27 | Below the submitted adapter |
| DPO on second-round prompts only, 473 pairs | Small's fix against Mini's longer answer | Fresh set, within three rounds: 46 on seed 1 (untuned 40), 36 on seed 2 (untuned 40) | The seed-1 gain was noise |
| SFT on 14,178 known-correct repairs, proof-only | APRIL, AxiomMath ports, real pull requests, feedback rows | Fresh set, within three rounds: 29 (untuned 40) | The model stops reasoning; 47 of 64 first answers do not compile |

Three results held across these runs:

- Supervised training on correct proofs without reasoning removes the reasoning, at 749 rows and at 14,178 rows. The model gets worse.
- Supervised training on the model's own passing answers changes nothing.
- Preference training changes answer length easily and correctness not at all. Pass and fail answers to the same prompt differ in one tactic inside about 2,300 tokens of similar reasoning.

One 64-item seed is not sufficient to show a gain of 5 items. On two seeds, the same adapter scored +6 and then −4 against the untuned model.

## How to reproduce

```bash
bash scripts/inference/lean_repair/eval_command.sh --seed 1 --rounds 3 --adapter ethduke/inkling-2-mini-lean-proof-repair
```

- Leave out `--adapter` to score the untuned model. Seeds 1, 2 and 3 give the table.
- These numbers need `--rounds 3`. Without it, the script runs one round.
- The script needs one GPU and no token. On its first run, it installs Lean 4.33.1, the Mathlib cache and the Lean REPL from public sources. Three rounds take about two hours per seed on one H200.
- Our round 3 ran at batch 16. The script runs round 3 at batch 8, so its round-3 samples are not identical to ours. Rounds 1 and 2 use the script's batches (32 and 16).
- Training: `JOB_INPUT=<folder holding pairs.jsonl> python scripts/training/lean_repair/run_sft.py --settings scripts/training/lean_repair/dpo_mixed_short_long.yaml --output <run directory>`.
- Pairs: `scripts/before_training/lean_repair/build_preference_rows.py`.
- AxiomMath held-out eval: the same script with `--seed 1 --rounds 3 --items <eval_axiom64 file> --projects <folder of the 4 Lake projects built on Lean 4.33.1>`. The items come from `scripts/inference/lean_repair/axiom_port_items.py`. Each item is checked in its own project (the `--project_dir` and `--context_field` options of `scripts/environments/lean/check_proofs.py`).

## Data and overlap with the eval

- The split is by source theorem and by repository. No theorem group or repository is in both training and eval data.
- Training rows are also removed when they are too close to an eval text: the same proof, a statement similarity of 0.9 or more, or a 5-gram containment of 0.8 or more.
- We froze the 64 fresh items before the three-seed comparison. We did not select an adapter on them.
- We matched the 593 training pairs of the submitted adapter against all eval items again. No pair matches a fresh item. Two pairs state the same theorem as one APRIL-194 item.
- The 14,178-row SFT run in the table above has 6 rows that state the same theorem as 2 fresh items. That run scored below the untuned model.
- The 80 AxiomMath eval items match no training or preference row: no exact match and no 5-gram containment of 0.8 or more. The 333 AxiomMath training ports come from 25 other repositories.

## Third-party models and data

| What | Version or source | Use |
|---|---|---|
| `thinkingmachines/Inkling-2-Mini` | revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` | Base model; source of sampled answers |
| `thinkingmachines/Inkling-2-Small` | hosted API (Hugging Face Inference Providers and Nebius Token Factory); revision not recorded | Chosen side of 204 pairs |
| APRIL (`uw-math-ai/APRIL`, arXiv 2602.02990) | revision `4e3075279b4aedfb28fe435d08a8caf76272586d` | Broken and fixed proofs; eval items |
| Left to Solve (`lefttosolve2/open-math-agents`) | commit `60eabf727f47f3461edc92d004e29f25c9997c7a` | Proofs for synthetic breaks and real pull-request repairs |
| 29 AxiomMath repositories | MIT or Apache-2.0 | Proofs ported to Lean 4.33.1 |
| Lean 4 and Mathlib | Lean 4.33.1 with Mathlib `0df444a360eaa60ab8c11dca51a86af692955474`; Lean 4.22.0-rc4 with Mathlib `928758ac3743dc7f171fc66f450506723896f1c5` for APRIL-194 | Checker |
| Lean REPL (`leanprover-community/repl`) | tag `v4.33.0` for Lean 4.33.1; tag `v4.22.0-rc4` for APRIL-194 | Checker |
| GSM8K (`openai/gsm8k`) | revision `e53f048856ff4f594e959d75785d2c2d37b678ee`, config `main`, test split; 100 items after a shuffle with seed 20261208 | Regression check |

## Platforms used

| Platform | What ran there | Amount, and how we computed it |
|---|---|---|
| Hugging Face Jobs | Training and eval on H200s, including the submitted adapter | $117.60 on the billing page: 23 h 44 min of jobs, of which 23.4 h on H200 ($117.00). The submitted adapter used 3,683 s of training and 2,258 s of checks. |
| Hugging Face Inference Providers | Sampling Mini and Small. The billing page lists all requests under OpenRouter; the run configs name the routes `:deepinfra` (Mini) and `:primeintellect` (Small) | $53.29 on the billing page, for 34,017 requests |
| Modal | Lean checks on CPU; early sampling and SFT runs | 27.81 GPU-hours of job time in the run ledger (sampling 22.89 h, SFT 4.84 h, tests 0.07 h), on B200 and H100. The billing page shows $264. |
| Brev | Later training runs and the three-round evals on one H200 | At least $140.12: 77,846 s (21.62 h) of job time in the run ledgers × $6.48 per hour. This includes the AxiomMath eval on 10 to 12 December (25,255 s). Idle and setup time of the instance is not in the ledgers. |
| Nebius Token Factory | Inkling-2-Small repairs of failed attempts; outside review of the plan by GLM-5.4 | $40 on the billing page |

## Open questions

The result is modest: the adapter saves tokens, not repairs. Lean checks every answer, so in a repair loop the cost of a wrong answer is one more round, and the cost of a long answer is the tokens. These questions follow from that, and we did not test them:

- Can pairs that teach correctness, not only length, raise the repair rate? Our feedback-round and matched-length pairs did not.
- Does the saving hold on upgrades to newer Lean and Mathlib versions?
- Does the token saving become a GPU-time saving with continuous batching?
- Does the saving stay at a higher token limit for the untuned model?
