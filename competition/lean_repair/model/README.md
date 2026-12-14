---
base_model: thinkingmachines/Inkling-2-Mini
base_model_relation: adapter
license: apache-2.0
library_name: peft
pipeline_tag: text-generation
language:
- en
tags:
- lean4
- theorem-proving
- proof-repair
- lora
- dpo
- halo
- white-circle-halo-competition
---

# Inkling-2-Mini Lean 4 proof-repair adapter (DPO, short against long)

This LoRA adapter is for `thinkingmachines/Inkling-2-Mini`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. We made it for the White Circle Halo Competition, track `ft-inkling`. We trained it with Halo's DPO trainer.

The task is Lean 4 proof repair. The model gets a broken proof and Lean's error message. It must return a full proof that Lean accepts. If the proof fails, the model gets the new error and tries again, up to three rounds.

## What the adapter does

- It makes Mini's answers shorter. Over three rounds, Mini generates 25.6% fewer tokens with the adapter.
- It does not make Mini more accurate. Within three rounds, the adapter repairs 129 of 192 item-runs and the untuned model repairs 124. This difference is not significant.
- With one round only, the adapter is worse: 70 against 82 of 192.
- On 64 real breaks from a Lean version port, in 4 repositories it never saw, it repairs 51 against 52 within three rounds with 31% fewer tokens. 5 of its answers reach the 4,096-token limit, against 30. A cut answer uses the full 4,096 tokens and repairs nothing, so the adapter spends far fewer tokens on answers that give no result. It still repairs as many proofs, which suggests that most of the untuned model's extra length was not needed for the repair. We did not measure which parts of the reasoning are needed.

## Intended use

Use the adapter as the first-pass model in a loop that checks each answer with Lean and gives the error back for up to three rounds. In that loop, it gives the same accuracy as untuned Mini at a lower token cost.

Do not use it:

- for a single attempt with no Lean feedback (use the untuned model);
- to get more proofs repaired than the untuned model;
- without a Lean check on each answer.

## Limits

- One eval set: 64 single-error APRIL breaks, checked on Lean 4.33.1 with Mathlib `0df444a`.
- One held-out set of real breaks: 64 declarations from 4 AxiomMath repositories, one seed, one version pair. The port goes down from Lean 4.36.0 to 4.33.1, not up.
- Not tested on other Lean versions or on multi-file repairs.
- Not tested at token limits other than 4,096 new tokens, or at reasoning efforts other than `low`.
- The adapter was trained once. The recipe sets no seed.
- Loaded only through Halo's adapter loader (`apply_adapter`). Other loaders are not tested.

## Load the adapter

The adapter targets the attention projections of the language model (`q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj`), LoRA rank 16, alpha 32, dropout 0. We loaded it in the public Halo image (`halo:hopper`) through Halo's eval script:

```bash
python scripts/inference/lean_repair/generate_transformers.py --requests <requests.jsonl> --output <out.jsonl> \
    --config scripts/inference/lean_repair/base_rate.yaml --model-key inkling2-mini-low --max-tokens 4096 \
    --adapter <this repository>
```

The script loads the base model in bf16 and applies the adapter. It stops with an error if a saved tensor has no place in the model.

## Training

| Item | Value |
|---|---|
| Trainer | Halo DPO (`scripts/training/preference/dpo.py`), sigmoid loss, beta 0.1 |
| Data | 593 preference pairs |
| Steps | 75 (one pass; 1 pair per device, 8 accumulation steps) |
| Learning rate | 5e-5, cosine, 5 warm-up steps |
| Maximum length | 7,168 tokens |
| Precision | bf16, gradient checkpointing |
| Hardware | one H200, Hugging Face Jobs, Halo 1.3.0 hopper image |
| Time | 3,677.9 s (wrapper timer); the trainer reports 3,598 s |
| Recipe | `scripts/training/lean_repair/dpo_mixed_short_long.yaml` |

The pairs:

- Each pair has a prompt (broken proof, Lean error, instruction), a chosen answer and a rejected answer.
- The chosen answer passes the strict Lean check and has at most 3,000 tokens. It is Mini's own answer (389 pairs) or Inkling-2-Small's answer where Mini has no pass (204 pairs).
- The rejected answer is Mini's own answer to the same prompt that was longer than 4,096 tokens.
- In 301 of the 593 pairs, the rejected answer also passes Lean. Thus the pairs teach length, not correctness.
- Builder: `scripts/before_training/lean_repair/build_preference_rows.py`.

The training prompts come from APRIL training items and Left to Solve proofs. No training prompt is in the eval set. Two of the 593 pairs state the same theorem as one APRIL-194 item (`tme-331`). No pair matches a fresh-64 item.

## Evaluation

The eval command:

```bash
bash scripts/inference/lean_repair/eval_command.sh --seed 1 --rounds 3 --adapter <this repository>
```

- Leave out `--adapter` to score the untuned model.
- Run seeds 1, 2 and 3. The seeds give the sampling seeds 20361202, 20461202 and 20561202.
- `--rounds 3` is necessary. Without it, the script runs one round.
- The script needs one GPU and no token. It installs Lean 4.33.1, the Mathlib cache and the Lean REPL from public sources.
- Each seed takes about two hours on one H200 for three rounds (1.75 to 1.91 h of generation in our runs).

Settings: `reasoning_effort` low, temperature 0.6, top_p 0.95, at most 4,096 new tokens per answer. Batch 32 in round 1 and 16 in round 2. Our round 3 ran at batch 16; the script uses batch 8 in round 3, so its round-3 samples are not identical to ours.

The strict check: the answer compiles, has no `sorry`, uses no axiom other than `propext`, `Classical.choice` and `Quot.sound`, and keeps the theorem statement.

Eval data: `competition/lean_repair/fresh_eval64.jsonl`, 64 APRIL items, 16 for each error type (`tme`, `thme`, `lme`, `mlme`). No training row uses these items.

## Results

64 fresh items × 3 seeds = 192 item-runs. Lean 4.33.1, strict check.

| | Untuned Mini | Mini with the adapter |
|---|---|---|
| Repaired within 1 round | 82 | 70 |
| Repaired within 2 rounds | 109 | 113 |
| Repaired within 3 rounds | 124 | 129 |
| Within 3 rounds, seeds 1 / 2 / 3 (of 64) | 40 / 40 / 44 | 40 / 45 / 44 |
| Mean generated tokens per item, all rounds | 5,705.8 | 4,244.7 |
| Round-1 answers cut at 4,096 tokens | 50 of 192 | 24 of 192 |
| Round-2 answers cut at 4,096 tokens | 46 of 110 | 20 of 122 |
| Round-3 answers cut at 4,096 tokens | 41 of 83 | 15 of 79 |

Paired tests (exact McNemar, two-sided):

- Within 3 rounds: 21 item-runs pass only with the adapter, 16 only without it. p = 0.51.
- Within 1 round: 16 pass only with the adapter, 28 only without it. p = 0.096. The adapter finishes more answers in round 1, but fewer of its finished answers are correct.

Other checks:

- APRIL-194 (194 APRIL test items, Lean 4.22.0-rc4, one seed): within 1 / 2 / 3 rounds, adapter 78 / 105 / 118, untuned 75 / 99 / 110. Within 3 rounds p = 0.215. We used 64 of these items to select the checkpoint.
- GSM8K, 100 items of the test split: 100 correct with the adapter and 100 without it.

## Held-out eval on real version-port breaks

The items are 64 declarations from 4 AxiomMath repositories (CycleCutoff 22, LogNarayana 18, RiemannJensen 14, PartitionZheng 10) that fail after their projects move from Lean 4.36.0 to 4.33.1. No training row comes from these repositories. We wrote the sample rule before any result and scored all 64 items, seed 1, three rounds, with the same settings as above. Each item is checked inside its repository's own Lake project.

| | Untuned Mini | Mini with the adapter |
|---|---|---|
| Repaired within 1 round (of 64) | 39 | 34 |
| Repaired within 2 rounds | 50 | 46 |
| Repaired within 3 rounds | 52 | 51 |
| Mean generated tokens per item, all rounds | 4,416 | 3,052 |
| Answers cut at 4,096 tokens, all rounds | 30 | 5 |

- Within 3 rounds: 46 items pass with both models, 5 only with the adapter, 6 only without it. McNemar p = 1.0. Within 1 round: 6 against 11 (p = 0.33). Within 2 rounds: 4 against 8 (p = 0.39).
- The mean paired token saving is 1,364 per item (95% interval 708 to 2,020). The adapter uses fewer tokens on 48 of 64 items, and fewer per item in each repository.
- Within 3 rounds per repository, untuned against adapter: CycleCutoff 20 against 18, LogNarayana 13 against 14, RiemannJensen 9 against 9, PartitionZheng 10 against 10.
- The saving is shown at the 4,096-token limit only. The training pairs reject answers of 4,096 tokens or more, so this limit is also the training criterion.
- GPU time was not lower. With static batches, a batch runs until its longest answer stops. Generation took 7,809 s with the adapter and 7,699 s without it.
- No eval item matches a training row: no exact match and no 5-gram containment of 0.8 or more.
- Command: `bash scripts/inference/lean_repair/eval_command.sh --seed 1 --rounds 3 --items <eval_axiom64 file> --projects <folder of the 4 Lake projects> [--adapter <this repository>]`. The item builder is `scripts/inference/lean_repair/axiom_port_items.py`.

## Not measured

- Accuracy at a token limit other than 4,096, or with more than three rounds.
- Breaks from a real upgrade to a newer Lean version.
- Speed with continuous batching. On static batches the GPU time was not lower (see the held-out section). The token count is the measured cost.
- The variance of training: the adapter was trained once.

## Reproduce

1. Build the pairs with `scripts/before_training/lean_repair/build_preference_rows.py`.
2. Train: `JOB_INPUT=<folder holding pairs.jsonl> python scripts/training/lean_repair/run_sft.py --settings scripts/training/lean_repair/dpo_mixed_short_long.yaml --output <run directory>`.
3. Score: run the eval command above with seeds 1, 2 and 3, with and without `--adapter`.

The code is in the public fork of `whitecircle/halo` that the submission names.

## Licence

The adapter is Apache-2.0, the licence of the base model. The use of the adapter is also subject to Thinking Machines' [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/). That policy covers modified versions of the model. If you put the model in a product for other users, the policy makes you responsible for their compliance.

The training data includes outputs of Inkling-2-Mini and Inkling-2-Small, and APRIL and Left to Solve proofs (Apache-2.0). The dataset card lists each source.
