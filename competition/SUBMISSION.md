# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none
- Team lead: @ethduke
- Branch of the public fork that holds the final code: `lean4-proof-repair-lora`

## What changed and why

Inkling-2-Mini reasons before it repairs a broken Lean 4 proof. At a limit of 4,096 new tokens, the limit cuts about a quarter of its first answers before the proof appears.

We trained a LoRA adapter with Halo's DPO trainer on 593 preference pairs:

- The chosen answer is a short answer that passes a strict Lean 4.33.1 check. It is Mini's own answer, or Inkling-2-Small's where Mini has no pass.
- The rejected answer is Mini's own answer that was longer than the limit.

The adapter keeps the reasoning and makes it shorter. The branch also holds the data builders, a strict Lean checker (`scripts/environments/lean`), the eval command, and the recipes and results of the runs that did not help.

## Result

Broken proofs repaired within 3 rounds of compiler feedback. Strict check on Lean 4.33.1, 64 fresh items, 3 seeds (192 item-runs), one H200, `reasoning_effort` low, at most 4,096 new tokens per answer.

| | Untuned Mini | With the adapter |
|---|---|---|
| Repaired within 1 round | 82 | 70 |
| Repaired within 2 rounds | 109 | 113 |
| Repaired within 3 rounds | 124 | 129 |
| Per seed, within 3 rounds (of 64) | 40, 40, 44 | 40, 45, 44 |
| Mean generated tokens per item, all rounds | 5,705.8 | 4,244.7 |
| Round-1 answers cut at the limit | 50 | 24 |
| Round-2 answers cut at the limit | 46 of 110 | 20 of 122 |
| Round-3 answers cut at the limit | 41 of 83 | 15 of 79 |

The accuracy difference is not significant (McNemar p = 0.51 within 3 rounds). The measured gain is 25.6% fewer generated tokens at equal accuracy over three rounds.

Held out: on 64 real breaks from a port of 4 AxiomMath repositories from Lean 4.36.0 to 4.33.1 (repositories no training row comes from; seed 1, 3 rounds), the adapter repairs 51 against 52 (p = 1.0) with 3,052 against 4,416 tokens per item, and 5 against 30 answers cut. Within 1 and 2 rounds: 34 against 39 and 46 against 50. GPU time on static batches was not lower (7,809 s against 7,699 s of generation).

## How to reproduce

```bash
bash scripts/inference/lean_repair/eval_command.sh --seed 1 --rounds 3 --adapter ethduke/inkling-2-mini-lean-proof-repair
```

- Leave out `--adapter` to score the untuned model. Seeds 1, 2 and 3 give the table.
- The score needs `--rounds 3`. Without it, the script runs one round.
- The script needs one GPU and no token. On its first run, it installs Lean 4.33.1, the Mathlib cache and the Lean REPL from public sources.
- Three rounds take about two hours per seed on one H200.
- Our round 3 ran at batch 16. The script uses batch 8 in round 3, so its round-3 samples are not identical to ours.

## What it builds on

- APRIL (`uw-math-ai/APRIL`, arXiv 2602.02990): broken and fixed Lean proofs, and eval items.
- Left to Solve (`lefttosolve2/open-math-agents`): proofs for synthetic breaks and real pull-request repairs.
- 29 AxiomMath repositories (MIT or Apache-2.0): proofs ported to Lean 4.33.1, and the held-out port breaks.
- Lean REPL (`leanprover-community/repl`) and Mathlib (`leanprover-community/mathlib4`): the proof checker and its library.

## Limits

- No accuracy gain: 129 against 124 of 192 is inside the noise.
- After one round alone, the adapter is behind: 70 against 82 (McNemar p = 0.096). It draws level in the feedback rounds.
- We measured on one 64-item set of single-error breaks on Lean 4.33.1, and on 64 real port breaks with one seed and one version pair. We did not test other Lean versions or multi-file repairs.
- Supervised training on 14,178 known-correct repairs, and preference training on feedback-round pairs, both scored level with or below the untuned model. Neither is part of the adapter.
- A GSM8K check of 100 items found no regression (100 against 100).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ethduke, 2026-12-01
