---
license: apache-2.0
language:
- en
tags:
- lean4
- theorem-proving
- proof-repair
- mathlib
pretty_name: Lean 4 proof repair (Lean 4.33.1)
configs:
- config_name: sft_mixed
  data_files: data/sft_mixed.jsonl
- config_name: sft_self_short
  data_files: data/sft_self_short.jsonl
- config_name: sft_small_repair
  data_files: data/sft_small_repair.jsonl
- config_name: dpo_short_long
  data_files: data/dpo_short_long.jsonl
- config_name: dpo_matched
  data_files: data/dpo_matched.jsonl
---

# Lean 4 proof repair (Lean 4.33.1)

Each row gives a model a broken Lean 4 proof and the Lean error. The model must give a proof that Lean accepts. A row can have more than one round: the model answers, gets the new error, and answers again.

Every proof in the data passes Lean 4.33.1 with Mathlib `0df444a`. The check is strict: no `sorry`, no axioms other than `propext`, `Classical.choice` and `Quot.sound`, and the statement does not change.

## Files

| Config | Rows | Use | Answers by |
|---|---|---|---|
| `sft_mixed` | 5,313 | SFT | gold fixes: APRIL 2,294, Left to Solve mutants 2,081, AxiomMath ports 273, real pull requests 80; Inkling-2-Mini 585 |
| `sft_self_short` | 2,172 | SFT | Inkling-2-Mini, short passing answers (1,682 in one round, 490 in two) |
| `sft_small_repair` | 826 | SFT | Inkling-2-Small, round-2 repairs of a failed Mini attempt |
| `dpo_short_long` | 589 | DPO | chosen: a short pass; rejected: an answer longer than 4,096 tokens |
| `dpo_matched` | 1,021 | DPO | chosen: a pass; rejected: a failure of similar length (at most 1.3×) |

- SFT rows use chat `messages`. The last assistant turn has `reasoning_content`.
- DPO rows have `prompt`, `chosen` and `rejected`.

## Fields

Every SFT row has these fields:

- `provenance`: the Lean version, the Mathlib commit, the checker commit, the statement and axiom checks, the source, the licence, the repository and the theorem group.
- `provenance.credit`: the GitHub accounts that wrote the Left to Solve proof the row uses.
- `labels`: the source, the error type (`tme`, `thme`, `lme`, `mlme`, `rename`, `rewrite`, `repair`, `port`), the rounds to the fix, the token counts, and the pass rates of Mini and Small on the prompt.
Every DPO row has `source`, `group`, `error_type`, `base_pass_rate` and the token counts of both answers. `dpo_matched` rows also have `labels`: the diff span between `chosen` and `rejected`, the Lean error type of `rejected` (`tactic_failed`, `type_mismatch`, `unknown_identifier`, `unsolved_goals`, `instance_synth`, `simp_no_progress`, `timeout`, `other`), and a tag: `minimal_edit` (4 changed lines or fewer, 520 pairs) or `wholesale` (501 pairs).

## Held-out data

These items are not in the data:

- the 194 APRIL test items and the 64-item dev set;
- the 64 items of `fresh_eval64`;
- 1,361 Left to Solve theorem groups, and the 17 repositories and 48 theorems of `reservoir_v0`;
- the settled conjectures of `ethduke/settled-conjectures`.

The split is by theorem group and by repository. No group or repository is in both train and eval.

All configs also drop each row that is too similar to an eval text: the same proof, a statement similarity of 0.9 or more, or a 5-gram containment of 0.8 or more. This filter removed 4 pairs from `dpo_short_long` and 5 from `dpo_matched`. `dpo_matched` also drops one pair with the same proof on both sides.

## Results with Inkling-2-Mini

Strict check on Lean 4.33.1, `fresh_eval64`, 3 seeds (192 attempts):

| Model | Pass in 1 round | Pass in 2 rounds |
|---|---|---|
| Inkling-2-Mini | 82 | 109 |
| Inkling-2-Mini + DPO on `dpo_short_long`, before the filter (593 pairs) | 70 | 113 |

- The differences are not significant: McNemar p = 0.096 for 1 round and 0.64 for 2 rounds.
- In round 1, the 4,096-token limit cut 8 of 64 DPO answers in each seed, against 15 to 18 of 64 for Mini.
- SFT on Inkling-2-Small rows lowered the dev score to 23 of 64.
- DPO on `dpo_matched` stayed at chance on its held-out pairs (accuracy 0.48 to 0.52).

## Limits

- The 194 APRIL test items were checked on Lean 4.22.0-rc4. The data was checked on Lean 4.33.1. Lemma names and `simp` sets are different in the two versions.
- The run logs do not record some checker commits. We found them from the run times.
- The licence of NuminaMath-LEAN is not confirmed. 698 rows of `sft_mixed` come from it. These rows have `provenance.upstream.licence: unknown`.

## Licence and credit

The data is Apache-2.0. `NOTICE` names each source and its licence:

- APRIL, Left to Solve, Herald, Lean Workbook, NuminaMath-LEAN and Mathlib;
- 29 AxiomMath repositories (MIT or Apache-2.0; the MIT text is in `licenses/MIT-AxiomMath.txt`);
- outputs of Inkling-2-Mini and Inkling-2-Small (Thinking Machines).

71 Left to Solve pairs are not in the data: their broken side was never licensed. Each Left to Solve proof stays credited to the account in its `-- Credit:` header.
