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
- config_name: eval_fresh64
  data_files: eval/fresh64.jsonl
- config_name: eval_april194
  data_files: eval/april194.jsonl
- config_name: eval_dev64
  data_files: eval/dev64.jsonl
- config_name: eval_reservoir
  data_files: eval/reservoir.jsonl
- config_name: eval_rename
  data_files: eval/rename.jsonl
- config_name: eval_axiom64
  data_files: eval/axiom64.jsonl
---

# Lean 4 proof repair (Lean 4.33.1)

We made this dataset for the White Circle Halo Competition (track `ft-inkling`), and we trained our model on it with Halo.

Each row gives a model a broken Lean 4 proof and the Lean error. The model must give a proof that Lean accepts. A row can have more than one round: the model answers, gets the new error, and answers again.

Every proof in the data passes Lean 4.33.1 with Mathlib `0df444a`. The check is strict: no `sorry`, no axioms other than `propext`, `Classical.choice` and `Quot.sound`, and the statement does not change.

## Files

| Config | Rows | Use | Answers by |
|---|---|---|---|
| `sft_mixed` | 5,290 | SFT | gold fixes: APRIL 2,271, Left to Solve mutants 2,081, AxiomMath ports 273, real pull requests 80; Inkling-2-Mini 585 |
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

## Held-out splits

The `eval_*` configs hold the held-out items. Each item has a broken proof, its Lean error and a correct proof.

| Config | Items | Lean | Source and selection | Use |
|---|---|---|---|---|
| `eval_fresh64` | 64 | 4.33.1 | APRIL items, 16 for each error type (`tme`, `thme`, `lme`, `mlme`); selection below | test |
| `eval_april194` | 194 | 4.22.0-rc4 | APRIL test items, one for each source theorem: 200 sampled with seed 20261202, 194 kept | test |
| `eval_dev64` | 64 | 4.22.0-rc4 | 64 items of `eval_april194` | dev: we used it to select checkpoints |
| `eval_reservoir` | 79 | 4.33.1 | 48 theorems from 17 held-out repositories, with synthetic breaks (`tme` 45, `thme` 18, `rename` 16) | test, not scored yet |
| `eval_rename` | 323 | 4.33.1 | Left to Solve proofs from 192 held-out groups, with one lemma renamed | test, not scored yet |
| `eval_axiom64` | 64 | 4.33.1 | Declarations of 4 held-out AxiomMath repositories that fail after a port from Lean 4.36.0 to 4.33.1; selection below | test |

How we selected `eval_fresh64` (8 December 2026):

1. The candidates are APRIL items of the rechecked Lean 4.33.1 pool that import only Mathlib.
2. We removed each candidate that shares a source theorem, a broken proof or a correct proof with an eval set or with a sampled training prompt.
3. For each error type, we shuffled the candidates with `random.Random(20261208)` and kept the first 16.

Why `eval_april194` has 194 items: we checked the correct proof of each of the 200 sampled items with the strict check on Lean 4.22.0-rc4. Six correct proofs failed, so we removed their items:

- `thme-391` and `tme-258` use the axiom `Lean.ofReduceBool`.
- `mlme-103`, `thme-1085`, `tme-393` and `thme-945` do not compile (unknown identifiers `cos_add` and `sin_add`, unsolved goals, and a type error).

How we selected `eval_axiom64` (10 December 2026, before any model result on these items):

1. The candidates are 108 declarations of 4 AxiomMath repositories that compile on Lean 4.36.0 and fail on Lean 4.33.1 with Mathlib `0df444a`: CycleCutoff (Apache-2.0), LogNarayana (Apache-2.0), RiemannJensen (Apache-2.0) and PartitionZheng (MIT). No training row comes from these repositories.
2. We removed 28 candidates. That left a pool of 80 (CycleCutoff 31, LogNarayana 25, RiemannJensen 14, PartitionZheng 10):
   - 22: the old proof uses a declaration that the repository did not prove (`sorry`);
   - 2: the statement names such a declaration;
   - 3: the file context before the declaration names such a definition;
   - 1: the declaration is a definition, not a theorem.
3. With `random.Random(20261210)`, for each repository in sorted name order, we took a sample of at most 16 sorted ids. We filled the rest up to 64 from the remaining ids. The result is CycleCutoff 22, LogNarayana 18, RiemannJensen 14 and PartitionZheng 10.
4. We split the 64 into two halves of 32, each with half of every repository (`half`). We scored both halves.

`eval_axiom64` has no correct proof: `correct_proof` is null. The strict check keeps the broken declaration's statement. Each row also has `context` (the file up to the declaration, which the checker compiles before the answer), `prompt_context` (the part of it that the model sees), `statement`, `target`, `project` and `file`. To score it, run `eval_command.sh --rounds 3` with `--items` and with `--projects`, which names a folder that holds the 4 Lake projects built on Lean 4.33.1. We matched the 80 pool items against every training and preference row: no exact match and no 5-gram containment of 0.8 or more. The repository names and file paths appear in no training row.

Every `eval_*` row has these fields: `id`, `config`, `error_type`, `incorrect_proof`, `error`, `line_at_error`, `state_at_error`, `correct_proof`, `src_hash`, `group`, `lean`, `mathlib` (the full commit) and `provenance`. `provenance` gives the source, the licence and, for APRIL items, the upstream dataset. Reservoir rows also give the repository, the commit, the file and the declaration. Rename rows also give the Left to Solve problem, the renamed lemma and the credited account.

- The training split is by theorem group and by repository. 1,361 Left to Solve theorem groups are held out. No group or repository is in both train and eval.
- We matched every row of `dpo_short_long` and `dpo_matched` against the first five `eval_*` configs: no row matches. `eval_axiom64` is checked above.
- The settled conjectures of `ethduke/settled-conjectures` are not in the data.
- `eval_rename` needs the Left to Solve and formal-conjectures modules to compile.
- All configs drop each row that is too similar to an eval text: the same proof, a statement similarity of 0.9 or more, or a 5-gram containment of 0.8 or more. This filter removed 4 pairs from `dpo_short_long`, 5 from `dpo_matched` and 23 APRIL rows from `sft_mixed` that match `eval_fresh64` items. `dpo_matched` also drops one pair with the same proof on both sides.

## Results with Inkling-2-Mini

Strict check, reasoning effort low, at most 4,096 new tokens. Each cell gives the passes within 1 / 2 / 3 rounds.

| Model | `eval_fresh64`, 3 seeds (of 192) | `eval_april194`, 1 seed (of 194) | `eval_axiom64`, 1 seed (of 64) |
|---|---|---|---|
| Inkling-2-Mini | 82 / 109 / 124 | 75 / 99 / 110 | 39 / 50 / 52 |
| Inkling-2-Mini + DPO on `dpo_short_long`, before the filter (593 pairs) | 70 / 113 / 129 | 78 / 105 / 118 | 34 / 46 / 51 |

- The differences are not significant: on `eval_fresh64`, McNemar p = 0.096 for 1 round, 0.64 for 2 rounds and 0.51 for 3 rounds; on `eval_april194`, p = 0.22 for 3 rounds; on `eval_axiom64`, p = 0.33, 0.39 and 1.0.
- The 593 training pairs match no `eval_fresh64` item. Two of them state the same theorem as the `eval_april194` item `tme-331`; the filter removed both before the release.
- On `eval_axiom64`, the DPO model generated 3,052 tokens per item against 4,416, and the 4,096-token limit cut 5 of its answers against 30.
- In round 1, the 4,096-token limit cut 8 of 64 DPO answers in each seed of `eval_fresh64`, against 15 to 18 of 64 for Mini.
- SFT on Inkling-2-Small rows lowered the `eval_dev64` score to 23 of 64.
- DPO on `dpo_matched` stayed at chance on its held-out pairs (accuracy 0.48 to 0.52).
- Both models pass 100 of 100 GSM8K items, so DPO did not reduce this skill. GSM8K is not part of this dataset.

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
