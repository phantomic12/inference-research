# 41 — Evidence audit: how thin is the evidence under the recommendations?

Status: **audit, generated data + this interpretation**. The numbers below are
not hand-copied estimates. They are emitted by `tools/evidence_audit.py` into
`site/public/joined/evidence_audit.json` from the current
`worth_running.json` (463 rows) and `pick.json` (236 answers, 708 top-3
entries, 38 distinct recommended models). Reproduce with:

```sh
python3 tools/evidence_audit.py
# evidence_audit.json: 463 catalog rows, 38 distinct recommended models, 274 with capability None
#   coding:    eligible=106 (+capability 105), single-in-axis=6,  single-hard=9,  axis100<3bench=9
#   agentic:   eligible=105 (+capability 104), single-in-axis=5,  single-hard=8,  axis100<3bench=0
#   math:      eligible=85  (+capability 84),  single-in-axis=4,  single-hard=6,  axis100<3bench=9
#   knowledge: eligible=119 (+capability 117), single-in-axis=8,  single-hard=10, axis100<3bench=8
#   saturated 100 with <3 benchmarks (task axes): 26 across 25 models
```

This page states its own limit in one sentence: **the audit counts reported
benchmark rows; it does not rerun any benchmark, and a counted row is still
mostly a vendor claim (99.0% of catalog benchmark rows, 3738 of 3775).**

## Definitions (no new scoring rule)

Everything follows the picker, so the audit cannot quietly disagree with it:

| Term | Rule used |
|---|---|
| Eligible | `bench_count >= 4`, `thin` is false, and `has_hard(row, axis)` from `tools/pick_index.py` — exactly the gate in `pick_index.rank` before its fit filter. `eligible_with_capability` additionally requires `capability is not None`. |
| Benchmarks "in an axis" | `tools/build_joined_views._axis_for(name) == axis` — the assignment that produced `worth_running.axes` in the first place. |
| Hard benchmarks | Name contains a `pick_index.HARD[axis]` substring (case-insensitive): SWE-bench / LiveCodeBench / SciCode / DeepSWE … for coding; BFCL / Terminal-Bench / OSWorld / GAIA … for agentic; AIME / HMMT / MATH-500 … for math; GPQA / HLE / MMLU-Pro … for knowledge. |
| Top-20 recommendations | Distinct models ranked by appearances in top-3 slots for that task in `pick.json` (ties: first-seen order). Math recommends only 14 distinct models and knowledge 19, so "top-20" is all of them there. |
| Single-benchmark recommendation | A recommended model with exactly one benchmark row in the task axis (reported separately from exactly one HARD-matching row, which is stricter and often smaller because some axis rows are not HARD). |
| Saturated-100 artefact | `worth_running.axes[axis] == 100.0` with fewer than 3 benchmark rows assigned to that axis. 100 is relative to the best catalog row for each benchmark name, so this is "best reporter of one or two tests", not an absolute score. |

## Headline numbers

| Task axis | Eligible (+capability) | Distinct recommended | Top-20 in-axis names | Single in-axis | Single HARD | Axis = 100 with < 3 in-axis |
|---|---|---|---|---|---|---|
| Coding | 106 (105) | 22 | 24 | 6 of 22 (27%) | 9 of 22 (41%) | 9 of 9 |
| Agentic | 105 (104) | 18 | 27 | 5 of 18 (28%) | 8 of 18 (44%) | 0 of 0 |
| Math | 85 (84) | 14 | 21 | 4 of 14 (29%) | 6 of 14 (43%) | 9 of 14 |
| Knowledge | 119 (117) | 19 | 13 | 8 of 19 (42%) | 10 of 19 (53%) | 8 of 9 |

Catalog bench-count context: 194 of 463 rows have no `bench_count` at all,
35 more report fewer than 4, and the recommended 38 sit at a median of about
9–11 reported benchmarks each (per task: coding median 9.5, agentic 10.5,
math 10, knowledge 10; minimum 4). That median sounds reassuring and is the
wrong number to read — see "bench_count is not in-axis evidence" below.

## Interpretation

### 1. The eligible pool is already narrow

Only 84–117 models (with a capability score) clear the picker gate per axis,
out of 463 catalog rows. Math is thinnest: 85 eligible, 84 scorable. The
recommendations then concentrate further — 38 distinct models cover all 708
top-3 slots across every hardware × task × concurrency cell. That
concentration is partly the fit ladder doing its job (most large models only
fit on a few presets), but it also means a handful of models' reported rows
carry the entire surface.

### 2. Capability `None` is the majority, and two of them pass the stated gate

274 of 463 rows (59.2%) have `capability: None`. Breakdown: 194 have no
`bench_count`, 267 still carry benchmark rows, 80 carry axis scores, and 61
report ≥ 4 benchmarks. Most are correctly excluded downstream (thin, or
`score_of` returns `None`), and none of the 38 recommended models is in this
set. But the brief's three-condition eligibility rule alone admits two of
them — `deepseek-r1-0528-qwen3-8b` (coding, math, knowledge) and
`llama-3-1-8b` (agentic, knowledge) — both `thin: false` with `bench_count`
5 and 14. They never reach a recommendation only because `score_of` refuses
a `None` capability. Anyone reimplementing eligibility from the three
conditions without that fourth check would silently rank them.

### 3. `bench_count` measures breadth across all axes, not evidence for this task

A knowledge recommendation can rest on a single GPQA row while the model
reports 8–12 benchmarks overall. That is the central finding:

- **Knowledge:** 8 of 19 recommended models (42%) have exactly one in-axis
  benchmark — almost always GPQA Diamond alone (`veriloop-e2`,
  `swift-1-5-qwen3-8-27b`, `inkling-2-mini-concise`, `qwen3-8-flash-next`,
  `qwen4-35b-a3b`, `olala-v1-0-mini-7a1b`,
  `nemotron-research-reasoning-qwen-1-5b`,
  `looped-qwen3-8-flash-next`). Counting HARD matches instead, it is 10 of
  19 (53%): `raon-1-mini`, `raon-1-mini-preview` and `granite-4-0-h-tiny`
  also reduce to one hard row.
- **Coding:** 6 of 22 have one in-axis row, and 9 of 22 have one HARD row.
  The single-HARD set includes models whose second coding row is HumanEval —
  counted in the coding axis by the scorer, excluded from HARD on purpose.
- **Math:** the most-recommended math model, `veriloop-e2`, has exactly one
  math benchmark (AIME 2026). `raon-1-mini-preview` is the same shape.
- **Agentic:** 5 of 18 have one in-axis row (mostly a single BFCL version);
  8 of 18 have one HARD row.

So when a card says "bench_count 9", read it as "nine rows somewhere in the
catalog", not "nine tests of coding".

### 4. The top-20 rests on fewer distinct tests than the name count suggests

Distinct in-axis benchmark names behind each top-20: coding 24, agentic 27,
math 21, knowledge 13. Even those counts flatter the diversity, because
spelling and version fragments count as separate names:

- Coding's 24 names are mostly LiveCodeBench (unversioned, v5, v6, and a
  dated 2024-08–11-01 variant: `LiveCodeBench v6` alone is reported by 10 of
  the 20 models) and the SWE-bench family in at least nine spellings
  (`SWE-bench Pro`, `SWE-Bench Pro`, `SWE-bench Pro v2`,
  `SWE-bench Pro (no-hack)`, `SWE-bench Verified`,
  `SWE-Bench-Verified (Claude Code)`, …).
- Knowledge's 13 names collapse to essentially three tests: GPQA Diamond
  (13 of 19 models, counting `GPQA-Diamond` and bare `GPQA` separately),
  MMLU-Pro (7), and HLE in three spellings (3).
- Math's 21 names are dominated by AIME years (`AIME 2026` ×7, `AIME 2025`
  ×6, plus `pass@1` / `@avg16` / `LOSS:` variants of the same sittings).
- Agentic is the most genuinely spread (Terminal-Bench 2.1 ×5, BFCL in seven
  spellings across v3/v4, tau2-bench, OSWorld, WebArena, GAIA, BrowseComp),
  but seven spellings of BFCL is still one test family.

In short: the recommendations are largely "who reports the current standard
test for this axis, and how did they do on it" — which is defensible, but it
is one or two tests deep per model, not a broad evaluation.

### 5. Axis scores of exactly 100 are mostly thin-bucket artefacts

26 model-axis cells score exactly 100.0 with fewer than 3 benchmarks in that
axis, across 25 models:

- **Coding: all 9** hundred-scorers are below 3 in-axis benchmarks.
  `llama-3-1-8b` reaches coding 100 from HumanEval + Multipl-E HumanEval —
  the exact failure mode `pick_index.py`'s docstring warns about (it is
  kept out of recommendations by `capability: None`, not by the axis).
- **Knowledge: 8 of 9** (`swift-1-5-qwen3-8-27b` and `qwen4-35b-a3b` on a
  single GPQA row each; `ornith-1-5-122b` on two HLE rows).
- **Math: 9 of 14** (`granite-4-1-3b` 100 on Minerva Math alone;
  `lfm3-vl-2b` on a single MathVista row).
- **Agentic: none** — no model reaches exactly 100.0 on the agentic axis in
  the current data, consistent with that axis being shrunk toward its prior.

The gate does catch some of these (several are `thin` or capability-`None`),
but not all: `rio-2-5-open`, `motif-3` and `qwen3-8b` all score coding 100
from a single benchmark and *are* recommended, because the picker's score
is capability-led (`capability + 0.35 × (axis − capability)`) and their
capability is earned elsewhere. The axis-100 badge itself should never be
quoted without its benchmark names.

### 6. Almost every row is a vendor claim

99.0% of catalog benchmark rows (3738/3775) are `vendor_claim: true`, and
among the recommended models the share is 98.7–100% per task. There is
effectively no independent replication under these recommendations. That
does not make the numbers false, but it means a flattering harness choice,
a cherry-picked version, or a plain reporting error propagates straight
into the ranking undetected.

## What to distrust

- **Any axis score of 100 with fewer than 3 in-axis benchmarks** — treat it
  as "best reporter of a small bucket". Named cases above, e.g.
  `llama-3-1-8b` coding 100, `granite-4-1-3b` math 100,
  `swift-1-5-qwen3-8-27b` knowledge 100.
- **A model's task ranking when it is in the single-benchmark lists** —
  knowledge recommendations resting on GPQA alone (8 of 19), coding on
  LiveCodeBench alone (5 of the 6 single-in-axis cases), math on one AIME
  year. One test, one harness, one sitting.
- **`bench_count` as evidence strength for the task you asked about.** It
  counts every axis. Ask for the in-axis count instead; the JSON carries
  both per model.
- **Fine score gaps (1–3 points) between recommended models.** With one or
  two in-axis tests per model, different test *choices* explain gaps of
  that size; the picker already dampens the axis to a 0.35 nudge, but the
  capability term itself is built from the same vendor rows.
- **Eligibility as published in three conditions.** `bench_count >= 4`,
  not thin, and a HARD row is not sufficient — `capability is not None` is
  load-bearing (see `deepseek-r1-0528-qwen3-8b`, `llama-3-1-8b`).
- **Version-specific claims.** `LiveCodeBench v5` vs `v6`, Terminal-Bench
  2.1 vs 3.0 vs 4.0, AIME 2024 vs 2026 are scored against different catalog
  bests. A model leading on an older sitting is not comparable to one
  leading on the current sitting without that caveat.
- **Anything the catalog has no row for.** 59% of catalog rows have no
  capability score and 194 have no bench_count at all; absence from a
  recommendation usually means "unscored or unfitted", not "bad".

## What would strengthen the evidence

These are observations for whoever owns the picker, not changes made here:

1. Require ≥ 2 HARD benchmarks in-axis (or ≥ 3 in-axis benchmarks) before a
   model can headline a task, instead of the current ≥ 1 HARD gate.
2. Print the in-axis benchmark count and names on recommendation cards next
   to `bench_count`, so a single-GPQA knowledge pick is visible as such.
3. Suppress or annotate an axis score of 100 built from < 3 in-axis rows.
4. Prefer independently replicated rows where they exist, and flag
   vendor-only evidence per model rather than only per row in the data.
5. Normalize benchmark spellings (`GPQA-Diamond` ≡ `GPQA Diamond`, BFCL
   variants) before counting distinct tests, so diversity claims are honest.

## Limitations of this audit

- It inherits `build_joined_views._axis_for` heuristics: some real in-axis
  tests land in `other` (2,154 of 3,775 rows), and rollup rows are excluded
  from axes by design. Counts are "counted by the scorer", which is the
  right denominator for what the scores actually use.
- `HARD` membership in `pick_index.py` is substring matching; a name like
  `MATH-500` also matches math HARD via `math-500`, while `Math500` reaches
  the math axis through the scorer but not HARD. Both views are reported.
- "Top-20" is defined by top-3 appearance frequency across the fixed
  hardware grid in `pick.json`; a different grid would rank appearances
  differently. The JSON records appearances per model so the choice is
  auditable.
- Snapshot: generated from the `pick.json` dated 2026-12-10 in the worktree.
  Rerun `tools/evidence_audit.py` after regenerating either input.
