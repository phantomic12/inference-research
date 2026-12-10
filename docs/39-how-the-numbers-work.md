# 39 — How the numbers work

How a recommendation on [Pick](/pick/) is produced, in the order the code
(`tools/pick_index.py`, which emits `site/public/joined/pick.json`) applies it:
capability, then a task nudge, then eligibility, then whether the model fits,
then a speed estimate. In one sentence: tokens/s and capability are estimates
built from published bandwidths and vendor-published benchmarks, not
measurements on your machine — expect roughly ±30% on speed, and read the rest
of this page before trusting any single figure.

## Capability, and why the per-axis score is not used alone

Each model in `worth_running.json` carries a **capability** score and a score
per task axis (coding, agentic, maths, knowledge). Per the catalog's own basis,
capability is an evidence-weighted mean across axes: within an axis each
benchmark is scored relative to the best result recorded for that benchmark,
discounted for saturation and for the age of its leaders, and shrunk toward
the catalog median when the evidence behind it is thin. That makes capability
comparable between models tested on different suites.

A per-axis score on its own is not comparable that way. It is relative to the
best result recorded for each benchmark name bucket, so a model that reports
only old, thinly covered tests can reach 100. The standing example is
**Llama 3.1 8B**: its coding axis is 100.0 in the current catalog, reached
from HumanEval and MBPP rows — tests from an earlier era that no longer
separate current models. In the current data the point is sharper: Llama 3.1
8B has **no capability score at all** ("not ranked: no discriminating
evidence"), so it is excluded from every recommendation before scoring even
starts. That is defensible as evidence and useless as a recommendation, which
is why ranking never starts from the axis score.

## The score, and the 0.35 nudge

`tools/pick_index.py` ranks by:

```
score = capability + 0.35 × (task axis − capability)
```

Capability carries the ranking; the task axis only nudges it toward the job
you picked. A model 10 points above its own capability on coding gains 3.5
points, not 10 — enough to break ties toward specialists, not enough for a
saturated-era 100 to beat a comparable modern model. If a model has no score
for the chosen axis, the score is its capability alone.

One adjustment sits on top: a model that only runs by spilling weights out of
VRAM is docked points (2 points if it runs from system RAM, 8 if it offloads
from a GPU), because a spilling configuration is slower and less predictable
than one that fits, and should not win on quality alone.

## Who is eligible at all

Before fit or speed are considered, a model must pass all of these:

- **bench_count ≥ 4** — at least four reported benchmarks. Fewer, and the
  evidence is too thin to rank on.
- **Not thin** — its ranking must not rest on one or two axes only.
- **A capability score must exist.** Unranked models (see Llama 3.1 8B above)
  never appear.
- **At least one separation-heavy benchmark in the task's axis.** For coding:
  SWE-bench, LiveCodeBench, and similar current tests. For agentic work:
  BFCL, Terminal-Bench, OSWorld, and similar. For maths: AIME and similar.
  For knowledge: GPQA, HLE, MMLU-Pro, and similar. Saturated-era rows
  (HumanEval, MBPP, MMLU 5-shot, ARC, GSM8K, HellaSwag) are excluded on
  purpose: they identify an era, not a model. This requirement is what keeps
  an 8B with a HumanEval row out of a coding recommendation even before its
  missing capability score excludes it.

Models that pass eligibility but do not fit, or would run below the speed
floor (6 tokens/s fully in VRAM, 8 tokens/s otherwise), are dropped from the
answer; the count of eligible models that fit but missed the top three is
shown as "also considered" on [Pick](/pick/).

## Tokens per second: a bandwidth estimate

Decode is memory-bound, so the estimate is how fast the hardware can stream
the weights each token touches:

```
est_tok_s = bw_gbps × 10^9 × efficiency ÷ (traffic_gib × 2^30)
```

- `bw_gbps` is the card's (or machine's) published memory bandwidth.
- `traffic_gib` is the 4-bit traffic figure scaled to the chosen quant:
  `traffic_q4_gib × bits ÷ 4`. For a mixture-of-experts model this is the
  active weights touched per token, not the whole checkpoint.
- `efficiency` is a fixed discount per configuration, because no engine
  streams at peak bandwidth:

| Configuration | Efficiency |
|---|---|
| GPU, dense model | 0.55 |
| GPU, MoE model | 0.42 |
| Apple unified memory | 0.45 |
| Weights offloaded to system RAM | 0.30 |
| CPU only | 0.30 |

The MoE GPU discount exists because routing and gather/scatter cost a sparse
model part of the bandwidth a dense one gets to use. Offloaded experts stream
from system RAM at a fixed **80 GB/s** (what a mainstream dual-channel DDR5
box actually streams), regardless of the card. CPU-only presets use their own
assumed bandwidths with the CPU efficiency.

For multi-user answers the estimate is divided by the square root of the
concurrency (1, 4, or 16), a deliberately crude sharing model.

**What is not modelled:** prefill (time to first token), batching behaviour,
kernel quality differences between engines, and prompt length. Long prompts
hurt offloaded configurations further than this estimate admits. Treat every
tokens/s figure as "within about ±30% of a roofline", never as a measurement.

## Footprint, and the 0.92 VRAM rule

```
footprint = weights_q4_gib × (bits ÷ 4) + kv_8k_gib × concurrency + 0.8
```

Weights at the chosen bit-width, plus the KV cache for an 8k context per
concurrent user, plus a fixed **0.8 GiB** overhead. A model counts as fitting
in VRAM only if:

```
footprint ≤ 0.92 × vram_gb
```

The 8% reserve covers fragmentation and runtime allocation the formula does
not itemise. If nothing on the quant ladder fits in VRAM, the model can still
run offloaded: its weights must fit in the usable VRAM plus 70% of system
RAM, with the spill reported on the answer card.

## The quant ladder

Quants are tried in this order, and the **highest rung that fits** is chosen:

1. FP8 / Q8_0 (8-bit)
2. Q6_K (6-bit)
3. Q5_K_M (5-bit)
4. Q4_K_M / AWQ-4bit (4-bit)
5. Q3_K_M (3.5 bpw effective)

The highest fitting rung is chosen because it preserves the most quality
subject to fitting at all. The trade-off is speed: fewer bits means less
traffic per token and a higher estimated tokens/s, so the ladder deliberately
spends speed to buy fidelity. If even 4-bit does not fit, the recommendation
says what is given up rather than silently moving down the ladder without
comment — and the strongest model excluded purely by capacity is named on the
answer card.

## A worked example

Rio-2.5-Open recommended for coding on an RTX 4090 (24 GB, 1008 GB/s), one
user, in the current `pick.json`:

- capability 83.3, coding axis 100.0 → score 83.3 + 0.35 × 16.7 = **89.1**
- footprint at 5-bit: 15.3 × 5/4 + 0.75 × 1 + 0.8 = **20.68 GiB**, under the
  0.92 × 24 = 22.08 GiB limit, so it fits in VRAM at Q5_K_M
- traffic at 5-bit: 1.6 × 5/4 = 2.0 GiB per token (it is an MoE, so the 0.42
  efficiency applies)
- est. speed: 1008 × 10^9 × 0.42 ÷ (2.0 × 2^30) = **197 tokens/s (estimate)**

Every input above is a field in `worth_running.json` or `pick.json`; nothing
is measured.

## What this page cannot tell you

- Whether the estimate matches your engine, kernel build, and driver. Real
  llama.cpp and vLLM numbers differ from a roofline in both directions.
- Time to first token, or how speed holds up as prompts and contexts grow
  past 8k.
- Whether a lab's published benchmark reproduces independently. Capability
  figures are vendor-published benchmarks, discounted and shrunk, not
  re-run here.
- How much quality a specific quant build loses on your workload. Retention
  is recorded per model where a measured build exists, not assumed.
- Anything about models outside the catalog, embedding or speech models, or
  hardware outside the preset grid.

## See also

- [Pick](/pick/) — the recommendations this method produces.
- `tools/pick_index.py` — the code; if this page and the code disagree, the
  code is what generated the numbers.
- `docs/37-decision-surface-spec.md` — the data contract (`pick.json` shape)
  this page describes.
