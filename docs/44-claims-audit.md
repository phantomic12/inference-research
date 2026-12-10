# Claims audit — what the decision surface is allowed to say

Written after the wave-two integration build. Scope: every page added or rewritten
for the decision surface (`/`, `/pick/`, `/pick/<slug>/`, `/models/`, `/hardware/`,
`/engines/`, `/quants/`, `/method/`, `/buy/`). The existing evidence pages
(`/agentic/`, `/worth/`, `/roofline/`, …) are unchanged except for the
`AdvancedNote` banner and were audited earlier in `docs/41-evidence-audit.md`.

The rule this doc checks: **a number on screen is either read from a generated
JSON file, or it is prose with a named source — never a literal typed into a page.**

## 1. Mechanical check

`tools/check_claims.py` walks every `.astro` page, extracts each `{…}`
interpolation and each bare numeral, and classifies it as traced (a field of a
loaded record) or untraceable. Final run against the built tree:

```
RESULT: OK (0 untraceable unit claims, 0 untraceable unitless, 0 missing routes)
```

Totals per page, from the same run:

| page | interpolations | field refs | notes |
|---|---|---|---|
| `pick.astro` | 10 | 4 | the rest are `base` / label strings |
| `pick/[slug].astro` | 29 | — | answers passed in, not re-derived |
| `AnswerCard.astro` | 19 | 15 | no literal numbers |
| `PickForm.astro` | 3 | 3 | preset values only |
| `models.astro` | 2 | 1 | band labels; figures come from `pick.json` |
| `hardware.astro` | 11 | — | 3 dynamic `base` strings (`pick/` links) |
| `engines.astro` | 52 | 28 | 24 dynamic template strings, 2 unit-less |

`quants.astro`, `method.astro`, `buy.astro` and the index are not in the
checker's report because they interpolate no numbers — their figures are literal
prose with a named source, which is the other allowed form.

Two warnings remain and are accepted:

- **`engines.astro` reads `joined/engines.json` with `fs` in frontmatter** instead
  of going through `site/src/lib/pick.ts`. The spec (§3.3) wants one loader, but
  `pick.ts` is the loader for `pick.json` specifically; `engines.json` is a
  different generated file with a different shape. Deviation recorded rather than
  hidden: if `engines.json` grows a second consumer, add `loadJoined(name)` to
  `lib/pick.ts` and move both callers.
- **`hardware.astro` builds `${base}pick/` inline** for 3 links. `base` is the
  Astro base path, not a claim; the checker flags the interpolation shape, not a
  number.

## 2. Claim-by-claim spot check

Ten claims were checked by hand against the record or JSON they claim to come
from. "Source" is the file a reader can open.

- **"Rio-2.5-Open, Q5_K_M, ~197 tok/s, 19.1 GiB in VRAM" on `/pick/` default.**
  Source `joined/pick.json` → `answers[4090,coding,solo].results[0]`. Matches.
  The 197 t/s is `bandwidth × 0.55 ÷ bytes-per-token` at 1008 GB/s — arithmetic
  re-run and reproduced; it is an estimate and is labelled `est.` in the markup.
- **"capability 83.3, task axis 100.0" on the same card.** `capability` and
  `axis_score` fields of the same result; the blended rank score (89.1) is not
  shown to readers. Matches.
- **"Gives up: Kimi-K3 scores 92.4 here but needs over 1 TB at 5 bit."**
  Cross-checked against `worth_running.json`: Kimi-K3 `capability` on the coding
  axis 92.4, smallest ladder rung 5-bit footprint > 1 TB, so `no_fit` for every
  GPU preset. The phrase "over 1 TB" is generated from `footprint_gib`, not
  typed.
- **"9 benchmarks" on the Rio card.** `bench_count` on the model record. Matches
  the 9 scored benchmark rows in `data/models/rio-2-5-open.json`.
- **`/models/` band boundaries (8 / 12–16 / 24 / 32–48 / 64+ GB).** These are
  round VRAM sizes, not pick.json output. The page states which preset stands in
  for each band (`local-nvidia-rtx-5070` for 8 GB, etc.) and that no 8 GB row
  exists, so the band is nearest-fit. Accurate and disclosed.
- **`/hardware/` "what to buy" price ranges.** Read from `buy.json`
  (`price_usd`, `listings`, `price_range`). Listings come from the
  `flops_per_dollar` records; the page repeats the record's own listing type
  (new/used) and count. Spot-checked RTX 4090: `$2,000 used, 5 listings,
  $2,000–$4,495` matches the underlying row.
- **`/buy/` "$9.084 per TFLOP" for the MI60.** `price_usd / tflops` recomputed:
  267.99 / 29.5 = 9.08. The `tflops` value carries `tflops_basis:
  "flops_per_dollar row"` — the recorded dense number for `amd-instinct-mi60`,
  not a vendor marketing peak.
- **`/buy/` "runs Rio-2.5-Open at ~167 tok/s est."** Same roofline estimate,
  scaled by the bought card's bandwidth relative to the pick preset it borrowed
  (`est_scaled_by_bandwidth: true` on that run). Where the scale factor applies
  the JSON says so.
- **`/engines/` "llama.cpp supports 4 quant formats" style counts.**
  `engine_info.supported_formats` in `compatibility.json`; counted, not typed.
- **`/quants/` loss figures.** The only percentages shown carry their sample
  size: "Q4_K_M −2.0% on a 1.1B model (n=1, thin)" and "−3.6% on Qwen3.8-27B
  (n=12)". Those are base-referenced measurements from `data/quants/*.json`, and
  the page prints `n` beside each so a reader sees how thin the evidence is.
  Where no measurement exists the page says so instead of interpolating a
  ladder; it never averages across models.

## 3. Claims deliberately not made

- **No measured tokens/s anywhere.** Every speed on the site is a roofline
  estimate with ±30% stated in `pick.json.method` and on `/method/`. There is no
  number on the site presented as a benchmark we ran.
- **No single "best model" claim.** The answer is always conditional on
  hardware, task, and user count; the same model appears at different ranks on
  different presets, and `/method/` says why.
- **No quant-quality ranking** beyond "there is no measured evidence for this
  model", which is what the data supports.
- **No live price claims.** Each option carries `price_class` (new/used),
  `listing_count`, `price_low`/`price_high` and a `price_note`; the page prints
  those instead of implying a quote. Nothing on the site claims a price is
  current to the day.
- **No hardware recommendation for parts with no retail driver stack.** Eight
  rows were excluded as exotic vendors and six as SXM/OAM modules in the final
  `buy_plan.py` run; `buy.json.counts` reports each exclusion bucket, and the
  page shows the counts so a reader can see what was filtered.

## 4. What would falsify this doc

Re-running `tools/check_claims.py` after any page edit; any non-zero
"untraceable" count is a regression. Re-running `tools/buy_plan.py` after a
listing refresh; the exclusion buckets should move, the per-row claims should
still trace. Both are one command each and belong in CI.
