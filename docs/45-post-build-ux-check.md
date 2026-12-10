# 45 — Post-build UX check: does a stranger get an answer?

The check `docs/40-ux-audit.md` asked for, run after the decision surface was
built and integrated. Method: read the built HTML with the client script disabled,
then with it enabled, at 1280px and 380px; click-count from `/` to a complete
recommendation. Findings are ordered by how much they cost a new visitor.

## What now works

- **The landing page answers "what do I run?" above the fold.** `/` opens with
  "What should you run on your own machine?" and three doors: *I have a GPU*,
  *I am buying hardware*, *I just want the best model for a task*. 389 words.
- **`/pick/` is complete without JavaScript.** The default answer (RTX 4090,
  coding, one user) is server-rendered: three cards with quant, engine,
  estimated tok/s, memory split, why it won, and what it gives up. One click
  from `/`, zero interactions, a full answer.
- **Every card names a trade-off.** `give_up` is generated from the ranking: it
  names the model that beat this one on the task axis and why it was excluded
  ("Kimi-K3 scores 92.4 here but needs over 1 TB at 5 bit"). This is the
  difference between a recommendation and a table.
- **One screen per question.** `/hardware/` (what to buy), `/engines/`,
  `/models/`, `/quants/`, `/method/` each answer their question in the opening
  paragraph instead of listing records.
- **`/models/` stays answer-first.** 1,199 words, six memory bands, three picks
  per band, each with quant/engine/speed/footprint and a record link.

## Findings

### G-1 `/quants/` and `/method/` were unreachable from navigation (fixed)

`/quants/` had **zero inbound links** in the built tree — a page answering
"which quant should I use?" that nothing pointed at. `/method/` was reachable
only from one hint line on `/pick/`. Both are now in the *More* menu, and the
quant label on every answer card links to `/quants/` with the title "how the
quant ladder works". A page nobody can reach does not exist, however good it is.

### G-2 The speed number outranks its provenance (accepted)

"~197 tok/s est." is the most prominent figure on a card and it is a roofline
estimate, not a measurement. The `est.` suffix plus the caveat above the list
are the only signals. Accepted: the number is why the reader is on the page, the
label appears on every instance, `/method/` is one click away, and a per-card
alert box trains people to ignore labels.

### G-3 Every buy card recommended the same model (fixed)

`buy.json` originally attached "the best two pick runs that fit" per option,
which resolved to Rio-2.5-Open on all 22 cards — true, and useless for choosing.
It now carries one run per task (coding, knowledge, agentic), so a card reads as
a capability profile.

### G-4 Buy recommendations included parts nobody can run (fixed)

The first pass surfaced a Huawei Ascend 310P, a Tenstorrent Wormhole and an
NVIDIA V100 SXM2 in budget bands. Two have no retail driver stack; the third is
a module needing a carrier board and chassis. `buy_plan.py` now excludes
non-retail vendors (8 rows) and SXM/OAM form factors (6 rows), and
`buy.json.counts` reports both buckets so the filter is visible, not silent.

### G-5 Choosing a preset is a three-dropdown chain (accepted)

Hardware → task → users. Keyboard-operable, URL updates so answers are
shareable, and it is dull. A "tell me your card" free-text field would be better
but needs a name resolver the data does not have; a bad fuzzy match is worse
than a dropdown.

### G-6 No comparison affordance on the results (open)

"This or the next one down?" requires opening two `/pick/<slug>/` pages or
scrolling between cards; `/compare/` exists for records but is not wired to
answers. Left open deliberately: results are already ranked and the honest
comparison is the `give_up` line, not a table.

### G-7 Deep-slug pages are thin (accepted)

84 `/pick/<hardware>-<task>/` pages exist so every answer is addressable and
shareable; most are three cards and a footer. That is the price of linkable
answers.

## Not verified

- Live-region behaviour on `/pick/<slug>/` when the form changes (static audit
  only, see `docs/43-a11y-audit.md`).
- Anything below 380px; 320px untested.
- 200% zoom.
