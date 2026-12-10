# 40 — UX audit: why the current site fails its user

> **Status: historical "before" audit.** This document was written against a
> snapshot taken before `/pick/`, `/hardware/`, `/engines/`, `/models/` and
> `/quants/` existed, which is why it records those routes as 404. It is kept
> because it is the clearest statement of the failure the decision surface was
> built to fix. **Read `docs/45-post-build-ux-check.md` for the state after the
> build** — several findings here (notably F1: routes missing, and F2: no
> recommendation language) are resolved, and two new ones were introduced and
> fixed in integration.

Status: **audit of the site as built, not of the plan**. The premise of this
document is that the site is failing. It does not grade intentions, specs, or
data that exists but is never shown to a visitor.

## Method (read this before quoting any number)

- Snapshot in time. The audit was run against a copy of `/opt/data/wt-pick`
  made on 2026-12-10 (evening UTC; `pick.json` itself is stamped
  `"generated": "2026-12-10"`). Other work streams were editing files
  concurrently, so this is a moment-in-time snapshot, not a stable release.
  A finding that says a route is missing means it was missing in this snapshot.
- Build. Copied to `/opt/data/wt-qa14` (equivalent of the brief's `rsync`
  command; `rsync` is not installed in this environment, so the copy was made
  with Python's `shutil.copytree`, excluding `node_modules`, `dist`, `.git`),
  symlinked `node_modules`, ran `node scripts/prebuild.mjs`, then
  `npx astro build`. Result: **11,195 pages built**. The `node_modules`
  symlink points at `/opt/data/inference-research/site/node_modules` (the
  path named in the brief lacks `@astrojs/sitemap` and cannot build).
  `npm run build` was not run, so the Pagefind index step was not executed;
  nothing in this audit depends on search-result quality.
- Serve and fetch. `dist/` was served on `http://127.0.0.1:41037` and every
  audited URL was fetched with `curl`/Python `urllib`. Word counts are
  visible-text words after stripping `script`/`style`/tags and HTML comments.
  One artifact to ignore: this local server mounts `dist/` at the root while
  the site's configured `base` is `/inference-research/`, so `_astro` asset
  URLs 404 locally. That is a local-serve artifact, not a site defect, and
  no finding relies on it.
- Scope. Pages fetched: `/`, `/worth/`, `/agentic/`, `/cost/`, `/compat/`,
  `/roofline/`, `/per-dollar/`, `/compare/`, `/search/`, plus `/pick/`,
  `/hardware/`, `/engines/`, `/models/` (all 404), `src/layouts/Base.astro`,
  `src/pages/index.astro`, and `site/public/joined/*.json`.

## The measurements, up front

| Question the brief asked | Measured answer |
|---|---|
| Clicks + words from homepage to one specific model+quant+engine answer | **Unreachable.** The shortest route that even contains the ingredients is `/` → `/worth/` (1 click), then set *Fits in* and *Users* (2 JS controls), then scan a 105-row page (5 pages). `/worth/` puts **773 words** before its first data row and has **7,996 words** in total. It still never yields the answer: its columns are Resident / Read-per-token / KV / Need / Quant-kept / Offload — no tokens/sec, no engine, no quant label per model. The complete answer for “RTX 4090, coding, solo” already exists in `pick.json` (see Finding 1) behind routes that return 404. |
| Homepage numbers with a unit and a source | 15 stat tiles + 5 status-bar numbers. **15/15 tiles have a noun label** (the record type), i.e. a trivial corpus-count unit. **0/20 numbers have a meaningful unit, a date, or a cited source** on the page. See Finding 6. |
| Pages with no “what to do next” | **9 of 9.** Every audited page ends with the same generated-data footer + type strip. None ends with a next action. See Finding 7. |
| Pages that state a recommendation at all | **0 of 9.** The word “recommend” occurs 0 times on every audited page; “you should run”, “top pick”, “best for”, “start with” also occur 0 times on every page. See Finding 2. |

## Findings, in priority order

### 1. The answer exists in the data and is unreachable on the site

- Evidence: `site/public/joined/pick.json` is present in this snapshot,
  `"generated": "2026-12-10"`, with **236 answers, every one containing
  exactly 3 results, each with model, quant label, estimated tok/s, engine,
  a `why`, and a `give_up`**. For `h: "nvidia-rtx-4090"`, `t: "coding"`,
  `u: "solo"` the first result is Rio-2.5-Open, `Q5_K_M`, `llama.cpp`,
  `est_tok_s: 197`, footprint 20.68 GiB, with
  `give_up: "Kimi-K3 scores 92.4 here but needs over 1 TB at 5 bit — it does not fit."`
  Fetched against the built site: `/pick/` → 404, `/hardware/` → 404,
  `/engines/` → 404, `/models/` → 404. `buy.json` and `engines.json` do not
  exist. No audited page links to `/pick/` (checked: the string `/pick/` is
  absent from all 9 pages' HTML). `docs/37-decision-surface-spec.md` §7
  acceptance criterion 2 requires reaching a specific recommendation from
  `/` in **two clicks**; the actual number is not “more than two”, it is
  **infinity on the built routes**.
- Why it hurts: a visitor with 24 GB and a coding task is handed a research
  corpus instead of the answer the project has already computed. Every other
  finding below is secondary to this one: the site's core promise is
  unfulfilled while the data to fulfil it sits in `public/joined/`.
- Fix: ship `/pick/` and `/pick/[slug]/` (spec §2, §5) rendering `pick.json`
  server-side, default selection pre-rendered with no submit step, and link
  it as the first nav item and the homepage's primary action. Until those
  routes exist, remove or qualify every page that implies an answer exists.

### 2. No page recommends anything

- Evidence: counts of recommendation language over visible text —
  `/`: recommend 0, “you should run” 0, “best for” 0, “start with” 0.
  `/worth/`: recommend 0. `/agentic/`: recommend 0. `/cost/`, `/compat/`,
  `/roofline/`, `/per-dollar/`, `/compare/`, `/search/`: recommend 0 on each.
  The homepage hero says “Find the model worth running.” and promises models
  “filtered to what actually fits your machine” — then names no model and
  asks nothing about the visitor's machine. `/worth/` opens “Models ranked
  by capability against what they actually need.” A ranking is not a
  recommendation: it does not say which row is *theirs*.
- Why it hurts: the arriving user has a decision to make (“what do I run?”).
  A site that will only rank, join, and describe forces the hardest step —
  turning evidence into a choice — back onto the person who came for help
  with exactly that step. Worse, the hero's wording (“Find the model worth
  running”) claims the site does the finding. It does not.
- Fix: every question-shaped page must state a specific model + quant +
  engine + estimated speed + trade-off above the fold (the `pick.json`
  result shape already has all five fields), or stop using finding/recommend
  language in headings and heroes.

### 3. Even the best available journey cannot produce model + quant + engine + speed

- Evidence: the `/worth/` table header is Model · Year · Worth now ·
  Active · Resident · Read/token · KV/user · Need · Quant kept · Offload ·
  Scheme · Bits · Quality kept · Where it runs (10 cells render per row in
  this snapshot). First data row, stripped: “VeriLoop E2 9 tests · GPQA
  Diamond 99.5 · AIME 2026 98.3 · SWE-bench Pro 97.8 · Terminal-Bench 2.1
  98 … 27.781B 13.9 GB 13.9 GB 0.5 GB 14.4 GB -0.8% GGUF —”. There is no
  tok/s column on `/worth/` or `/agentic/` (visible-text count of “tok/s”:
  0 on both; the only “estimate” hits on `/worth/` are benchmark names such
  as “AA Intelligence Index v4.3.2 (estimated, 4 loops)”). `/agentic/`
  likewise offers no speed, quant, or engine. To complete the join manually
  the user must also open `/compat/` (engine support), a model record, and
  `/roofline/` or `/cost/` (speed/cost) — four cross-page joins, each with
  its own filter vocabulary.
- Why it hurts: “at what quant, with what engine, at how many tokens per
  second, and what do I give up?” (spec §1) is the literal question. The
  current site answers none of its four parts on any single page, and the
  parts are scattered across pages with incompatible controls.
- Fix: the answer card must carry all four parts together (Finding 1's
  data already does). As an interim measure, at minimum add estimated tok/s
  and engine to `/worth/` rows; do not ship a “fits my machine” page whose
  rows cannot say how fast anything runs.

### 4. Defaults show a 24 GB visitor models that are 10–50× too large

- Evidence: `/agentic/`'s *Fits in* filter defaults to “anything” (options:
  anything, 16 GB, 24 GB, 32 GB, 48 GB, 80 GB, 128 GB; no option is marked
  selected in the HTML). Its first rows by weight are 280 GB, 13.9 GB,
  500 GB, 276 GB, 376.6 GB, 62.5 GB, 17.6 GB, 13.7 GB, 90 GB, 13.2 GB —
  **only 4 of the first 10, and 7 of the first 15, fit in 24 GB**.
  `/worth/`'s *Fits in* likewise defaults to “anything” (16/24/48/64/128 GB
  options). The homepage's primary button, “Agentic ranking →”, sends every
  visitor — including the coding user — to this unfiltered list.
- Why it hurts: the first thing a small-VRAM user learns is that the top of
  the list is mostly hardware fiction for them (a 1,390 GB model appears in
  the first screenful of `/agentic/`). Trust is spent before the user finds
  the filter that makes the page relevant, if they find it at all.
- Fix: default every fit filter to a stated, common VRAM class (spec §5
  already mandates a no-interaction default answer for `/pick/`), and make
  the homepage ask for VRAM/task before linking anywhere. Never open on
  “anything”.

### 5. Five of nine audited pages are empty shells without JavaScript

- Evidence: fetched HTML contains no data rows for the main tables —
  `/cost/`: “Loading cost data…” (the bundle fetches
  `/joined/cost_per_token.json`); `/compat/`: “Loading compatibility
  data…” and “Loading…” (fetches `compatibility.json`); `/roofline/`:
  “Loading…” twice (fetches `roofline.json`); `/per-dollar/`: “loading…”
  (its JS bundle fetches `joined/flops_per_dollar.json`);
  `/compare/`: 0 table rows in HTML (presets are links; the table is built
  after a runtime fetch). Only `/`, `/worth/`, and `/agentic/` render their
  substantive tables server-side.
- Why it hurts: a static site whose evidence pages are blank until a fetch
  completes cannot be shared meaningfully (a pasted link shows “Loading…”),
  cannot be indexed or quoted, fails outright with JS disabled or on a slow
  connection, and hides exactly the numbers a sceptical reader came to check.
  It also contradicts the site's own footer claim that every number traces
  to a record — the numbers are not in the page at all.
- Fix: render these tables at build time from the joined JSON (the loaders
  in spec §3.3 exist for this). Keep JS only for filtering/sorting already-
  rendered rows.

### 6. The homepage counts the corpus instead of helping the user

- Evidence: `/` is 276 visible words. Its only substantive numbers are the
  15 stat tiles — 236 Accelerators, 165 FLOP classes, 119 Inference
  engines, 109 Quantization formats, 75 Interconnect, 4,671 Benchmarks,
  480 Gotchas, 317 Where to buy, 15 Hosted inference APIs, 717 Models,
  294 Papers, 23 Compilers, 316 Metric exposures, 39 KV-cache efficiency,
  3,516 Sources — plus a status bar (10,830 verified · 97 contested ·
  140 draft · 25 deprecated · mean confidence 0.77, with 0.77 rendered
  twice: badge and adjacent text). Unit audit: 15/15 tiles carry a noun
  label, so the “unit” is “records of this type”; **0/15 tiles and 0/5
  status numbers carry a date (“as of”), a source citation, or a unit a
  user can act on** (GB, tok/s, $, users). The tiles link to type indexes,
  not to evidence. The “Decision docs” cards show the slug as meta
  (“01-hardware-selection”) instead of who or what question the doc serves.
  The footer then asserts: “Every number on this site traces to a record,
  and every record to the 3516 sources it was checked against.” — a claim
  the homepage's own numbers do not demonstrate.
- Why it hurts: corpus size is a fact about the project, not about the
  visitor's machine. A user deciding what to run learns nothing from
  “4,671 Benchmarks”, and the duplicated, undated 0.77 teaches them the
  numbers are decorative. The homepage spends its scarcest resource —
  first-screen attention — on inventory.
- Fix: replace the stat grid with the decision entry (task + VRAM + users);
  if corpus counts stay, demote them below the decision surface and give
  each a date and a provenance link that lands on evidence, not an index.

### 7. No page tells the user what to do next

- Evidence: page tails (last ~700 visible characters) for all nine pages
  end with the identical footer (“Generated from data/ by
  tools/build_site_data.py — 11,092 records, 0.77 mean confidence,
  contested 97 draft 140. Every number on this site traces to a record…”)
  followed by the record-type strip. `/cost/`'s last substantive sentence
  is “The join is computed by tools/cost_per_token.py — no numbers are
  hand-entered.” `/roofline/`'s is “The ridge computation is done by
  tools/build_joined_views.py…”. **0 of 9 pages end with a next-step
  section, a recommended action, or a link framed as “now check X”.**
  Relatedly, spec §2 requires each advanced view to carry a top banner —
  “Advanced view. Start at [Pick] if you want a recommendation rather than
  a table.” Measured: the phrases “advanced view” and any `/pick/` link
  are absent on all of `/worth/`, `/agentic/`, `/cost/`, `/compat/`,
  `/roofline/`, `/per-dollar/`.
- Why it hurts: a user who finishes `/compat/` knowing engine X supports
  family Y has been given a fact with no onward path; a user who finishes
  `/worth/` has no bridge to engine, speed, or cost. Dead ends convert a
  research site into a cul-de-sac, repeatedly.
- Fix: end every page with one explicit next step tied to what the page
  proved (“Now check whether llama.cpp supports this family → Compat”),
  and add the spec's advanced-view banner + Pick link to all six evidence
  views.

### 8. The methodology wall stands between the user and the first model

- Evidence: `/worth/` places **773 visible words** (nav included; ~700
  after the H1) before its first data row; `/agentic/` places 310. Before
  seeing a single model, the `/worth/` reader must absorb the Resident vs
  Read/token vs Need distinctions, then: “Worth now is not a raw average,
  and it is not a plain relative score either. Capability is moving fast
  enough that recency has to dominate, so it is applied twice…” — including
  age factors (2026-led 1.0, 2025-led 0.30, 2024-led 0.06, older 0; model
  multipliers 1.0 / 0.60 / 0.25 / 0.10 / 0.05 / 0.50-unknown) and a hardware
  fit tier table (24 GiB 100%, 48 GiB 95%, 80 GiB 92%, 160 GiB 82%,
  400 GiB 68%, beyond 55%). `/agentic/` similarly requires the shrink rule
  (K = 2.0, median 69.4) before row one. Each model cell then dumps every
  benchmark (“9 tests · GPQA Diamond 99.5 · AIME 2026 98.3 · …”) inline.
- Why it hurts: the people least able to evaluate a recency-weighted,
  shrunk, fit-multiplied score are first-time visitors with a practical
  question — and they are exactly who must decode it before reaching any
  answer. The explanation is good research writing placed where an answer
  belongs; nobody reads 700 words of caveat to earn a table row.
- Fix: put the answer/table first and the “How to read this” material
  after it (or behind a disclosure). Show one headline figure per model
  with its evidence count; move per-benchmark dumps into the model record.

### 9. Evidence views are dressed as front doors, and the reader must do the join

- Evidence: top nav (`Base.astro`) is Agentic · Worth · Cost · Compat,
  with Roofline, FLOPS-per-dollar, Graph, Docs, Compare, Search under
  “More” — no Pick, Hardware, Engines, or Models entries exist to promote.
  `/compat/` presents a 14-family × 8-engine matrix whose legend explains
  “? means no record states it — that is a real answer.” — honest, but it
  never says what *this* user should run. `/roofline/` derives the ridge
  point (1000 × TFLOPS ÷ GB/s) and states “That number decides which
  hardware property actually matters for each workload” — then leaves the
  deciding to the reader. `/per-dollar/` opens with ~250 words of trap
  warnings (“Cheap compute per dollar is the easiest number in this repo
  to get wrong…”) before any JS-loaded row. `/cost/` leads with “2,200x
  spread between the cheapest and most expensive option” but the HTML
  names neither the cheapest nor the recommended option.
- Why it hurts: these are corroborating views (spec §2 quite rightly keeps
  and demotes them), but presented in the nav with equal weight as entry
  points they teach the visitor that browsing matrices *is* the product.
  Each page is correct; the composition requires the reader to perform the
  cross-page join the project exists to perform.
- Fix: demote per spec §2 (banner + back-link), and give each evidence page
  one worked, named example that ends in an action (“so for a 24 GB coding
  box: …”), rather than a formula and a shrug.

### 10. Numbers that are wrong, duplicated, or stale in the chrome itself

- Evidence: (a) `<title>` on `/` is “inference-research · inference-research”
  — the layout appends “· inference-research” to a title prop that already
  is the site name. (b) `/search/` meta description: “Full-text search over
  all 2,000+ inference-research records” — the same page's footer and the
  build both say 11,092 records; the description understates the corpus by
  roughly 5×. (c) The homepage renders mean confidence 0.77 twice in the
  same status bar (badge + text). (d) **0 ISO dates appear in the visible
  text of any of the nine audited pages** (only an undated “Generated from
  data/ by…” line), so no number on the front-door pages can be checked
  for freshness; `/per-dollar/` is the sole page using “as of” (its listing
  dates), and even it shows none in server HTML because rows are JS-loaded.
- Why it hurts: chrome-level errors are what a careful reader notices
  first, and they license distrust of everything downstream. An undated
  “236 Accelerators” or “2,200x spread” cannot be weighed against a price
  observed last month.
- Fix: fix the title composition, regenerate the search description from
  `META.total`, render 0.77 once, and stamp every page with its data
  generation date next to its headline numbers.

### 11. Navigation duplicates itself and never asks the only question that matters

- Evidence: `Base.astro` renders the same four links (Agentic, Worth,
  Cost, Compat) twice per page — once in the desktop nav and again inside
  the “More” `<details>` as a second `<nav aria-label="Questions">` — so
  every page contains two identically-labelled navigation landmarks and
  the homepage contains its Agentic link four times (header ×2, hero
  button, question card). There is no skip link in `Base.astro`. Wider
  than nav: **no page asks for the visitor's hardware, task, or user
  count.** The homepage's four “Start from a question” cards
  (“Which model for agentic work?”, “Does it fit my machine?”, “What does
  serving cost?”, “Does engine X support model Y?”) each link to a generic
  table; none collects the machine the question depends on. The only input
  in the header is record search.
- Why it hurts: duplicated landmarks and a missing skip link are friction
  for keyboard and assistive-tech users on every page (spec §4 requires
  keyboard-only usability; this audit verified the DOM, not a browser run
  — see Limitations). The missing hardware question is worse: “Does it fit
  my machine?” is answered without ever learning the machine.
- Fix: one nav landmark, a skip link to `<main>`, and a hardware/task/users
  control as the homepage's first element (spec §5's default-selection
  rule is the pattern to copy).

### 12. Limits and caveats are buried, generic, or absent where the claim is made

- Evidence: spec §4 requires every new page to state its limits in one
  sentence. On the current pages, caveats live in “How to read this”
  sections *after* the tables (`/agentic/`, `/cost/`, `/roofline/`), or in
  the shared footer that says the same thing on every page regardless of
  what the page claims. The homepage hero — the strongest claim on the
  site, “filtered to what actually fits your machine” — carries no limit,
  no date, and no link to method. The one genuinely decision-shaped
  caveat in the data, `pick.json`'s “Tokens/s is a bandwidth estimate, not
  a measurement; expect ±30%…”, is rendered nowhere because `/pick/` does
  not exist.
- Why it hurts: a reader who acts on the hero or a headline number without
  scrolling to the footnotes is acting on an unqualified claim; a reader
  who does scroll meets boilerplate identical on a marketing page and a
  cost table. Caveats that are everywhere in general are nowhere in
  particular.
- Fix: one dated, page-specific limits sentence immediately under each
  headline claim (what the number is not, and when it was computed),
  before the table it qualifies.

## Limitations of this audit

- DOM/`curl` audit only: no browser rendering was exercised, so 380 px
  layout, visual hierarchy, focus order, and screen-reader behaviour were
  assessed from markup (landmarks, headings, controls), not observed.
  Findings 11's accessibility points should be confirmed in a browser pass.
- The Pagefind index was not built in this snapshot (`astro build` only),
  so search-result quality was not assessed; Finding 10(b) concerns the
  static meta description, which is present regardless.
- Counts are from the 2026-12-10 snapshot described under Method. If a
  stream lands `/pick/` tomorrow, Findings 1–4 must be re-measured, not
  assumed fixed.

## The three findings that matter most

1. **Finding 1 — the computed answer is shipped as data and withheld as
   pages.** `pick.json` already contains, for the exact
   hardware/task/users grid, a model + quant + engine + estimated speed +
   trade-off. `/pick/`, `/hardware/`, `/engines/`, and `/models/` all 404
   and nothing links to them. Until this is fixed, the site's central
   promise (“Find the model worth running”) is false.
2. **Finding 2 — no page recommends anything.** Zero occurrences of
   recommendation language on all nine audited pages; rankings and joins
   are offered where a choice was asked for. A user leaves with homework,
   not an answer.
3. **Findings 3 + 4 — the workaround journey fails twice:** it costs 773
   words before the first row on `/worth/` and still cannot yield speed,
   engine, or quant together; and its defaults (“anything” fit,
   top rows up to 1,390 GB) mislead the small-VRAM visitor from the first
   screen. Fixing the routes (Finding 1) without fixing defaults and
   answer-completeness would merely fail faster.
