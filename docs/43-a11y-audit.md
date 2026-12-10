# Accessibility audit — keyboard, contrast, 380px, heading order

Scope: source-only audit (no build) of `site/src/styles/global.css`,
`site/src/components/PickForm.astro`, `site/src/layouts/Base.astro`,
plus targeted greps of `site/src/pages/index.astro`,
`site/src/pages/pick/[slug].astro`, and the table wrappers in
`worth.astro` / `agentic.astro` / `cost.astro` / `compat.astro` /
`roofline.astro` / `per-dollar.astro`.

`site/src/pages/pick.astro` does not exist. The pick route is
`site/src/pages/pick/[slug].astro`. Per brief, this audit covers
PickForm in place of a `pick.astro` page audit; the slug page's
heading outline was checked by grep only (see F-14), and its results
region could not be audited from the files read (see "Not verified").

Severity ranking is by user impact, not by ease of fix.

## Contrast ratios (computed)

Formula (WCAG 2.x relative luminance): for each sRGB channel
`c = value/255`, linearise as `c/12.92` if `c <= 0.03928`, else
`((c+0.055)/1.055)^2.4`; then
`L = 0.2126·R + 0.7152·G + 0.0722·B`, and
`ratio = (Llighter + 0.05) / (Ldarker + 0.05)`.

Worked examples:

- Light `--fg-dim` `#57606a` on `--bg` `#ffffff`
  (global.css:53, :45): sRGB (0.341, 0.376, 0.416) → linear
  (0.0953, 0.1170, 0.1441) → `L = 0.2126·0.0953 + 0.7152·0.1170 +
  0.0722·0.1441 = 0.1143`. White `L = 1.0000`.
  Ratio `= 1.0500 / 0.1643 = 6.39:1`.
- Dark `--accent` `#58a6ff` on `--bg` `#0d1117`
  (global.css:100, :89): sRGB (0.345, 0.651, 1.000) → linear
  (0.0976, 0.3813, 1.0000) → `L = 0.2126·0.0976 + 0.7152·0.3813 +
  0.0722·1.0000 = 0.3657`. `#0d1117` linearises to `L = 0.0055`.
  Ratio `= 0.4157 / 0.0555 = 7.49:1`.

All pairs computed the same way from the hex values in global.css:

| Pair | Foreground L | Background L | Ratio | AA normal (4.5:1) | AA large (3:1) | AAA (7:1) |
|---|---|---|---|---|---|---|
| Light `--fg-dim #57606a` on `--bg #ffffff` | 0.1143 | 1.0000 | **6.39:1** | Pass | Pass | Fail |
| Light `--accent #0969da` on `--bg #ffffff` | 0.1522 | 1.0000 | **5.19:1** | Pass | Pass | Fail |
| Light `--fg-faint #8b949e` on `--bg #ffffff` | 0.2914 | 1.0000 | **3.08:1** | **Fail** | Pass (barely) | Fail |
| Light `--fg-dim #57606a` on `--bg-raised #f6f8fa` | 0.1143 | 0.9363 | **6.00:1** | Pass | Pass | Fail |
| Light `--accent-dim #0550ae` on `--bg #ffffff` | 0.0883 | 1.0000 | **7.59:1** | Pass | Pass | Pass |
| Dark `--fg-dim #8b949e` on `--bg #0d1117` | 0.2914 | 0.0055 | **6.15:1** | Pass | Pass | Fail |
| Dark `--accent #58a6ff` on `--bg #0d1117` | 0.3657 | 0.0055 | **7.49:1** | Pass | Pass | Pass |
| Dark `--fg-faint #6e7781` on `--bg #0d1117` | 0.1809 | 0.0055 | **4.16:1** | **Fail** | Pass | Fail |
| Dark `--fg-dim #8b949e` on `--bg-raised #161b22` | 0.2914 | 0.0107 | **5.62:1** | Pass | Pass | Fail |
| Dark `--accent-dim #1f6feb` on `--bg #0d1117` | 0.1766 | 0.0055 | **4.08:1** | Fail as text | Pass | Fail |

Pass thresholds: WCAG 1.4.3 (AA) 4.5:1 normal text, 3:1 large text
(≥18pt / ≥14pt bold); 1.4.6 (AAA) 7:1 / 4.5:1; 1.4.11 (AA non-text,
focus outlines and control boundaries) 3:1 against adjacent colours.

Bottom line: `--fg-dim` and `--accent` pass AA for normal text in
both themes. `--fg-faint` fails AA for normal text in both themes
and is used for real content (see F-03). `--accent-dim` in dark
mode fails AA as text (4.08:1) but passes the 3:1 non-text floor
where it is used as a focus outline.

---

## Findings, ranked by user impact

### F-01 — No global `:focus-visible` style; most interactive elements rely on the UA outline
- Where: `global.css` — the only `:focus` rules in the stylesheet are
  `global.css:330` (`.searchbox input:focus`), `global.css:354-358`
  (`.search-results li a:focus`) and `global.css:578`
  (`.control select:focus, .control input:focus`). PickForm adds its
  own `:focus-visible` rules (`PickForm.astro:185-188`, `:199-202`,
  `:250-254`), which is why the pick form is fine.
- What breaks: links (`a`, `global.css:207`), `.theme-toggle`
  (`global.css:382-399`), the nav `summary` (`global.css:273-288`),
  `.chip` buttons (`global.css:582-593`), `.stat`, `.doccard`,
  `.model-chip`, `a.tag` have no authored focus style. Visibility
  depends entirely on the browser default outline, which is thin,
  UA-dependent, and on dark backgrounds frequently close to the
  `--bg` colour. `global.css:207` also removes the link underline,
  so a keyboard user tabbing through nav/cards gets, at best, a
  faint default ring. Keyboard-only users cannot reliably tell
  where they are on most pages.
- WCAG: 2.4.7 Focus Visible (AA); 1.4.11 Non-text Contrast (AA,
  3:1 against adjacent colours); 2.4.13 Focus Appearance (AAA).
- Fix: add one global rule, e.g.
  `:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }`
  covering links, buttons, summary and chips; keep the PickForm
  card-level rules. Verify the indicator reaches 3:1 against both
  `--bg` and `--bg-raised` in light (5.19:1, pass) and dark (7.49:1,
  pass) themes — `--accent` satisfies this in both.

### F-02 — Search-result links suppress the focus outline (`outline: none`)
- Where: `global.css:354-358` —
  `.search-results li a:hover, .search-results li a:focus { background: var(--bg-hover); text-decoration: none; outline: none; }`.
- What breaks: on keyboard focus the only change is a background
  tint (`--bg-hover`, a small step from `--bg-raised`). There is no
  outline and no border change, so the focused result is easy to
  miss, especially the first/only result. This is the one place in
  the stylesheet that actively removes the indicator.
- WCAG: 2.4.7 Focus Visible (AA); 1.4.11 Non-text Contrast (AA).
- Fix: drop `outline: none` here and let the global `:focus-visible`
  rule (F-01) apply, or add an explicit 2px `--accent` outline;
  keep the background change as a supplement, not the sole signal.

### F-03 — `--fg-faint` fails AA contrast in both themes and carries real content
- Where: tokens `global.css:54` (light `#8b949e`, 3.08:1) and
  `global.css:98` (dark `#6e7781`, 4.16:1). Used at, among others:
  `.hint` (`global.css:429`), control labels `.control > label`
  (`global.css:560-566`), search placeholder (`global.css:329`),
  `.sr-meta` (`global.css:360-369`), `caption`
  (`global.css:705`), `.breadcrumb` (`global.css:410-416`),
  `.row-id` (`global.css:538`), `.doccard .m` (`global.css:756`),
  `.stat.provenance .n` (`global.css:742`), `.auth`-adjacent meta.
- What breaks: 3.08:1 (light) and 4.16:1 (dark) are below the
  4.5:1 AA floor for normal text. These are not decorative: form
  labels, hints, captions and provenance counts are read by
  low-vision users. Every such string effectively excludes users
  who need AA contrast.
- WCAG: 1.4.3 Contrast (Minimum) (AA); also affects 1.4.6 (AAA).
- Fix: darken light `--fg-faint` (and lighten dark `--fg-faint`)
  until both reach ≥4.5:1 on `--bg` and `--bg-raised` — as a guide,
  light needs a value on the order of `#5f6b76`-`#67707a` on white,
  dark needs roughly `#9aa5b1` on `#0d1117`; recompute before
  shipping. Alternatively demote `--fg-faint` to purely decorative
  use and move labels/hints/captions to `--fg-dim` (6.39:1 light /
  6.15:1 dark, both pass AA). Do not leave form labels on
  `--fg-faint` (global.css:564).
  Note: placeholder text (`global.css:329`) is the least severe
  instance but still text; fixing the token fixes it too.

### F-04 — Horizontally scrolling table regions are not keyboard-focusable
- Where: `.table-scroll` (`global.css:699`, `overflow-x: auto`),
  `.cost-table-wrap` (`global.css:803`), `.compat-matrix-wrap`
  (`global.css:827`), `.compare-grid` (`global.css:708`). Wrappers
  are correctly present around the tables in agentic (`agentic.astro:139-140`),
  cost (`cost.astro:61-62`), compat (`compat.astro:53-54`) and
  roofline (`roofline.astro:57-58`, `:81-82`) — so the page does not
  overflow at 380px — but none of the scroll containers has
  `tabindex="0"` or a `role`/`aria-label` in the CSS or (from the
  grep) the markup.
- What breaks: at 380px the compat matrix (cells `min-width: 5rem`,
  `global.css:829`) and cost/roofline tables scroll; a keyboard-only
  user tabs through the links inside but cannot scroll the region
  itself to reach off-screen columns, and gets no announcement that
  the region scrolls. Sighted keyboard users are stranded;
  screen-reader users hear table content cell-by-cell but a sighted
  keyboard user cannot bring hidden columns into view.
- WCAG: 2.1.1 Keyboard (A); 2.4.7 Focus Visible (AA, the region's
  focus must be visible); 4.1.3 Status Messages in spirit for the
  missing "scrollable region" announcement.
- Fix: `tabindex="0"` plus `role="region"` and an `aria-label`
  (e.g. "Compatibility matrix, scroll horizontally") on each wrapper,
  with a `:focus-visible` outline so the focused region is visible.

### F-05 — per-dollar tables are not wrapped in a scroll container and will overflow at 380px
- Where: `per-dollar.astro:73`, `:98`, `:180` (`<table class="pd-table">`,
  `.pd-list-table`); styles `per-dollar.astro:248-257`
  (`.pd-table { width: 100% }`, `th { white-space: nowrap }`) plus
  global `td.num, th.num { white-space: nowrap }` (`global.css:704`).
  No `table-scroll` / `overflow-x` wrapper appears in this file,
  unlike agentic/cost/compat/roofline.
- What breaks: `white-space: nowrap` numeric/header cells set a
  minimum content width above 380px; with `width: 100%` and no
  scroll wrapper the table either clips cells or forces horizontal
  page scroll at phone widths — exactly what the spec §4 bar
  ("usable at 380px") forbids.
- WCAG: 1.4.10 Reflow (AA) — content must not require two-dimensional
  scrolling at 320 CSS px width (380px target here); 1.3.1 in
  consequence (clipped header text).
- Fix: wrap each `pd-table`/`pd-list-table` in `.table-scroll`
  (already defined, `global.css:699`) and apply the F-04
  focusable-region treatment.

### F-06 — Search box is a `listbox` in name only; combobox pattern incomplete
- Where: `Base.astro:72-84` — input has `aria-controls="sr"`,
  `aria-expanded="false"` and the results div has `role="listbox"`,
  `aria-label="Search results"`. Results are rendered as
  `<ol><li><a>` (`Base.astro:193-211`); there is no `role="option"`,
  no `aria-activedescendant`, and no arrow-key navigation — Tab is
  the only way into results, and Escape blurs the input
  (`Base.astro:230-233`), discarding the user's place rather than
  returning focus predictably.
- What breaks: screen readers announce a listbox whose children are
  links/list items — a broken contract. Keyboard users must Tab
  through up to 14 results; there is no type-ahead/arrow pattern the
  `aria-expanded` attribute promises. Escape-to-blur moves focus to
  `<body>`, so the next Tab restarts at the top of the page.
- WCAG: 4.1.2 Name Role Value (A); 2.1.1 Keyboard (A, operable but
  undiscoverable pattern); 2.4.3 Focus Order (A) on Escape.
- Fix: either implement the combobox pattern properly
  (`role="combobox"`/`aria-expanded`/`aria-controls` on the input,
  `role="listbox"`/`role="option"` + `aria-activedescendant` and
  ↑/↓/Home/End handling), or drop `role="listbox"` and expose the
  panel as a plain labelled region (`role="region"`,
  `aria-label="Search results"`) with ordinary tabbable links.
  Escape should close the panel and keep/return focus to the input.

### F-07 — Theme toggle does not expose its state
- Where: `Base.astro:85` —
  `<button class="theme-toggle" id="theme-toggle" type="button" aria-label="Toggle light/dark theme" title="Toggle light/dark theme">◐</button>`;
  script at `Base.astro:136-153` flips `data-theme` without updating
  any ARIA state.
- What breaks: the accessible name is constant, so a screen-reader
  user cannot tell whether dark or light is currently active, nor
  what activating the button will select. The `◐` glyph is the
  visible state cue, which is meaningless to AT.
- WCAG: 4.1.2 Name Role Value (A); 1.3.1 Info and Relationships (A).
- Fix: add `aria-pressed` (true = dark) updated in the click handler,
  or swap the `aria-label` between "Switch to dark theme" /
  "Switch to light theme". Wrap the `◐` in `aria-hidden="true"`
  so it is not separately announced.

### F-08 — Masthead search input has no visible label; accessible name does not contain the visible text
- Where: `Base.astro:73-82` — no `<label>`; `aria-label="Search all records"`
  while the placeholder (the only visible prompt) reads
  `Search ${total} records…  /` (`Base.astro:76`).
- What breaks: voice-control users who say the visible words
  ("Search 1,234 records") do not match the accessible name
  ("Search all records"). The `/` hint is placeholder-only and
  disappears on input.
- WCAG: 2.5.3 Label in Name (A); 1.3.1 Info and Relationships (A);
  3.3.2 Labels or Instructions (A).
- Fix: add a visually present (or visually-hidden but permanent, not
  placeholder-only) label whose text is the accessible name, e.g.
  `aria-label="Search all records"` plus a visible hint outside the
  input; keep placeholder as supplementary example text only.

### F-09 — `/` keyboard shortcut has no opt-out and an incomplete guard
- Where: `Base.astro:223-229` — fires on `ke.key === '/'` when
  `document.activeElement?.tagName !== 'INPUT'`.
- What breaks: the guard excludes inputs only — not `TEXTAREA`,
  `SELECT`, or `contenteditable` — and a single-character shortcut
  that fires on keypress cannot be turned off or remapped. Typing
  `/` in any other editable context hijacks the character and moves
  focus.
- WCAG: 2.1.4 Character Key Shortcuts (A).
- Fix: remap to a modified key (e.g. `Ctrl+/` or `Alt+/`), or extend
  the guard to `INPUT, TEXTAREA, SELECT, [contenteditable]` and
  provide a visible way to disable it. At minimum, do not intercept
  the keystroke when focus is in an editable element.

### F-10 — PickForm radio blurbs are inside the label, so the description is read twice
- Where: `PickForm.astro:84-96` — each radio has
  `aria-describedby="pick-task-{id}-blurb"` while the same blurb
  `<span>` sits inside the associated `<label for>` (`PickForm.astro:93-96`),
  and the label also contains the task name span.
- What breaks: a screen reader computes the radio's accessible name
  from the whole label (name + blurb) and then reads the blurb again
  as the description. Users hear every blurb twice per radio, and
  the name/description boundary the author intended is lost. The
  labels themselves are correctly bound (`for`/`id` at
  `PickForm.astro:86,93`), the fieldset/legend grouping is correct
  (`PickForm.astro:79-80`), and both selects have bound labels
  (`PickForm.astro:104-105`, `:117-118`) — this is a naming-quality
  defect, not a missing-label defect.
- WCAG: 1.3.1 Info and Relationships (A); 4.1.2 Name Role Value (A);
  2.5.3 Label in Name (A) — the visible label text and the computed
  name no longer align cleanly.
- Fix: move the blurb span outside the `<label>` (keep the
  `aria-describedby` pointing at it), or drop `aria-describedby`
  and let the label carry name+blurb once. Keep `id`/`for` as-is.

### F-11 — "More" menu: native and keyboard-operable, but no Escape/outside-close and no expanded state
- Where: `Base.astro:86-109` (`<details class="nav-more"><summary>More</summary>…`),
  styles `global.css:271-303`.
- What is right: `<details>/<summary>` is natively focusable and
  toggles with Enter/Space; the disclosure marker is replaced by a
  bordered button-like summary (`global.css:273-288`), min-height
  44px. The duplicated mobile nav (`Base.astro:89-95`) is
  `display:none` on desktop (`global.css:269`, `:303`) and the
  desktop nav is hidden ≤48rem (`global.css:871`), so only one copy
  is in the tab order / accessibility tree per viewport — no
  duplicate-link trap. `aria-current="page"` is correctly emitted
  only on the matching link in each nav (`Base.astro:66-70`,
  `:90-94`, `:97-106`), and styled distinctly (`global.css:266`).
- What breaks: (a) nothing closes the menu — no Escape handler, no
  click-outside close; a keyboard user who opens "More" and tabs
  past it leaves an absolutely-positioned panel (`global.css:289-300`)
  floating over content, and following links may be obscured by it.
  (b) Expanded/collapsed state depends on UA exposure of `details`;
  there is no authored `aria-expanded` to guarantee it. (c) On the
  pick page both nav copies carry `aria-current="page"` in the DOM;
  only CSS keeps one out of the accessibility tree, so if the
  breakpoint CSS fails there are two current-page markers.
- WCAG: 2.1.1 Keyboard (A, operable but no dismiss path);
  2.4.7 Focus Visible (AA, panel can obscure the focused element);
  4.1.2 Name Role Value (A, expanded state, current-page uniqueness).
- Fix: add a small script — Escape closes and returns focus to
  `summary`, click/focus outside closes; add `aria-expanded` synced
  to the `open` attribute (or verify UA exposure and document it).
  Keep the duplicated-nav pattern only while the breakpoint hiding
  is guaranteed; alternatively render the mobile links once and
  restyle, so `aria-current` exists exactly once in the DOM.

### F-12 — `prefers-reduced-motion` rule is incomplete (currently harmless, fragile)
- Where: `global.css:886` —
  `@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }`.
- What breaks: it suppresses transitions only. Animations and
  smooth scrolling are not covered. In the audited stylesheet no
  `animation:` or `scroll-behavior` declarations exist (grep found
  only this rule), so there is currently nothing to animate — but
  the first future animation anywhere in the site will silently
  ignore the user's motion preference.
- WCAG: 2.3.3 Animation from Interactions (AAA); 2.2.2 Pause, Stop,
  Hide (A) for any non-essential animation added later.
- Fix: extend to
  `*, *::before, *::after { transition: none !important; animation: none !important; scroll-behavior: auto !important; }`
  inside the existing media query.

### F-13 — Bare tables outside a scroll wrapper can force page-level overflow (prose/docs)
- Where: `.prose table { margin: … }` (`global.css:783`) with no
  `overflow-x` wrapper; global `table { width: 100% }`
  (`global.css:700`) and `td.num/th.num { white-space: nowrap }`
  (`global.css:704`).
- What breaks: any prose/docs table whose nowrap numeric columns
  exceed the viewport has no container to scroll within, so at
  380px the page itself scrolls sideways or cells clip. The
  list/detail pages that use `.table-scroll` are protected; prose
  tables are not.
- WCAG: 1.4.10 Reflow (AA).
- Fix: wrap prose tables in `.table-scroll` (with the F-04
  focusable-region treatment) at the markup level, or add a
  `:has()`-free CSS guarantee that `.prose table` sits in a
  horizontal scroll container.

### F-14 — Heading-order risks in reusable components (panel `h3`, neighbourhood `h4`)
- Where: `.panel > h3` (`global.css:618-631`), `.nb-group > h4`
  (`global.css:793-798`), `.family-group h3` (`global.css:842`).
  Verified outlines: `index.astro` — single `h1` at `index.astro:44`,
  `h2` at `:52`, `:70`, `:101`, `:129`, no skips. `pick/[slug].astro`
  (grep) — `h1` at `:184`, `h2` at `:236`, `:267`, `:302`, no skips.
  PickForm itself uses no headings (legend, not heading — correct).
- What breaks: nothing in the verified pages. But a `.panel`
  rendered before any `h2`, or a `.nb-group` `h4` rendered without a
  preceding `h3`, would skip a level. These classes make that easy
  to do accidentally on future/detail pages.
- WCAG: 1.3.1 Info and Relationships (A); 2.4.6 Headings and Labels (AA).
- Fix: document the required context in CSS comments (panel `h3`
  only under an `h2`; nb-group `h4` only under an `h3`), or demote
  the component headings to styled `<p>`/`<div>` where the page
  outline does not support them. Verify on each detail page that
  uses `.panel`.

### F-15 — Minor: chip targets below 44px; link colour carries meaning with thin margin
- Where: `.chip` (`global.css:582-593`, padding `--space-1/--space-2`,
  `--text-sm`) renders well under 44px tall; links coloured only
  (`global.css:207-208`, underline on hover only).
- What breaks: chips pass WCAG 2.2 AA target size (2.5.8, 24×24px)
  but fail the AAA 44px target (2.5.5). Inline links rely on colour:
  light `--accent` vs surrounding `--fg` text is only a ~3:1
  distinction, near the 1.4.1 exemption threshold ("links identified
  by colour alone need ≥3:1 against adjacent text plus a non-colour
  cue on hover/focus"). Hover underline exists (`global.css:208`);
  keyboard focus cue depends on F-01 being fixed.
- WCAG: 2.5.8 Target Size (Minimum) (AA — pass); 2.5.5 Target Size
  (AAA — fail); 1.4.1 Use of Color (A — marginal pass).
- Fix: give `.chip` `min-height: 44px` where they are primary
  controls; once F-01 lands, links gain a focus cue and the colour-
  alone risk drops. Consider underlining links in running prose.

---

## Checks that pass (no action)

- PickForm labelling and grouping: every control has a bound label —
  radios `PickForm.astro:86,93` inside `fieldset`/`legend`
  (`PickForm.astro:79-80`), hardware select label
  `PickForm.astro:104-105`, users select label
  `PickForm.astro:117-118`. Form itself labelled
  `PickForm.astro:78`. (Blurb duplication is F-10, not a missing label.)
- PickForm focus: `:focus-visible` styles on the whole option card
  (`PickForm.astro:184-188`), the radio (`PickForm.astro:199-202`)
  and both selects (`PickForm.astro:250-254`); checked state is not
  colour alone — it thickens the border and the native radio state
  carries the semantics (`PickForm.astro:177-182`).
- PickForm at 380px: `@media (max-width: 38rem)` stacks options and
  selects full-width (`PickForm.astro:256-271`); `min-width: 0`
  throughout (`PickForm.astro:131,143,164,206,227,233`); selects and
  options meet 44px height (`PickForm.astro:165,240`).
- Global controls at 380px: `@media (max-width: 48rem)` makes
  `.control` full-width and inputs `width: 100%; min-width: 0`
  (`global.css:878-880`), undoing the desktop `min-width: 9rem/15rem`
  (`global.css:575,577`); controls become non-sticky
  (`global.css:883`).
- Contrast AA: `--fg-dim` 6.39:1 light / 6.15:1 dark and `--accent`
  5.19:1 light / 7.49:1 dark on `--bg` all pass AA for normal text
  (see table). Status is never colour alone — each status carries
  an icon glyph and a text label (`global.css:446-453`), matching
  the stated design principle.
- Nav keyboard operation: `details/summary` toggles with
  Enter/Space without script (`Base.astro:86-87`); summary is
  button-sized (44px, `global.css:277`). `aria-current="page"` set
  only on the active link per nav (`Base.astro:66-70,97-106`),
  visually reinforced (`global.css:266`).
- Heading order on verified pages: `index.astro` (`h1:44` → `h2:52,70,101,129`)
  and `pick/[slug].astro` (`h1:184` → `h2:236,267,302`) have no
  skipped levels (F-14 covers reusable-component risk).
- Tables that are wrapped do not overflow the page at 380px:
  agentic/cost (`cost-table-wrap`), compat (`compat-matrix-wrap`),
  roofline (`table-scroll`) — see F-04 for the remaining
  keyboard-scrollability gap.
- Images/icons in audited files: no `<img>` or inline `<svg>` in
  `Base.astro`, `PickForm.astro`, or `index.astro` (grep), so no
  missing-alt defects in scope. The brand link text includes the
  `/` caret character (`Base.astro:64`) but its purpose remains
  clear. Status glyphs are CSS-generated alongside text labels
  (see above); `.banner-icon` spans should be `aria-hidden="true"`
  wherever markup uses them — not verifiable from CSS alone.

## Not verified (out of read scope)

- The pick results region (`pick/[slug].astro` beyond its headings):
  whether result updates are announced (`aria-live`) and whether
  result cards are keyboard-reachable once rendered client-side.
  Recommend a follow-up pass once the slug page settles; if results
  re-render on every change without a live region, that is a
  4.1.3 Status Messages (AA) defect.
- `site/src/pages/worth/` subdirectory markup (only `worth.astro`
  was grepped; it contains no `<table>`).
- `calc.statusbar`/hint text instances on other pages, and
  `.panel`/`.nb-group` heading contexts on detail pages (F-14).

---

## Ranked shortlist (fix in this order)

1. **F-01 + F-02 — Focus visibility everywhere.** Add global
   `:focus-visible` (links, buttons, `summary`, chips, cards) and
   remove `outline: none` from search-result links. Without this,
   keyboard users are effectively blind on most pages. (2.4.7, 1.4.11)
2. **F-03 — `--fg-faint` contrast.** 3.08:1 light / 4.16:1 dark fails
   AA for the labels, hints and captions that carry real content.
   Retoken or move content to `--fg-dim`. (1.4.3)
3. **F-05 + F-13 — Unwrapped tables overflow at 380px.** Wrap
   per-dollar tables and prose tables in `.table-scroll`. (1.4.10)
4. **F-04 — Scrollable regions not keyboard-focusable.** `tabindex="0"`
   + `role="region"` + label on every horizontal table wrapper.
   (2.1.1, 2.4.7)
5. **F-06 — Search listbox pattern.** Implement the combobox pattern
   or demote to a plain labelled region; fix Escape focus handling.
   (4.1.2, 2.4.3)
6. **F-07 — Theme toggle state.** Expose `aria-pressed`/dynamic label;
   hide the glyph from AT. (4.1.2)
7. **F-11 — "More" menu dismissal.** Escape/outside-close, focus
   return to `summary`, guaranteed expanded state, single
   `aria-current` in the DOM. (2.1.1, 4.1.2)
8. **F-10 — PickForm blurb read twice.** Move blurb out of the label
   or drop `aria-describedby`. (1.3.1, 4.1.2)
9. **F-08 + F-09 — Search label-in-name and `/` shortcut.** Visible
   label matching the accessible name; remap/guard the shortcut.
   (2.5.3, 2.1.4)
10. **F-12 + F-14 + F-15 — Hygiene.** Complete the reduced-motion
    rule; constrain panel/nb-group heading levels; 44px chips and
    prose link underlines. (2.3.3, 1.3.1, 2.5.5/1.4.1)
