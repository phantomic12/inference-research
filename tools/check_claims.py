#!/usr/bin/env python3
"""Trace every rendered number on the decision-surface pages to a joined JSON field.

    python3 tools/check_claims.py                  # audit the routes in spec §7
    python3 tools/check_claims.py site/src/pages/pick.astro [...]
    python3 tools/check_claims.py --strict-pages   # missing pages fail the run
    python3 tools/check_claims.py --strict-unitless  # unitless numbers also gate
    python3 tools/check_claims.py --verbose --json-out report.json

Acceptance test 3 (docs/37-decision-surface-spec.md §7): every number rendered on
/pick/, /pick/[slug]/, /hardware/, /engines/ and /models/ traces to a field in a
joined JSON file. This tool approximates "rendered" statically:

  * It parses .astro sources. The frontmatter (between the --- fences) is code,
    not rendered text, so numeric literals there are ignored unless they are
    also rendered as text.
  * In the body it finds {expr} interpolations with a brace matcher that skips
    strings and comments. An interpolation whose member accesses name a field
    that exists somewhere in the joined JSONs is a *field reference* and is
    trusted (counted, not failed). Any other interpolation is *dynamic*: its
    rendered value cannot be known statically, so it is counted and sampled
    for human review, never failed. Reliable checking of those needs the
    built HTML, which this tool deliberately does not require.
  * Literal numbers in text position that carry a unit (GiB, GB, TB, GB/s,
    tok/s, TFLOP/s, $, USD, %) must exist in the joined JSON values, allowing
    rounding to the displayed precision (plus TB<->GiB scaling). A number
    found only inside a JSON *string* (a label, a why/give_up sentence) is
    reported as string-only: traced, but weakly.
  * Unitless literal numbers are reported separately and do not gate CI
    unless --strict-unitless is given (model names, years and versions make
    most of them noise).
  * Pages that do not exist yet are reported MISSING and do not fail the run
    unless --strict-pages is given, so concurrent streams can land pages
    incrementally. A missing joined JSON is likewise skipped with a note.

What this cannot catch, by construction: a wrong-but-plausible field reference
({r.est_tok_s} where {r.est_tok_s_multi} was meant), arithmetic performed in
frontmatter or in a client script, numbers assembled from pieces, and any
number whose value coincides with an unrelated field elsewhere in the JSONs
(the pools are global, not bound to the row being rendered). See
docs/44-claims-audit.md.

Exit codes: 0 = no failures, 1 = untraceable unit-bearing numbers (or a
--strict-* gate tripped), 2 = usage / I/O error.
"""
from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
JOINED = ROOT / "site" / "public" / "joined"

# Routes from spec §2/§7. A route is present if any of its candidate files is.
ROUTES = {
    "/pick/": ["site/src/pages/pick.astro"],
    "/pick/[slug]/": ["site/src/pages/pick/[slug].astro"],
    "/hardware/": ["site/src/pages/hardware.astro"],
    "/engines/": ["site/src/pages/engines.astro"],
    "/models/": ["site/src/pages/models.astro"],
}
# Components that render inside those routes; scanned when they exist.
COMPONENTS = [
    "site/src/components/AnswerCard.astro",
    "site/src/components/PickForm.astro",
]

# Canonical unit -> (display tokens, scale to canonical base).
# Memory base is GiB: TB scales by 1024. GB (VRAM sizes in the JSONs) shares
# the GiB pool because the joined files use both spellings for the same
# magnitudes (vram_gb, footprint_gib); see audit doc for the residue risk.
UNIT_TOKENS = [
    ("memory", {"GiB": 1.0, "GB": 1.0, "TB": 1024.0, "TiB": 1024.0}),
    ("bandwidth", {"GB/s": 1.0, "Gbps": 1.0, "GBps": 1.0}),
    ("tok_s", {"tok/s": 1.0, "tokens/s": 1.0, "token/s": 1.0}),
    ("tflops", {"TFLOP/s": 1.0, "TFLOPS": 1.0, "TFLOPs": 1.0}),
    ("usd", {"USD": 1.0}),
    ("percent", {"%": 1.0}),
]
TOKEN_TO_UNIT = {}
for canon, toks in UNIT_TOKENS:
    for tok, scale in toks.items():
        TOKEN_TO_UNIT[tok.lower()] = (canon, scale)
# Longest tokens first so GB/s wins over GB and tok/s over s-like suffixes.
UNIT_ALT = "|".join(re.escape(t) for t in sorted(TOKEN_TO_UNIT, key=len, reverse=True))

NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+")
# number (not glued to a word character or dot on the left) + optional unit
CLAIM_RE = re.compile(
    r"(?<![\w.])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+)"
    r"(?![\w])\s*(" + UNIT_ALT + r")?(?![\w])",
    re.IGNORECASE,
)
USD_PREFIX_RE = re.compile(r"\$\s*$")
INEQUALITY_PREFIX_RE = re.compile(r"(over|more than|>|≥|under|less than|<|about|around|~)\s*$", re.IGNORECASE)


def parse_number(raw: str) -> tuple[float, int]:
    """'1,234.5' -> (1234.5, 1 decimal place)."""
    clean = raw.replace(",", "")
    decimals = len(clean.split(".", 1)[1]) if "." in clean else 0
    return float(clean), decimals


class Pools:
    """Global value pools per canonical unit, plus a unitless pool and a weak
    pool of numbers that occur only inside JSON strings."""

    def __init__(self) -> None:
        self.by_unit: dict[str, dict[float, str]] = {}
        self.unitless: dict[float, str] = {}
        self.string_only: dict[float, str] = {}
        self.known_fields: set[str] = set()
        self.loaded: list[str] = []
        self.absent: list[str] = []
        self.joined_dir: Path | None = None

    def _add(self, pool: dict[float, str], value: float, where: str) -> None:
        # First provenance wins; later duplicates add no information.
        pool.setdefault(value, where)

    def load(self, joined: Path) -> None:
        self.joined_dir = joined
        if not joined.is_dir():
            raise SystemExit(f"error: joined dir not found: {joined}")
        for f in sorted(joined.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise SystemExit(f"error: cannot read {f}: {exc}") from exc
            self.loaded.append(f.name)
            self._walk(data, f.name, "")

    def _walk(self, node, fname: str, path: str) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                self.known_fields.add(key)
                self._walk(val, fname, f"{path}.{key}" if path else key)
        elif isinstance(node, list):
            # List lengths are legitimate rendered counts ("236 answers").
            self._add(self.unitless, float(len(node)), f"{fname}:{path or '$'} (list length)")
            for item in node:
                self._walk(item, fname, f"{path}[*]")
        elif isinstance(node, bool) or node is None:
            return
        elif isinstance(node, (int, float)):
            self._add(self.unitless, float(node), f"{fname}:{path}")
        elif isinstance(node, str):
            for m in NUMBER_RE.finditer(node):
                try:
                    value, _ = parse_number(m.group(0))
                except ValueError:
                    continue
                self._add(self.string_only, value, f"{fname}:{path} (string)")

    # -- unit assignment -------------------------------------------------
    def assign_units(self) -> None:
        """Best-effort field-name -> unit mapping so numeric JSON values land
        in the pool for the unit a page would render them with."""
        field_unit = [
            (re.compile(r"(?i)(gib|_gb$|^gb$|vram|footprint|resident|spill|weights|traffic|kv_|single_user|multi_user|ram_gb|memory)"), "memory"),
            (re.compile(r"(?i)(bw_gbps|bandwidth|gbps)"), "bandwidth"),
            (re.compile(r"(?i)(tok_s|tokens?(_|/))"), "tok_s"),
            (re.compile(r"(?i)(tflop|flops_per|ridge)"), "tflops"),
            (re.compile(r"(?i)(price|usd|dollars?|cost)"), "usd"),
            (re.compile(r"(?i)(pct|percent|_pct$)"), "percent"),
        ]

        def rec(node, fname, path, last_key):
            if isinstance(node, dict):
                for k, v in node.items():
                    rec(v, fname, f"{path}.{k}" if path else k, k)
            elif isinstance(node, list):
                for item in node:
                    rec(item, fname, f"{path}[*]", last_key)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                canon = next((c for rx, c in field_unit if rx.search(last_key or "")), None)
                if canon:
                    self._add(self.by_unit.setdefault(canon, {}), float(node), f"{fname}:{path}")

        for name in self.loaded:
            data = json.loads((self.joined_dir / name).read_text(encoding="utf-8"))
            rec(data, name, "", "")

    def find(self, pool: dict[float, str], value: float, decimals: int, scale: float = 1.0):
        """Return a provenance string if `value` (in display units) matches a
        pool entry after scaling and rounding-tolerance, else None."""
        if not pool:
            return None
        target = value * scale
        tol = 0.5 * (10 ** (-decimals)) * scale
        for cand in (target, round(target)):
            for delta in (0, tol, -tol):
                want = cand + delta
                if want in pool:
                    return pool[want]
        # Sorted search for near misses within tolerance (float equality above
        # misses values like 92.445 stored as 92.44500000000001).
        keys = sorted(pool)
        i = bisect.bisect_left(keys, target - tol)
        while i < len(keys) and keys[i] <= target + tol:
            return pool[keys[i]]
        return None

    def check_unit_claim(self, value: float, decimals: int, canon: str, scale: float, inequality: bool):
        pool = self.by_unit.get(canon, {})
        hit = self.find(pool, value, decimals, scale)
        if hit:
            return ("traced", hit)
        if inequality and scale != 1.0 and pool:
            # "over 1 TB": an inequality claim is traced if the pool reaches it.
            if max(pool) >= value * scale:
                return ("traced-inequality", f"max {canon} value in joined JSONs")
        hit = self.find(self.unitless, value, decimals, scale)
        if hit:
            return ("traced-unitless-pool", hit)
        # Scale variants: a GiB claim may trace to a TB-scale value and back.
        if canon == "memory" and scale == 1.0:
            hit = self.find(pool, value, decimals, 1.0 / 1024.0)
            if hit:
                return ("traced-scaled", hit)
        hit = self.find(self.string_only, value, decimals, scale)
        if hit:
            return ("string-only", hit)
        return ("untraceable", "")


# --------------------------------------------------------------------------
# .astro source handling
# --------------------------------------------------------------------------

def split_frontmatter(text: str) -> tuple[str, str, int]:
    """Return (frontmatter, body, body_start_offset). No frontmatter -> body."""
    if not text.startswith("---"):
        return "", text, 0
    end = text.find("\n---", 3)
    if end == -1:
        return text, "", len(text)
    nl = text.find("\n", end + 1)
    start = nl + 1 if nl != -1 else len(text)
    return text[:start], text[start:], start


def blank_spans(text: str, spans) -> str:
    chars = list(text)
    for a, b in spans:
        for i in range(a, min(b, len(chars))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def find_interpolations(body: str):
    """Locate top-level {expr} spans in the body, skipping strings/comments.
    Returns (spans, exprs) where spans are (start, end) in body coordinates."""
    spans, exprs = [], []
    i, n = 0, len(body)
    while i < n:
        if body.startswith("<!--", i):
            j = body.find("-->", i + 4)
            i = n if j == -1 else j + 3
            continue
        if body[i] != "{":
            i += 1
            continue
        start = i
        depth = 0
        j = i
        while j < n:
            c = body[j]
            if c in "\"'`":
                quote = c
                j += 1
                while j < n:
                    if quote == "`" and body.startswith("${", j):
                        # Template substitution: skip its braces, keep scanning
                        # the literal as part of this interpolation.
                        d = 1
                        j += 2
                        while j < n and d:
                            if body[j] == "{":
                                d += 1
                            elif body[j] == "}":
                                d -= 1
                            j += 1
                        continue
                    if body[j] == "\\":
                        j += 2
                        continue
                    if body[j] == quote:
                        j += 1
                        break
                    j += 1
                continue
            if body.startswith("//", j):
                k = body.find("\n", j)
                j = n if k == -1 else k
                continue
            if body.startswith("/*", j):
                k = body.find("*/", j + 2)
                j = n if k == -1 else k + 2
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        spans.append((start, j))
        exprs.append(body[start + 1 : j - 1])
        i = j
    return spans, exprs


def blank_tags_and_blocks(text: str) -> str:
    spans = []
    for rx in (r"<script\b[^>]*>.*?</script\s*>", r"<style\b[^>]*>.*?</style\s*>",
               r"<!--.*?-->", r"<[^>]*>"):
        for m in re.finditer(rx, text, re.DOTALL | re.IGNORECASE):
            spans.append(m.span())
    return blank_spans(text, spans)


STRING_LITERAL_RE = re.compile(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`", re.DOTALL)
MEMBER_RE = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[\s*['\"]([A-Za-z_][A-Za-z0-9_]*)['\"]\s*\]")


def scan_literal_claims(segment: str, line_starts, line_offset: int, source: str, pools: Pools, findings: list) -> int:
    """Check <number><unit> pairs in a literal text segment. Returns count.
    line_starts are offsets within `segment`; line_offset is added to the
    1-based line found (frontmatter height for body scans)."""
    count = 0
    for m in CLAIM_RE.finditer(segment):
        raw, unit_tok = m.group(1), m.group(2)
        value, decimals = parse_number(raw)
        before = segment[max(0, m.start() - 24):m.start()]
        if unit_tok is None and USD_PREFIX_RE.search(before):
            canon, scale, shown_unit = "usd", 1.0, "$"
        elif unit_tok is not None:
            canon, scale = TOKEN_TO_UNIT[unit_tok.lower()]
            shown_unit = unit_tok
        else:
            # Unitless literal: identifier-glued numbers (Q4, 14B, K2.6's K3)
            # are names, not claims; a space-separated bare number may be a
            # count or score and is worth listing, not gating on.
            if m.start() > 0 and (segment[m.start() - 1].isalpha() or segment[m.start() - 1] == "-"):
                continue
            if m.end() < len(segment) and segment[m.end()].isalpha():
                continue
            line = bisect.bisect_right(line_starts, m.start()) + line_offset
            hit = pools.find(pools.unitless, value, decimals) or pools.find(pools.string_only, value, decimals)
            findings.append({
                "file": source, "line": line, "kind": "unitless",
                "text": raw, "status": "traced" if hit else "untraceable",
                "detail": hit or "no joined-JSON value within rounding tolerance",
                "context": segment[max(0, m.start() - 30):m.end() + 20].strip(),
            })
            count += 1
            continue
        inequality = bool(INEQUALITY_PREFIX_RE.search(before))
        status, detail = pools.check_unit_claim(value, decimals, canon, scale, inequality)
        line = bisect.bisect_right(line_starts, m.start()) + line_offset
        findings.append({
            "file": source, "line": line, "kind": "unit",
            "text": f"{raw} {shown_unit}".strip(), "status": status,
            "detail": detail, "context": segment[max(0, m.start() - 30):m.end() + 20].strip(),
        })
        count += 1
    return count


def classify_interpolation(expr: str, pools: Pools) -> str:
    members = [a or b for a, b in MEMBER_RE.findall(expr)]
    if any(m in pools.known_fields for m in members):
        return "field"
    return "dynamic"


def audit_file(path: Path, rel: str, pools: Pools) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    frontmatter, body, _ = split_frontmatter(text)
    fm_lines = frontmatter.count("\n")
    body_line_starts = [0] + [m.end() for m in re.finditer("\n", body)]
    findings: list[dict] = []
    warnings: list[str] = []

    if re.search(r"joined/|readFileSync", frontmatter) and "lib/pick" not in text:
        warnings.append("frontmatter reads joined JSON directly; spec §3.3 wants site/src/lib/pick.ts as the only loader")

    spans, exprs = find_interpolations(body)
    # Interpolations inside <style>/<script> blocks are CSS/JS braces, not
    # rendered text; drop them before classifying.
    code_spans = []
    for rx in (r"<script\b[^>]*>.*?</script\s*>", r"<style\b[^>]*>.*?</style\s*>"):
        for m in re.finditer(rx, body, re.DOTALL | re.IGNORECASE):
            code_spans.append(m.span())

    def in_code(pos):
        return any(a <= pos < b for a, b in code_spans)

    kept = [(s, e) for (s, e) in spans if not in_code(s)]
    exprs = [e for (s, _), e in zip(spans, exprs) if not in_code(s)]
    spans = kept
    dynamic_samples: list[str] = []
    n_field = 0
    for (a, _b), expr in zip(spans, exprs):
        kind = classify_interpolation(expr, pools)
        line = bisect.bisect_right(body_line_starts, a) + fm_lines
        if kind == "field":
            n_field += 1
        else:
            snippet = " ".join(expr.split())[:110]
            dynamic_samples.append(f"line {line}: {{{snippet}}}")
        # String literals inside an expression are rendered text too.
        for sm in STRING_LITERAL_RE.finditer(expr):
            lit = sm.group(0)[1:-1]
            # Drop ${...} substitutions: values there are dynamic or field
            # references, already classified above.
            lit = re.sub(r"\$\{[^}]*\}", " ", lit)
            start_in_expr = sm.start()
            line_starts = [0] + [m.end() for m in re.finditer("\n", lit)]
            local_offset = fm_lines + bisect.bisect_right(body_line_starts, a + start_in_expr) - 1
            scan_literal_claims(lit, line_starts, local_offset, rel, pools, findings)

    masked = blank_spans(body, spans)
    masked = blank_tags_and_blocks(masked)
    scan_literal_claims(masked, body_line_starts, fm_lines, rel, pools, findings)
    return {
        "file": rel,
        "interpolations": len(spans),
        "field_refs": n_field,
        "dynamic": dynamic_samples,
        "warnings": warnings,
        "findings": findings,
    }


def resolve_targets(root: Path, explicit: list[str]) -> tuple[list[tuple[Path, str]], dict[str, bool]]:
    targets: list[tuple[Path, str]] = []
    route_present: dict[str, bool] = {}
    if explicit:
        for e in explicit:
            p = Path(e) if Path(e).is_absolute() else root / e
            targets.append((p, e))
        return targets, route_present
    for route, candidates in ROUTES.items():
        present = False
        for cand in candidates:
            p = root / cand
            if p.exists():
                present = True
                targets.append((p, cand))
        # Glob fallback for /pick/[slug]/ style dynamic segments.
        if not present and route == "/pick/[slug]/":
            for p in sorted((root / "site/src/pages/pick").glob("*.astro")) if (root / "site/src/pages/pick").is_dir() else []:
                present = True
                targets.append((p, str(p.relative_to(root))))
        route_present[route] = present
    for cand in COMPONENTS:
        p = root / cand
        if p.exists() and all(t[0] != p for t in targets):
            targets.append((p, cand))
    return targets, route_present


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help=".astro files to audit (default: spec §7 routes + pick components)")
    ap.add_argument("--root", default=str(ROOT), help="repo root (default: parent of tools/)")
    ap.add_argument("--strict-pages", action="store_true", help="missing routes fail the run")
    ap.add_argument("--strict-unitless", action="store_true", help="untraceable unitless numbers also fail")
    ap.add_argument("--verbose", action="store_true", help="list traced claims too")
    ap.add_argument("--json-out", help="write the full report as JSON to this path")
    args = ap.parse_args(argv)

    root = Path(args.root)
    pools = Pools()
    pools.load(root / "site" / "public" / "joined")
    pools.assign_units()

    targets, route_present = resolve_targets(root, args.files)
    missing_routes = [r for r, ok in route_present.items() if not ok]

    results = []
    failures: list[dict] = []
    unitless_failures: list[dict] = []
    for path, rel in targets:
        if not path.exists():
            results.append({"file": rel, "missing": True, "findings": [], "dynamic": [], "warnings": [], "interpolations": 0, "field_refs": 0})
            continue
        res = audit_file(path, rel, pools)
        results.append(res)
        for f in res["findings"]:
            if f["kind"] == "unit" and f["status"] == "untraceable":
                failures.append(f)
            elif f["kind"] == "unitless" and f["status"] == "untraceable":
                unitless_failures.append(f)

    print(f"check_claims: repo={root}")
    print(f"joined JSON loaded: {', '.join(pools.loaded) or '(none)'}")
    print(f"known JSON fields: {len(pools.known_fields)}; "
          f"unitless pool: {len(pools.unitless)} values; "
          f"string-only pool: {len(pools.string_only)} values")
    if route_present:
        for route, ok in route_present.items():
            print(f"  route {route}: {'present' if ok else 'MISSING'}")
    print()
    for res in results:
        rel = res["file"]
        if res.get("missing"):
            print(f"{rel}: MISSING (skipped)")
            continue
        kinds = {}
        for f in res["findings"]:
            kinds[(f["kind"], f["status"])] = kinds.get((f["kind"], f["status"]), 0) + 1
        summary = ", ".join(f"{k[0]}:{k[1]}={v}" for k, v in sorted(kinds.items())) or "no literal numbers"
        print(f"{rel}: {res['interpolations']} interpolations "
              f"({res['field_refs']} field refs, {len(res['dynamic'])} dynamic), {summary}")
        for w in res["warnings"]:
            print(f"  WARNING {rel}: {w}")
        for d in res["dynamic"][:5]:
            print(f"  dynamic {rel} {d}")
        if len(res["dynamic"]) > 5:
            print(f"  dynamic {rel} ... and {len(res['dynamic']) - 5} more (see --json-out)")

    def show(title, items):
        if not items:
            return
        print(f"\n{title} ({len(items)}):")
        for f in items:
            print(f"  {f['file']}:{f['line']}: {f['text']!r} — {f['detail'] or 'untraceable'} | …{f['context']}…")

    show("UNTRACEABLE unit-bearing numbers (CI failure)", failures)
    show("Untraceable unitless numbers (advisory unless --strict-unitless)", unitless_failures)
    if args.verbose:
        traced = [f for r in results for f in r.get("findings", []) if f["status"] != "untraceable"]
        show("Traced claims", traced)

    if args.json_out:
        report = {
            "root": str(root),
            "loaded": pools.loaded,
            "routes": route_present,
            "results": results,
            "failures": failures,
            "unitless_failures": unitless_failures,
        }
        Path(args.json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nreport written to {args.json_out}")

    failed = bool(failures)
    if args.strict_unitless and unitless_failures:
        failed = True
    if args.strict_pages and missing_routes:
        failed = True
        print(f"missing routes (--strict-pages): {', '.join(missing_routes)}")
    print(f"\nRESULT: {'FAIL' if failed else 'OK'} "
          f"({len(failures)} untraceable unit claims, {len(unitless_failures)} untraceable unitless, "
          f"{len(missing_routes)} missing routes)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
