#!/usr/bin/env python3
"""Audit every agentic benchmark row against the source record it cites.

This is the permanent, in-repo version of the throwaway row-by-row audit that
caught two fabricated-looking scores and four corrupted source URLs. The old
scripts lived in a scratch directory that is pruned after 24h idle; the method
belongs here, where it can be re-run in review and covered by tests.

Method
------
1. Collect every model benchmark row whose name canonicalizes to an agentic
   family (tools/benchmark_names.py is the ONLY name table).
2. Resolve the row's ``source`` id through ``data/sources/<id>.json``. A URL
   embedded in the row is never trusted -- the source record is the audit trail.
3. Fetch that URL with a browser User-Agent, retrying transient failures 5x.
   PDFs are read with pypdf (an arXiv PDF has no scrapable text layer).
4. Normalise before comparing: 70.2, 70.20 and 0.702 are the same reported
   score under different precision / percent-vs-fraction conventions. The row's
   own ``scale`` decides which alternate form we offer, and the output says
   which form actually matched.
5. Report per-row PASS / MISMATCH / UNVERIFIABLE and the three counts.

Honesty limit
-------------
PASS means "this numeric value appears somewhere in the cited source text".
That is NECESSARY but NOT SUFFICIENT: the number may belong to another model in
the same table, another harness, or another benchmark. The tool prints a
snippet so a human can read the surrounding context; it does not and cannot
prove a row is correct. MISMATCH means "fetched the source, score not found" --
also not proof of error (a number can be present only in a figure image).
UNVERIFIABLE means the source could not be read at all; it says nothing about
the row's correctness.

    python3 tools/audit_agentic_rows.py --model deepseek-v3-2
    python3 tools/audit_agentic_rows.py --all
    python3 tools/audit_agentic_rows.py --all --json

Always dry: this tool never writes to data/ or anywhere else.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "data" / "models"
SOURCES = ROOT / "data" / "sources"

# Direct execution puts tools/ on sys.path already; an import by path (as the
# tests do) may not. Fall back rather than duplicating the name table.
try:
    from benchmark_names import canonical as _canonical  # noqa: E402
except ModuleNotFoundError:  # pragma: no cover - exercised via test import
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from benchmark_names import canonical as _canonical  # noqa: E402

# A real browser UA: several vendor cards and CDNs 403 the default urllib
# agent. The retry pattern was the one the original audit used successfully.
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
ACCEPT = "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8"
ATTEMPTS = 5
TIMEOUT = 30

# Number tokens, not substrings: "170.2" must not be read as containing 70.2.
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Half a point of rounding when the source prints the score as a fraction. This
# must stay small: a stored 99.9 rescales to 0.999, and a loose 0.0051 tolerance
# lets any stray "1.0" or "1" on the page satisfy a 99.9 row.
_TOL_ABS = 0.0005
_TOL_REL = 0.002    # 0.2% when the source prints it on the row's own scale

PASS, MISMATCH, UNVERIFIABLE = "PASS", "MISMATCH", "UNVERIFIABLE"


class FetchError(Exception):
    """The source could not be read; the row is UNVERIFIABLE, not wrong."""


def _hf_token() -> str | None:
    """Optional HF token: many cited cards are gated and 401 anonymously."""
    import os
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if tok:
        return tok.strip()
    for p in (Path.home() / ".cache/huggingface/token",
              Path("/opt/data/home/.cache/huggingface/token")):
        try:
            if p.exists() and p.read_text(encoding="utf-8").strip():
                return p.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    return None


def fetch_source(url: str, *, attempts: int = ATTEMPTS, timeout: int = TIMEOUT,
                 sleep=None) -> tuple[str, str]:
    """Fetch one source URL. Return (text, 'pdf'|'text'); raise FetchError.

    Browser UA, 5 attempts on transient failures (network error, timeout, 429,
    5xx). A clear 4xx is permanent: retrying it wastes 4 timeouts and changes
    nothing. PDF bytes go through pypdf; HTML is decoded with replacement so a
    stray non-UTF8 byte cannot kill an otherwise readable card.
    """
    sleep = sleep or time.sleep
    headers = {"User-Agent": UA, "Accept": ACCEPT}
    if "huggingface.co" in url:
        tok = _hf_token()
        if tok:
            headers["Authorization"] = "Bearer " + tok
    last = "no attempt made"
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = response.read()
                ctype = response.headers.get("Content-Type", "")
            if data[:4] == b"%PDF" or "pdf" in ctype.lower():
                from pypdf import PdfReader
                reader = PdfReader(io.BytesIO(data))
                text = "\n".join((page.extract_text() or "") for page in reader.pages)
                kind = "pdf"
            else:
                text = data.decode("utf-8", "replace")
                kind = "text"
            if not text.strip():
                raise FetchError("source fetched but no text could be extracted")
            # A 143-byte <div id="root"> shell fetches successfully and contains
            # no content. Retrying will not help and calling the rows MISMATCH
            # blames them for the site's client-side rendering, so fail the fetch
            # as unreadable -- which the caller already reports as UNVERIFIABLE.
            if kind == "text" and len(visible_text(text).strip()) < _MIN_READABLE_CHARS:
                raise FetchError(
                    f"source returned only {len(visible_text(text).strip())} characters of "
                    "text (JavaScript shell or stub), so it could not be read")
            return text, kind
        except FetchError as exc:
            # empty PDF text is a permanent property of the document
            raise FetchError(f"{url}: {exc}") from exc
        except urllib.error.HTTPError as exc:
            last = f"HTTP {exc.code}"
            if exc.code < 500 and exc.code != 429:
                break  # permanent HTTP errors will not fix themselves
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if attempt < attempts:
            sleep(min(2 ** (attempt - 1), 8))
    raise FetchError(f"failed after {attempts} attempt(s): {last}")


def resolve_source(row: dict, sources_dir: Path = SOURCES) -> tuple[str | None, str | None, str | None]:
    """Return (url, source_id, error). The row's own URL field is ignored."""
    sid = row.get("source")
    if not isinstance(sid, str) or not sid.strip():
        return None, None, "row has no source id"
    sid = sid.strip()
    path = sources_dir / f"{sid}.json"
    if not path.is_file():
        return None, sid, f"no {path.relative_to(ROOT) if ROOT in path.parents else path}"
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, sid, f"unreadable source record: {exc}"
    url = rec.get("url")
    if not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return None, sid, f"source record has no usable url ({url!r})"
    if "[" in url or "]" in url:
        # Source URLs are schema-validated against exactly this corruption.
        # Reconstructing it by hand was a one-off repair, not an audit step.
        return None, sid, f"source url contains a redaction placeholder: {url!r}"
    return url, sid, None


def score_candidates(score: float, scale: float | None = 100) -> list[dict]:
    """Numeric forms the same score may take in a source, with an interpretation.

    ``scale=100`` (the catalog default): the card may print 70.2 or 0.702.
    ``scale=1``: the card may print 0.702 or 70.2. Any other/missing scale offers
    both forms and reports which one matched, instead of guessing.
    """
    value = float(score)
    out = [{"value": value, "interpretation": "as stored (row scale)"}]
    try:
        sc = float(scale) if scale is not None else 100.0
    except (TypeError, ValueError):
        sc = 100.0
    if sc == 100:
        out.append({"value": value / 100.0,
                    "interpretation": "fraction of 1 (row score / 100)"})
    elif sc == 1:
        out.append({"value": value * 100.0,
                    "interpretation": "percent (row score * 100)"})
    else:
        out.append({"value": value / 100.0, "interpretation": "fraction of 1 (/100)"})
        out.append({"value": value * 100.0, "interpretation": "percent (*100)"})
    # Drop duplicate forms (e.g. a zero score) keeping the first interpretation.
    seen, unique = set(), []
    for cand in out:
        key = round(cand["value"], 9)
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def _close(a: float, b: float) -> bool:
    """Are these the same published number, allowing for rounding?

    The tolerance has to scale with the magnitude to survive rounding (59.1 vs
    59.10) but must not scale so far that it invents matches: a stored 99.9 also
    produces the candidate 0.999, and a 0.2% relative window accepts a bare "1.0"
    as that candidate. Numbers below 10 are therefore held to three decimal
    places, which is the precision a fraction-of-1 score is published at.
    """
    diff = abs(a - b)
    if diff <= _TOL_ABS:
        return True
    magnitude = max(abs(a), abs(b))
    if magnitude < 10:
        # A fraction-of-1 score prints 2-4 decimals; anything coarser is a
        # different number that happens to be nearby.
        return diff <= 0.00051
    return magnitude > 0 and diff / magnitude <= _TOL_REL


def visible_text(html: str) -> str:
    """Strip markup so a match lands in rendered text, not in SVG path data.

    A model card is mostly HTML, and a numeric-looking substring inside an icon's
    ``d="M70.71 37a3.25..."`` attribute is not a published score. Without this the
    audit reports PASS on coordinates: a false negative on the row's real value
    becomes a false positive, which is the worse failure for an audit whose whole
    job is to catch fabricated numbers. Table cells survive because their text
    content is kept; attribute values do not.
    """
    # Drop elements whose content is never a score.
    html = re.sub(r"<(script|style|svg|noscript)\b[^>]*>.*?</\1>", " ", html,
                  flags=re.S | re.I)
    # Turn cell/row boundaries into separators so "79.7</td><td>" does not glue
    # two numbers into one token.
    # Row ends become newlines and cell ends become separators, so a table row
    # stays one retrievable unit after whitespace is collapsed. Without this the
    # whole document is a single line and "is the score in the model's row?" is
    # unanswerable -- which is exactly the check that catches a number borrowed
    # from a neighbouring column.
    html = re.sub(r"</tr>", "\n", html, flags=re.I)
    html = re.sub(r"</(td|th|li|p|div|h\d)>", " | ", html, flags=re.I)
    # Remove every remaining tag (this also removes attribute values).
    html = re.sub(r"<[^>]+>", " ", html)
    # Decode the entities that commonly wrap table content, then normalise space.
    for ent, ch in (("&nbsp;", " "), ("&amp;", "&"), ("&lt;", "<"), ("&gt;", ">"),
                    ("&#39;", "'"), ("&quot;", '"')):
        html = html.replace(ent, ch)
    # Collapse runs of spaces/tabs but keep the row newlines introduced above.
    html = re.sub(r"[^\S\n]+", " ", html)
    return re.sub(r" *\n *", "\n", html)


# How far a number may sit from its benchmark's name and still be "the score for
# that benchmark". A leaderboard row is roughly "| name | 59.1% | #25 ... |", so a
# correct match is within a few dozen characters. 400 is loose enough for a dense
# table and far too tight to reach an unrelated number on the same page.
_SCORE_WINDOW = 400


def _benchmark_anchor(benchmark: str | None) -> str | None:
    """The shortest distinctive fragment of a benchmark name to look for."""
    if not benchmark:
        return None
    # "SWE-bench Pro" -> "SWE-bench", "tau2-bench" -> "tau2", "BrowseComp" -> "BrowseComp"
    parts = [p for p in re.split(r"[\s\-_]+", benchmark) if len(p) >= 4]
    if not parts:
        return benchmark.strip() or None
    return max(parts, key=len).lower()


# A source page with less visible text than this is a JavaScript shell, a cookie
# wall, or a redirect stub: fetching succeeded and returned no content. Reporting
# that as MISMATCH blames the row for the source's rendering strategy, and 89
# rows were "mismatched" this way while the pages were 143-byte <div id="root">
# documents. Below this floor the honest answer is "could not read it".
_MIN_READABLE_CHARS = 200


def compare(text: str, score: float, scale: float | None = 100,
            benchmark: str | None = None) -> dict:
    """Pure, network-free core: does the fetched text contain this score?

    Returns PASS with the interpretation and a context snippet, or MISMATCH.

    Presence alone is not evidence. A model page carries ~1,700 numbers, and the
    audit's own rescaling candidates turn one stored value into several: a stored
    10.5 also becomes 0.105, and any stray 0.1 on the page then satisfies it. That
    is how a entirely fabricated tau2-bench row passed this audit. So when the
    benchmark name is known, the number must also appear near that name: a real
    leaderboard cell keeps its score adjacent to what it measured.
    """
    text = visible_text(text)
    result = {
        "score": float(score),
        "candidates": score_candidates(score, scale),
        "matched_interpretation": None,
        "snippet": "",
    }
    found = [(float(m.group(0)), m.start(), m.end()) for m in _NUMBER.finditer(text)]
    anchor = _benchmark_anchor(benchmark)
    anchor_pos = [m.start() for m in re.finditer(re.escape(anchor), text, re.I)] if anchor else []

    def near_anchor(start: int, end: int) -> bool:
        """Is this number in the same table row as the benchmark's name?

        A markdown table row like "| Open-Mixtral-8x22b | 73.47 | 76.14 | 79.12 |
        79.14 |" puts the name and its score thousands of characters apart once
        every column is rendered, so a proximity window either misses the real
        match (400 chars) or reaches unrelated numbers (whole page). Row equality
        is the property that actually holds: a score belongs to the row that names
        the model and the benchmark.
        """
        if not anchor_pos:
            return False
        for p in anchor_pos:
            line_start = text.rfind("\n", 0, p) + 1
            line_end = text.find("\n", p)
            if line_end == -1:
                line_end = len(text)
            if line_start <= start and end <= line_end:
                return True
        return False

    fallback = None
    for cand in result["candidates"]:
        for value, start, end in found:
            if not _close(value, cand["value"]):
                continue
            snippet = re.sub(r"\s+", " ", text[max(0, start - 70):end + 70]).strip()
            hit = {**result, "status": PASS,
                   "matched_interpretation": cand["interpretation"],
                   "snippet": snippet}
            if near_anchor(start, end):
                return hit
            # Keep it only as a last resort, and say so, so a reviewer sees that the
            # number was found somewhere other than beside its own benchmark name.
            if fallback is None:
                fallback = {**hit, "detail_note": "number found, but not near the benchmark name"}
    if fallback is not None and anchor_pos:
        # The number exists but not beside the benchmark's name. In a wide
        # comparison table the benchmark is the column header and the score sits
        # thousands of characters away from it, so this audit cannot confirm the
        # pairing without knowing the column order. That is a job for a human
        # reading the snippet, not a data error to report as MISMATCH.
        return {**fallback, "status": UNVERIFIABLE,
                "detail_note": "number found, but not beside the benchmark name; a human must read the table"}
    if fallback is not None and not anchor_pos:
        # The source never names the benchmark (an image-only table, a URL that
        # serves a landing page). A bare number on such a page is not evidence that
        # THIS benchmark scored it, so this cannot be a PASS -- that is the exact
        # false positive that let a fabricated row through. Report it as
        # unverifiable and hand the snippet to a human.
        return {**fallback, "status": UNVERIFIABLE,
                "detail_note": "number found, but the source text never names the benchmark"}
    return {**result, "status": MISMATCH}


def iter_rows(models_dir: Path = MODELS, model: str | None = None):
    """Yield (slug, model_name, row) for every canonical agentic row."""
    paths = ([models_dir / f"{model}.json"] if model else sorted(models_dir.glob("*.json")))
    for path in paths:
        if not path.is_file():
            continue
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for row in rec.get("benchmarks") or []:
            if not isinstance(row, dict) or not _canonical(row.get("name") or ""):
                continue
            yield path.stem, rec.get("name") or path.stem, row


def audit_rows(rows, *, sources_dir: Path = SOURCES, fetcher=None) -> list[dict]:
    """Audit rows, caching one fetch per source URL. ``fetcher`` is injectable
    for offline tests; it must have fetch_source's (url) -> (text, kind) shape."""
    fetch = fetcher or fetch_source
    cache: dict[str, tuple[str, str] | str] = {}
    results = []
    for slug, model_name, row in rows:
        url, sid, err = resolve_source(row, sources_dir)
        base = {
            "model": slug, "model_name": model_name,
            "benchmark": row.get("name"),
            "canonical": _canonical(row.get("name") or ""),
            "score": row.get("score"), "source": sid, "url": url or "",
        }
        if err or url is None:
            result = {**base, "status": UNVERIFIABLE, "detail": err or "source returned no url",
                      "matched_interpretation": None, "snippet": ""}
        else:
            if url not in cache:
                try:
                    cache[url] = fetch(url)
                except Exception as exc:  # noqa: BLE001 - any fetch fault is unverifiable
                    cache[url] = f"{type(exc).__name__}: {exc}"
            fetched = cache[url]
            if isinstance(fetched, str):
                result = {**base, "status": UNVERIFIABLE, "detail": fetched,
                          "matched_interpretation": None, "snippet": ""}
            else:
                text, kind = fetched
                cmp = compare(text, row.get("score"), row.get("scale", 100), row.get("name"))
                result = {**base, "status": cmp["status"], "detail": kind,
                          "matched_interpretation": cmp["matched_interpretation"],
                          "snippet": cmp["snippet"]}
                # Carry the reason a row could not be confirmed. Without it every
                # unverifiable row reports only "text", and 188 of them look alike:
                # an unreadable source, a table whose header is cut off, and a
                # number that is simply absent become indistinguishable.
                if cmp.get("detail_note"):
                    result["detail_note"] = cmp["detail_note"]
        results.append(result)
    return results


def counts(results: list[dict]) -> dict[str, int]:
    return {status: sum(r["status"] == status for r in results)
            for status in (PASS, MISMATCH, UNVERIFIABLE)}


def print_report(results: list[dict]) -> None:
    for r in results:
        detail = r.get("matched_interpretation") or r.get("detail", "")
        print(f"{r['status']:<13} {r['model']} | {r['benchmark']} = {r['score']} "
              f"| source={r['source']} | {detail}")
        if r.get("snippet"):
            print(f"              snippet: {r['snippet'][:240]}")
    c = counts(results)
    print(f"\nPASS={c[PASS]} MISMATCH={c[MISMATCH]} UNVERIFIABLE={c[UNVERIFIABLE]} "
          f"TOTAL={len(results)}")
    print("NOTE: PASS means the score's numeric value was found somewhere in the cited "
          "source text.\nThat is necessary but NOT sufficient: the number may belong "
          "to a different model, harness,\nor benchmark in the same document. A human "
          "must read the surrounding context (snippets above).\nMISMATCH = source read "
          "but score not found (it may exist only in a figure image).\nUNVERIFIABLE = "
          "source could not be read; this says nothing about the row's correctness.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    scope = ap.add_mutually_exclusive_group()
    scope.add_argument("--model", help="audit one model by slug (review loop)")
    scope.add_argument("--all", action="store_true", help="audit every agentic row")
    ap.add_argument("--json", action="store_true", help="emit results as JSON")
    ap.add_argument("--timeout", type=int, default=TIMEOUT, help="per-request seconds")
    args = ap.parse_args(argv)
    if not args.all and not args.model:
        args.all = True  # default scope is all; the run is always dry/read-only

    fetcher = fetch_source if args.timeout == TIMEOUT else (
        lambda url: fetch_source(url, timeout=args.timeout))
    results = audit_rows(iter_rows(model=args.model), fetcher=fetcher)
    if args.json:
        print(json.dumps({"counts": counts(results), "results": results}, indent=2))
    else:
        print_report(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
