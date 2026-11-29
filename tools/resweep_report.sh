#!/usr/bin/env bash
# Cron entry point for the independent-agentic re-sweep.
#
# Watchdog pattern: print NOTHING when there is nothing new, so the job stays
# silent. Print a short review request only when the sweep found rows that are
# not already in the catalog as independent measurements. A cron job that reports
# "nothing changed" every week trains the reader to ignore it.
set -uo pipefail
cd /opt/data/inference-research || exit 1

OUT=$(bash tools/resweep_leaderboards.sh 2>&1)
RC=$?

# rc 0 = swept, nothing new. Stay silent.
if [ "$RC" -eq 0 ]; then
  exit 0
fi

# rc 10 = new rows to review. Produce the list.
if [ "$RC" -eq 10 ]; then
  python3 - <<'PY'
import json, pathlib, sys

sys.path.insert(0, 'tools')
from benchmark_names import canonical as _canon


def _bkey(name):
    """Canonical spelling when known, else the raw name, so dedupe is stable.

    canonical() returns None for a benchmark it has never seen, which is the
    normal case for a genuinely new row -- that must fall back to the raw name
    rather than crash the watchdog.
    """
    return (_canon(name or '') or (name or '')).lower()


def _hkey(harness):
    """Normalize harness for comparison.

    A catalog row leaves harness unset when the measurement used no special
    scaffold, and the sweep writes the literal string 'as listed' for exactly the
    same case. Comparing '' against 'as listed' makes every already-stored row
    look new on every run, which is how this watchdog reported deepseek-v3-2's
    BrowseComp-Plus twice.
    """
    return (harness or 'as listed').strip().lower()


cat = pathlib.Path('data/models')
have = set()
for p in cat.glob('*.json'):
    try:
        rec = json.loads(p.read_text())
    except Exception:
        continue
    for b in rec.get('benchmarks') or []:
        if b.get('vendor_claim') is False:
            # Canonical, not raw: the sweep reports whatever spelling the
            # leaderboard uses, so "BrowseComp Plus" vs the catalog's
            # "BrowseComp-Plus" made an already-stored row look new every run.
            have.add((rec.get('id'), _bkey(b.get('name')),
                      _hkey(b.get('harness'))))

KNOWN_SOURCES = {p.stem for p in pathlib.Path('data/sources').glob('*.json')}

# Rows a human already reviewed and declined. Without this the watchdog re-reports
# the same rejects every week and trains the reader to ignore it.
declined = set()
dec = pathlib.Path('cache/thirdparty/declined.json')
if dec.exists():
    try:
        for d in json.loads(dec.read_text()).get('declined') or []:
            declined.add((d.get('slug'), _bkey(d.get('benchmark')),
                          (d.get('source') or '')))
    except Exception:
        pass
new, unminted = [], set()
for name in ('part-a.json', 'part-b.json'):
    f = pathlib.Path('cache/thirdparty') / name
    if not f.exists():
        continue
    try:
        d = json.loads(f.read_text())
    except Exception:
        continue
    for m in (d.get('models') or []) + (d.get('blocked') or []):
        rows = m.get('benchmarks') or [x.get('benchmark') for x in (m.get('rows') or [])]
        for r in rows:
            if not isinstance(r, dict):
                continue
            key = (m.get('slug'), _bkey(r.get('name')),
                   _hkey(r.get('harness')))
            if key in have:
                continue
            src = r.get('source') or ''
            if (m.get('slug'), _bkey(r.get('name')), src) in declined:
                continue
            if src and src not in KNOWN_SOURCES:
                unminted.add(src)
            new.append(f"  {m.get('slug')} | {r.get('name')} = {r.get('score')} | "
                       f"harness={r.get('harness') or 'as listed'} | {src}")

seen, lines = set(), []
for line in new:
    if line not in seen:
        seen.add(line)
        lines.append(line)

# Everything found was already reviewed and declined. Say nothing at all: a weekly
# "nothing to report" is noise, and this is the common case.
if not lines:
    raise SystemExit(20)

import os
print(f"Independent agentic re-sweep: new rows found {__import__('datetime').date.today()}")
for line in lines[:40]:
    print(line)
if len(lines) > 40:
    print(f"  ... and {len(lines) - 40} more")
if unminted:
    print()
    print("Needs a data/sources/ record minted before apply_third_party.py will accept these:")
    for s in sorted(unminted):
        print(f"  {s}")
print()
print("Nothing was written to data/ or git — this needs a reviewed commit.")
PY
  PYRC=$?
  [ "$PYRC" -eq 20 ] && exit 0
  exit 0
fi

# Anything else is a real failure worth surfacing.
echo "Independent agentic re-sweep FAILED (rc=$RC) $(date -u +%Y-%m-%d)"
echo "$OUT" | tail -20
exit 1
