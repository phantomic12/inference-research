#!/usr/bin/env bash
# Re-sweep the public leaderboards for INDEPENDENT agentic evidence.
#
# Why this exists: agents searched seven leaderboards once and found independent
# data for 16 of 131 models. That number cannot be improved by searching harder —
# it improves only as third parties actually run these checkpoints, which happens
# on their schedule, not ours. So the sweep has to repeat.
#
# This script is deliberately read-only with respect to data/. It runs both lookup
# tools, writes their payloads under cache/thirdparty/, and STOPS. It never mints a
# source record and never calls apply_third_party.py --write, because a change to
# the published catalog should be a reviewed commit, not something a cron job did
# at 04:00. If it finds new rows it exits 10 so the operator (or the cron wrapper)
# can see there is something to review.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

MODELS=cache/thirdparty/all-agentic-models.txt
STAMP=$(date -u +%Y-%m-%dT%H:%M:%SZ)
OUT=cache/thirdparty
LOG=$OUT/resweep.log

mkdir -p "$OUT"
echo "=== resweep $STAMP ===" >>"$LOG"

# Rebuild the model list from the joined payload so a model added since the last
# run is included and a removed one is not.
python3 - "$MODELS" <<'PY' >>"$LOG" 2>&1 || exit 1
import json, pathlib, sys
src = pathlib.Path('site/public/joined/worth_running.json')
if not src.exists():
    sys.exit("no joined payload; run the build first")
d = json.loads(src.read_text())
ids = [r['id'] for r in d['rows'] if (r.get('axes') or {}).get('agentic') is not None]
pathlib.Path(sys.argv[1]).write_text('\n'.join(ids))
print(f"model list: {len(ids)}")
PY

# Two tools, disjoint source sets. Neither is a superset of the other: the first
# covers swebench.com / Open Agent Leaderboard / tbench.ai / GAIA, the second
# covers Vals AI / taubench.com / the official BFCL CSV.
python3 tools/third_party_agentic.py --models "$MODELS" --out "$OUT/part-a.json" >>"$LOG" 2>&1
RC_A=$?

python3 tools/third_party_agentic_leaderboards.py --models "$MODELS" >>"$LOG" 2>&1
RC_B=$?

# Count what is actually new: rows whose (slug, benchmark, harness) is not already
# in the catalog as an independent measurement.
NEW=$(python3 - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
cat = pathlib.Path('data/models')
have = set()
for p in cat.glob('*.json'):
    try:
        rec = json.loads(p.read_text())
    except Exception:
        continue
    for b in rec.get('benchmarks') or []:
        if b.get('vendor_claim') is False:
            have.add((rec.get('id'), (b.get('name') or '').lower(), (b.get('harness') or '').lower()))
found = set()
for name in ('part-a.json', 'part-b.json'):
    f = out / name
    if not f.exists():
        continue
    try:
        d = json.loads(f.read_text())
    except Exception:
        continue
    blocks = d.get('models') or d.get('blocked') or []
    for m in blocks:
        for r in (m.get('benchmarks') or [x.get('benchmark') for x in (m.get('rows') or [])]):
            if not isinstance(r, dict):
                continue
            found.add((m.get('slug'), (r.get('name') or '').lower(), (r.get('harness') or '').lower()))
print(len(found - have))
PY
)

echo "resweep $STAMP: rc_a=$RC_A rc_b=$RC_B new_rows=$NEW" >>"$LOG"
echo "rc_a=$RC_A rc_b=$RC_B new_rows=$NEW"

# 10 means "there is something to review", distinct from 0 (nothing new) and from
# a real failure. 64/65/78 are the tool's own non-retryable codes and pass through.
if [ "$NEW" -gt 0 ] 2>/dev/null; then
  exit 10
fi
[ "$RC_A" -ne 0 ] && exit "$RC_A"
[ "$RC_B" -ne 0 ] && exit "$RC_B"
exit 0
