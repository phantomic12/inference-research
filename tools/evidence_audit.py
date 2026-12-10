#!/usr/bin/env python3
"""Audit the evidence under the /pick/ recommendations.

``pick.json`` answers "what should I run?" from ``worth_running.json`` axis
scores, but an axis score of 100 can mean "best on three hard tests" or "best
on the one easy test this model chose to report". This tool quantifies how
thin that evidence is, per task axis, without inventing any new scoring rule:

* eligibility is exactly pick_index.py's rule (bench_count >= 4, not thin,
  at least one separation-heavy benchmark in the task axis via has_hard);
* "benchmarks in an axis" uses build_joined_views._axis_for -- the same
  assignment that produced the axis scores in the first place;
* "models scoring 100" reads worth_running.axes[axis] == 100.0 verbatim.

Outputs site/public/joined/evidence_audit.json with, per task axis:

* eligible model count (with and without a capability score);
* the distinct benchmark names and models behind the top-20 recommendations
  (ranked by how often a model appears in top-3 slots for that task);
* models with capability None (catalog-wide, and the eligible-but-unscorable
  ones that the eligibility rule alone would wrongly admit);
* recommendations resting on a single benchmark name in the task axis;
* the bench_count distribution among recommended models;
* models scoring 100 on an axis with fewer than 3 benchmarks in that axis.

Usage:  python3 tools/evidence_audit.py [--out site/public/joined/evidence_audit.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

JOINED = ROOT / "site" / "public" / "joined"

from pick_index import HARD, TASKS, has_hard  # noqa: E402
import build_joined_views as bjv  # noqa: E402


def axis_benchmarks(row: dict, axis: str) -> list[dict]:
    """Benchmark rows of `row` that the axis scorer counts in `axis`."""
    return [b for b in row.get("benchmarks") or []
            if bjv._axis_for(b.get("name") or "") == axis]


def hard_benchmarks(row: dict, axis: str) -> list[dict]:
    """Benchmark rows matching pick_index.HARD[axis] (substring rule)."""
    keys = HARD[axis]
    return [b for b in row.get("benchmarks") or []
            if any(k in (b.get("name") or "").lower() for k in keys)]


def is_eligible(row: dict, axis: str) -> bool:
    """pick_index.rank eligibility, minus capability (score_of handles that)."""
    return (int(row.get("bench_count") or 0) >= 4
            and not row.get("thin")
            and has_hard(row, axis))


def dist(counts: collections.Counter) -> dict:
    return {str(k): counts[k] for k in sorted(counts, key=lambda x: (x is None, x))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(JOINED / "evidence_audit.json"))
    args = ap.parse_args()

    wr = json.loads((JOINED / "worth_running.json").read_text())["rows"]
    pick = json.loads((JOINED / "pick.json").read_text())
    by_id = {r["id"]: r for r in wr}

    # --- recommendations, per task -------------------------------------------
    # appearances: how often a model lands in a top-3 slot for the task.
    # top20: the 20 most-appearing distinct models (ties keep first-seen order).
    rec_by_task: dict[str, list[str]] = {}
    appearances_by_task: dict[str, collections.Counter] = {}
    entries_by_task: dict[str, int] = {}
    all_rec_ids: list[str] = []
    seen_all: set[str] = set()
    for tid, _label, _axis, _blurb in TASKS:
        counter: collections.Counter = collections.Counter()
        first_seen: list[str] = []
        n_entries = 0
        for ans in pick["answers"]:
            if ans["t"] != tid:
                continue
            for res in ans["results"]:
                n_entries += 1
                mid = res["model_id"]
                if mid not in counter:
                    first_seen.append(mid)
                counter[mid] += 1
                if mid not in seen_all:
                    seen_all.add(mid)
                    all_rec_ids.append(mid)
        ranked = sorted(first_seen, key=lambda m: -counter[m])
        rec_by_task[tid] = ranked
        appearances_by_task[tid] = counter
        entries_by_task[tid] = n_entries

    # --- capability-None catalog ---------------------------------------------
    cap_none = [r for r in wr if r.get("capability") is None]
    cap_none_summary = {
        "count": len(cap_none),
        "share_of_catalog": round(len(cap_none) / len(wr), 3) if wr else 0,
        "with_benchmarks": sum(1 for r in cap_none if r.get("benchmarks")),
        "with_axes": sum(1 for r in cap_none if r.get("axes")),
        "bench_count_none": sum(1 for r in cap_none if r.get("bench_count") is None),
        "bench_count_ge_4": sum(1 for r in cap_none
                                if int(r.get("bench_count") or 0) >= 4),
        "thin_true": sum(1 for r in cap_none if r.get("thin")),
        "thin_false": sum(1 for r in cap_none if r.get("thin") is False),
        "thin_none": sum(1 for r in cap_none if r.get("thin") is None),
        "ids": sorted(r["id"] for r in cap_none),
    }

    axes_out: dict[str, dict] = {}
    saturated_all: list[dict] = []

    for tid, _label, axis, _blurb in TASKS:
        eligible = [r for r in wr if is_eligible(r, axis)]
        eligible_scored = [r for r in eligible if r.get("capability") is not None]
        eligible_unscorable = [r["id"] for r in eligible
                               if r.get("capability") is None]

        top20_ids = rec_by_task[tid][:20]
        top20_rows = [by_id[m] for m in top20_ids if m in by_id]

        # Distinct benchmark names behind the top-20, in-axis and overall.
        in_axis_names: collections.Counter = collections.Counter()
        all_names: collections.Counter = collections.Counter()
        hard_names: collections.Counter = collections.Counter()
        for r in top20_rows:
            for b in axis_benchmarks(r, axis):
                in_axis_names[b.get("name")] += 1
            for b in hard_benchmarks(r, axis):
                hard_names[b.get("name")] += 1
            for b in r.get("benchmarks") or []:
                all_names[b.get("name")] += 1

        # Recommendations resting on a single benchmark name in the task axis.
        single_axis = []
        single_hard = []
        for mid in rec_by_task[tid]:
            r = by_id.get(mid)
            if not r:
                continue
            ab = axis_benchmarks(r, axis)
            hb = hard_benchmarks(r, axis)
            entry = {
                "model_id": mid,
                "name": r.get("name"),
                "bench_count": r.get("bench_count"),
                "axis_benchmarks": [b.get("name") for b in ab],
                "hard_benchmarks": [b.get("name") for b in hb],
                "capability": r.get("capability"),
                "axis_score": (r.get("axes") or {}).get(axis),
                "appearances": appearances_by_task[tid][mid],
                "in_top20": mid in top20_ids,
            }
            if len(ab) == 1:
                single_axis.append(entry)
            if len(hb) == 1:
                single_hard.append(entry)

        # bench_count distribution among recommended models (distinct + entries).
        task_entries = [res for ans in pick["answers"] if ans["t"] == tid
                        for res in ans["results"]]
        bench_dist_models = collections.Counter(
            by_id[m].get("bench_count") for m in rec_by_task[tid] if m in by_id)
        bench_dist_entries = collections.Counter(
            res.get("bench_count") for res in task_entries)
        bench_values = sorted(int(by_id[m].get("bench_count") or 0)
                              for m in rec_by_task[tid] if m in by_id)

        # Axis score exactly 100 with fewer than 3 benchmarks in that axis.
        hundred = []
        for r in wr:
            if (r.get("axes") or {}).get(axis) != 100.0:
                continue
            ab = axis_benchmarks(r, axis)
            rec = {
                "model_id": r["id"],
                "name": r.get("name"),
                "axis_benchmark_count": len(ab),
                "axis_benchmarks": [b.get("name") for b in ab],
                "bench_count": r.get("bench_count"),
                "capability": r.get("capability"),
                "thin": bool(r.get("thin")),
                "recommended_for_task": r["id"] in rec_by_task[tid],
            }
            hundred.append(rec)
            if len(ab) < 3:
                saturated_all.append({"task": tid, "axis": axis, **rec})
        hundred.sort(key=lambda x: (x["axis_benchmark_count"], x["model_id"]))
        thin_hundred = [h for h in hundred if h["axis_benchmark_count"] < 3]

        # Vendor-claimed share of the evidence behind recommended models.
        rec_rows = [by_id[m] for m in rec_by_task[tid] if m in by_id]
        bench_rows = [b for r in rec_rows for b in r.get("benchmarks") or []]
        vendor_rows = sum(1 for b in bench_rows if b.get("vendor_claim"))

        axes_out[tid] = {
            "axis": axis,
            "eligible_count": len(eligible),
            "eligible_with_capability": len(eligible_scored),
            "eligible_capability_none": {
                "count": len(eligible_unscorable),
                "ids": sorted(eligible_unscorable),
            },
            "eligible_ids": sorted(r["id"] for r in eligible_scored),
            "recommendations": {
                "entries": entries_by_task[tid],
                "distinct_models": len(rec_by_task[tid]),
                "distinct_model_ids": rec_by_task[tid],
            },
            "top20": {
                "model_ids": top20_ids,
                "models": [
                    {
                        "model_id": m,
                        "name": by_id[m].get("name") if m in by_id else None,
                        "appearances": appearances_by_task[tid][m],
                        "bench_count": by_id[m].get("bench_count") if m in by_id else None,
                        "axis_benchmarks": [b.get("name") for b in axis_benchmarks(by_id[m], axis)] if m in by_id else [],
                        "hard_benchmarks": [b.get("name") for b in hard_benchmarks(by_id[m], axis)] if m in by_id else [],
                        "capability": by_id[m].get("capability") if m in by_id else None,
                        "axis_score": (by_id[m].get("axes") or {}).get(axis) if m in by_id else None,
                    }
                    for m in top20_ids
                ],
                "distinct_in_axis_benchmark_names": len(in_axis_names),
                "in_axis_benchmarks": dict(sorted(in_axis_names.items())),
                "distinct_hard_benchmark_names": len(hard_names),
                "hard_benchmarks": dict(sorted(hard_names.items())),
                "distinct_all_benchmark_names": len(all_names),
                "all_benchmark_names": dict(sorted(all_names.items())),
            },
            "single_benchmark_in_axis": {
                "count": len(single_axis),
                "share_of_distinct_recommended": (
                    round(len(single_axis) / len(rec_by_task[tid]), 3)
                    if rec_by_task[tid] else 0),
                "models": single_axis,
            },
            "single_hard_benchmark": {
                "count": len(single_hard),
                "share_of_distinct_recommended": (
                    round(len(single_hard) / len(rec_by_task[tid]), 3)
                    if rec_by_task[tid] else 0),
                "models": single_hard,
            },
            "bench_count_among_recommended": {
                "distinct_models": dist(bench_dist_models),
                "entries": dist(bench_dist_entries),
                "min": min(bench_values) if bench_values else None,
                "median": (bench_values[len(bench_values) // 2]
                           if len(bench_values) % 2
                           else (bench_values[len(bench_values) // 2 - 1]
                                 + bench_values[len(bench_values) // 2]) / 2
                           if bench_values else None),
                "max": max(bench_values) if bench_values else None,
            },
            "axis_100_below_3_benchmarks": {
                "count": len(thin_hundred),
                "models": thin_hundred,
            },
            "axis_100_all": {
                "count": len(hundred),
                "models": hundred,
            },
            "vendor_claim_share_recommended": {
                "benchmark_rows": len(bench_rows),
                "vendor_claim_rows": vendor_rows,
                "share": round(vendor_rows / len(bench_rows), 3) if bench_rows else 0,
            },
        }

    # Catalog-wide bench_count / axis-100 context.
    bench_dist_all = collections.Counter(r.get("bench_count") for r in wr)
    vendor_all_rows = [b for r in wr for b in r.get("benchmarks") or []]
    vendor_all = sum(1 for b in vendor_all_rows if b.get("vendor_claim"))

    # Recommended models overall (any task).
    rec_rows_all = [by_id[m] for m in all_rec_ids if m in by_id]
    bench_dist_rec_all = collections.Counter(r.get("bench_count") for r in rec_rows_all)

    doc = {
        "generated": pick.get("generated"),
        "method": {
            "eligibility": "bench_count >= 4, not thin, and has_hard(row, axis) "
                           "using pick_index.HARD -- exactly pick_index.rank's rule, "
                           "before its capability-None and fit filters",
            "axis_membership": "build_joined_views._axis_for(benchmark name) == axis "
                               "-- the assignment that produced worth_running.axes",
            "hard_membership": "benchmark name contains a pick_index.HARD[axis] "
                               "substring (case-insensitive)",
            "top20": "distinct models ranked by appearances in pick.json top-3 "
                     "slots for the task (ties: first-seen order); fewer than 20 "
                     "when the task recommends fewer distinct models",
            "single_benchmark": "recommended model with exactly one benchmark row "
                                "in the task axis (and, separately, exactly one "
                                "HARD-matching row)",
            "axis_100": "worth_running.axes[axis] == 100.0 with fewer than 3 "
                        "benchmark rows assigned to that axis",
            "caveat": "Audit only: no score is recomputed. Axis scores are "
                      "relative to the best catalog row per benchmark name, so "
                      "100 means 'best reporter of these tests', not an absolute "
                      "level. Benchmark rows are vendor-published in nearly "
                      "every case (see vendor_claim_share).",
        },
        "catalog": {
            "worth_running_rows": len(wr),
            "pick_answers": len(pick["answers"]),
            "pick_entries": sum(len(a["results"]) for a in pick["answers"]),
            "recommended_distinct_models": len(all_rec_ids),
            "recommended_model_ids": all_rec_ids,
            "bench_count_distribution_all_models": dist(bench_dist_all),
            "bench_count_distribution_recommended_models": dist(bench_dist_rec_all),
            "capability_none": cap_none_summary,
            "vendor_claim_share_all": {
                "benchmark_rows": len(vendor_all_rows),
                "vendor_claim_rows": vendor_all,
                "share": round(vendor_all / len(vendor_all_rows), 3) if vendor_all_rows else 0,
            },
            "recommended_with_capability_none": [
                m for m in all_rec_ids
                if m in by_id and by_id[m].get("capability") is None],
            "recommended_thin": [m for m in all_rec_ids
                                 if m in by_id and by_id[m].get("thin")],
            "recommended_bench_count_below_4": [
                m for m in all_rec_ids
                if m in by_id and int(by_id[m].get("bench_count") or 0) < 4],
        },
        "axes": axes_out,
        "saturated_100_below_3_benchmarks_all": {
            "count": len(saturated_all),
            "by_task": dist(collections.Counter(s["task"] for s in saturated_all)),
            "models": saturated_all,
        },
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n")

    print(f"evidence_audit.json: {len(wr)} catalog rows, "
          f"{len(all_rec_ids)} distinct recommended models, "
          f"{len(cap_none)} with capability None")
    for tid, _l, _a, _b in TASKS:
        d = axes_out[tid]
        print(f"  {tid}: eligible={d['eligible_count']} "
              f"(+capability {d['eligible_with_capability']}), "
              f"recommended distinct={d['recommendations']['distinct_models']}, "
              f"top20 in-axis benchmarks={d['top20']['distinct_in_axis_benchmark_names']}, "
              f"single-in-axis={d['single_benchmark_in_axis']['count']}, "
              f"single-hard={d['single_hard_benchmark']['count']}, "
              f"axis100<3bench={d['axis_100_below_3_benchmarks']['count']}")
    print(f"  saturated 100 with <3 benchmarks (task axes): {len(saturated_all)} "
          f"across {len({s['model_id'] for s in saturated_all})} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
