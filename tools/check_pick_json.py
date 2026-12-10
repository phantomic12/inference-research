#!/usr/bin/env python3
"""Validate ``pick.json`` against the decision-surface contract.

Contract: docs/37-decision-surface-spec.md section 3.1, cross-checked against
``site/src/lib/pick.ts`` (the typed shape pages consume) and recomputed from
``worth_running.json`` rows. This tool only reads; it never writes the joined
data. The producer is ``tools/pick_index.py``.

Checks (one PASS/FAIL line each, with counts):

    refs_exist                      every answer h/t/u exists in the
                                    hardware/tasks/users arrays
    answer_grid                     no duplicate (h, t, u) answer; every
                                    expected grid combination present once
    ordering_desc_score             results ordered by descending score
    quant_ladder_label              quant_bits on the ladder, quant_label matches
    footprint_formula               footprint_gib == weights_q4*(bits/4)
                                    + kv_8k_gib*concurrency + 0.8 (within 0.05 GiB)
    gpu_fit_threshold               fit == "gpu" implies footprint <= 0.92*vram_gb
    est_tok_s_range                 1 <= est_tok_s <= 1000
    why_give_up_nonempty            every result has non-empty why and give_up
    no_duplicate_model              no model_id twice within one answer
    result_count_top3               at most 3 results; exactly min(3, eligible)
                                    when the grid combination is expected
    eligible_models_appear          recomputed producer eligibility/ranking
                                    reproduces the result model_ids in order,
                                    and also_considered == eligible - shown
    no_fit_consistency              no_fit true iff zero results (and, when
                                    recomputable, zero eligible fitting models)
    derived_fields_match            capability, axis_score, bench_count, score,
                                    fit, resident/spill and est_tok_s recomputed
                                    from worth_running.json match the result
    spec_eligibility_floor          no result with bench_count < 3 or thin true
                                    (spec section 3.1 floor)

Eligibility constants (ladder, HARD benchmark names, efficiencies, fit
penalties) mirror ``tools/pick_index.py`` deliberately: the validator must
recompute what the producer claims, not invent a second ranking.

Usage:
    python3 tools/check_pick_json.py
    python3 tools/check_pick_json.py --pick PATH --worth PATH

Exit code 0 when every check passes, 1 otherwise. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
JOINED = ROOT / "site" / "public" / "joined"

# Mirrored from tools/pick_index.py (producer). Keep in sync deliberately.
EFF = {"gpu": 0.55, "gpu_moe": 0.42, "unified": 0.45, "offload": 0.30, "cpu": 0.30}
DDR_STREAM_GBPS = 80.0
GIB = 2**30
LADDER = [
    (8, "FP8 / Q8_0"),
    (6, "Q6_K"),
    (5, "Q5_K_M"),
    (4, "Q4_K_M / AWQ-4bit"),
    (3, "Q3_K_M (3.5 bpw)"),
]
FIT_PENALTY = {"gpu": 0.0, "ram": 2.0, "offload": 8.0}
HARD = {
    "coding": ("swe-bench", "swe bench", "livecodebench", "scicode", "deepswe",
               "programbench", "swe atlas", "frontierswe", "swe-marathon", "swe-mm"),
    "agentic": ("bfcl", "tau", "τ", "osworld", "webarena", "terminal-bench", "terminal bench",
                "swe atlas", "agentbench", "androidworld", "gaia"),
    "math": ("aime", "hmmt", "math-500", "imo", "cmimc", "smt 2025", "brumo",
             "supermatbench (qa)", "minerva", "olympiad"),
    "knowledge": ("gpqa", "hle", "mmlu-pro", "supergpqa", "critpt", "healthbench", "mmlu-redux"),
}

FOOTPRINT_TOL = 0.05
FIT_TOL = 1e-9
MAX_FAILURE_LINES = 12


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def weights_gib(row, bits):
    return float(row.get("weights_q4_gib") or 0) * bits / 4.0


def traffic_gib(row, bits):
    return float(row.get("traffic_q4_gib") or row.get("weights_q4_gib") or 0) * bits / 4.0


def footprint(row, bits, conc):
    return round(weights_gib(row, bits) + float(row.get("kv_8k_gib") or 0) * max(1, conc) + 0.8, 2)


def tok_s(row, hw, bits, fit):
    t = traffic_gib(row, bits)
    if t <= 0:
        return 0
    if fit == "offload":
        bw, eff = DDR_STREAM_GBPS, EFF["offload"]
    elif hw.get("class") == "cpu":
        bw, eff = float(hw.get("bw_gbps") or 0), EFF["cpu"]
    elif hw.get("class") == "unified":
        bw, eff = float(hw.get("bw_gbps") or 0), EFF["unified"]
    else:
        bw = float(hw.get("bw_gbps") or 0)
        eff = EFF["gpu_moe"] if row.get("moe") else EFF["gpu"]
    return int(round(bw * 1e9 * eff / (t * GIB)))


def evaluate(row, hw, conc):
    """Best fitting rung for (row, hw, conc), mirroring the producer."""
    vram = float(hw.get("vram_gb") or 0)
    ram = float(hw.get("ram_gb") or 0)
    usable = vram * 0.92 if vram else 0.0
    for bits, label in LADDER:
        fp = footprint(row, bits, conc)
        if fp <= usable:
            return {"bits": bits, "label": label, "footprint": fp, "fit": "gpu",
                    "resident_gib": round(weights_gib(row, bits), 1), "spill_gib": 0.0,
                    "tok_s": tok_s(row, hw, bits, "gpu")}
    capacity = usable + ram * 0.70
    for bits, label in LADDER:
        w = weights_gib(row, bits)
        if w <= capacity:
            fit = "ram" if hw.get("class") == "cpu" else "offload"
            return {"bits": bits, "label": label, "footprint": footprint(row, bits, conc),
                    "resident_gib": round(min(w, usable), 1),
                    "spill_gib": round(max(0.0, w - usable), 1),
                    "fit": fit, "tok_s": tok_s(row, hw, bits, fit)}
    return None


def score_of(row, task, fit="gpu"):
    cap = row.get("capability")
    if cap is None:
        return None
    ax = (row.get("axes") or {}).get(task)
    base = float(cap) if ax is None else float(cap) + 0.35 * (float(ax) - float(cap))
    return round(base - FIT_PENALTY.get(fit, 0.0), 1)


def has_hard(row, task):
    names = " | ".join((b.get("name") or "").lower() for b in row.get("benchmarks") or []
                       if isinstance(b, dict))
    return any(k in names for k in HARD.get(task, ()))


def rank_eligible(wr_rows, hw, task, conc):
    """Producer eligibility + ranking. Returns sorted [{row, best, score}]."""
    scored = []
    for row in wr_rows:
        best = evaluate(row, hw, conc)
        s = score_of(row, task, best["fit"]) if best else score_of(row, task)
        if s is None or int(row.get("bench_count") or 0) < 4 or row.get("thin"):
            continue
        if not has_hard(row, task):
            continue
        if not best:
            continue
        if best["tok_s"] < (8 if best["fit"] != "gpu" else 6):
            continue
        scored.append({"row": row, "best": best, "score": s})
    scored.sort(key=lambda x: (-x["score"], -x["best"]["tok_s"]))
    return scored


class Report:
    def __init__(self):
        self.checks = []  # (name, detail, failures)

    def add(self, name, detail, failures):
        self.checks.append((name, detail, list(failures)))

    def print_and_count_failures(self):
        failed = 0
        for name, detail, failures in self.checks:
            status = "PASS" if not failures else "FAIL"
            if failures:
                failed += 1
            print(f"{status} {name}: {detail}")
            for msg in failures[:MAX_FAILURE_LINES]:
                print(f"  - {msg}")
            if len(failures) > MAX_FAILURE_LINES:
                print(f"  - ... and {len(failures) - MAX_FAILURE_LINES} more")
        passed = len(self.checks) - failed
        print(f"SUMMARY: {passed}/{len(self.checks)} checks passed, {failed} failed")
        return failed


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def index_by_id(items, kind, failures):
    idx = {}
    for it in items:
        if not isinstance(it, dict) or not it.get("id"):
            failures.append(f"{kind} entry without id: {it!r}")
            continue
        if it["id"] in idx:
            failures.append(f"duplicate {kind} id {it['id']!r}")
        idx[it["id"]] = it
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate pick.json against the spec 3.1 contract.")
    ap.add_argument("--pick", default=str(JOINED / "pick.json"))
    ap.add_argument("--worth", default=str(JOINED / "worth_running.json"))
    args = ap.parse_args(argv)

    report = Report()

    # ---- load inputs -------------------------------------------------
    try:
        pick = load_json(args.pick)
    except Exception as exc:  # noqa: BLE001 - report, do not crash
        report.add("load_pick", f"could not read {args.pick}", [f"{type(exc).__name__}: {exc}"])
        report.print_and_count_failures()
        return 1
    try:
        worth_doc = load_json(args.worth)
    except Exception as exc:  # noqa: BLE001
        report.add("load_worth", f"could not read {args.worth}", [f"{type(exc).__name__}: {exc}"])
        report.print_and_count_failures()
        return 1

    structure_failures = []
    if not isinstance(pick, dict):
        structure_failures.append("pick.json top level is not an object")
        pick = {}
    for key in ("tasks", "hardware", "users", "answers"):
        if not isinstance(pick.get(key), list):
            structure_failures.append(f"pick.json.{key} missing or not a list")
    wr_rows = worth_doc.get("rows") if isinstance(worth_doc, dict) else None
    if not isinstance(wr_rows, list):
        structure_failures.append("worth_running.json.rows missing or not a list")
        wr_rows = []
    if structure_failures:
        report.add("structure", "top-level shapes", structure_failures)
        report.print_and_count_failures()
        return 1

    tasks = pick["tasks"]
    hardware = pick["hardware"]
    users = pick["users"]
    answers = pick["answers"]

    index_failures = []
    hw_by_id = index_by_id(hardware, "hardware", index_failures)
    task_by_id = index_by_id(tasks, "task", index_failures)
    user_by_id = index_by_id(users, "user", index_failures)
    worth_by_id = {}
    for row in wr_rows:
        if isinstance(row, dict) and row.get("id"):
            if row["id"] in worth_by_id:
                index_failures.append(f"duplicate worth_running id {row['id']!r}")
            worth_by_id[row["id"]] = row
    task_axis = {tid: (t.get("axis") or tid) for tid, t in task_by_id.items()}
    concurrency = {uid: (u.get("concurrency") if is_num(u.get("concurrency")) else 1)
                   for uid, u in user_by_id.items()}

    # Normalised answer/result views (defensive against malformed entries).
    norm_answers = []
    malformed = []
    for i, a in enumerate(answers):
        if not isinstance(a, dict):
            malformed.append(f"answers[{i}] is not an object")
            continue
        results = a.get("results")
        if not isinstance(results, list):
            malformed.append(f"answers[{i}] ({a.get('h')}/{a.get('t')}/{a.get('u')}) results missing or not a list")
            results = []
        norm_answers.append((a, [r for r in results if isinstance(r, dict)]))

    total_results = sum(len(rs) for _, rs in norm_answers)

    def akey(a):
        return (a.get("h"), a.get("t"), a.get("u"))

    def alabel(a):
        return f"{a.get('h')}/{a.get('t')}/{a.get('u')}"

    # ---- refs_exist ---------------------------------------------------
    f = list(index_failures) + list(malformed)
    for a, _rs in norm_answers:
        if a.get("h") not in hw_by_id:
            f.append(f"{alabel(a)}: h {a.get('h')!r} not in hardware array")
        if a.get("t") not in task_by_id:
            f.append(f"{alabel(a)}: t {a.get('t')!r} not in tasks array")
        if a.get("u") not in user_by_id:
            f.append(f"{alabel(a)}: u {a.get('u')!r} not in users array")
    for a, rs in norm_answers:
        for r in rs:
            if r.get("model_id") not in worth_by_id:
                f.append(f"{alabel(a)}: model_id {r.get('model_id')!r} not in worth_running.json")
    report.add(
        "refs_exist",
        f"{len(norm_answers)} answers, {total_results} results; "
        f"{len(hw_by_id)} hardware, {len(task_by_id)} tasks, {len(user_by_id)} users, "
        f"{len(worth_by_id)} worth_running models",
        f,
    )

    # ---- answer_grid --------------------------------------------------
    f = []
    keys = Counter(akey(a) for a, _ in norm_answers)
    for k, c in sorted(keys.items(), key=lambda kv: str(kv[0])):
        if c > 1:
            f.append(f"duplicate answer for {k[0]}/{k[1]}/{k[2]} ({c} copies)")
    expected_keys = set()
    for hw in hardware:
        if not isinstance(hw, dict):
            continue
        for t in tasks:
            if not isinstance(t, dict):
                continue
            for u in users:
                if not isinstance(u, dict):
                    continue
                # Producer emits no cpu+team answers (concurrency > 4 on cpu class).
                if hw.get("class") == "cpu" and is_num(u.get("concurrency")) and u["concurrency"] > 4:
                    continue
                expected_keys.add((hw.get("id"), t.get("id"), u.get("id")))
    present = set(keys)
    for k in sorted(expected_keys - present, key=str):
        f.append(f"missing answer for expected grid combination {k[0]}/{k[1]}/{k[2]}")
    for k in sorted(present - expected_keys, key=str):
        f.append(f"unexpected answer outside expected grid {k[0]}/{k[1]}/{k[2]}")
    report.add(
        "answer_grid",
        f"{len(norm_answers)} answers for {len(expected_keys)} expected (h,t,u) combinations",
        f,
    )

    # ---- ordering_desc_score ------------------------------------------
    f = []
    checked = 0
    for a, rs in norm_answers:
        scores = [r.get("score") for r in rs]
        if any(not is_num(s) for s in scores):
            f.append(f"{alabel(a)}: non-numeric score in {scores!r}")
            continue
        checked += 1
        if scores != sorted(scores, reverse=True):
            f.append(f"{alabel(a)}: scores not descending: {scores}")
    report.add("ordering_desc_score", f"{checked} answers with results checked", f)

    # ---- quant_ladder_label -------------------------------------------
    ladder = dict(LADDER)
    f = []
    for a, rs in norm_answers:
        for r in rs:
            bits = r.get("quant_bits")
            mid = f"{r.get('model_id')!r} in {alabel(a)}"
            if bits not in ladder:
                f.append(f"{mid}: quant_bits {bits!r} not on ladder {sorted(ladder)}")
            elif r.get("quant_label") != ladder[bits]:
                f.append(f"{mid}: quant_label {r.get('quant_label')!r} != ladder label "
                         f"{ladder[bits]!r} for {bits} bits")
    report.add("quant_ladder_label", f"{total_results} results checked against ladder {sorted(ladder)}", f)

    # ---- footprint_formula --------------------------------------------
    f = []
    checked = 0
    for a, rs in norm_answers:
        conc = concurrency.get(a.get("u"), 1)
        for r in rs:
            row = worth_by_id.get(r.get("model_id"))
            mid = f"{r.get('model_id')!r} in {alabel(a)}"
            if row is None:
                continue
            checked += 1
            if not is_num(r.get("footprint_gib")) or not is_num(r.get("quant_bits")):
                f.append(f"{mid}: footprint_gib/quant_bits missing or non-numeric "
                         f"(footprint={r.get('footprint_gib')!r}, quant_bits={r.get('quant_bits')!r})")
                continue
            expected = footprint(row, r["quant_bits"], conc)
            if abs(expected - r["footprint_gib"]) > FOOTPRINT_TOL:
                f.append(f"{mid}: footprint_gib {r['footprint_gib']} != recomputed {expected} "
                         f"(weights+kv*{conc}+0.8, tol {FOOTPRINT_TOL} GiB)")
    report.add("footprint_formula", f"{checked} results recomputed from worth_running.json", f)

    # ---- gpu_fit_threshold --------------------------------------------
    f = []
    checked = 0
    for a, rs in norm_answers:
        hw = hw_by_id.get(a.get("h"))
        if hw is None:
            continue
        vram = hw.get("vram_gb")
        for r in rs:
            if r.get("fit") != "gpu":
                continue
            checked += 1
            if not is_num(vram) or not is_num(r.get("footprint_gib")):
                f.append(f"{r.get('model_id')!r} in {alabel(a)}: fit=gpu but vram/footprint non-numeric")
            elif r["footprint_gib"] > 0.92 * vram + FIT_TOL:
                f.append(f"{r.get('model_id')!r} in {alabel(a)}: fit=gpu but footprint "
                         f"{r['footprint_gib']} GiB > 0.92*{vram} GB")
    report.add("gpu_fit_threshold", f"{checked} fit=gpu results checked", f)

    # ---- est_tok_s_range ----------------------------------------------
    f = []
    for a, rs in norm_answers:
        for r in rs:
            v = r.get("est_tok_s")
            if not is_num(v) or not (1 <= v <= 1000):
                f.append(f"{r.get('model_id')!r} in {alabel(a)}: est_tok_s {v!r} outside 1..1000")
    report.add("est_tok_s_range", f"{total_results} est_tok_s values checked, range 1..1000", f)

    # ---- why_give_up_nonempty -----------------------------------------
    f = []
    for a, rs in norm_answers:
        for r in rs:
            for field in ("why", "give_up"):
                v = r.get(field)
                if not isinstance(v, str) or not v.strip():
                    f.append(f"{r.get('model_id')!r} in {alabel(a)}: {field} missing or empty")
    report.add("why_give_up_nonempty", f"{total_results} results x (why, give_up)", f)

    # ---- no_duplicate_model -------------------------------------------
    f = []
    for a, rs in norm_answers:
        ids = [r.get("model_id") for r in rs]
        for mid, c in Counter(ids).items():
            if c > 1:
                f.append(f"{alabel(a)}: model {mid!r} appears {c} times in one answer")
    report.add("no_duplicate_model", f"{len(norm_answers)} answers checked", f)

    # ---- recompute producer ranking once (shared checks) --------------
    expected_by_key = {}
    for a, _rs in norm_answers:
        hw = hw_by_id.get(a.get("h"))
        if hw is None or a.get("t") not in task_by_id or a.get("u") not in user_by_id:
            continue
        k = akey(a)
        if k in expected_by_key:
            continue
        expected_by_key[k] = rank_eligible(wr_rows, hw, task_axis.get(a.get("t"), a.get("t")),
                                           concurrency.get(a.get("u"), 1))

    # ---- result_count_top3 --------------------------------------------
    f = []
    for a, rs in norm_answers:
        if len(rs) > 3:
            f.append(f"{alabel(a)}: {len(rs)} results, more than the top-3 contract allows")
        exp = expected_by_key.get(akey(a))
        if exp is not None and len(rs) != min(3, len(exp)):
            f.append(f"{alabel(a)}: {len(rs)} results but {min(3, len(exp))} expected "
                     f"({len(exp)} eligible fitting models)")
    report.add("result_count_top3", f"{len(norm_answers)} answers checked, max 3 results each", f)

    # ---- eligible_models_appear ---------------------------------------
    f = []
    checked = 0
    for a, rs in norm_answers:
        exp = expected_by_key.get(akey(a))
        if exp is None:
            continue
        checked += 1
        exp_ids = [s["row"]["id"] for s in exp[:3]]
        got_ids = [r.get("model_id") for r in rs]
        if got_ids != exp_ids:
            missing = [m for m in exp_ids if m not in got_ids]
            extra = [m for m in got_ids if m not in exp_ids]
            detail = ""
            if missing:
                detail += f" eligible fitting model(s) missing: {missing}"
            if extra:
                detail += f" unexpected model(s): {extra}"
            if not detail:
                detail = " same models, wrong order"
            f.append(f"{alabel(a)}: results {got_ids} != recomputed top-3 {exp_ids}.{detail}")
        exp_also = max(0, len(exp) - len(rs))
        if a.get("also_considered") != exp_also:
            f.append(f"{alabel(a)}: also_considered {a.get('also_considered')!r} != "
                     f"recomputed {exp_also} ({len(exp)} eligible fitting, {len(rs)} shown)")
    report.add("eligible_models_appear",
               f"{checked} answers recomputed (eligibility: bench_count>=4, not thin, "
               f"has separation-heavy benchmark, fits, tok_s floor)", f)

    # ---- no_fit_consistency -------------------------------------------
    f = []
    no_fit_count = 0
    for a, rs in norm_answers:
        exp = expected_by_key.get(akey(a))
        if a.get("no_fit") is True:
            no_fit_count += 1
            if rs:
                f.append(f"{alabel(a)}: no_fit=true but {len(rs)} results present")
            if exp is not None and exp:
                f.append(f"{alabel(a)}: no_fit=true but {len(exp)} eligible models fit")
        elif a.get("no_fit") is False:
            if not rs:
                f.append(f"{alabel(a)}: no_fit=false but zero results")
        else:
            f.append(f"{alabel(a)}: no_fit {a.get('no_fit')!r} is not a boolean")
    report.add("no_fit_consistency",
               f"{len(norm_answers)} answers checked, {no_fit_count} with no_fit=true", f)

    # ---- derived_fields_match -----------------------------------------
    f = []
    checked = 0
    for a, rs in norm_answers:
        hw = hw_by_id.get(a.get("h"))
        task_key = task_axis.get(a.get("t"), a.get("t"))
        conc = concurrency.get(a.get("u"), 1)
        for r in rs:
            row = worth_by_id.get(r.get("model_id"))
            if row is None or hw is None:
                continue
            checked += 1
            mid = f"{r.get('model_id')!r} in {alabel(a)}"
            fit = r.get("fit")
            if fit not in FIT_PENALTY:
                f.append(f"{mid}: fit {fit!r} not one of {sorted(FIT_PENALTY)}")
                continue
            if is_num(row.get("capability")) and is_num(r.get("capability")):
                if round(float(row["capability"]), 1) != round(float(r["capability"]), 1):
                    f.append(f"{mid}: capability {r['capability']!r} != worth_running {row['capability']!r}")
            if int(row.get("bench_count") or 0) != r.get("bench_count"):
                f.append(f"{mid}: bench_count {r.get('bench_count')!r} != worth_running "
                         f"{row.get('bench_count')!r}")
            ax = (row.get("axes") or {}).get(task_key)
            if ax is None:
                if r.get("axis_score") is not None:
                    f.append(f"{mid}: axis_score {r['axis_score']!r} but worth_running has no "
                             f"{task_key!r} axis")
            elif r.get("axis_score") is None or round(float(ax), 1) != round(float(r["axis_score"]), 1):
                f.append(f"{mid}: axis_score {r.get('axis_score')!r} != worth_running axes[{task_key!r}]={ax!r}")
            exp_score = score_of(row, task_key, fit)
            if exp_score is None or not is_num(r.get("score")) or round(float(r["score"]), 1) != exp_score:
                f.append(f"{mid}: score {r.get('score')!r} != recomputed {exp_score!r} "
                         f"(capability + 0.35*(axis-capability) - fit penalty {FIT_PENALTY[fit]})")
            bits = r.get("quant_bits")
            if is_num(bits):
                usable = float(hw.get("vram_gb") or 0) * 0.92
                w = weights_gib(row, bits)
                if fit == "gpu":
                    exp_res, exp_spill = round(w, 1), 0.0
                else:
                    exp_res = round(min(w, usable), 1)
                    exp_spill = round(max(0.0, w - usable), 1)
                for field, exp_v in (("resident_gib", exp_res), ("spill_gib", exp_spill)):
                    if not is_num(r.get(field)) or abs(float(r[field]) - exp_v) > 0.051:
                        f.append(f"{mid}: {field} {r.get(field)!r} != recomputed {exp_v} (fit={fit})")
                exp_tok = tok_s(row, hw, bits, fit)
                if r.get("est_tok_s") != exp_tok:
                    f.append(f"{mid}: est_tok_s {r.get('est_tok_s')!r} != recomputed {exp_tok} "
                             f"(bandwidth roofline, fit={fit})")
    report.add("derived_fields_match",
               f"{checked} results recomputed (capability/axis/bench/score/fit/resident/spill/est_tok_s)", f)

    # ---- spec_eligibility_floor ---------------------------------------
    f = []
    for a, rs in norm_answers:
        for r in rs:
            row = worth_by_id.get(r.get("model_id"))
            if row is None:
                continue
            bench = row.get("bench_count")
            if is_num(bench) and bench < 3:
                f.append(f"{r.get('model_id')!r} in {alabel(a)}: bench_count {bench} < 3 "
                         f"(spec 3.1: may appear only in also_considered)")
            if row.get("thin") is True:
                f.append(f"{r.get('model_id')!r} in {alabel(a)}: thin=true "
                         f"(spec 3.1: may appear only in also_considered)")
            if is_num(r.get("bench_count")) and r["bench_count"] < 3:
                f.append(f"{r.get('model_id')!r} in {alabel(a)}: result bench_count "
                         f"{r['bench_count']} < 3 (spec 3.1 floor)")
    report.add("spec_eligibility_floor",
               f"{total_results} results checked (bench_count>=3 and not thin per spec 3.1)", f)

    failed = report.print_and_count_failures()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
