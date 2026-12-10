#!/usr/bin/env python3
"""Build ``pick.json`` — the recommendation set behind /pick/.

The rest of the site is evidence tables; this is the join. Given a task, a
hardware configuration and a concurrency, it returns three runnable
(model, quant, engine, tokens/s) triples with the trade-off each one makes.

Inputs, all already on the site:

    worth_running.json   capability, per-axis scores, q4 weights and traffic, KV at 8k
    roofline.json        accelerator VRAM and memory bandwidth

Two numbers here are estimates and are labelled as estimates everywhere:

    decode t/s = bw * efficiency / bytes read per token
    footprint  = weights at the chosen bit-width + KV * concurrency + 0.8 GiB

Ranking is deliberately NOT "highest axis score". A per-axis score is relative to
the best result recorded for each benchmark name bucket, so a model that reports
only old, thinly-covered tests can reach 100 — Llama 3.1 8B scores 100 on coding
from HumanEval and MBPP. That is defensible as evidence and useless as a
recommendation.

So the ranking is:

    score = capability + 0.35 * (axis - capability)

`capability` is the cross-axis, saturation-decayed, shrunk score and is comparable
between models; the axis term only nudges toward the user's task. On top of that a
model must report at least one separation-heavy benchmark in the task's axis —
SWE-bench, LiveCodeBench, Terminal-Bench, AIME, GPQA, HLE, BFCL, OSWorld — or it
does not appear. That requirement is what keeps an 8B with a HumanEval row out of
a coding recommendation.

Usage:  python3 tools/pick_index.py [--out site/public/joined/pick.json]
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
JOINED = ROOT / "site" / "public" / "joined"

# --- efficiency constants (documented in docs/37-decision-surface-spec.md) ---
EFF = {"gpu": 0.55, "gpu_moe": 0.42, "unified": 0.45, "offload": 0.30, "cpu": 0.30}
DDR_STREAM_GBPS = 80.0  # what a mainstream dual-channel DDR5 box actually streams
GIB = 2**30

LADDER = [
    (8, "FP8 / Q8_0"),
    (6, "Q6_K"),
    (5, "Q5_K_M"),
    (4, "Q4_K_M / AWQ-4bit"),
    (3, "Q3_K_M (3.5 bpw)"),
]

GPU_PRESETS = [
    ("nvidia-rtx-5090", "RTX 5090 — 32 GB", "nvidia", ["cuda"]),
    ("nvidia-rtx-4090", "RTX 4090 — 24 GB", "nvidia", ["cuda"]),
    ("nvidia-rtx-3090", "RTX 3090 — 24 GB", "nvidia", ["cuda"]),
    ("nvidia-rtx-6000-ada", "RTX 6000 Ada — 48 GB", "nvidia", ["cuda"]),
    ("nvidia-rtx-5080", "RTX 5080 — 16 GB", "nvidia", ["cuda"]),
    ("nvidia-rtx-5070-ti", "RTX 5070 Ti — 16 GB", "nvidia", ["cuda"]),
    ("local-nvidia-rtx-5070", "RTX 5070 — 12 GB", "nvidia", ["cuda"]),
    ("nvidia-rtx-4080", "RTX 4080 — 16 GB", "nvidia", ["cuda"]),
    ("amd-radeon-rx-7900-xtx", "RX 7900 XTX — 24 GB", "amd", ["rocm", "vulkan"]),
    ("amd-radeon-ai-pro-r9700", "Radeon AI PRO R9700 — 32 GB", "amd", ["rocm", "vulkan"]),
    ("amd-radeon-rx-9070-xt", "RX 9070 XT — 16 GB", "amd", ["rocm", "vulkan"]),
    ("amd-instinct-mi100", "Instinct MI100 — 32 GB", "amd", ["rocm"]),
    ("amd-instinct-mi210", "Instinct MI210 — 64 GB", "amd", ["rocm"]),
    ("xpu-intel-dc-gpu-flex-170", "Intel Arc/Flex — 16 GB", "intel", ["sycl", "vulkan"]),
    ("apple-m2-ultra", "Apple M2 Ultra — 192 GB unified", "apple", ["metal"]),
]

CPU_PRESETS = [
    ("cpu-32gb", "CPU only — 32 GB DDR5", 0, 80, 32),
    ("cpu-64gb", "CPU only — 64 GB DDR5", 0, 80, 64),
    ("cpu-128gb", "CPU only — 128 GB DDR4, 4 channels", 0, 60, 128),
    ("cpu-256gb", "CPU only — 256 GB DDR5, 8 channels", 0, 200, 256),
]

MULTI_PRESETS = [
    ("2x3090", "2× RTX 3090 — 48 GB", 48, 936, 64, "nvidia"),
    ("2x4090", "2× RTX 4090 — 48 GB", 48, 1008, 64, "nvidia"),
]

TASKS = [
    ("coding", "Coding", "coding", "writing, editing and reasoning over code"),
    ("agentic", "Agentic / tool use", "agentic", "multi-step tasks, function calling, terminal work"),
    ("math", "Math & reasoning", "math", "competition maths, proofs, quantitative work"),
    ("knowledge", "Chat & knowledge", "knowledge", "open-ended questions, summarising, world knowledge"),
]

USERS = [("solo", "Just me", 1), ("few", "3-5 people", 4), ("team", "A team", 16)]

ENGINE_NAME = {"llamacpp": "llama.cpp", "vllm": "vLLM", "mlx-lm": "MLX", "sglang": "SGLang"}

# Separation-heavy tests per axis. Saturated-era rows (HumanEval, MBPP, MMLU 5-shot,
# ARC, GSM8K, HellaSwag) are excluded on purpose: they identify an era, not a model.
HARD = {
    "coding": ("swe-bench", "swe bench", "livecodebench", "scicode", "deepswe",
               "programbench", "swe atlas", "frontierswe", "swe-marathon", "swe-mm"),
    "agentic": ("bfcl", "tau", "τ", "osworld", "webarena", "terminal-bench", "terminal bench",
                "swe atlas", "agentbench", "androidworld", "gaia"),
    "math": ("aime", "hmmt", "math-500", "imo", "cmimc", "smt 2025", "brumo",
             "supermatbench (qa)", "minerva", "olympiad"),
    "knowledge": ("gpqa", "hle", "mmlu-pro", "supergpqa", "critpt", "healthbench", "mmlu-redux"),
}


def engine_for(vendor: str, conc: int) -> str:
    if vendor == "apple":
        return "mlx-lm"
    if vendor in ("nvidia", "amd", "intel") and conc > 1:
        return "vllm"
    return "llamacpp"


def load():
    wr = json.loads((JOINED / "worth_running.json").read_text())["rows"]
    ro = json.loads((JOINED / "roofline.json").read_text())["accelerators"]
    return wr, {a["rid"].split("/")[-1]: a for a in ro}


def hardware(ro):
    out = []
    for rid, label, vendor, backends in GPU_PRESETS:
        a = ro.get(rid)
        if not a or not a.get("vram_gb") or not a.get("memory_bandwidth_gbps"):
            print(f"  ! missing accelerator {rid}", file=sys.stderr)
            continue
        out.append({"id": rid, "label": label, "vram_gb": a["vram_gb"],
                    "bw_gbps": a["memory_bandwidth_gbps"],
                    "ram_gb": max(32, int(a["vram_gb"])),
                    "class": "unified" if vendor == "apple" else "gpu",
                    "vendor": vendor, "backends": backends})
    for pid, label, vram, bw, ram in CPU_PRESETS:
        out.append({"id": pid, "label": label, "vram_gb": vram, "bw_gbps": bw,
                    "ram_gb": ram, "class": "cpu", "vendor": "cpu", "backends": ["cpu"],
                    "note": "bandwidth is a mainstream DDR5 assumption, not a measurement"})
    for pid, label, vram, bw, ram, vendor in MULTI_PRESETS:
        out.append({"id": pid, "label": label, "vram_gb": vram, "bw_gbps": bw,
                    "ram_gb": ram, "class": "gpu", "vendor": vendor, "backends": ["cuda"],
                    "note": "tensor parallel: bandwidth is per GPU and does not add"})
    return out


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
    elif hw["class"] == "cpu":
        bw, eff = float(hw["bw_gbps"]), EFF["cpu"]
    elif hw["class"] == "unified":
        bw, eff = float(hw["bw_gbps"]), EFF["unified"]
    else:
        bw = float(hw["bw_gbps"])
        # routing and gather/scatter cost a sparse model some of the bandwidth a dense
        # one gets to use, so MoE decode is discounted inside the GPU path too
        eff = EFF["gpu_moe"] if row.get("moe") else EFF["gpu"]
    return int(round(bw * 1e9 * eff / (t * GIB)))


def evaluate(row, hw, conc):
    """Best fitting rung, or None. fit is 'gpu' or 'offload'."""
    vram = float(hw["vram_gb"])
    ram = float(hw["ram_gb"])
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
            fit = "ram" if hw["class"] == "cpu" else "offload"
            return {"bits": bits, "label": label, "footprint": footprint(row, bits, conc),
                    "resident_gib": round(min(w, usable), 1),
                    "spill_gib": round(max(0.0, w - usable), 1),
                    "fit": fit, "tok_s": tok_s(row, hw, bits, fit)}
    return None


def has_hard(row, task):
    names = " | ".join((b.get("name") or "").lower() for b in row.get("benchmarks") or [])
    return any(k in names for k in HARD[task])


# A configuration that spills weights to system RAM is slower and less predictable
# than one that fits, so it carries a penalty instead of competing on quality alone.
FIT_PENALTY = {"gpu": 0.0, "ram": 2.0, "offload": 8.0}


def score_of(row, task, fit="gpu"):
    cap = row.get("capability")
    if cap is None:
        return None
    ax = (row.get("axes") or {}).get(task)
    base = float(cap) if ax is None else float(cap) + 0.35 * (float(ax) - float(cap))
    return round(base - FIT_PENALTY[fit], 1)


def rank(wr, hw, task, conc):
    scored, excluded_best = [], (None, -1.0)
    for row in wr:
        best = evaluate(row, hw, conc)
        s = score_of(row, task, best["fit"]) if best else score_of(row, task)
        if s is None or int(row.get("bench_count") or 0) < 4 or row.get("thin"):
            continue
        if not has_hard(row, task):
            continue
        if not best:
            if s > excluded_best[1]:
                excluded_best = (row, s)
            continue
        if best["tok_s"] < (8 if best["fit"] != "gpu" else 6):
            continue
        scored.append({"row": row, "best": best, "score": s})
    scored.sort(key=lambda x: (-x["score"], -x["best"]["tok_s"]))
    return scored, excluded_best


def make_answer(wr, hw, task, conc):
    scored, (nofit_row, nofit_score) = rank(wr, hw, task, conc)
    results = []
    for item in scored[:3]:
        row, best, s = item["row"], item["best"], item["score"]
        eng = engine_for(hw["vendor"], conc)
        cap = float(row["capability"])
        axis = (row.get("axes") or {}).get(task)
        if nofit_row is not None and nofit_score > s:
            need = footprint(nofit_row, best["bits"], conc)
            need_s = f"{need:.0f} GiB" if need < 1000 else f"over 1 TB"
            give_up = (f"{nofit_row['name']} scores {nofit_score:.1f} here but needs "
                       f"{need_s} at {best['bits']} bit — it does not fit.")
        else:
            give_up = ("Nothing stronger was excluded by capacity; this is the ceiling of what "
                       "fits on this machine.")
        if best["fit"] == "offload":
            give_up += (" Routed experts stream from system RAM at ~80 GB/s, so expect the "
                        "tokens/s to drop further once the prompt is long.")
        why = f"capability {cap:.1f}"
        if axis is not None:
            why += f", task axis {float(axis):.1f}"
        why += ("; fits entirely in VRAM at %d bit" % best["bits"] if best["fit"] == "gpu"
                else "; weights stream from RAM at %d bit" % best["bits"])
        ret = row.get("quant_retention")
        if isinstance(ret, (int, float)) and ret < 0.97:
            why += (f". Recorded quant retention is {ret * 100:.0f}% — read the ladder "
                    f"before trusting the delta")
        results.append({
            "model_id": row["id"], "name": row["name"],
            "quant_bits": best["bits"], "quant_label": best["label"],
            "footprint_gib": best["footprint"], "fit": best["fit"],
            "resident_gib": best.get("resident_gib"), "spill_gib": best.get("spill_gib"),
            "est_tok_s": best["tok_s"],
            "est_tok_s_multi": (int(round(best["tok_s"] / math.sqrt(conc))) if conc > 1 else None),
            "capability": round(cap, 1),
            "axis_score": round(float(axis), 1) if axis is not None else None,
            "score": s,
            "bench_count": int(row.get("bench_count") or 0),
            "engine": ENGINE_NAME[eng], "engine_id": eng,
            "why": why, "give_up": give_up,
            "record": f"models/{row['id']}",
        })
    return {"results": results, "also_considered": max(0, len(scored) - len(results)),
            "no_fit": not results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(JOINED / "pick.json"))
    args = ap.parse_args()

    wr, ro = load()
    hws = hardware(ro)
    answers = []
    for hw in hws:
        for tid, _tlabel, tkey, _ in TASKS:
            for uid, _ulabel, conc in USERS:
                if hw["class"] == "cpu" and conc > 4:
                    continue
                answers.append({"h": hw["id"], "t": tid, "u": uid,
                                **make_answer(wr, hw, tkey, conc)})

    doc = {
        "generated": "2026-12-10",
        "method": {
            "score": "capability + 0.35 * (task axis - capability); capability is the "
                     "cross-axis, saturation-decayed, shrunk score from worth_running.json",
            "eligibility": "bench_count >= 4, not thin, and at least one separation-heavy "
                           "benchmark in the task axis (SWE-bench, LiveCodeBench, "
                           "Terminal-Bench, AIME, GPQA, HLE, BFCL, OSWorld, ...)",
            "decode_tok_s": "bw_gbps * 1e9 * efficiency / (traffic_gib * 2^30)",
            "efficiency": EFF,
            "footprint_gib": "weights_gib*(bits/4) + kv_8k_gib*concurrency + 0.8 overhead",
            "fit_threshold": "footprint <= 0.92 * vram_gb; MoE may offload experts to RAM",
            "quant_choice": "highest rung that fits: " + ", ".join(l for _, l in LADDER),
            "caveat": "Tokens/s is a bandwidth estimate, not a measurement; expect ±30%. "
                      "Kernel quality, prefill, batching and prompt length are not modelled. "
                      "Capability figures are vendor-published benchmarks.",
        },
        "tasks": [{"id": i, "label": l, "axis": a, "blurb": b} for i, l, a, b in TASKS],
        "hardware": hws,
        "users": [{"id": i, "label": l, "concurrency": c} for i, l, c in USERS],
        "answers": answers,
    }
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")))
    empty = sum(1 for a in answers if a["no_fit"])
    print(f"pick.json: {len(answers)} answers, {empty} with no fit, "
          f"{len(hws)} hardware rows, {out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
