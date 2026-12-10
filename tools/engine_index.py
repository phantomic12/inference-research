#!/usr/bin/env python3
"""Build ``engines.json`` — the engine guidance behind /engines/.

For each hardware class (CUDA, ROCm, Vulkan/SYCL, Metal/unified, CPU) this
emits the recommended engine for one user and for several users, why (the
engine record's own ``best_for`` lines, quoted verbatim), what the engine
does badly (its ``avoid_for`` lines, also verbatim), which quant formats it
takes, and how many of the catalog's generation families it supports in the
compatibility matrix.

Inputs, all already on the site / in the repo (offline only):

    site/public/joined/compatibility.json   families, engines, engine_info
    site/public/joined/pick.json            hardware rows (backends per
                                            board) and the engine_id the
                                            recommendation set actually picks
                                            per user tier
    data/engines/*.json                     the engine records engine_info
                                            is built from (supported_formats,
                                            and best_for/avoid_for where the
                                            joined copy is empty — llama.cpp)
    docs/13-model-compatibility.md §3.1     the generation-engine matrix

Matrix note: the ``matrix`` field shipped in compatibility.json holds the
§1 family-definition table (3 columns: n / definition / kernel class), not
engine cells aligned to its ``engines`` list, so the §3.1 table is parsed
directly here. ``Y`` and ``Y*`` count as supported; ``partial``, ``N`` and
``?`` are reported separately, never folded into the supported count.

Usage:  python3 tools/engine_index.py [--out site/public/joined/engines.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
JOINED = ROOT / "site" / "public" / "joined"

# pick.json engine ids -> compatibility.json / data/engines ids
PICK_TO_ENGINE = {
    "llamacpp": "llama.cpp",
    "vllm": "vllm",
    "mlx-lm": "mlx-lm",
    "sglang": "sglang",
}

# Raw supported_formats tokens -> display labels. Anything unlisted is
# passed through title-cased rather than dropped.
FORMAT_LABEL = {
    "gguf": "GGUF",
    "awq": "AWQ",
    "gptq": "GPTQ",
    "marlin": "Marlin (AWQ/GPTQ/FP8)",
    "fp8": "FP8",
    "fp4": "FP4",
    "nvfp4": "NVFP4",
    "mxfp4": "MXFP4",
    "exl2": "EXL2",
    "exl3": "EXL3",
    "safetensors": "safetensors (bf16/fp16)",
    "hf": "Hugging Face safetensors",
    "bitsandbytes": "bitsandbytes",
    "compressed-tensors": "compressed-tensors",
    "modelopt": "ModelOpt",
    "int4": "INT4",
    "mlx-quantized-4bit": "MLX 4-bit",
    "mlx-quantized-8bit": "MLX 8-bit",
    "mlx-quantized-bf16": "MLX bf16",
}


def quant_formats(raw: list[str]) -> list[str]:
    out = []
    for tok in raw:
        label = FORMAT_LABEL.get(tok.lower())
        out.append(label if label else tok.replace("-", " ").title())
    return out


def parse_generation_matrix(doc_path: pathlib.Path, engines: list[str]) -> dict:
    """Parse the §3.1 generation table: family -> {engine_id: cell}.

    Cells are normalised by stripping markdown bold. The header row names
    the engine columns in order; only those columns are read.
    """
    lines = doc_path.read_text(encoding="utf-8").splitlines()
    header_idx = None
    cols: list[str] = []
    for i, line in enumerate(lines):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "family" and len(cells) > 2 and cells[1] in engines:
            header_idx, cols = i, cells[1:]
            break
    if header_idx is None:
        raise SystemExit(f"generation matrix header not found in {doc_path}")

    matrix: dict[str, dict[str, str]] = {}
    for line in lines[header_idx + 1:]:
        s = line.strip()
        if not s.startswith("|"):
            if matrix:
                break
            continue
        if s.startswith("|---"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        family = cells[0].strip("`").strip()
        if family not in ("dense-gqa", "dense-mha", "mla", "sliding-window",
                          "hybrid-attention-ssm", "ssm", "recurrent",
                          "diffusion", "encoder-decoder", "multimodal"):
            continue
        row = {}
        for j, eng in enumerate(cols):
            cell = cells[j + 1].replace("**", "").strip() if j + 1 < len(cells) else "?"
            row[eng] = cell or "?"
        matrix[family] = row
    if len(matrix) != 10:
        raise SystemExit(f"expected 10 generation families, parsed {len(matrix)}")
    return matrix


def engine_record(eid: str) -> dict:
    """data/engines record for an engine id (llama.cpp lives in llama-cpp.json)."""
    stem = "llama-cpp" if eid == "llama.cpp" else eid
    p = ROOT / "data" / "engines" / f"{stem}.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def build_engine(eid: str, joined_info: dict, gen_matrix: dict) -> dict:
    rec = engine_record(eid)
    # joined engine_info is the baseline; fill empty fields (llama.cpp ships
    # an empty entry there) from the engine record it was built from.
    info = dict(joined_info or {})
    for key in ("name", "license", "status", "supported_backends",
                "best_for", "avoid_for"):
        if not info.get(key) and rec.get(key):
            info[key] = rec[key]
    # The URL rid must be the record's own qualified id ("engines/llama-cpp"),
    # not engine_info's label ("engines/llama.cpp") — rids are route params and
    # a dotted id 404s every link to the record.
    rid = rec.get("rid") or (f"engines/{rec.get('id', eid)}")
    raw_formats = rec.get("supported_formats") or []

    supported, partial, unsupported, unknown = [], [], [], []
    for family, row in gen_matrix.items():
        cell = row.get(eid, "?")
        if cell in ("Y", "Y*"):
            supported.append(family)
        elif cell == "partial":
            partial.append(family)
        elif cell == "N":
            unsupported.append(family)
        else:  # "?", "—", anything else: no record states support
            unknown.append(family)

    return {
        "id": eid,
        "name": info.get("name") or eid,
        "rid": rid,
        "license": info.get("license"),
        "status": info.get("status"),
        "supported_backends": info.get("supported_backends") or [],
        "best_for": info.get("best_for") or [],
        "avoid_for": info.get("avoid_for") or [],
        "quant_formats": quant_formats(raw_formats),
        "supported_formats_raw": raw_formats,
        "families_supported": len(supported),
        "families_supported_list": supported,
        "families_partial": partial,
        "families_unsupported": unsupported,
        "families_unknown": unknown,
        "families_total_in_matrix": len(gen_matrix),
    }


# Hardware classes, matched against pick.json hardware rows. solo/multi pick
# the engine pick_index.engine_for() picks at concurrency 1 and >1 for that
# vendor (Apple is mlx-lm at every tier there; CPU rows only exist at the
# solo/few tiers, so "multi" for CPU means the few-people tier).
CLASSES = [
    {
        "id": "cuda",
        "label": "NVIDIA — CUDA",
        "answer_first": ("On an RTX 40/50 series card use llama.cpp for one user "
                         "and vLLM for several."),
        "solo_engine": "llama.cpp",
        "solo_label": "one user",
        "multi_engine": "vllm",
        "multi_label": "several users",
        "matches": lambda h: h.get("vendor") == "nvidia",
    },
    {
        "id": "rocm",
        "label": "AMD — ROCm (Vulkan fallback)",
        "answer_first": ("On an AMD Radeon card use llama.cpp for one user and "
                         "vLLM for several — and read vLLM's AMD caveats below "
                         "before you commit."),
        "solo_engine": "llama.cpp",
        "solo_label": "one user",
        "multi_engine": "vllm",
        "multi_label": "several users",
        "matches": lambda h: h.get("vendor") == "amd",
    },
    {
        "id": "vulkan-sycl",
        "label": "Intel — Vulkan / SYCL",
        "answer_first": ("On an Intel Arc or Flex card use llama.cpp (Vulkan or "
                         "SYCL) for one user and vLLM (XPU) for several."),
        "solo_engine": "llama.cpp",
        "solo_label": "one user",
        "multi_engine": "vllm",
        "multi_label": "several users",
        "matches": lambda h: h.get("vendor") == "intel",
    },
    {
        "id": "metal-unified",
        "label": "Apple Silicon — Metal / unified memory",
        "answer_first": ("On a Mac use MLX-LM for one user; for several users "
                         "use vLLM-Metal, the community plugin that puts vLLM's "
                         "paged KV on unified memory."),
        "solo_engine": "mlx-lm",
        "solo_label": "one user",
        "multi_engine": "vllm-metal",
        "multi_label": "several users",
        "matches": lambda h: h.get("vendor") == "apple",
    },
    {
        "id": "cpu",
        "label": "CPU only",
        "answer_first": ("With no GPU at all use llama.cpp — it is the only "
                         "engine here whose record lists a CPU path as a "
                         "primary target, and it is what every CPU pick uses."),
        "solo_engine": "llama.cpp",
        "solo_label": "one user",
        "multi_engine": "llama.cpp",
        "multi_label": "a small group (the 3–5-people pick tier; there is no team-tier CPU pick)",
        "matches": lambda h: h.get("class") == "cpu",
    },
]


def recommendation(slot: str, label: str, engine: dict) -> dict:
    return {
        "slot": slot,
        "label": label,
        "engine_id": engine["id"],
        "name": engine["name"],
        "rid": engine["rid"],
        "license": engine["license"],
        "why_best_for": engine["best_for"],
        "does_badly": engine["avoid_for"],
        "quant_formats": engine["quant_formats"],
        "supported_backends": engine["supported_backends"],
        "families_supported": engine["families_supported"],
        "families_supported_list": engine["families_supported_list"],
        "families_partial": engine["families_partial"],
        "families_total_in_matrix": engine["families_total_in_matrix"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(JOINED / "engines.json"))
    args = ap.parse_args()

    compat = json.loads((JOINED / "compatibility.json").read_text(encoding="utf-8"))
    pick = json.loads((JOINED / "pick.json").read_text(encoding="utf-8"))
    gen_matrix = parse_generation_matrix(
        ROOT / "docs" / "13-model-compatibility.md", compat["engines"])

    engines = {eid: build_engine(eid, compat.get("engine_info", {}).get(eid, {}),
                                 gen_matrix)
               for eid in compat["engines"]}

    # Cross-check the class recommendations against what pick.json actually
    # picks per hardware row and user tier.
    hw_by_id = {h["id"]: h for h in pick["hardware"]}
    pick_counts: Counter = Counter()
    for a in pick["answers"]:
        hw = hw_by_id.get(a["h"])
        if not hw:
            continue
        for r in a.get("results", []):
            pick_counts[(a["h"], a["u"], r.get("engine_id"))] += 1

    classes_out = []
    for cls in CLASSES:
        rows = [h for h in pick["hardware"] if cls["matches"](h)]
        evidence = Counter()
        for h in rows:
            for uid in ("solo", "few", "team"):
                for pid, eng in PICK_TO_ENGINE.items():
                    n = pick_counts.get((h["id"], uid, pid), 0)
                    if n:
                        evidence[(uid, eng)] += n
        classes_out.append({
            "id": cls["id"],
            "label": cls["label"],
            "answer_first": cls["answer_first"],
            "hardware": [{"id": h["id"], "label": h["label"],
                          "vram_gb": h.get("vram_gb"), "ram_gb": h.get("ram_gb"),
                          "class": h.get("class"), "vendor": h.get("vendor"),
                          "backends": h.get("backends") or []} for h in rows],
            "recommendations": [
                recommendation("solo", cls["solo_label"],
                               engines[cls["solo_engine"]]),
                recommendation("multi", cls["multi_label"],
                               engines[cls["multi_engine"]]),
            ],
            "pick_evidence": [
                {"users": u, "engine_id": e, "results": n}
                for (u, e), n in sorted(evidence.items())
            ],
            "no_pick_rows": not rows,
        })

    llama, vllm = engines["llama.cpp"], engines["vllm"]
    doc = {
        "generated": pick.get("generated"),
        "method": {
            "why_source": "engine_info.best_for in compatibility.json, quoted "
                          "verbatim (llama.cpp's joined entry is empty, so its "
                          "lines come from data/engines/llama-cpp.json, the "
                          "record engine_info is built from)",
            "badly_source": "engine_info.avoid_for, quoted verbatim, same source",
            "quant_source": "supported_formats in data/engines/*.json",
            "family_source": "docs/13-model-compatibility.md §3.1 generation "
                             "matrix; Y and Y* count as supported. The matrix "
                             "field in compatibility.json holds the §1 "
                             "family-definition table (3 columns), not engine "
                             "cells, so §3.1 is parsed directly.",
            "recommendation_source": "pick.json: engine_for() picks llama.cpp "
                                     "solo / vLLM multi on GPU vendors and "
                                     "mlx-lm on Apple; counts per class are in "
                                     "pick_evidence",
            "caveat": "Family counts say what records state, not what runs "
                      "well: '?' means no record states support, not that "
                      "support is absent. Nothing here is a measurement.",
        },
        "families": compat["families"],
        "generation_families": list(gen_matrix.keys()),
        "classes": classes_out,
        "engines": engines,
        "llama_vs_vllm": {
            "llama_better": llama["best_for"],
            "llama_badly": llama["avoid_for"],
            "vllm_better": vllm["best_for"],
            "vllm_badly": vllm["avoid_for"],
            "llama_engine": recommendation("solo", "one user", llama),
            "vllm_engine": recommendation("multi", "several users", vllm),
        },
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")

    for c in classes_out:
        recs = c["recommendations"]
        print(f"{c['id']}: {len(c['hardware'])} hardware rows | "
              f"solo={recs[0]['name']} "
              f"({recs[0]['families_supported']}/{recs[0]['families_total_in_matrix']} families, "
              f"{', '.join(recs[0]['quant_formats'])}) | "
              f"multi={recs[1]['name']} "
              f"({recs[1]['families_supported']}/{recs[1]['families_total_in_matrix']} families, "
              f"{', '.join(recs[1]['quant_formats'])})")
    print(f"engines.json: {len(classes_out)} classes, {len(engines)} engines, "
          f"{out.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
