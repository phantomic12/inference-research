#!/usr/bin/env python3
"""Build ``buy.json`` — what to buy for $B, and what it runs.

Spec: docs/37-decision-surface-spec.md §3.2. This tool is the hardware side of
the decision surface: pick.json answers "given hardware, what do I run?", this
file answers the inverse — "given a budget, which single accelerator can a
person actually buy, and what does it run?"

Inputs (both already in site/public/joined/):

    flops_per_dollar.json  accelerator prices: cheapest verified asking price
                           per accelerator, with the listing count and the
                           asking band (price_low..price_high) behind it
    pick.json              the hardware presets and the runnable
                           (model, quant, engine, est. tok/s) answers

Method
------
Budget buckets are fixed asking-price bands: under $500, $500-1000,
$1000-2000, $2000-4000 and $4000+. A row lands in the bucket containing its
cheapest asking price (price_usd), on a [min, max) basis, so a $500 card is a
$500-1000 card and a $4,000 card opens the top bucket.

Every option carries its price_usd, the asking band and listing count it came
from, VRAM, memory bandwidth, dollars per TFLOP, a "runs" list, a one-line
why, and a watch_out naming the option's real weakness.

What each option runs: the best two models are taken from pick.json's solo
answers (coding first, then knowledge) on the hardware row whose id matches
the accelerator. Where pick.json has no preset with that id (most datacenter
and exotic parts), the nearest pick hardware row is used instead — nearest by
VRAM first, then bandwidth — and the run says which pick preset it came from.
A run is kept only if its pick footprint still fits 92% of the bought card's
VRAM; its est_tok_s is the pick estimate rescaled by the bandwidth ratio when
the preset's bandwidth differs from the bought card's (it does not for an
exact id match, where the two files agree). est_tok_s stays an estimate
everywhere: a bandwidth roofline number from pick.json, never a measurement.

Exclusions (each excluded row is named in the output's "excluded" list with
its reason, and counted in "counts"):

    rental            price_unit is not "per-accelerator" (per-GPU-hour
                      rental rates are not a purchase price, however cheap
                      the hourly figure looks next to a buying budget)
    system_scale      the row is priced inside a multi-accelerator system, not
                      as a single-unit purchase (flops_per_dollar flags these
                      with system_scale; rack-scale products such as the
                      NVL72 and SuperPoD lines are also caught here when the
                      listing title or product name shows the figure is a
                      per-accelerator share of a rack, not a unit price)
    multi_unit        the cheapest listing is a multi-unit bundle divided down
                      to a per-accelerator figure (divisor != 1); you cannot
                      buy one unit at that price
    adapter_only      the product is the carrier/adapter, not a GPU (bare
                      SXM/OAM modules are kept — they are single GPUs — but
                      their watch_out says a carrier, cooling and host are
                      still to buy)
    no_price          the row has no usable price_usd
    duplicate         the same accelerator also appears at a cheaper eligible
                      asking price; only the cheapest row per accelerator is
                      kept, because that is the price a buyer in the bucket
                      actually pays

Budget bands with no eligible listings are omitted from "budgets" and counted
in counts.bands_with_no_listings, rather than shown as empty findings.

dollars_per_tflop is copied from the flops_per_dollar row. The few rows scored
on INT8 TOPS instead of TFLOPS (e.g. Instinct MI250) have no dollars_per_tflop;
for those it is computed as price_usd / roofline.json dense_tflops and the
option's "tflops_basis" field says so.

Usage:  python3 tools/buy_plan.py [--out site/public/joined/buy.json]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
JOINED = ROOT / "site" / "public" / "joined"

# (id, label, min_usd inclusive, max_usd exclusive or None)
BUCKETS = [
    ("under-500", "Under $500", 0, 500),
    ("500-1000", "$500-1,000", 500, 1000),
    ("1000-2000", "$1,000-2,000", 1000, 2000),
    ("2000-4000", "$2,000-4,000", 2000, 4000),
    ("4000-plus", "$4,000 and up", 4000, None),
]

FIT_FRACTION = 0.92  # pick.json's fit threshold, applied to the bought card
RUN_TASKS = ["coding", "knowledge", "agentic"]  # first two distinct models win

ADAPTER_RE = re.compile(r"\badapter\b|carrier (board|chassis)", re.IGNORECASE)
BARE_MODULE_RE = re.compile(r"\bsxm\d?\b|\boam\b|bare module", re.IGNORECASE)
RACK_RE = re.compile(r"nvl72|superpod|cloudmatrix", re.IGNORECASE)
MULTI_PRESET_RE = re.compile(r"^\d+x")


def is_rack_derived(row: dict) -> bool:
    """Per-accelerator share of a rack-scale system, not a unit price."""
    texts = [row.get("name") or ""]
    texts += [l.get("title") or "" for l in row.get("listings") or []]
    return any(RACK_RE.search(t) for t in texts)


def money(v) -> str:
    return f"${v:,.0f}"


def load_json(name: str) -> dict:
    return json.loads((JOINED / name).read_text())


def is_adapter_only(row: dict) -> bool:
    """The listing sells the carrier/adapter itself, not a GPU."""
    texts = [row.get("supply") or "", row.get("listing", {}).get("title") or ""]
    return any(ADAPTER_RE.search(t) for t in texts)


# Vendors whose accelerator a private buyer can actually run: a driver, a
# framework, and hobbyist evidence that it works. Everything else is a research
# part priced for someone with a support contract.
RETAIL_VENDORS = {"nvidia", "amd", "intel", "apple"}

# Server-only form factors. An SXM2/SXM4/OAM part needs a carrier board and a
# chassis; the listing price is for the module alone.
SERVER_FORM = re.compile(r"(?i)\b(sxm2|sxm4|sxm5|sxm|oam)\b")


def exclusion_reason(row: dict) -> str | None:
    """Why this flops_per_dollar row cannot be a buy option, or None."""
    if row.get("price_usd") is None:
        return "no usable purchase price"
    if row.get("price_unit") != "per-accelerator":
        return (f"not a purchase: price is {row.get('price_unit')} "
                f"({row.get('price_class')} market), not per-accelerator")
    if row.get("system_scale"):
        return "priced per accelerator inside a multi-accelerator system, not a single-unit purchase"
    if is_rack_derived(row):
        return "per-accelerator figure derived from a rack-scale system (NVL72/SuperPoD class), not a single-unit purchase"
    if (row.get("divisor") or 1) != 1:
        return (f"multi-unit listing divided down by {row.get('divisor')}; "
                "one unit cannot be bought at the per-accelerator figure")
    if is_adapter_only(row):
        return "the product is the adapter/carrier, not a GPU"
    if SERVER_FORM.search(row.get("name") or ""):
        return ("server-only form factor (SXM/OAM): the listing is the module, and it needs "
                "a carrier board and chassis to run")
    if (row.get("vendor") or "") not in RETAIL_VENDORS:
        return ("specialised accelerator with no retail driver stack for a private buyer; "
                "supported through the vendor's own SDK and contract")
    return None


def exclusion_kind(reason: str) -> str:
    prefixes = (("no usable", "no_price"), ("not a purchase", "rental"),
                ("priced per accelerator inside", "system_scale"),
                ("per-accelerator figure derived", "system_scale"),
                ("multi-unit", "multi_unit"), ("the product is", "adapter_only"),
                ("server-only form factor", "server_form"),
                ("specialised accelerator", "exotic_vendor"))
    for prefix, kind in prefixes:
        if reason.startswith(prefix):
            return kind
    return "other"


def roofline_tflops(roof: dict) -> dict[str, float]:
    out = {}
    for acc in roof.get("accelerators", []):
        rid = acc.get("rid") or ""
        accel = rid.split("/", 1)[1] if "/" in rid else None
        tf = acc.get("dense_tflops")
        if accel and tf:
            out[accel] = float(tf)
    return out


def dollars_per_tflop(row: dict, roof_tf: dict) -> tuple[float | None, str]:
    if row.get("dollars_per_tflop") is not None:
        return round(float(row["dollars_per_tflop"]), 3), "flops_per_dollar row"
    tf = row.get("tflops") or roof_tf.get(row.get("accel", ""))
    if tf and row.get("price_usd") is not None:
        return round(float(row["price_usd"]) / float(tf), 3), "price / roofline dense_tflops"
    return None, "not recorded"


def nearest_pick_hardware(accel: str, row: dict, pick_hw: list[dict]) -> dict | None:
    """Exact id match, else nearest single-GPU/unified preset by VRAM then bandwidth."""
    by_id = {h["id"]: h for h in pick_hw}
    if accel in by_id:
        return by_id[accel]
    # Single-GPU presets only, same vendor first (engine/stack match matters
    # more than raw VRAM proximity), then VRAM, then bandwidth.
    candidates = [h for h in pick_hw if h.get("class") in ("gpu", "unified")
                  and not MULTI_PRESET_RE.match(h.get("id", ""))]
    same_vendor = [h for h in candidates if h.get("vendor") == row.get("vendor")]
    pool = same_vendor or candidates
    if not pool:
        return None
    vram, bw = row.get("vram_gb") or 0, row.get("memory_bandwidth_gbps") or 0
    return min(pool,
               key=lambda h: (abs((h.get("vram_gb") or 0) - vram),
                              abs((h.get("bw_gbps") or 0) - bw)))


def runs_for(row: dict, pick: dict, pick_hw: list[dict]) -> tuple[list[dict], dict | None]:
    """One pick.json solo run per task (coding, agentic, knowledge) that fits."""
    hw = nearest_pick_hardware(row["accel"], row, pick_hw)
    if hw is None:
        return [], None
    answers = {(a["h"], a["t"], a["u"]): a for a in pick["answers"]}
    vram = row.get("vram_gb") or 0
    bw_buy = float(row.get("memory_bandwidth_gbps") or hw.get("bw_gbps") or 0)
    bw_src = float(hw.get("bw_gbps") or 0)
    runs, seen = [], set()
    for task in RUN_TASKS:
        ans = answers.get((hw["id"], task, "solo"))
        if not ans or ans.get("no_fit"):
            continue
        for res in ans.get("results", []):
            if res["model_id"] in seen:
                continue
            if (res.get("footprint_gib") or 0) > FIT_FRACTION * vram:
                continue
            est = int(res["est_tok_s"])
            scaled = False
            if res.get("fit") == "gpu" and bw_src and bw_buy and abs(bw_buy - bw_src) / bw_src > 0.01:
                est = max(1, round(est * bw_buy / bw_src))
                scaled = True
            runs.append({
                "task": task,
                "model": res["name"],
                "model_id": res["model_id"],
                "quant_label": res["quant_label"],
                "footprint_gib": res["footprint_gib"],
                "fit": res["fit"],
                "engine": res["engine"],
                "est_tok_s": est,
                "pick_hardware": hw["id"],
                "est_scaled_by_bandwidth": scaled,
            })
            seen.add(res["model_id"])
            break
        if len(runs) == 3:
            break
    return runs, hw


def stack_weakness(vendor: str, hw: dict | None, *, exact_match: bool) -> str | None:
    if vendor == "nvidia":
        # pick preset matches the card, so its CUDA answers transfer directly.
        return None
    if exact_match:
        # A pick preset exists for this exact card on its native stack.
        return None
    names = {"amd": "ROCm/Vulkan", "intel": "SYCL/Vulkan", "apple": "Metal/MLX"}
    stack = names.get(vendor)
    if stack is None:
        backends = (hw or {}).get("backends") or []
        stack = "/".join(b.upper() if b != "vulkan" else "Vulkan" for b in backends) or "vendor"
        return (f"driver support is the risk: no pick preset exists for this vendor's "
                f"stack, so the run is borrowed from a {stack} preset and engine "
                "releases for this card land late or not at all")
    return (f"driver support is the risk: this runs on the {stack} stack, not CUDA, "
            "so engine releases land late or not at all")


def watch_out_for(row: dict, hw: dict | None, dpt: float | None) -> str:
    caveats = " ".join(row.get("caveats") or []).lower()
    parts: list[str] = []
    if "no flash-attention" in caveats or "pre-ampere" in caveats:
        parts.append("pre-Ampere design: no bf16 figure and no flash-attention kernels "
                     "in most stacks, so modern serving engines largely pass it by")
    elif BARE_MODULE_RE.search(row.get("accel", "")) or \
            BARE_MODULE_RE.search(row.get("listing", {}).get("title") or ""):
        parts.append("bare datacenter module, not a card: a carrier board, cooling "
                     "and a compatible host still have to be bought")
    exact = hw is not None and hw.get("id") == row.get("accel")
    stack = stack_weakness(row.get("vendor", ""), hw, exact_match=exact)
    if stack:
        parts.append(stack)
    bw = row.get("memory_bandwidth_gbps") or 0
    price = row.get("price_usd") or 0
    # Bandwidth per dollar, not raw bandwidth: a dear card with modest GB/s
    # is bandwidth-poor as a purchase even at 900 GB/s.
    if bw and price and bw / price < 1.0:
        parts.append(f"bandwidth per dollar is the ceiling: {bw:g} GB/s for "
                     f"{money(price)} caps decode speed whatever fits in the VRAM")
    elif bw and bw < 700:
        parts.append(f"memory bandwidth is the ceiling: {bw:g} GB/s caps decode "
                     "speed whatever model fits in the VRAM")
    vram = row.get("vram_gb") or 0
    if vram and vram <= 16:
        parts.append(f"only {vram:g} GB of VRAM: anything beyond small models at "
                     "aggressive quants spills or does not fit")
    tdp = row.get("tdp_w")
    if tdp and tdp >= 450:
        parts.append(f"{tdp:g} W board power: cooling and PSU headroom are part of the real cost")
    if any("draft" in c.lower() for c in row.get("caveats") or []):
        parts.append("the price is a draft, unverified figure — confirm it before budgeting")
    low, high = row.get("price_low"), row.get("price_high")
    if low and high and high > 2 * low:
        parts.append(f"asking prices sprawl from {money(low)} to {money(high)}; "
                     f"the {money(row['price_usd'])} figure is the cheapest listing, not the typical one")
    if row.get("price_class") == "used":
        parts.append("used asking price, not a completed sale, and no warranty")
    if not parts:
        parts.append("asking price, not a completed sale")
    return "; ".join(parts[:2]) + "."


def why_for(row: dict, bucket_options: list[dict], dpt: float | None) -> str:
    vram = row.get("vram_gb")
    bw = row.get("memory_bandwidth_gbps")
    bits = []
    if vram:
        bits.append(f"{vram:g} GB")
    if bw:
        bits.append(f"{bw:g} GB/s")
    head = " and ".join(bits) if bits else "No VRAM/bandwidth figure recorded"
    ranked: list[float] = []
    rank = None
    if dpt is not None:
        ranked = sorted(o["dollars_per_tflop"] for o in bucket_options
                        if o["dollars_per_tflop"] is not None)
        rank = ranked.index(dpt) + 1 if dpt in ranked else None
    tail = (f"${dpt:.2f} per TFLOP ranks #{rank} of {len(ranked)} priced options in this bucket."
            if rank else "No dollars-per-TFLOP figure is recorded for it.")
    return (f"{head} for {money(row['price_usd'])} ({row.get('price_class')}, "
            f"{row.get('listing_count')} listing{'s' if (row.get('listing_count') or 0) != 1 else ''}); {tail}")


def build(flops: dict, pick: dict, roof: dict) -> dict:
    pick_hw = pick["hardware"]
    roof_tf = roofline_tflops(roof)
    excluded: list[dict] = []
    counts = {"rows_in": len(flops["rows"]), "options_out": 0,
              "excluded_rental": 0, "excluded_system_scale": 0,
              "excluded_multi_unit": 0, "excluded_adapter_only": 0,
              "excluded_no_price": 0, "excluded_server_form": 0,
              "excluded_exotic_vendor": 0, "duplicates_collapsed": 0,
              "bands_with_no_listings": 0}

    eligible: dict[str, dict] = {}
    for row in flops["rows"]:
        reason = exclusion_reason(row)
        if reason:
            counts[f"excluded_{exclusion_kind(reason)}"] += 1
            excluded.append({"accel": row.get("accel"), "name": row.get("name"),
                             "price_usd": row.get("price_usd"), "reason": reason})
            continue
        accel = row["accel"]
        current = eligible.get(accel)
        if current is not None:
            keep, drop = (row, current) if row["price_usd"] < current["price_usd"] else (current, row)
            eligible[accel] = keep
            counts["duplicates_collapsed"] += 1
            excluded.append({"accel": accel, "name": drop.get("name"),
                             "price_usd": drop.get("price_usd"),
                             "reason": "same accelerator kept at a cheaper eligible asking price"})
        else:
            eligible[accel] = row

    def bucket_of(price: float) -> tuple[str, str, float, float | None] | None:
        for bid, label, lo, hi in BUCKETS:
            if price >= lo and (hi is None or price < hi):
                return bid, label, lo, hi
        return None

    grouped: dict[str, list[dict]] = {bid: [] for bid, *_ in BUCKETS}
    meta: dict[str, dict] = {}
    for row in eligible.values():
        found = bucket_of(float(row["price_usd"]))
        if not found:
            continue
        bid, label, lo, hi = found
        meta[bid] = {"id": bid, "label": label, "usd": hi if hi is not None else lo,
                     "min_usd": lo, "max_usd": hi}
        dpt, basis = dollars_per_tflop(row, roof_tf)
        runs, hw = runs_for(row, pick, pick_hw)
        low, high = row.get("price_low"), row.get("price_high")
        band = money(low) if low == high else f"{money(low)}–{money(high)}"
        n = row.get("listing_count") or 0
        grouped[bid].append({
            "accel": row["accel"],
            "name": row["name"],
            "vendor": row.get("vendor"),
            "price_usd": row["price_usd"],
            "price_class": row.get("price_class"),
            "price_low": low,
            "price_high": high,
            "listing_count": n,
            "price_note": f"{row.get('price_class')}, {n} listing{'s' if n != 1 else ''}, {band}",
            "vram_gb": row.get("vram_gb"),
            "bw_gbps": row.get("memory_bandwidth_gbps"),
            "tdp_w": row.get("tdp_w"),
            "tflops": row.get("tflops"),
            "dollars_per_tflop": dpt,
            "tflops_basis": basis,
            "pick_hardware": hw["id"] if hw else None,
            "runs": runs,
            "why": "",          # filled below, once bucket ranks are known
            "watch_out": watch_out_for(row, hw, dpt),
            "caveats": row.get("caveats") or [],
            "_row": row,
        })

    budgets = []
    for bid, *_ in BUCKETS:
        options = grouped[bid]
        if not options:
            counts["bands_with_no_listings"] += 1
            continue
        options.sort(key=lambda o: (o["dollars_per_tflop"] is None,
                                    o["dollars_per_tflop"] or 0, o["price_usd"]))
        for opt in options:
            row = opt.pop("_row")
            opt["why"] = why_for(row, options, opt["dollars_per_tflop"])
        counts["options_out"] += len(options)
        budgets.append({**meta[bid], "options": options})

    return {
        "generated": flops.get("generated"),
        "method": {
            "what": "Single accelerators a person can actually buy per budget band, "
                    "with the models each one runs. Prices are the cheapest verified "
                    "asking price per accelerator in flops_per_dollar.json; every "
                    "option carries the asking band and listing count behind it.",
            "buckets": "Asking-price bands on price_usd: under $500, $500-1,000, "
                       "$1,000-2,000, $2,000-4,000, $4,000 and up ([min, max) basis). "
                       "Bands with no eligible listings are omitted and counted.",
            "runs": "Best two solo answers (coding, then knowledge) from pick.json on "
                    "the hardware preset with the matching id, else the nearest preset "
                    "by VRAM then bandwidth. A run is kept only if its pick footprint "
                    "fits 92% of the bought card's VRAM; est_tok_s is the pick "
                    "bandwidth estimate, rescaled by bandwidth ratio when the preset "
                    "bandwidth differs. Estimates, not measurements.",
            "excluded": "Rental (per-GPU-hour) rows, system_scale rows, multi-unit "
                        "listings divided down per accelerator, adapter/carrier-only "
                        "products, rows with no price, and duplicate accelerator rows "
                        "priced above the cheapest eligible listing. Each is named in "
                        "the excluded list with its reason.",
            "caveat": "Asking prices, not completed sales; theoretical TFLOPS is not "
                      "delivered throughput. Read watch_out before buying.",
        },
        "counts": counts,
        "excluded": excluded,
        "budgets": budgets,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(JOINED / "buy.json"))
    args = ap.parse_args()

    flops, pick, roof = load_json("flops_per_dollar.json"), load_json("pick.json"), load_json("roofline.json")
    doc = build(flops, pick, roof)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, separators=(",", ":")) + "\n")

    print(f"buy.json: {doc['counts']['options_out']} options in "
          f"{len(doc['budgets'])} budget bands, {len(doc['excluded'])} excluded rows, "
          f"{out.stat().st_size / 1024:.0f} KB")
    for bucket in doc["budgets"]:
        top = bucket["options"][0]
        run0 = top["runs"][0] if top["runs"] else {}
        print(f"  {bucket['label']}: top {top['name']} at {money(top['price_usd'])} "
              f"({top['price_note']}), ${top['dollars_per_tflop']} per TFLOP"
              + (f"; runs {run0.get('model')} at ~{run0.get('est_tok_s')} tok/s est."
                 if run0 else "; no pick.json run fits"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
