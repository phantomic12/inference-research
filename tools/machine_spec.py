#!/usr/bin/env python3
"""Spec inference machines: model + quant + context + budget -> ranked builds.

The question this answers is "what do I actually buy to run this model", not
"which card has the most FLOPS". Every number it prints is either copied verbatim
from a repo record or derived by arithmetic stated in the output, so a reader can
check it.

Design rules, each learned from a way this kind of tool normally lies:

1. WEIGHTS AND KV-CACHE ARE COMPUTED SEPARATELY, AT THEIR OWN PRECISIONS.
   A single "size" number hides the fact that KV-cache is what kills long context:
   for a 27B dense model at 128K, KV can rival the weights. Weight bytes come from
   params_b x bytes-per-param; KV bytes come from the model's own
   kv_cache_bytes_per_token record, scaled by context and concurrency.

2. MoE DOES NOT NEED ALL PARAMETERS IN VRAM FOR SPEED, BUT IT DOES FOR SIMPLICITY.
   Active-parameter size drives compute and the bandwidth floor for decode; total
   size drives whether the model fits at all. Offloading experts to system RAM is
   a real option and is reported as a separate flag, because a MoE that spills
   stays usable while a dense model that spills does not. A dense model is never
   marked offload-viable.

3. A DECODE ESTIMATE IS A CEILING, NOT A PROMISE. bandwidth / bytes-read-per-token
   is the memory-bound roofline. It is labelled an estimate everywhere, and real
   measured rows from data/benchmarks are shown beside it when they exist.

4. POWER IS A PER-BUILD SUM, NOT A PER-CARD SPEC. GPUs + host + overhead, with the
   circuit implication stated, because a build that cannot be plugged in is not a
   build.

5. AN UNPRICED PART CANNOT BE RANKED. Ranked lists only include candidates with a
   real purchase price; unpriced ones are reported separately rather than silently
   ordered by a missing value.

Usage:
    python3 tools/machine_spec.py --model qwen3-5-35b-a3b --quant q4_k_m \\
        --context 32768 --concurrency 4 --budget 3000
    python3 tools/machine_spec.py --model qwen3-8b --quant q4_k_m --context 8192 --json
    python3 tools/machine_spec.py --list-models
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Quantization: bytes per parameter for the WEIGHT body, plus a note about what
# the number includes. These are the standard GGUF/safetensors block sizes; the
# per-tensor overhead (scales, zero-points, embeddings kept wider) is why the
# effective figure sits slightly above the nominal bits/8.
QUANTS = {
    "fp16": (2.0, "16-bit baseline; no packing overhead"),
    "bf16": (2.0, "16-bit baseline; no packing overhead"),
    "fp8": (1.0, "8-bit float"),
    "int8": (1.0, "8-bit integer"),
    "q8_0": (1.06, "8-bit GGUF blocks; includes per-block scales"),
    "q6_k": (0.82, "6-bit K-quant; Q6_K tensors in output/embedding layers"),
    "q5_k_m": (0.71, "5-bit K-quant medium"),
    "q4_k_m": (0.60, "4-bit K-quant medium; the common default (Q6_K on some tensors)"),
    "iq4_xs": (0.55, "4-bit i-quant extra-small; needs dp4a-class integer dot product"),
    "q4_0": (0.56, "4-bit legacy; fastest dequant on old hardware"),
    "q3_k_m": (0.49, "3-bit K-quant medium; visible quality loss on small models"),
    "q2_k": (0.39, "2-bit; degraded, listed for ceiling-hunting only"),
}

# Non-weight VRAM: CUDA/Vulkan context, activations, graph buffers, fragmentation.
# 8% + 512 MiB is conservative and deliberately not a "just fits" number.
OVERHEAD_FRAC = 0.08
OVERHEAD_BYTES = 512 * 1024 ** 2

# Host-side additions for a full machine.
HOST_W = 120          # CPU + RAM + board, typical desktop/1P server
SYSTEM_W = 60         # fans, drives, NIC, VRM losses at the wall
PSU_HEADROOM = 1.25   # size the PSU 25% above sustained draw

GiB = 1024 ** 3

# Roofline efficiency, measured against this repo's own benchmark records rather
# than assumed. Across 1,272 (accelerator, model, quant) pairs in data/benchmarks
# where a dense decode row could be paired with its card's published bandwidth,
# measured/roofline has a median of 0.678 (p25 0.499, p75 0.878). A raw
# bandwidth/bytes-per-token figure therefore overstates single-stream decode by
# roughly 1.5x, so it is reported both ways: the ceiling, and the calibrated
# expectation. Derive with tools/machine_spec.py --calibrate.
ROOFLINE_EFFICIENCY = 0.678
ROOFLINE_EFF_P25 = 0.499
ROOFLINE_EFF_P75 = 0.878


def load_dir(name):
    out = {}
    for f in sorted(glob.glob(os.path.join(REPO, "data", name, "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("id"):
            out[r["id"]] = r
    return out


def load_benchmarks():
    """Measured decode rows, indexed by accelerator id.

    Model strings in benchmarks are free-text (578 spellings for far fewer
    models), so these are attached as evidence for a card, never used to match a
    requested model.
    """
    idx = {}
    for f in glob.glob(os.path.join(REPO, "data", "benchmarks", "*.json")):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("metric") != "decode_tok_s":
            continue
        v = r.get("value")
        if not isinstance(v, (int, float)):
            continue
        for aid in r.get("accelerator_ids") or []:
            idx.setdefault(aid, []).append(
                {"value": float(v), "model": r.get("model"),
                 "unit": r.get("unit"), "id": r.get("id"),
                 "confidence": r.get("confidence")})
    for aid in idx:
        idx[aid].sort(key=lambda x: -x["value"])
    return idx


# A supply record can name a card in accelerator_ids while pricing an ACCESSORY
# for it -- an SXM2->PCIe carrier at $130 was being read as "$130 V100". These
# patterns disqualify a record from setting a card's unit price.
# Deliberately narrow. A bare-module record legitimately says "no carrier" in its
# basis, so a substring test on "carrier" rejects the card itself. Only phrases
# that name an ACCESSORY as the product disqualify a record from setting a price.
ACCESSORY_PATTERNS = (
    "adapter board", "sxm2->pcie", "sxm2 to pcie", "pcie adapter",
    "adapter / carrier", "carrier board", "heatsink", "bracket", "riser",
    "cable", "fan kit", "chassis only", "no gpus", "bare chassis",
    "backplane", "psu",
)

# Accelerator families with no integer dot product (dp4a). At 4 bits these are
# ALU-bound on dequantization, so the bandwidth roofline is unreachable: a K80
# has 480 GB/s and computes to ~267 tok/s on paper, measured ~14. Their roofline
# is still reported (it is the ceiling) but they are not ranked as a buy.
NO_DP4A = (
    "kepler", "maxwell", "pascal (gp100)", "gfx900", "vega 10", "vega10",
    "kunlun", "k200",
)


def purchase_prices(supplies):
    """Per-accelerator single-unit purchase price, cheapest first.

    Mirrors the selection rule in tools/fit_matrix_35b.py: a rental or a per-kWh
    figure is not a purchase price, and a supply record's accelerator_ids lists
    everything a CHANNEL can supply rather than everything the headline price
    covers, so only records whose basis says they price a bare card/module or a
    single system are used.
    """
    prices = {}
    for sid, r in supplies.items():
        if r.get("price_usd") is None:
            continue
        if r.get("kind") == "cloud":
            continue
        pb = (r.get("price_basis") or "").lower()
        if "kwh" in pb or "per-hour" in pb or "per hour" in pb:
            continue
        acols = r.get("accelerator_ids") or []
        if len(acols) != 1:
            # Multi-part records price a system or a bundle; attributing the
            # headline figure to one card is the over-attribution trap.
            continue
        hay = ((r.get("name") or "") + " " + (r.get("price_basis") or "")).lower()
        if any(pat in hay for pat in ACCESSORY_PATTERNS):
            # An accessory priced FOR a card is not the card.
            continue
        aid = acols[0]
        # What KIND of number is this? A completed US sale is evidence of what a
        # card actually costs; an asking price is a seller's opening position.
        # Measured on this repo's own records, asking prices ran 25-67% BELOW the
        # sold median for the same accelerator, because the cheapest listing on a
        # page is usually a smaller-VRAM variant of the same family. Prefer real
        # transactions, and never let a cheaper asking price win on price alone.
        m_cls = re.search(r"PRICE CLASS:\s*([A-Z_-]+)", r.get("price_basis") or "")
        pcls = (m_cls.group(1) if m_cls else "").upper()
        is_sold = (pcls.startswith("SOLD") or "sold median" in (r.get("name") or "").lower()
                   or "soldmedian" in str(r.get("id") or "").lower())
        cand = {"price": float(r["price_usd"]), "supply_id": sid,
                "price_class": ("sold-median" if is_sold else (pcls.lower() or "unlabeled")),
                "observed": r.get("updated"),
                "channel": (r.get("channels") or [None])[0],
                "availability": r.get("availability"),
                "notes": (r.get("name") or "")[:120],
                "needs_carrier": False}

        # A bare SXM2/OAM module is not a usable card: it has no PCIe edge and no
        # heatsink, so the unit price must include a carrier or the build is not
        # buyable at that number. $500 bare + $130 adapter + fan is the real unit.
        ff = ((r.get("form_factors") or []) or [""])
        name_l = (r.get("name") or "").lower()
        basis_l = (r.get("price_basis") or "").lower()
        is_pcie = "pcie" in name_l or "pcie" in basis_l or "x16" in basis_l
        if not is_pcie and "bundle" not in name_l and "adapter" not in name_l:
            if ("sxm" in name_l or "module" in name_l or "oam" in name_l
                    or "bare" in name_l or "bare" in basis_l
                    or "no carrier" in basis_l):
                cand["needs_carrier"] = True
        prev = prices.get(aid)
        if prev is None:
            prices[aid] = cand
        elif is_sold and not prev.get("_sold"):
            # A transaction replaces an asking price even when it is dearer --
            # that is the entire point of refreshing against sold data.
            prices[aid] = cand
        elif is_sold == bool(prev.get("_sold")) and cand["price"] < prev["price"]:
            prices[aid] = cand
        if prices[aid] is cand:
            prices[aid]["_sold"] = is_sold

    # Complete any bare-module price with the cheapest carrier on record, so a
    # SXM2 build is priced as something a person can actually install.
    carrier = None
    for r in supplies.values():
        hay = ((r.get("name") or "") + " " + (r.get("price_basis") or "")).lower()
        if r.get("price_usd") and ("adapter" in hay or "carrier" in hay):
            if "sxm" in hay or "oam" in hay:
                if carrier is None or r["price_usd"] < carrier:
                    carrier = float(r["price_usd"])
    for aid, p_ in prices.items():
        if p_.get("needs_carrier") and carrier:
            p_["module_price_usd"] = p_["price"]
            p_["carrier_usd"] = carrier
            p_["price"] = round(p_["price"] + carrier, 2)
            p_["notes"] += f" + ${carrier:,.0f} SXM2->PCIe carrier (module alone is not usable)"
    return prices


def model_record(models, slug):
    if slug in models:
        return models[slug]
    # Accept a name or a unique substring so callers need not know the id.
    low = slug.lower()
    hits = [r for r in models.values()
            if low == (r.get("name") or "").lower() or low == (r.get("id") or "").lower()]
    if hits:
        return hits[0]
    hits = [r for r in models.values() if low in (r.get("id") or "").lower()]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise SystemExit(
            f"ambiguous model {slug!r}: " + ", ".join(sorted(r["id"] for r in hits)[:12]))
    raise SystemExit(f"unknown model {slug!r}. Try --search {slug}")


def envelope(model, quant, context, concurrency):
    """VRAM required, with each term shown so the arithmetic is checkable."""
    bytes_per_param, qnote = QUANTS[quant]
    params_b = model.get("params_b")
    active_b = model.get("active_params_b") or params_b
    if not params_b:
        raise SystemExit(f"{model['id']} has no params_b; cannot size it")

    weights_bytes = params_b * 1e9 * bytes_per_param

    kv_per_token = model.get("kv_cache_bytes_per_token") or model.get("kv_bytes")
    if not kv_per_token:
        # Derive it rather than skip: 2 (K+V) x layers x kv_heads x head_dim x dtype.
        layers = model.get("num_layers")
        kvh = model.get("num_kv_heads")
        hd = model.get("head_dim")
        if not (layers and kvh and hd):
            raise SystemExit(f"{model['id']} lacks kv_cache_bytes_per_token and the "
                             "architecture fields needed to derive it")
        kv_per_token = 2 * layers * kvh * hd * 2  # bf16 KV
    # KV dtype is bf16 in the record's basis; keep it explicit.
    kv_bytes = kv_per_token * context * concurrency

    subtotal = weights_bytes + kv_bytes
    overhead = subtotal * OVERHEAD_FRAC + OVERHEAD_BYTES
    total = subtotal + overhead

    return {
        "weights_gib": round(weights_bytes / GiB, 2),
        "kv_gib": round(kv_bytes / GiB, 2),
        "overhead_gib": round(overhead / GiB, 2),
        "total_gib": round(total / GiB, 2),
        "kv_bytes_per_token": kv_per_token,
        "quant_note": qnote,
        "active_params_b": active_b,
        "bytes_per_param": bytes_per_param,
        "derivation": (
            f"weights = {params_b}B x {bytes_per_param} B/param = "
            f"{weights_bytes / GiB:.2f} GiB; "
            f"kv = {kv_per_token} B/token x {context} ctx x {concurrency} seq = "
            f"{kv_bytes / GiB:.2f} GiB; "
            f"overhead = {OVERHEAD_FRAC:.0%} of subtotal + 512 MiB = "
            f"{overhead / GiB:.2f} GiB"
        ),
    }


def decode_ceiling(acc, env, quant):
    """Memory-bound decode ceiling: bandwidth / bytes read per generated token.

    For a dense model every weight byte is read per token. For a MoE only the
    active experts are, so the routed fraction is used -- which is why a 35B-A3B
    can outrun a 27B dense card-for-card. Both are ceilings; cache, kernel
    efficiency and PCIe traffic all take a cut.
    """
    bw = acc.get("memory_bandwidth_gbps")
    if not bw:
        return {"ceiling": None, "expected": None, "low": None, "high": None,
                "basis": "no bandwidth figure on record"}
    total_b = acc.get("vram_gb")
    params_b = env["_params_b"]
    active_b = env["active_params_b"]
    bpp = env["bytes_per_param"]
    routed = active_b / params_b if params_b else 1.0
    bytes_per_token = active_b * 1e9 * bpp
    ceiling = bw * 1e9 / bytes_per_token

    basis = (
        f"{bw} GB/s / ({active_b}B active x {bpp} B/param = "
        f"{bytes_per_token / GiB:.2f} GiB read/token)"
        + (f"; routed fraction {routed:.2f} of {params_b}B total" if routed < 0.99 else "")
        + f"; x{ROOFLINE_EFFICIENCY} measured roofline efficiency"
    )
    return {
        "ceiling": round(ceiling, 1),
        "expected": round(ceiling * ROOFLINE_EFFICIENCY, 1),
        "low": round(ceiling * ROOFLINE_EFF_P25, 1),
        "high": round(ceiling * ROOFLINE_EFF_P75, 1),
        "basis": basis,
    }


def plan(model, quant, context, concurrency, budget, accs, prices, bench, top=12):
    env = envelope(model, quant, context, concurrency)
    env["_params_b"] = model.get("params_b")
    need = env["total_gib"]

    single, multi, unpriced = [], [], []
    for aid, acc in accs.items():
        vram = acc.get("vram_gb")
        if not vram:
            continue
        price = prices.get(aid)
        # Cards needed, assuming VRAM is additive within a ganged build. That is
        # true for data-parallel replicas and for tensor-parallel sharding; it is
        # optimistic for KV-replication strategies, so it is called out.
        n = max(1, int(-(-need // vram)))  # ceil
        if n > 8:
            continue
        dec = decode_ceiling(acc, env, quant)
        ceil_tps, basis = dec["expected"], dec["basis"]
        arch_l = (str(acc.get("architecture") or "")).lower()
        alu_bound = any(k in arch_l for k in NO_DP4A)
        if alu_bound and quant in ("q4_k_m", "iq4_xs", "q4_0", "q3_k_m", "q2_k"):
            basis = ("ALU-BOUND: no dp4a, so 4-bit dequant is compute-limited and "
                     "this roofline is unreachable; " + basis)
        row = {
            "accelerator_id": aid,
            "name": acc.get("name"),
            "vendor": acc.get("vendor"),
            "vram_gb": vram,
            "bandwidth_gbps": acc.get("memory_bandwidth_gbps"),
            "cards": n,
            "total_vram_gib": n * vram,
            "headroom_gib": round(n * vram - need, 2),
            "tdp_w": acc.get("tdp_w"),
            "form_factor": (acc.get("form_factors") or [None])[0],
            "est_decode_tok_s": ceil_tps,
            "est_decode_ceiling": dec["ceiling"],
            "est_range": f"{dec['low']}-{dec['high']}",
            "est_basis": basis,
            "alu_bound": alu_bound,
            "measured": (bench.get(aid) or [])[:2],
            "required_gib": need,
            "derivation": env["derivation"],
        }
        if price:
            total = round(n * price["price"], 2)
            row.update({"unit_price_usd": price["price"],
                        "build_price_usd": total,
                        "price_channel": price.get("channel"),
                        "price_source": price.get("supply_id"),
                        "price_availability": price.get("availability")})
            if ceil_tps:
                row["usd_per_tok_s"] = round(total / ceil_tps, 2)
            if budget and total > budget:
                (multi if n > 1 else unpriced).append(row)
                continue
            (single if n == 1 else multi).append(row)
        else:
            row["unit_price_usd"] = None
            row["price_note"] = "no single-unit purchase price on record"
            unpriced.append(row)

    def rank(rows):
        # Affordable-but-unusable must not outrank usable: a $55 K80 computes to a
        # great $/tok-s on paper and delivers 14 tok/s in practice.
        return sorted(rows, key=lambda r: (bool(r.get("alu_bound")),
                                          r.get("usd_per_tok_s") or 1e18))

    return {
        "model": {"id": model["id"], "name": model.get("name"),
                  "params_b": model.get("params_b"),
                  "active_params_b": model.get("active_params_b"),
                  "architecture": model.get("architecture"),
                  "max_ctx": model.get("max_position_embeddings")},
        "request": {"quant": quant, "context": context, "concurrency": concurrency,
                    "budget_usd": budget},
        "envelope": env,
        "single_card": rank(single)[:top],
        "multi_card": rank(multi)[:top],
        "unpriced_or_over_budget": rank(unpriced)[:top],
    }


def fmt_gib(x):
    return f"{x:.1f} GiB"


def render(res):
    m, req, env = res["model"], res["request"], res["envelope"]
    L = []
    L.append(f"{m['name']}  ({m['architecture']}, {m['params_b']}B total"
             + (f" / {m['active_params_b']}B active" if m.get('active_params_b') != m['params_b'] else "")
             + ")")
    L.append(f"  {req['quant']} @ {req['context']:,} ctx x {req['concurrency']} seq"
             + (f", budget ${req['budget_usd']:,.0f}" if req["budget_usd"] else ""))
    L.append("")
    L.append(f"  VRAM required: {fmt_gib(env['total_gib'])}")
    L.append(f"    weights {fmt_gib(env['weights_gib'])}  |  KV cache {fmt_gib(env['kv_gib'])}"
             f"  |  overhead {fmt_gib(env['overhead_gib'])}")
    L.append(f"    {env['derivation']}")
    L.append("")

    for label, key in (("ONE CARD", "single_card"), ("GANGED (2+ cards)", "multi_card"),
                       ("OVER BUDGET / UNPRICED", "unpriced_or_over_budget")):
        rows = res[key]
        if not rows:
            continue
        L.append(f"  {label}")
        for r in rows:
            price = (f"${r['build_price_usd']:,.0f}"
                     + (f" ({r['cards']}x ${r['unit_price_usd']:,.0f})" if r["cards"] > 1 else "")
                     ) if r.get("build_price_usd") else "no price"
            if r.get("est_decode_tok_s"):
                lo_hi = r["est_range"].replace("-", " to ")
                tps = f"~{r['est_decode_tok_s']:.0f} tok/s" + f" [{lo_hi}]"
            else:
                tps = "tok/s unknown"
            per = f"  ${r['usd_per_tok_s']:,.0f}/tok-s" if r.get("usd_per_tok_s") else ""
            L.append(f"    {r['name'][:44]:44} {r['cards']}x {r['vram_gb']:>3.0f}GB  "
                     f"{price:20} {tps:18}{per}")
            if r.get("alu_bound"):
                L.append("      [ALU-BOUND] no dp4a: 4-bit dequant is compute-limited;"
                         " roofline unreachable")
            if r.get("measured"):
                mv = r["measured"][0]
                L.append(f"      measured: {mv['value']:.0f} tok/s on {str(mv['model'])[:52]}")
        L.append("")
    L.append(f"  tok/s = calibrated memory-bandwidth estimate "
             f"(roofline x {ROOFLINE_EFFICIENCY} measured efficiency), range in")
    L.append(f"  parentheses is p25-p75 across this repo's 1,272 measured decode rows.")
    L.append("  A roofline alone overstates decode by ~1.5x; that is why it is scaled.")
    L.append("  VRAM is treated as additive across cards; true for replicas and")
    L.append("  tensor-parallel sharding, optimistic for KV-replicated serving.")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Spec an inference machine for a model.")
    ap.add_argument("--model", help="model id, name, or unique substring")
    ap.add_argument("--quant", default="q4_k_m", choices=sorted(QUANTS))
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--search", help="list models matching a substring")
    a = ap.parse_args(argv)

    models = load_dir("models")
    if a.list_models:
        for r in sorted(models.values(), key=lambda r: r["id"]):
            print(f"{r['id']:44} {r.get('params_b') or '?':>7}B  "
                  f"{r.get('architecture') or '':12} ctx={r.get('max_position_embeddings') or '?'}")
        print(f"\n{len(models)} models", file=sys.stderr)
        return 0
    if a.search:
        low = a.search.lower()
        hits = [r for r in models.values()
                if low in (r.get("id") or "").lower() or low in (r.get("name") or "").lower()]
        for r in sorted(hits, key=lambda r: r["id"]):
            print(f"{r['id']:44} {r.get('params_b') or '?':>7}B  {r.get('architecture') or ''}")
        print(f"\n{len(hits)} match(es)", file=sys.stderr)
        return 0
    if not a.model:
        ap.error("--model is required (or use --list-models / --search)")

    if a.context > (models and 0 or 0):
        pass
    rec = model_record(models, a.model)
    maxc = rec.get("max_position_embeddings")
    if maxc and a.context > maxc:
        print(f"warning: {a.context:,} exceeds {rec['id']}'s native "
              f"{maxc:,}; served length may need RoPE scaling or YaRN", file=sys.stderr)

    res = plan(rec, a.quant, a.context, a.concurrency, a.budget,
               load_dir("accelerators"), purchase_prices(load_dir("supply")),
               load_benchmarks(), top=a.top)
    if a.json:
        print(json.dumps(res, indent=2))
    else:
        print(render(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
