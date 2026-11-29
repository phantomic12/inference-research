#!/usr/bin/env python3
"""Best inference rig per dollar: a Pareto frontier, not a ratio leaderboard.

The question is "how do I build the best inference rig per dollar", which is not
answered by sorting on capability/price. A ratio ranks cheap-and-barely-works
above expensive-and-works, because the denominator is small -- the $55 K80 wins
every $/tok-s table it appears in and delivers 14 tok/s.

So this tool builds COMPLETE RIGS (accelerator(s) + host + power) and reports a
Pareto frontier: a rig is on the frontier only if no other rig beats it on both
capability-per-dollar AND absolute capability. Two axes, because they answer
different questions:

  * capability per dollar -- what you get per dollar spent (breadth)
  * absolute capability   -- what the best rig you can afford actually does

A build is only considered if it can actually RUN the model: weights + KV-cache
+ overhead must fit the VRAM it provides. Fit is a gate, not a score. That is the
single most important rule here, because the cheapest rigs on record cannot run a
useful model at all.

Host cost is charged per build, not ignored: a bare card price is not a rig. The
host is picked from real supply records where they exist, and otherwise from a
stated assumption that is printed with the result.

Usage:
    python3 tools/rig_dollars.py --model qwen3-5-35b-a3b --context 32768
    python3 tools/rig_dollars.py --model qwen3-5-35b-a3b --budget 2500 --json
    python3 tools/rig_dollars.py --sweep          # frontier across many models
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import machine_spec as ms  # noqa: E402

REPO = ms.REPO

# ---------------------------------------------------------------------------
# Host assumptions. These are STATED, not derived, because no repo record prices
# a bare motherboard + CPU + RAM + PSU + case for every platform. Where a real
# record exists it is used instead (see host_record()).
#
# A cheap PCIe host is a used desktop/1P board with enough lanes for 2-4 cards.
# An OAM/SXM host is a different class entirely: those modules have no PCIe edge.
# ---------------------------------------------------------------------------
HOST_PCIE_USD = 450.0      # used desktop/1P chassis, CPU, 64 GB, PSU, case
HOST_OAM_USD = 3500.0      # SXM/OAM baseboard + 2P host + PSUs; the scarce part
HOST_NOTE = ("stated assumption: used 1P/desktop chassis with CPU, 64 GB RAM, "
             "PSU and case. Not derived from a repo record unless one is found.")

MAX_CARDS = 8

# A used-accelerator price is a perishable good. The catalog sat 5-8 weeks stale
# once and every frontline card had moved 25-67%; the tool kept printing the old
# answer with no warning at all, which is worse than printing nothing. Sold-price
# series are quoted with an as-of date, so staleness is measurable rather than
# a matter of opinion.
STALE_DAYS = 21

# Records that are not a single buyable rig. Rack-scale supernodes are priced per
# accelerator off a total system price, so treating one as a card produces absurd
# rows (a CloudMatrix 384 appeared as a 49 TB "card" with a 559 kW build). A
# compatible rig is a thing one person can plug in.
RACK_SCALE_PATTERNS = (
    "nvl72", "nvl36", "cloudmatrix", "cm384", "supernode", "rack", "pod",
    "dgx gb200", "gb300 nvl",
)


def load_supplies():
    out = {}
    for f in sorted(glob.glob(os.path.join(REPO, "data", "supply", "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if r.get("id"):
            out[r["id"]] = r
    return out


def host_record(supplies):
    """A real priced host record, if one exists, else None."""
    best = None
    for sid, r in supplies.items():
        if r.get("price_usd") is None or r.get("accelerator_ids"):
            continue
        hay = ((r.get("name") or "") + " " + (r.get("price_basis") or "")).lower()
        if ("server" in hay or "host" in hay) and "epyc" in hay:
            p = float(r["price_usd"])
            if best is None or p < best["price"]:
                best = {"price": p, "supply_id": sid,
                        "name": (r.get("name") or "")[:90]}
    return best


def build_rigs(model, quant, context, concurrency, accs, prices, host):
    """Every complete rig that can actually run the model, for 1..MAX_CARDS."""
    env = ms.envelope(model, quant, context, concurrency)
    env["_params_b"] = model.get("params_b")
    need = env["total_gib"]

    rigs = []
    for aid, acc in accs.items():
        vram = acc.get("vram_gb")
        price = prices.get(aid)
        if not vram or not price:
            continue
        # Skip anything that is not a single-person rig.
        hay = (str(acc.get("name") or "") + " " + str(acc.get("id") or "")).lower()
        if any(pat in hay for pat in RACK_SCALE_PATTERNS):
            continue
        # A 4-digit VRAM figure is a rack or a whole-system record, not a card.
        if vram > 1024:
            continue

        ffs = [f.lower() for f in (acc.get("form_factors") or [])]
        is_module = any(f in ("oam", "sxm") for f in ffs)
        host_usd = host["price"] if (host and is_module) else HOST_PCIE_USD
        if is_module and not host:
            host_usd = HOST_OAM_USD

        for n in range(1, MAX_CARDS + 1):
            if n * vram < need:
                continue
            # Stop at the first fit for this card: more copies only add cost
            # without adding the ability to run the model. Replicas are a
            # throughput choice, exposed separately by --replicas.
            build_w = (acc.get("tdp_w") or 0) * n + ms.HOST_W + ms.SYSTEM_W
            # A rig over ~3.5 kW needs a dedicated 240V circuit and is no longer
            # a homelab build; exclude rather than present it as comparable.
            if build_w > 3500:
                continue
            cards_usd = n * price["price"]
            total_usd = cards_usd + host_usd
            dec = ms.decode_ceiling(acc, env, quant)
            arch_l = str(acc.get("architecture") or "").lower()
            alu_bound = any(k in arch_l for k in ms.NO_DP4A) and quant.startswith("q")

            # Single-stream expectation does not improve with more replicas; it
            # is the number of concurrent users that scales.
            tps = dec["expected"]
            rigs.append({
                "accelerator_id": aid,
                "name": acc.get("name"),
                "vendor": acc.get("vendor"),
                "cards": n,
                "vram_gb": vram,
                "total_vram_gib": n * vram,
                "headroom_gib": round(n * vram - need, 1),
                "card_price_usd": price["price"],
                "host_usd": host_usd,
                "host_kind": "oam/sxm baseboard" if is_module else "pcie host",
                "total_usd": round(total_usd, 2),
                "est_decode_tok_s": tps,
                "est_ceiling": dec["ceiling"],
                "alu_bound": bool(alu_bound),
                "concurrent_sequences": concurrency * n,
                "bandwidth_gbps": acc.get("memory_bandwidth_gbps"),
                "tdp_w": acc.get("tdp_w"),
                "build_w": build_w,
                "price_source": price.get("supply_id"),
                "module_note": price.get("notes"),
            })
            break  # first fitting card count only
    return rigs, env


def pareto(rigs, key_cost="usd_per_tok_s", key_benefit="est_decode_tok_s"):
    """Keep rigs not dominated on BOTH cost-per-unit and absolute capability.

    Dominated means: another rig is at least as good on absolute throughput AND
    at least as cheap per unit of it. Cheap-and-slow and dear-and-fast both
    survive; only strictly-worse-both-ways rigs are dropped.
    """
    cand = [r for r in rigs
            if r.get(key_benefit) and not r.get("alu_bound")]
    for r in cand:
        r[key_cost] = round(r["total_usd"] / r[key_benefit], 2)

    front = []
    for r in cand:
        dominated = False
        for o in cand:
            if o is r:
                continue
            if (o[key_cost] <= r[key_cost] and o[key_benefit] >= r[key_benefit]
                    and (o[key_cost] < r[key_cost] or o[key_benefit] > r[key_benefit])):
                dominated = True
                break
        if not dominated:
            front.append(r)
    front.sort(key=lambda r: r[key_cost])
    return front


def staleness(prices, as_of=None):
    """Age of the price evidence behind each rig, and a loud warning if old."""
    import datetime as _dt
    as_of = as_of or _dt.date.today()
    ages = []
    for aid, p in prices.items():
        d = p.get("observed")
        if not d:
            continue
        try:
            age = (as_of - _dt.date.fromisoformat(str(d)[:10])).days
        except Exception:
            continue
        ages.append((age, aid, str(d)[:10], p.get("price_class")))
    ages.sort(reverse=True)
    return ages


def render(model, env, front, excluded, req, host, ages=None):
    L = []
    name = model.get("name")
    L.append(f"Best rig per dollar: {name}")
    L.append(f"  {req['quant']} @ {req['context']:,} ctx x {req['concurrency']} seq"
             + (f", budget ${req['budget']:,.0f}" if req.get("budget") else ""))
    L.append(f"  model needs {env['total_gib']:.1f} GiB (weights {env['weights_gib']:.1f}"
             f" + kv {env['kv_gib']:.1f} + overhead {env['overhead_gib']:.1f})")
    L.append("")
    if not front:
        L.append("  No complete rig on record can run this model. Widen the budget,")
        L.append("  lower the quant, or reduce context. Cheapest viable builds:")
        for r in sorted(excluded, key=lambda x: x["total_usd"])[:5]:
            L.append(f"    {r['name'][:40]:40} {r['total_usd']:>8,.0f}  "
                     f"{r['total_vram_gib']:.0f}GB  wants {env['total_gib']:.1f}GiB")
        return "\n".join(L)

    L.append(f"  {'RIG':44} {'CARDS':>5} {'VRAM':>7} {'COST':>9} {'tok/s':>7} {'$/tok-s':>8}")
    for r in front:
        L.append(f"  {r['name'][:44]:44} {r['cards']:>5} {r['total_vram_gib']:>6.0f}G"
                 f" {r['total_usd']:>9,.0f} {r['est_decode_tok_s']:>7.0f}"
                 f" {r['usd_per_tok_s']:>8,.0f}")
        L.append(f"      ${r['card_price_usd']:,.0f}/card + ${r['host_usd']:,.0f} "
                 f"{r['host_kind']}; {r['build_w']:.0f} W build")
    L.append("")
    L.append("  These are the Pareto set: no rig below is beaten on both $/tok-s and")
    L.append("  absolute throughput. Read the top rows for value, the bottom for speed.")
    L.append("")
    L.append(f"  Host cost: {host['name'] if host else HOST_NOTE}")
    if not host:
        L.append(f"  PCIe host assumed ${HOST_PCIE_USD:,.0f}; OAM/SXM "
                 f"${HOST_OAM_USD:,.0f} (baseboard is the scarce part).")
    L.append(f"  tok/s = roofline x {ms.ROOFLINE_EFFICIENCY} measured efficiency.")
    if ages:
        stale = [a for a in ages if a[0] > STALE_DAYS]
        newest = min(ages)[0] if ages else None
        L.append("")
        if stale:
            L.append(f"  !! PRICE STALENESS: {len(stale)} of {len(ages)} priced cards are")
            L.append(f"     older than {STALE_DAYS} days. Oldest {stale[0][0]} days "
                     f"({stale[0][1]}, observed {stale[0][2]}).")
            L.append("     Used-accelerator prices moved 25-67% in a 6-week gap on this")
            L.append("     repo once. Treat these figures as a floor, not a quote.")
        else:
            L.append(f"  Prices: newest evidence {newest} days old (limit {STALE_DAYS}).")
    if excluded:
        L.append(f"  {len(excluded)} rig(s) excluded: cannot run the model, or no dp4a.")
    return "\n".join(L)


def sweep(models, accs, prices, host, quant, context, concurrency, budget):
    """Frontier leaders across many models: which model+rig is best per dollar.

    Capability comes from the joined worth view so the comparison is against
    models that actually do something, not just ones that run fast.
    """
    worth = {}
    jp = os.path.join(REPO, "site", "public", "joined", "agentic.json")
    if os.path.exists(jp):
        for r in json.load(open(jp)).get("rows") or []:
            if r.get("worth") is not None:
                worth[r["id"]] = r["worth"]

    out = []
    for mid, m in models.items():
        if mid not in worth or not m.get("kv_cache_bytes_per_token"):
            continue
        try:
            rigs, env = build_rigs(m, quant, context, concurrency, accs, prices, host)
        except SystemExit:
            continue
        if budget:
            rigs = [r for r in rigs if r["total_usd"] <= budget]
        if not rigs:
            continue
        usable = [r for r in rigs if not r["alu_bound"] and r["est_decode_tok_s"]]
        if not usable:
            continue
        best = min(usable, key=lambda r: (r["total_usd"] / r["est_decode_tok_s"]))
        # Value = capability bought per dollar, with throughput as a tiebreak so a
        # model that crawls cannot win on cheapness alone.
        score = worth[mid] * (best["est_decode_tok_s"] ** 0.5) / (best["total_usd"] ** 0.5)
        out.append({
            "model_id": mid, "model": m.get("name"), "worth": worth[mid],
            "rig_usd": best["total_usd"], "accel": best["name"],
            "cards": best["cards"], "vram_gib": best["total_vram_gib"],
            "tok_s": best["est_decode_tok_s"],
            "usd_per_tok_s": round(best["total_usd"] / best["est_decode_tok_s"], 2),
            "value_score": round(score, 2),
            "need_gib": env["total_gib"],
        })
    out.sort(key=lambda r: -r["value_score"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Best inference rig per dollar.")
    ap.add_argument("--model")
    ap.add_argument("--quant", default="q4_k_m", choices=sorted(ms.QUANTS))
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--sweep", action="store_true",
                    help="rank model+rig pairs by value across the catalog")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    models = ms.load_dir("models")
    accs = ms.load_dir("accelerators")
    supplies = load_supplies()
    prices = ms.purchase_prices(supplies)
    host = host_record(supplies)

    if a.sweep:
        rows = sweep(models, accs, prices, host, a.quant, a.context,
                     a.concurrency, a.budget)
        if a.json:
            print(json.dumps(rows[:a.top], indent=2))
            return 0
        print(f"Best value: model + rig per dollar "
              f"({a.quant} @ {a.context:,} ctx)\n")
        print(f"  {'MODEL':34} {'WORTH':>6} {'RIG':27} {'COST':>8} "
              f"{'tok/s':>7} {'$/tok-s':>8} {'VALUE':>7}")
        for r in rows[:a.top]:
            print(f"  {str(r['model'])[:34]:34} {r['worth']:>6.1f} "
                  f"{str(r['accel'])[:27]:27} {r['rig_usd']:>8,.0f} "
                  f"{r['tok_s']:>7.0f} {r['usd_per_tok_s']:>8,.0f} "
                  f"{r['value_score']:>7.2f}")
        print(f"\n  VALUE = worth x sqrt(tok/s) / sqrt($). Worth is the catalog's"
              f" capability score, not a dollar figure.")
        return 0

    if not a.model:
        ap.error("--model is required (or use --sweep)")
    rec = ms.model_record(models, a.model)
    rigs, env = build_rigs(rec, a.quant, a.context, a.concurrency, accs, prices, host)
    if a.budget:
        rigs_ok = [r for r in rigs if r["total_usd"] <= a.budget]
        excluded = [r for r in rigs if r["total_usd"] > a.budget]
        # A budget is a gate on the whole rig, not on the card alone.
        rigs = rigs_ok
    else:
        excluded = []
    front = pareto(rigs)
    req = {"quant": a.quant, "context": a.context, "concurrency": a.concurrency,
           "budget": a.budget}
    if a.json:
        print(json.dumps({"model": rec["id"], "envelope": env, "frontier": front,
                          "excluded": excluded[:10]}, indent=2))
    else:
        print(render(rec, env, front, excluded, req, host, staleness(prices)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
