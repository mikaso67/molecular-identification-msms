"""T-063 step 4, ranking: rank of the truth among the products under two orders, from the kernel scores.

Orders: ICEBERG alone (ice score, high first) and ICEBERG + GLACIER as in notebook A (rerank_multi weights 1.0 and 1.0
on a flat base score: z(ice) + z(gl), pandas z over the molecule's products, missing scores count as 0).
Products without a score rank after the scored ones. Metrics over the 152 molecules (a molecule without the truth among
the products counts 0). Usage: t063_rank.py <folder with ice_scores.json, gl_scores.json, timing.json>
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/t063"


def z_scores(values):
    ok = [v is not None and math.isfinite(v) for v in values]
    xs = [v for v, o in zip(values, ok) if o]
    if len(xs) < 2:
        return [0.0] * len(values)
    mean = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
    if not sd > 0:
        return [0.0] * len(values)
    return [(v - mean) / sd if o else 0.0 for v, o in zip(values, ok)]


def clean(value):
    try:
        return float(value) if value is not None and math.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def score_keys(products, ice, gl, mode):
    """Sort key of every product: scored products by decreasing score, then one tie group of unscored ones."""
    ice_v = [clean(ice.get(s)) for s in products]
    gl_v = [clean(gl.get(s)) for s in products]
    if mode == "ice":
        return [(0, -v) if v is not None else (1, 0.0) for v in ice_v]
    fused = [a + b for a, b in zip(z_scores(ice_v), z_scores(gl_v))]
    return [(0, -f) if (a is not None or b is not None) else (1, 0.0) for f, a, b in zip(fused, ice_v, gl_v)]


def rank_range(products, target, keys):
    """First and last possible position of the target: its own score ties are random, unscored products tie together."""
    mine = keys[products.index(target)]
    better = sum(k < mine for k in keys)
    tied = sum(k == mine for k in keys)
    return better + 1, better + tied


def expected(range_, ks=(1, 25)):
    first, last = range_
    n = last - first + 1
    positions = range(first, last + 1)
    return {"top1": sum(p == 1 for p in positions) / n, "top25": sum(p <= 25 for p in positions) / n,
            "rr25": sum(1 / p for p in positions if p <= 25) / n}


def metrics(ranges, n):
    parts = [expected(r) for r in ranges if r]
    return {"top1": sum(p["top1"] for p in parts) / n, "top25": sum(p["top25"] for p in parts) / n,
            "mrr25": sum(p["rr25"] for p in parts) / n, "hits_top1": sum(p["top1"] for p in parts), "hits_top25": sum(p["top25"] for p in parts)}


def main():
    folder = Path(sys.argv[1])
    ice_all = json.loads((folder / "ice_scores.json").read_text())
    gl_all = json.loads((folder / "gl_scores.json").read_text())
    timing = json.loads((folder / "timing.json").read_text()) if (folder / "timing.json").exists() else {}
    timing["ice_meta"] = {k: v for k, v in json.loads((folder / "ice_meta.json").read_text()).items() if k != "log_tail"}
    timing["gl_meta"] = {k: v for k, v in json.loads((folder / "gl_meta.json").read_text()).items() if k != "log_tail"}
    kept = json.loads((OUT / "kept_free.json").read_text())
    truth_key = json.loads((OUT / "truth_keys.json").read_text())
    ids = list(truth_key)
    report = {"molecules": len(ids), "timing": timing}
    per_hit = []
    ranges = {"ice": {}, "ice+gl": {}, "random": {}}
    for mid in ids:
        products = list(kept.get(mid, {}))
        target = [x for x in products if kept[mid][x]["key"] == truth_key[mid]]
        if not target:
            for mode in ranges:
                ranges[mode][mid] = None
            continue
        for mode in ("ice", "ice+gl"):
            ranges[mode][mid] = rank_range(products, target[0], score_keys(products, ice_all.get(mid, {}), gl_all.get(mid, {}), mode))
        ranges["random"][mid] = (1, len(products))
    for mode in ranges:
        report[mode] = metrics(list(ranges[mode].values()), len(ids))
    for mid in ids:
        if not ranges["ice"][mid]:
            continue
        products = list(kept[mid])
        target = next(x for x in products if kept[mid][x]["key"] == truth_key[mid])
        per_hit.append({"id": mid, "products": len(products), "ops": kept[mid][target]["ops"],
                        "ice_score": clean(ice_all.get(mid, {}).get(target)), "gl_score": clean(gl_all.get(mid, {}).get(target)),
                        "rank_ice": ranges["ice"][mid], "rank_ice_gl": ranges["ice+gl"][mid]})
    report["hits"] = per_hit
    scored = lambda scores: sum(1 for m in scores for v in scores[m].values() if clean(v) is not None)
    total = sum(len(v) for v in kept.values())
    report["scored_products"] = {"products": total, "ice": scored(ice_all), "gl": scored(gl_all)}
    report["molecules_with_products"] = sum(1 for v in kept.values() if v)
    report["hits_without_any_score"] = sum(1 for h in per_hit if h["ice_score"] is None and h["gl_score"] is None)
    (OUT / "rank_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("hits", "ice", "ice+gl")}, indent=2))
    for mode in ("ice", "ice+gl", "random"):
        print(mode, report[mode])
    for row in per_hit:
        print(row)


if __name__ == "__main__":
    main()
