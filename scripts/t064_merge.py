"""T-064: marginal value of the T-063 products under four merge rules fixed in advance.

R0 list unchanged. R1 the 5 best products in ranks 21-25. R2 common scale: z-score of ICEBERG + GLACIER over the pool
candidates and the products of the molecule; a product (best first, at most 5) is inserted just above the first pool
candidate it outscores, never above rank 2 when the library tier fired (then only candidates of rank 3 or lower can be
outscored). R3 as R2 with a margin of 0.5 z. Products already in the list are skipped.
Usage: t064_merge.py <folder with ice_scores.json, gl_scores.json, ice_meta.json, gl_meta.json>
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
OUT = PROCESSED / "t064"
TOP = 25
MAX_INSERT = 5
MARGINS = {"R2": 0.0, "R3": 0.5}
WEIGHTS = {"class1": 0.10, "class2": 0.45, "class3": 0.45}


def clean(value):
    try:
        return float(value) if value is not None and math.isfinite(float(value)) else None
    except (TypeError, ValueError):
        return None


def combined(smiles, ice, gl):
    a, b = clean(ice.get(smiles)), clean(gl.get(smiles))
    return a + b if a is not None and b is not None else None


def z_scores(values):
    """pandas z (ddof=1) over the scored values; None stays None, fewer than 2 scored or no spread gives all 0."""
    xs = [v for v in values if v is not None]
    if len(xs) < 2:
        return [None if v is None else 0.0 for v in values]
    mean = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
    if not sd > 0:
        return [None if v is None else 0.0 for v in values]
    return [None if v is None else (v - mean) / sd for v in values]


def r1(pool, products):
    """pool: keys in order; products: [(key, z, cosine)] best first. Products take ranks 21 to 25."""
    taken = [k for k, _, _ in products[:MAX_INSERT]]
    return pool[: TOP - len(taken)] + taken


def r2(pool, pool_z, products, tier, margin):
    """Insert scored products (best first, at most 5) above the first eligible pool candidate they beat by `margin`."""
    first_eligible = 2 if tier else 0
    inserts = {}
    placed = 0
    for key, z, _ in products:
        if placed == MAX_INSERT or z is None:
            continue
        for index in range(first_eligible, len(pool)):
            if pool_z[index] is not None and z > pool_z[index] + margin:
                inserts.setdefault(index, []).append(key)
                placed += 1
                break
    merged = []
    for index, key in enumerate(pool):
        merged.extend(inserts.get(index, []))
        merged.append(key)
    return merged[:TOP]


def rank_of(keys, truth):
    return keys.index(truth) + 1 if truth in keys else None


def rule_lists(pool, smiles_of, tier, products, ice, gl):
    """Final top 25 under R0..R3 for one molecule. products: {smiles: info}."""
    in_pool = set(pool)
    cands = [(s, i) for s, i in products.items() if i["key"] not in in_pool]
    scores = [combined(smiles_of.get(k), ice, gl) if smiles_of.get(k) else None for k in pool] + [combined(s, ice, gl) for s, _ in cands]
    z = z_scores(scores)
    pool_z, prod_z = z[: len(pool)], z[len(pool):]
    ranked = sorted(range(len(cands)), key=lambda i: (prod_z[i] is None, -(prod_z[i] or 0.0), -cands[i][1]["cosine"], i))
    products_ranked = [(cands[i][1]["key"], prod_z[i], cands[i][1]["cosine"]) for i in ranked]
    out = {"R0": list(pool), "R1": r1(pool, products_ranked)}
    for name, margin in MARGINS.items():
        out[name] = r2(pool, pool_z, products_ranked, tier, margin)
    return out


def mrr(ranks):
    return sum(1 / r for r in ranks if r and r <= TOP) / len(ranks)


def main():
    folder = Path(sys.argv[1])
    ice_all = json.loads((folder / "ice_scores.json").read_text())
    gl_all = json.loads((folder / "gl_scores.json").read_text())
    products = json.loads((OUT / "products.json").read_text())
    lists = json.loads((OUT / "lists.json").read_text())
    key_smiles = json.loads((OUT / "key_smiles.json").read_text())
    retrieval = json.loads((PROCESSED / "t052_retrieval.json").read_text())
    source = {"class1": "np_class1", "class2": "np_hard_c2", "class3": "class3_clean"}
    truth = {mid: v["truth_key"] for mid, v in products.items()}
    molecules = {"class1": retrieval["np_mids"], "class2": retrieval["np_mids"], "class3": retrieval["clean_152_mids"]}
    rules = ("R0", "R1", "R2", "R3")
    ranks = {c: {r: {} for r in rules} for c in molecules}
    inserted = {r: {c: 0 for c in molecules} for r in rules}
    for cls, ids in molecules.items():
        for mid in ids:
            entry = retrieval[source[cls]][mid]
            pool = entry["retrieved_keys"]
            lists_of = {"R0": pool}
            if mid in lists:
                final = rule_lists(pool, key_smiles[mid], bool(entry["tier_keys"]), products[mid]["products"],
                                   ice_all.get(mid, {}), gl_all.get(mid, {}))
            else:
                final = {r: pool for r in rules}
            for rule in rules:
                ranks[cls][rule][mid] = rank_of(final[rule], truth[mid])
                inserted[rule][cls] += len(set(final[rule]) - set(pool))
    report = {"mrr": {}, "counts": {}}
    subset = {c: [m for m in ids if ranks[c]["R0"][m] is not None] if c != "class3" else ids for c, ids in molecules.items()}
    for rule in rules:
        per = {c: mrr([ranks[c][rule][m] for m in subset[c]]) for c in molecules}
        per_all = {c: mrr([ranks[c][rule][m] for m in molecules[c]]) for c in molecules}
        report["mrr"][rule] = {"per_class": per, "weighted": sum(WEIGHTS[c] * per[c] for c in per),
                               "per_class_all_molecules": per_all, "weighted_all_molecules": sum(WEIGHTS[c] * per_all[c] for c in per_all),
                               "inserted_products": inserted[rule]}
        top1 = {c: sum(ranks[c][rule][m] == 1 for m in subset[c]) / len(subset[c]) for c in molecules}
        top25 = {c: sum(ranks[c][rule][m] is not None for m in subset[c]) / len(subset[c]) for c in molecules}
        report["mrr"][rule].update({"top1": top1, "top25": top25})
    base = ranks
    for rule in rules[1:]:
        counts = {}
        for cls in ("class1", "class2"):
            worse = [m for m in subset[cls] if (ranks[cls][rule][m] or 99) > (base[cls]["R0"][m] or 99)]
            out_of_top = [m for m in worse if ranks[cls][rule][m] is None]
            better = [m for m in subset[cls] if (ranks[cls][rule][m] or 99) < (base[cls]["R0"][m] or 99)]
            counts[cls] = {"truth_moves_down": len(worse), "truth_leaves_top25": len(out_of_top), "truth_moves_up": len(better)}
        counts["class1_or_class2_molecules_down"] = len({m for cls in ("class1", "class2") for m in subset[cls]
                                                         if (ranks[cls][rule][m] or 99) > (base[cls]["R0"][m] or 99)})
        c3 = ranks["class3"][rule]
        counts["class3"] = {"truth_in_top25": sum(r is not None for r in c3.values()), "top1": sum(r == 1 for r in c3.values())}
        report["counts"][rule] = counts
    scored = lambda scores: sum(1 for m in scores for v in scores[m].values() if clean(v) is not None)
    report["scored_candidates"] = {"ice": scored(ice_all), "gl": scored(gl_all)}
    report["ranks_class3_hits"] = {rule: {m: r for m, r in ranks["class3"][rule].items() if r} for rule in rules}
    for name in ("ice_meta", "gl_meta"):
        path = folder / f"{name}.json"
        if path.exists():
            report[name] = {k: v for k, v in json.loads(path.read_text()).items() if k != "log_tail"}
    (OUT / "merge_ranks.json").write_text(json.dumps({"ranks": ranks, "subset": subset}))
    (OUT / "merge_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"mrr": report["mrr"], "counts": report["counts"], "scored": report["scored_candidates"]}, indent=2))


if __name__ == "__main__":
    main()
