"""T-115: rule R1 extended to ranks 2..k (R1-k) and ICE + GLACIER consensus (R1-consensus).

Same sets and gates as T-114: bench 612 with S81-like lists (pre-apex + N-1c + apex promotions),
c2 149 with V21 + N-1c lists. ICE and GL by exact SMILES from the frozen candidate evidence.
Outputs data/processed/t115/r1_extend.json.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from src import r1x  # noqa: E402
from t113_error_analysis import keyer, load_bench, load_c2, truth_rank  # noqa: E402
from t114_r1_stability import apply_n1c, bench_s81  # noqa: E402

OUT = ROOT / "data/processed/t115"
KS = [2, 3, 5]
T_ICE = [0.15, 0.20, 0.25, 0.30]
T_CONS = [0.10, 0.15, 0.20]


def score_maps(ev):
    ev = ev.copy()
    ev["molecule_id"] = ev.molecule_id.astype(str)
    return r1x._score_map(ev, "ice"), r1x._score_map(ev, "gl")


def rr(r):
    return 1.0 / r if r else 0.0


def evaluate(lists, new, ids, truth, key):
    gain = loss = fired = 0
    dmrr = 0.0
    for m in ids:
        if new[m] == lists[m]:
            continue
        fired += 1
        a, b = truth_rank(lists[m], key, truth[m]), truth_rank(new[m], key, truth[m])
        gain += b == 1 and a != 1
        loss += a == 1 and b != 1
        dmrr += rr(b) - rr(a)
    return dict(fired=fired, gained=gain, lost=loss, delta_mrr=round(dmrr / len(ids), 5))


def coverage(lists, ids, lib, hits, ice, gl):
    gated = [m for m in ids if lib.get(m, 0.0) < r1x.LIB_GATE and m not in hits and len(lists[m]) > 1]
    out = dict(molecules=len(ids), gated=len(gated))
    out["ice_r1"] = sum((m, lists[m][0]) in ice for m in gated)
    out["gl_r1"] = sum((m, lists[m][0]) in gl for m in gated)
    out["ice_and_gl_r1"] = sum((m, lists[m][0]) in ice and (m, lists[m][0]) in gl for m in gated)
    for k in KS:
        out[f"ice_r1_plus_one_of_2..{k}"] = sum(
            (m, lists[m][0]) in ice and any((m, s) in ice for s in lists[m][1:k]) for m in gated)
        out[f"ice_gl_r1_plus_one_of_2..{k}"] = sum(
            (m, lists[m][0]) in ice and (m, lists[m][0]) in gl
            and any((m, s) in ice and (m, s) in gl for s in lists[m][1:k]) for m in gated)
    return out


def sweep(lists, ids, truth, key, lib, hits, ice, gl):
    rows = []
    for k, t in itertools.product(KS, T_ICE):
        new, _ = r1x.promote_lists(lists, lib, ice, hits, k, t)
        rows.append(dict(rule="R1-k", k=k, t=t, t_gl=None, **evaluate(lists, new, ids, truth, key)))
    for k, t, tg in itertools.product(KS, T_CONS, T_CONS):
        new, _ = r1x.promote_lists(lists, lib, ice, hits, k, t, gl, tg)
        rows.append(dict(rule="R1-cons", k=k, t=t, t_gl=tg, **evaluate(lists, new, ids, truth, key)))
    return rows


def analyse(lists, ev, truth_df, key, hits):
    ice, gl = score_maps(ev)
    truth = dict(zip(truth_df.molecule_id.astype(str), truth_df.match_key))
    lib = {str(m): v for m, v in ev.groupby("molecule_id").library_max.first().items()}
    ids = sorted(lists)
    mrr = sum(rr(truth_rank(lists[m], key, truth[m])) for m in ids) / len(ids)
    return dict(mrr=round(mrr, 6), coverage=coverage(lists, ids, lib, hits, ice, gl),
                rows=sweep(lists, ids, truth, key, lib, hits, ice, gl))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(ks=KS, t_ice=T_ICE, t_cons=T_CONS, sets={})

    _, te, truth, ev = load_bench()
    s81, hits = bench_s81(te)
    report["sets"]["bench_s81"] = analyse(s81, ev, truth, keyer(ev), set(hits))

    lists, te, truth, ev = load_c2()
    key = keyer(pd.concat([ev, pd.read_parquet(ROOT / "data/processed/t076/results/c2_out/outsider_evidence.parquet")]))
    report["sets"]["c2_v21_n1c"] = analyse(apply_n1c(lists, te), ev, truth, key, set())

    (OUT / "r1_extend.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    b, c = report["sets"]["bench_s81"], report["sets"]["c2_v21_n1c"]
    print("bench mrr", b["mrr"], json.dumps(b["coverage"]))
    print("c2 mrr", c["mrr"], json.dumps(c["coverage"]))
    print(f"{'rule':8s} k  t    tgl  | bench fired +/-  dMRR    | c2 fired +/-  dMRR")
    for rb, rc in zip(b["rows"], c["rows"]):
        tg = f"{rb['t_gl']:.2f}" if rb["t_gl"] is not None else "  - "
        print(f"{rb['rule']:8s} {rb['k']} {rb['t']:.2f} {tg} | {rb['fired']:3d} +{rb['gained']}/-{rb['lost']} "
              f"{rb['delta_mrr']:+.4f} | {rc['fired']:3d} +{rc['gained']}/-{rc['lost']} {rc['delta_mrr']:+.4f}")


if __name__ == "__main__":
    main()
