"""T-114: stability of rule R1 (swap ranks 1 and 2 when ICE(r2) - ICE(r1) > t) and ICE coverage on S81-like lists.

Sets:
- bench: 612 molecules of the T-102 bench. "s65" = kernel final lists (T-113). "s81" = pre-apex lists + N-1c
  (lambda 0.35, tau 0.60) + the apex rank-1 promotions of the bench run, as S81 orders its last two cells.
- c2: 149 molecules of the T-076 harness. "v21" = harness lists (T-113). "v21_n1c" = same + N-1c.
ICE comes from the frozen candidate evidence (frozen 0.465 lists), looked up by SMILES, then by metric key.
Gates as in the kernel: library_max < 0.90 and rank 1 not an apex-extlib promotion.
Outputs data/processed/t114/r1_stability.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from src import net_extend as ne  # noqa: E402
from t111_local_control import read_lists  # noqa: E402
from t113_error_analysis import BENCH, keyer, load_bench, load_c2, truth_rank  # noqa: E402

OUT = ROOT / "data/processed/t114"
THRESHOLDS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
LAM, TAU, LIB_GATE = 0.35, 0.60, 0.90


def ice_lookup(ev):
    ev = ev[ev.ice.notna()]
    by_smiles = {(m, s): float(v) for m, s, v in zip(ev.molecule_id, ev.smiles, ev.ice)}
    by_key = {}
    for m, k, v in zip(ev.molecule_id, ev.metric_key, ev.ice):
        if k:
            by_key.setdefault((m, k), float(v))

    def get(m, s, key):
        v = by_smiles.get((m, s))
        if v is None:
            v = by_key.get((m, key(s)))
        return v

    return get, by_smiles


def apply_n1c(lists, te):
    fp = ne.Fingerprints()
    spectra = ne.test_spectra(te, lists)
    _, edges = ne.test_edges(spectra, TAU)
    return ne.rerank_all(lists, edges, fp, LAM)


def promote(lists, hits):
    out = dict(lists)
    for m, smi in hits.items():
        lst = out[m]
        out[m] = ([smi] + [s for s in lst if s != smi])[:25]
    return out


def bench_s81(te):
    pre, final = {}, {}
    for s in ("s1", "s2"):
        pre.update(read_lists(BENCH / f"k_{s}" / "submission_pre_apex_extlib.csv"))
        final.update(read_lists(BENCH / f"k_{s}" / "submission_s65.csv"))
    hits = {m: final[m][0] for m in final if final[m] and pre[m] and final[m][0] != pre[m][0]}
    return promote(apply_n1c(pre, te), hits), hits


def coverage(lists, ids, get, key, lib, hits):
    gated = [m for m in ids if lib.get(m, 0.0) < LIB_GATE and m not in hits and len(lists[m]) > 1]
    r1 = [m for m in gated if get(m, lists[m][0], key) is not None]
    both = [m for m in r1 if get(m, lists[m][1], key) is not None]
    exact = [m for m in gated if all(get(m, s, lambda _: None) is not None for s in lists[m][:2])]
    return dict(molecules=len(ids), gated=len(gated), ice_rank1=len(r1), ice_rank1_and_2=len(both),
                ice_rank1_and_2_exact_smiles=len(exact)), set(both)


def sweep(lists, ids, ranks, get, key, eligible, gated_only):
    rows = {}
    for t in THRESHOLDS:
        gain = loss = fired = 0
        for m in ids:
            if gated_only and m not in eligible:
                continue
            lst = lists[m]
            if len(lst) < 2:
                continue
            a, b = get(m, lst[1], key), get(m, lst[0], key)
            if a is None or b is None or not (a - b > t):
                continue
            fired += 1
            gain += ranks[m] == 2
            loss += ranks[m] == 1
        rows[f"{t:.2f}"] = dict(fired=fired, rank1_gained=gain, rank1_lost=loss,
                                delta_mrr=round((gain - loss) * 0.5 / len(ids), 5))
    return rows


def analyse(lists, ids, truth, key, get, lib, hits):
    ranks = {m: truth_rank(lists[m], key, truth[m]) for m in ids}
    mrr = sum(1.0 / r for r in ranks.values() if r) / len(ids)
    cov, eligible = coverage(lists, ids, get, key, lib, hits)
    return dict(mrr=round(mrr, 6), coverage=cov,
                gated=sweep(lists, ids, ranks, get, key, eligible, True),
                ungated=sweep(lists, ids, ranks, get, key, None, False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(thresholds=THRESHOLDS, lam=LAM, tau=TAU, lib_gate=LIB_GATE, sets={})

    lists, te, truth, ev = load_bench()
    key = keyer(ev)
    get, _ = ice_lookup(ev)
    tmap = dict(zip(truth.molecule_id, truth.match_key))
    lib = ev.groupby("molecule_id").library_max.first().to_dict()
    ids = sorted(lists)
    s81, hits = bench_s81(te)
    report["sets"]["bench_s65"] = analyse(lists, ids, tmap, key, get, lib, hits)
    report["sets"]["bench_s81"] = analyse(s81, ids, tmap, key, get, lib, hits)
    report["sets"]["bench_s81"]["apex_promotions"] = len(hits)
    report["sets"]["bench_s81"]["top1_changed_vs_s65"] = sum(s81[m][0] != lists[m][0] for m in ids)

    lists, te, truth, ev = load_c2()
    key = keyer(pd.concat([ev, pd.read_parquet(ROOT / "data/processed/t076/results/c2_out/outsider_evidence.parquet")]))
    get, _ = ice_lookup(ev)
    tmap = dict(zip(truth.molecule_id, truth.match_key))
    lib = ev.groupby("molecule_id").library_max.first().to_dict()
    ids = sorted(lists)
    report["sets"]["c2_v21"] = analyse(lists, ids, tmap, key, get, lib, {})
    report["sets"]["c2_v21_n1c"] = analyse(apply_n1c(lists, te), ids, tmap, key, get, lib, {})

    (OUT / "r1_stability.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    for name, res in report["sets"].items():
        print(name, "mrr", res["mrr"], json.dumps(res["coverage"]))
        for t, r in res["gated"].items():
            u = res["ungated"][t]
            print(f"  t={t} gated fired {r['fired']:3d} +{r['rank1_gained']} -{r['rank1_lost']} dMRR {r['delta_mrr']:+.4f}"
                  f" | ungated {u['fired']:3d} +{u['rank1_gained']} -{u['rank1_lost']} dMRR {u['delta_mrr']:+.4f}")


if __name__ == "__main__":
    main()
