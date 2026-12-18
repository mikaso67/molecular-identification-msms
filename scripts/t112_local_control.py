"""T-112 local control: N-1c variant C (biotransformation bonus) against plain N-1c.

Sets:
- c2: 149 train molecules of the T-076 harness (V21 lists, truth removed from the library).
- bench: 612 molecules of the T-102 bench (S65 lists of both shards, network over all 612).
Counts only, no score.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from src import net_biotrans as nb  # noqa: E402
from src import net_extend as ne  # noqa: E402
from t111_local_control import LAM, TAU, direction, read_lists  # noqa: E402

OUT = ROOT / "data/processed/t112"
LAM_BIO = 0.2
BENCH = ROOT / "data/processed/t102_bench"
BENCH_DATA = ROOT / "kaggle/datasets/msms-t102-bench-data"


def control(name, lists, te, truth):
    t0 = time.time()
    fp = ne.Fingerprints()
    cache = {}

    def keyc(s):
        if s not in cache:
            cache[s] = ne.inchikey14(s)
        return cache[s]

    ids = sorted(lists)
    spectra = ne.test_spectra(te, lists)
    edges, edges_ad = nb.edges_with_adduct(spectra, TAU)
    _, ref_edges = ne.test_edges(spectra, TAU)
    assert {m: sorted(v) for m, v in edges.items()} == {m: sorted(v) for m, v in ref_edges.items()}
    tedges = nb.transform_edges(spectra, edges_ad)
    base = ne.rerank_all(lists, edges, fp, LAM)
    new, spread = nb.rerank_bio(lists, edges, tedges, fp, LAM, LAM_BIO)
    names = {}
    for v in tedges.values():
        for _, _, n, s in v:
            names[f"{'+' if s > 0 else '-'}{n}"] = names.get(f"{'+' if s > 0 else '-'}{n}", 0) + 1
    res = dict(
        set=name, molecules=len(ids), with_test_neighbors=len(edges),
        edges=sum(len(v) for v in edges.values()) // 2,
        edges_with_transform=sum(len(v) for v in tedges.values()) // 2,
        transform_counts_directed=names, molecules_with_transform_edge=len(tedges),
        molecules_with_bonus_spread=spread,
        changed_lists_vs_n1c=sum(new[m] != base[m] for m in ids),
        C=direction(base, new, truth, ids, keyc),
        seconds=round(time.time() - t0, 1),
    )
    print(json.dumps(res, indent=1), flush=True)
    return res


def c2_set():
    d = ROOT / "data/processed/t076/results/c2_out"
    truth_df = pd.read_csv(ROOT / "kaggle/datasets/msms-harness-v21-data/truth.csv")
    te = pd.read_parquet(d / "effective_query_spectra.parquet")
    lists = read_lists(d / "submission.csv", sorted(truth_df.molecule_id))
    return control("train_c2", lists, te, dict(zip(truth_df.molecule_id, truth_df.ik14)))


def bench_set():
    lists, tes, truth = {}, [], {}
    for s in ("s1", "s2"):
        lists.update(read_lists(BENCH / f"k_{s}" / "submission_s65.csv"))
        tes.append(pd.read_parquet(BENCH_DATA / f"fake_test_{s}.parquet"))
        t = pd.read_csv(BENCH_DATA / f"truth_{s}.csv")
        truth.update({m: ne.inchikey14(smi) for m, smi in zip(t.molecule_id, t.smiles)})
    return control("t102_bench", lists, pd.concat(tes, ignore_index=True), truth)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = dict(lam=LAM, tau=TAU, lam_bio=LAM_BIO, tol=nb.TOL, sets=[c2_set(), bench_set()])
    (OUT / "local_control.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
