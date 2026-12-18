"""T-111 follow-up: local control of the analog train neighbours (S90) on the 149 c2 molecules.

Lists: V21 harness c2 lists. Reference: plain N-1c (lambda 0.35, tau 0.60) on the same lists.
Each molecule's truth (InChIKey14 and its tautomer variants) is excluded from its own train
search. Counts only, no score.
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

from src import net_analog as na  # noqa: E402
from src import net_extend as ne  # noqa: E402
from t111_local_control import LAM, TAU, direction, lib_max_of, read_lists  # noqa: E402

OUT = ROOT / "data/processed/t111"


def truth_variants(truth_df):
    cands = json.loads((ROOT / "data/processed/t076/candidates.json").read_text())
    taut = {c["match_key"]: set(c.get("taut_ik14") or []) for c in cands}
    out = {}
    for r in truth_df.itertuples(index=False):
        out[r.molecule_id] = {r.ik14, r.match_key, r.key} | taut.get(r.match_key, set())
    return out


def main():
    t0 = time.time()
    d = ROOT / "data/processed/t076/results/c2_out"
    truth_df = pd.read_csv(ROOT / "kaggle/datasets/msms-harness-v21-data/truth.csv")
    te = pd.read_parquet(d / "effective_query_spectra.parquet")
    lists = read_lists(d / "submission.csv", sorted(truth_df.molecule_id))
    ids = sorted(lists)
    truth = dict(zip(truth_df.molecule_id, truth_df.ik14))
    lib_max = lib_max_of(d / "frozen_candidate_evidence.parquet")
    fp = ne.Fingerprints()
    cache = {}

    def keyc(s):
        if s not in cache:
            cache[s] = ne.inchikey14(s)
        return cache[s]

    spectra = ne.test_spectra(te, lists)
    _, edges = ne.test_edges(spectra, TAU)
    base = ne.rerank_all(lists, edges, fp, LAM)
    gated = {m: spectra[m] for m in spectra if lib_max.get(m, 0.0) < ne.LIB_TAU}
    t1 = time.time()
    tn, st = na.train_analogs(gated, ne.raw_query_spectra(te), str(ROOT / "data/raw/train.parquet"),
                              exclude_by_mol=truth_variants(truth_df))
    t_search = time.time() - t1
    leaks = sum(keyc(s) == truth.get(m) for m, v in tn.items() for s, _ in v)
    new = ne.rerank_all(lists, edges, fp, LAM, train=tn)
    res = dict(set="train_c2_analog", molecules=len(ids), gated_lib_lt_090=len(gated), **st,
               molecules_with_train_neighbors=len(tn), train_neighbors=sum(len(v) for v in tn.values()),
               neighbors_equal_to_truth=leaks, B_analog=direction(base, new, truth, ids, keyc),
               seconds_train_search=round(t_search, 1), seconds=round(time.time() - t0, 1))
    print(json.dumps(res, indent=1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "local_control_analog.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
