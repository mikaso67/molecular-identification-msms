"""T-111 local control: rank 1 changes of the two N-1c extensions against plain N-1c.

Sets:
- visible: the 12 visible test molecules ranked by the smoke run (S59 lists, S59 lib_max).
  Truth = InChIKey14 of the train spectrum identical to the query spectrum.
- c2: 149 train molecules of the T-076 harness, condition c2 (their structures removed
  from the train library). Truth from the harness. External-library references and train
  spectra of the removed structures are excluded.
Counts only, no score.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src import net_extend as ne  # noqa: E402

TRAIN = ROOT / "data/raw/train.parquet"
EXT = str(ROOT / "data/external")
OUT = ROOT / "data/processed/t111"
LAM, TAU, ANCHOR_W = 0.35, 0.6, 3.0


def read_lists(path, ids=None):
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    lists = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    return lists if ids is None else {m: lists[m] for m in ids if m in lists}


def lib_max_of(path):
    ev = pd.read_parquet(path, columns=["molecule_id", "library_max"])
    return {str(m): float(v) for m, v in ev.groupby("molecule_id").library_max.first().items()}


def visible_truth(te, ids):
    rows = te[te.molecule_id.isin(ids)]
    precs = sorted(set(rows.precursor_mz.astype(float)))
    cols = ["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    tr = pq.read_table(TRAIN, columns=cols, filters=[("precursor_mz", "in", precs)]).to_pandas()
    truth = {}
    for r in rows.itertuples(index=False):
        for t in tr[tr.precursor_mz == float(r.precursor_mz)].itertuples(index=False):
            if ne._same_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, t.ms2_mzs, t.ms2_normalized_intensities):
                truth.setdefault(r.molecule_id, set()).add(t.inchikey14)
    return {m: sorted(v)[0] for m, v in truth.items() if len(v) == 1}


def train_lib(lists, gated, removed=frozenset()):
    ck = ne.candidate_keys(lists, gated)
    ck = {m: {k for k in v if k not in removed} for m, v in ck.items()}
    keys = set().union(*ck.values()) if ck else set()
    return ck, ne.load_train(str(TRAIN.parent), keys)


def direction(base, new, truth, ids, keyc):
    out = dict(molecules=len(ids), top1_changed=0, up=0, down=0, neutral=0, truth_rank_better=0, truth_rank_worse=0, truth_known=0)
    for m in ids:
        t = truth.get(m)
        b, n = base[m], new[m]
        if t is not None:
            out["truth_known"] += 1
            kb, kn = [keyc(s) for s in b[:25]], [keyc(s) for s in n[:25]]
            rb = kb.index(t) if t in kb else 99
            rn = kn.index(t) if t in kn else 99
            out["truth_rank_better"] += rn < rb
            out["truth_rank_worse"] += rn > rb
        if b[:1] == n[:1]:
            continue
        out["top1_changed"] += 1
        if t is None:
            out["neutral"] += 1
        elif keyc(n[0]) == t:
            out["up"] += 1
        elif keyc(b[0]) == t:
            out["down"] += 1
        else:
            out["neutral"] += 1
    return out


def run_set(name, lists, te, lib_max, truth, ids, refs, exclude=None, removed=frozenset()):
    t0 = time.time()
    fp = ne.Fingerprints()
    cache = {}

    def keyc(s):
        if s not in cache:
            cache[s] = ne.inchikey14(s)
        return cache[s]

    spectra = ne.test_spectra(te, lists)
    _, edges = ne.test_edges(spectra, TAU)
    base = ne.rerank_all(lists, edges, fp, LAM)
    hits = ne.ext_hits(ne.ext_queries(te), refs, lib_max, exclude=exclude)
    anchors = ne.anchor_map(lists, lib_max, hits)
    new_a = ne.rerank_all(lists, edges, fp, LAM, anchors, ANCHOR_W)
    gated = [m for m in spectra if lib_max.get(m, 0.0) < ne.LIB_TAU]
    t1 = time.time()
    ck, tr = train_lib(lists, gated, removed)
    tn, st = ne.train_neighbors({m: spectra[m] for m in gated}, ne.raw_query_spectra(te), ck, tr)
    t_train = time.time() - t1
    new_b = ne.rerank_all(lists, edges, fp, LAM, train=tn)
    linked = {b for v in edges.values() for b, _ in v}
    ids_net = [m for m in ids if m in edges]
    res = dict(
        set=name, molecules=len(ids), with_test_neighbors=len(ids_net),
        anchors_total=len(anchors), anchors_ext_hits=len(hits), anchors_linked=len(set(anchors) & linked),
        targets_with_anchor_neighbor=sum(any(b in anchors for b, _ in edges.get(m, [])) for m in ids),
        A=direction(base, new_a, truth, ids, keyc),
        gated_lib_lt_090=sum(m in gated for m in ids), train_rows_loaded=len(tr), train_stats=st,
        molecules_with_train_neighbors=sum(m in tn for m in ids), train_neighbors=sum(len(tn.get(m, [])) for m in ids),
        B=direction(base, new_b, truth, ids, keyc),
        base_vs_pre_top1_changed=sum(base[m][:1] != lists[m][:1] for m in ids),
        seconds_train_search=round(t_train, 1), seconds=round(time.time() - t0, 1),
    )
    print(json.dumps(res, indent=1), flush=True)
    return res


def visible(refs):
    d = ROOT / "data/processed/k_msms-s59-s41-restored"
    lists = read_lists(d / "submission.csv")
    lib_max = lib_max_of(d / "frozen_candidate_evidence.parquet")
    ids = [m for m, v in lists.items() if len(v) == 25]
    te = pd.read_parquet(ROOT / "data/raw/test.parquet")
    truth = visible_truth(te, ids)
    return run_set("visible12", lists, te, lib_max, truth, ids, refs)


def harness_c2(refs):
    d = ROOT / "data/processed/t076/results/c2_out"
    sel = json.loads((ROOT / "kaggle/datasets/msms-harness-v21-data/selection.json").read_text())
    removed = frozenset(sel["remove_ik14"])
    truth_df = pd.read_csv(ROOT / "kaggle/datasets/msms-harness-v21-data/truth.csv")
    te = pd.read_parquet(d / "effective_query_spectra.parquet")
    ids = sorted(truth_df.molecule_id)
    lists = read_lists(d / "submission.csv", ids)
    ids = [m for m in ids if m in lists]
    truth =dict(zip(truth_df.molecule_id, truth_df.ik14))
    lib_max = lib_max_of(d / "frozen_candidate_evidence.parquet")
    kc = {}

    def exclude(mid, ref):
        key = ref[4]
        if not key:
            if ref[5] not in kc:
                kc[ref[5]] = ne.inchikey14(ref[5])
            key = kc[ref[5]]
        return key in removed

    return run_set("train_c2", lists, te, lib_max, truth, ids, refs, exclude=exclude, removed=removed)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    refs = ne.load_ext_refs(EXT)
    print(f"external refs {len(refs)} in {time.time() - t0:.0f}s", flush=True)
    res = dict(lam=LAM, tau=TAU, anchor_w=ANCHOR_W, sets=[visible(refs), harness_c2(refs)])
    (OUT / "local_control.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
