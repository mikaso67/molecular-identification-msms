"""Train-library analog neighbours for the N-1c network, no learning.

For a molecule with lib_max < 0.90, every train spectrum of the same adduct is a
possible neighbour. Its structure acts like a test neighbour's top 1: a candidate gains
w**4 * Tanimoto(candidate, neighbour structure). Kept: modified cosine >= 0.70 with
>= 6 matched peaks, best spectrum per InChIKey14, 10 structures at most, spectra identical
to a query spectrum skipped.

Search: a sparse upper bound of the modified cosine (fragment bins +-1, neutral-loss
bins +-2) over the whole train, then the exact N-1c modified cosine on the best bounds.
"""

from __future__ import annotations

import glob
import heapq
import os
import shutil
import time

import numpy as np
import pandas as pd

try:
    from src.net_extend import (
        ADDUCTS, LIB_TAU, Fingerprints, _check, _same_spectrum, modified_cosine, process_peaks,
        raw_query_spectra, read_lib_max, rerank_all, test_edges, test_spectra,
    )
except ImportError:
    pass

BIN = 0.01


def _bin_matrix(rows, cols, vals, n_rows, n_cols):
    from scipy import sparse

    keep = (cols >= 0) & (cols < n_cols)
    return sparse.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n_rows, n_cols), dtype=np.float32)


def _smear(bins, vals, width, n_cols):
    out = {}
    for b, v in zip(bins, vals):
        for d in range(-width, width + 1):
            k = int(b) + d
            if 0 <= k < n_cols and v > out.get(k, 0.0):
                out[k] = float(v)
    return out


def query_matrices(spectra, n_cols):
    """Per adduct: list of molecule ids and smeared fragment / loss matrices (bins x queries)."""
    from scipy import sparse

    out = {}
    for ad in ADDUCTS:
        ids = [m for m in sorted(spectra) if ad in spectra[m]]
        fr, fc, fv, lr, lc, lv = [], [], [], [], [], []
        for q, m in enumerate(ids):
            u, w, pr = spectra[m][ad]
            for k, v in _smear(np.rint(u / BIN), w, 1, n_cols).items():
                fr.append(k); fc.append(q); fv.append(v)
            for k, v in _smear(np.rint((pr - u) / BIN), w, 2, n_cols).items():
                lr.append(k); lc.append(q); lv.append(v)
        shape = (n_cols, len(ids))
        out[ad] = (ids, sparse.csr_matrix((fv, (fr, fc)), shape=shape, dtype=np.float32),
                   sparse.csr_matrix((lv, (lr, lc)), shape=shape, dtype=np.float32))
    return out


def process_batch(mz_flat, it_flat, offsets, precursors):
    """Vectorised process_peaks for many single spectra: (spectrum index, bin, weight) after top 120."""
    n = len(offsets) - 1
    lens = np.diff(offsets)
    spec = np.repeat(np.arange(n), lens)
    if not len(spec):
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    mx = np.zeros(n)
    np.maximum.at(mx, spec, it_flat)
    it = it_flat / np.maximum(mx[spec], 1e-9)
    keep = mz_flat < precursors[spec] - 1.5
    spec, b, it = spec[keep], np.rint(np.round(mz_flat[keep], 2) / BIN).astype(np.int64), it[keep]
    key = spec * 10_000_000 + b
    order = np.lexsort((-it, key))
    key, spec, b, it = key[order], spec[order], b[order], it[order]
    first = np.r_[True, key[1:] != key[:-1]]
    spec, b, it = spec[first], b[first], it[first]
    order = np.lexsort((-it, spec))
    spec, b, it = spec[order], b[order], it[order]
    start = np.r_[0, np.flatnonzero(spec[1:] != spec[:-1]) + 1]
    rank = np.arange(len(spec)) - np.repeat(start, np.diff(np.r_[start, len(spec)]))
    top = rank < 120
    spec, b, w = spec[top], b[top], np.sqrt(it[top])
    norm = np.zeros(n)
    np.add.at(norm, spec, w * w)
    w = w / np.maximum(np.sqrt(norm[spec]), 1e-12)
    return spec, b, w.astype(np.float32)


def _train_files(inp):
    return sorted(glob.glob(inp + "/**/train.parquet", recursive=True), key=lambda p: ("mass-spectra" not in p.lower(), len(p)))


def bound_search(path, qmats, n_cols, tau=0.70, max_exact=300, exclude_keys=frozenset(), exclude_by_mol=None, deadline=None):
    """Per (molecule, adduct): heap of (bound, row data) for train spectra whose bound >= tau."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = ["inchikey14", "adduct", "precursor_mz", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"]
    heaps, stats = {}, dict(train_spectra=0, above_bound=0)
    for g in range(pf.metadata.num_row_groups):
        _check(deadline)
        t = pf.read_row_group(g, columns=cols)
        ad_all = t.column("adduct").to_numpy(zero_copy_only=False)
        for ad, (ids, qf, ql) in qmats.items():
            if not ids:
                continue
            sel = np.flatnonzero(ad_all == ad)
            if exclude_keys:
                keys = t.column("inchikey14").to_numpy(zero_copy_only=False)[sel]
                sel = sel[~np.isin(keys, list(exclude_keys))]
            if not len(sel):
                continue
            sub = t.take(sel)
            mzc, itc = sub.column("ms2_mzs").combine_chunks(), sub.column("ms2_normalized_intensities").combine_chunks()
            offsets = np.asarray(mzc.offsets, dtype=np.int64)
            mz_flat = np.asarray(mzc.values, dtype=np.float64)[offsets[0]:offsets[-1]]
            it_flat = np.asarray(itc.values, dtype=np.float64)[offsets[0]:offsets[-1]]
            offsets = offsets - offsets[0]
            prec = sub.column("precursor_mz").to_numpy().astype(np.float64)
            spec, b, w = process_batch(mz_flat, it_flat, offsets, prec)
            nl = np.rint((prec[spec] - b * BIN) / BIN).astype(np.int64)
            n = len(sel)
            bound = (_bin_matrix(spec, b, w, n, n_cols) @ qf + _bin_matrix(spec, nl, w, n, n_cols) @ ql).toarray()
            if exclude_by_mol:
                keys = sub.column("inchikey14").to_numpy(zero_copy_only=False)
                for q, m in enumerate(ids):
                    if exclude_by_mol.get(m):
                        bound[np.isin(keys, list(exclude_by_mol[m])), q] = 0.0
            stats["train_spectra"] += n
            rows, qs = np.nonzero(bound >= tau)
            stats["above_bound"] += len(rows)
            for r, q in zip(rows, qs):
                h = heaps.setdefault((ids[q], ad), [])
                item = (float(bound[r, q]), g, int(sel[r]))
                if len(h) < max_exact:
                    heapq.heappush(h, item)
                elif item > h[0]:
                    heapq.heapreplace(h, item)
    return heaps, stats


def exact_neighbors(path, heaps, spectra, raw_queries, tau=0.70, top=10, deadline=None):
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    cols = ["inchikey14", "precursor_mz", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"]
    need = {}
    for h in heaps.values():
        for _, g, r in h:
            need.setdefault(g, set()).add(r)
    rows = {}
    for g, rs in need.items():
        _check(deadline)
        t = pf.read_row_group(g, columns=cols).take(sorted(rs)).to_pylist()
        for r, rec in zip(sorted(rs), t):
            rows[g, r] = rec
    best, stats = {}, dict(exact=0, identical_skipped=0)
    for (m, ad), h in heaps.items():
        _check(deadline)
        for _, g, r in h:
            rec = rows[g, r]
            if any(_same_spectrum(rec["ms2_mzs"], rec["ms2_normalized_intensities"], q[0], q[1]) for q in raw_queries.get(m, ())):
                stats["identical_skipped"] += 1
                continue
            sp = process_peaks([rec["ms2_mzs"]], [rec["ms2_normalized_intensities"]], float(rec["precursor_mz"]))
            if sp is None:
                continue
            stats["exact"] += 1
            s, n = modified_cosine(spectra[m][ad], sp)
            k = rec["inchikey14"]
            if n >= 6 and s >= tau and s > best.setdefault(m, {}).get(k, (0.0, ""))[0]:
                best[m][k] = (s, rec["normalized_smiles"])
    out = {}
    for m, d in best.items():
        ranked = sorted(d.values(), reverse=True)[:top]
        if ranked:
            out[m] = [(smi, s) for s, smi in ranked]
    return out, stats


def train_analogs(spectra, raw_queries, path, exclude_keys=frozenset(), exclude_by_mol=None, deadline=None, max_exact=300):
    n_cols = 400_000
    qmats = query_matrices(spectra, n_cols)
    heaps, st1 = bound_search(path, qmats, n_cols, max_exact=max_exact, exclude_keys=exclude_keys, exclude_by_mol=exclude_by_mol, deadline=deadline)
    out, st2 = exact_neighbors(path, heaps, spectra, raw_queries, deadline=deadline)
    return out, {**st1, **st2}


def run_analog(work="/kaggle/working", inp="/kaggle/input", LAM=0.35, TAU=0.6, budget_s=780.0):
    """S89 with analog train neighbours. Writes submission.csv only at the end; raises on any problem."""
    t0 = time.time()
    deadline = t0 + budget_s
    sp = os.path.join(work, "submission.csv")
    if not os.path.exists(sp):
        raise FileNotFoundError(sp)
    shutil.copy(sp, os.path.join(work, "submission_pre_n1c.csv"))
    tp = sorted(glob.glob(inp + "/**/test.parquet", recursive=True), key=lambda p: ("mass-spectra" not in p.lower(), len(p)))
    te = pd.read_parquet(tp[0])
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lists = {m: [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    spectra = test_spectra(te, lists)
    keys, edges = test_edges(spectra, TAU)
    lib_max = read_lib_max(work)
    gated = {m: spectra[m] for m in spectra if lib_max.get(m, 0.0) < LIB_TAU}
    files = _train_files(inp)
    train, st = ({}, {}) if not files else train_analogs(gated, raw_query_spectra(te), files[0], deadline=deadline)
    _check(deadline)
    fp = Fingerprints()
    ref = rerank_all(lists, edges, fp, LAM)
    new = rerank_all(lists, edges, fp, LAM, train=train)
    nch = sum(new[m] != lists[m] for m in lists)
    nt1 = sum(new[m][:1] != lists[m][:1] for m in lists)
    vs_ref = sum(new[m][:1] != ref[m][:1] for m in lists)
    sub["smiles"] = [";".join(new[m]) if new[m] is not lists[m] else s for m, s in zip(sub.molecule_id.astype(str), sub.smiles)]
    tmp = os.path.join(work, "submission.n1c.tmp.csv")
    sub.to_csv(tmp, index=False)
    os.replace(tmp, sp)
    info = dict(mode="trainlib_analog", lib_max_known=len(lib_max), gated=len(gated), train_files=len(files), **st,
                train_neighbors=sum(len(v) for v in train.values()), molecules_with_train=len(train), LAM=LAM, TAU=TAU,
                molecules=len(lists), with_spectra=len(keys), with_neighbors=len(edges),
                edges=sum(len(v) for v in edges.values()) // 2, changed_lists=nch, top1_changed_vs_pre=nt1,
                top1_changed_vs_s81_n1c=vs_ref, seconds=round(time.time() - t0, 1))
    print("[n1c] " + " ".join(f"{k}={v}" for k, v in info.items()), flush=True)
    return info
