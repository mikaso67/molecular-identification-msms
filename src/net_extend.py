"""Spectral network rerank (N-1c) with two optional extensions, no learning.

Base: inside the test, molecules whose merged spectra share a modified cosine >= TAU
(>= 6 matched peaks) are neighbours. A candidate gains N = sum over neighbours of
w**4 * Tanimoto to the neighbour's top 5 (weights 1/rank). Final order:
z(-log rank) + LAM * z(N).

Anchor extension: a neighbour whose rank 1 is trusted (library lib_max >= 0.90 or an
external-library hit) contributes only that rank 1, with weight ANCHOR_W.

Train-library extension: a molecule with lib_max < 0.90 also gets up to 10 train
spectra as neighbours (same adduct, cosine >= 0.70, >= 6 matched peaks), each with its
known structure as top 1 (weight 1). A train neighbour must have its InChIKey14 among
the molecule's candidates, and a spectrum identical to a query spectrum is skipped.
"""

from __future__ import annotations

import glob
import os
import shutil
import time

import numpy as np
import pandas as pd

ADDUCTS = ("[M+H]+", "[M-H]-")
LIB_TAU = 0.90


def process_peaks(mzs, ints, precursor):
    mz = np.concatenate([np.asarray(x, float) for x in mzs])
    it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in ints])
    keep = mz < precursor - 1.5
    mz, it = mz[keep], it[keep]
    if not len(mz):
        return None
    kb = np.round(mz, 2)
    u, inv = np.unique(kb, return_inverse=True)
    w = np.zeros(len(u))
    np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]
    u, w = u[o], np.sqrt(w[o])
    oo = np.argsort(u)
    return u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], precursor


def test_spectra(te, molecules):
    out = {}
    for (m, ad), g in te.assign(_m=te.molecule_id.astype(str)).groupby(["_m", "adduct"]):
        if str(ad) not in ADDUCTS or m not in molecules:
            continue
        pr = float(np.median(pd.to_numeric(g.precursor_mz, errors="coerce")))
        sp = process_peaks(list(g.ms2_mzs), list(g.ms2_normalized_intensities), pr)
        if sp is not None:
            out.setdefault(m, {})[str(ad)] = sp
    return out


def modified_cosine(a, b):
    (ma, ia_, pa), (mb, ib, pb) = a, b
    sh = pa - pb
    cand = []
    for i in range(len(ma)):
        for off in (0.0, sh):
            lo = np.searchsorted(mb, ma[i] - off - 0.0101)
            hi = np.searchsorted(mb, ma[i] - off + 0.0101, "right")
            for j in range(lo, hi):
                cand.append((ia_[i] * ib[j], i, j))
    cand.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += v
        n += 1
    return s, n


def test_edges(spectra, tau):
    keys = sorted(spectra)
    edges = {}
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            best = None
            for ad in set(spectra[keys[x]]) & set(spectra[keys[y]]):
                s, n = modified_cosine(spectra[keys[x]][ad], spectra[keys[y]][ad])
                if n >= 6 and s >= tau and (best is None or s > best):
                    best = s
            if best is not None:
                edges.setdefault(keys[x], []).append((keys[y], best))
                edges.setdefault(keys[y], []).append((keys[x], best))
    return keys, edges


class Fingerprints:
    def __init__(self):
        from rdkit import Chem, DataStructs
        from rdkit.Chem import rdFingerprintGenerator

        self.chem, self.ds = Chem, DataStructs
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.cache = {}

    def __call__(self, smiles):
        if smiles not in self.cache:
            mol = self.chem.MolFromSmiles(smiles)
            self.cache[smiles] = self.gen.GetFingerprint(mol) if mol is not None else None
        return self.cache[smiles]

    def tanimoto(self, a, b):
        return self.ds.TanimotoSimilarity(a, b)


def _add_weighted(N, lst, fp, refs, scale):
    jf = [(fp(j), pp) for j, pp in refs]
    for i, c in enumerate(lst):
        fi = fp(c)
        if fi is None:
            continue
        N[i] += scale * sum(pp * fp.tanimoto(fi, fj) for fj, pp in jf if fj is not None)


def network_score(lst, neighbors, lists, fp, anchors=None, anchor_w=3.0, train=()):
    N = np.zeros(len(lst))
    anchors = anchors or {}
    for b, w in neighbors:
        if b in anchors:
            _add_weighted(N, lst, fp, [(anchors[b], 1.0)], anchor_w * w ** 4)
            continue
        lb = lists.get(b, [])[:5]
        p = 1 / np.arange(1, len(lb) + 1)
        p = p / p.sum() if len(lb) else p
        _add_weighted(N, lst, fp, list(zip(lb, p)), w ** 4)
    for smi, w in train:
        _add_weighted(N, lst, fp, [(smi, 1.0)], w ** 4)
    return N


def zmix_order(n_items, N, lam):
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    base = -np.log(np.arange(1, n_items + 1))
    return np.argsort(-(z(base) + lam * z(N)), kind="stable")


def rerank_all(lists, edges, fp, lam, anchors=None, anchor_w=3.0, train=None):
    train = train or {}
    out = {}
    for m, full in lists.items():
        lst = full[:25]
        nb = edges.get(m, [])
        tn = train.get(m, [])
        if (nb or tn) and len(lst) > 1:
            N = network_score(lst, nb, lists, fp, anchors, anchor_w, tn)
            out[m] = [lst[i] for i in zmix_order(len(lst), N, lam)]
        else:
            out[m] = full
    return out


def anchor_map(lists, lib_max, hits, tau=LIB_TAU):
    anchors = {m: lst[0] for m, lst in lists.items() if lst and lib_max.get(m, 0.0) >= tau}
    for m, smi in hits.items():
        anchors.setdefault(m, smi)
    return anchors


def read_lib_max(work):
    path = os.path.join(work, "frozen_candidate_evidence.parquet")
    if not os.path.exists(path):
        return {}
    ev = pd.read_parquet(path, columns=["molecule_id", "library_max"])
    return {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}


def _ref_cosine(qm, qi, rm, ri, tol=0.015):
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, "left")
    j1 = np.searchsorted(rm, qm + tol, "right")
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    return float(s), n


def ext_queries(te):
    queries = {}
    for r in te.itertuples(index=False):
        m = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        prec = float(r.precursor_mz)
        mode = 1 if "pos" in str(getattr(r, "ionization_mode", "positive")).lower() else -1
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        m, it = m[ok], it[ok]
        o = np.argsort(m)
        queries.setdefault(str(r.molecule_id), []).append(dict(mz=m[o], it=it[o], prec=prec, mode=mode))
    return queries


def load_ext_refs(inp):
    refs = []
    meta = sorted(glob.glob(inp + "/**/ext_meta.parquet", recursive=True), key=len)
    mzf = sorted(glob.glob(inp + "/**/ext_mz.npy", recursive=True), key=len)
    inf = sorted(glob.glob(inp + "/**/ext_in.npy", recursive=True), key=len)
    massf = sorted(glob.glob(inp + "/**/ext_mass.parquet", recursive=True), key=len)
    if meta and mzf and inf:
        meta_df = pd.read_parquet(meta[0])
        mz_all = np.load(mzf[0], mmap_mode="r")
        in_all = np.load(inf[0], mmap_mode="r")
        if massf:
            mass_df = pd.read_parquet(massf[0])
            if "exact_mass" in mass_df.columns:
                meta_df["exact_mass"] = mass_df["exact_mass"].values
                meta_df = meta_df[meta_df["exact_mass"].notna() & (meta_df["exact_mass"] > 0)].copy()
        for idx, row in meta_df.iterrows():
            try:
                mode = 1 if "pos" in str(row.get("ionization_mode", "pos")).lower() else -1
                prec = float(row["precursor_mz"])
                mz_p = np.asarray(mz_all[idx], dtype=np.float64)
                it_p = np.asarray(in_all[idx], dtype=np.float64)
                mask = (mz_p > 0) & (it_p > 0)
                mz_p, it_p = mz_p[mask], it_p[mask]
                if len(mz_p) < 3:
                    continue
                o = np.argsort(mz_p)
                refs.append((mode, prec, mz_p[o], it_p[o], str(row.get("inchikey14", "")), str(row["normalized_smiles"])))
            except Exception:
                continue
    mb = sorted(glob.glob(inp + "/**/spectra.parquet", recursive=True), key=lambda p: ("massbank" not in p.lower(), len(p)))
    if mb and "massbank" in mb[0].lower():
        cols = ["smiles", "exact_mass", "ion_mode", "mzs", "intensities", "is_casmi_subset"]
        mb_df = pd.read_parquet(mb[0], columns=cols)
        mb_df = mb_df[(~mb_df.is_casmi_subset.astype(bool)) & mb_df.smiles.notna()]
        for row in mb_df.itertuples(index=False):
            try:
                mode = 1 if "pos" in str(row.ion_mode).lower() else -1
                prec = float(row.exact_mass) + 1.007276 * mode
                mz_p = np.asarray(row.mzs, dtype=np.float64)
                it_p = np.asarray(row.intensities, dtype=np.float64)
                mask = (mz_p > 0) & (it_p > 0)
                mz_p, it_p = mz_p[mask], it_p[mask]
                if len(mz_p) < 3:
                    continue
                o = np.argsort(mz_p)
                refs.append((mode, prec, mz_p[o], it_p[o], "", str(row.smiles)))
            except Exception:
                continue
    return refs


def ext_hits(queries, refs, lib_max, tau=0.80, k_peaks=4, exclude=None, deadline=None):
    """Same rule as the apex external-library overlay: molecule -> promoted SMILES."""
    if not refs:
        return {}
    order = np.argsort([r[1] for r in refs], kind="stable")
    refs = [refs[i] for i in order]
    precs = np.array([r[1] for r in refs])
    hits = {}
    for mid, q_list in queries.items():
        _check(deadline)
        if lib_max.get(mid, 0.0) >= LIB_TAU:
            continue
        best = (0.0, 0, None)
        for q in q_list:
            tol = q["prec"] * 10e-6 + 0.002
            lo = np.searchsorted(precs, q["prec"] - tol, "left")
            hi = np.searchsorted(precs, q["prec"] + tol, "right")
            for ri in range(lo, hi):
                ref = refs[ri]
                if ref[0] != q["mode"] or (exclude is not None and exclude(mid, ref)):
                    continue
                cos, n = _ref_cosine(q["mz"], q["it"], ref[2], ref[3])
                if n >= k_peaks and cos > best[0]:
                    best = (cos, n, ref[5])
        if best[2] is not None and best[0] >= tau:
            hits[mid] = best[2]
    return hits


def _check(deadline):
    if deadline is not None and time.time() > deadline:
        raise TimeoutError("n1c extension over budget")


def inchikey14(smiles):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:
        return None
    return key[:14] if key else None


def _same_spectrum(mz_a, it_a, mz_b, it_b):
    a, b = np.asarray(mz_a, float), np.asarray(mz_b, float)
    if len(a) != len(b):
        return False
    ia, ib = np.asarray(it_a, float), np.asarray(it_b, float)
    ia = ia / max(float(ia.max()) if len(ia) else 1.0, 1e-12)
    ib = ib / max(float(ib.max()) if len(ib) else 1.0, 1e-12)
    return bool(np.allclose(a, b, atol=1e-4) and np.allclose(ia, ib, atol=1e-4))


def train_neighbors(spectra, raw_queries, cand_keys, train, tau=0.70, top=10, deadline=None):
    """molecule -> [(smiles, cosine)], best spectrum per InChIKey14, top 10 structures."""
    by_key = {k: g for k, g in train.groupby("inchikey14", sort=False)}
    out, stats = {}, dict(compared=0, identical_skipped=0)
    for m, per_adduct in spectra.items():
        _check(deadline)
        best = {}
        for key in cand_keys.get(m, ()):
            g = by_key.get(key)
            if g is None:
                continue
            for r in g.itertuples(index=False):
                ad = str(r.adduct)
                if ad not in per_adduct:
                    continue
                if any(_same_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, q[0], q[1]) for q in raw_queries.get(m, ())):
                    stats["identical_skipped"] += 1
                    continue
                sp = process_peaks([r.ms2_mzs], [r.ms2_normalized_intensities], float(r.precursor_mz))
                if sp is None:
                    continue
                stats["compared"] += 1
                s, n = modified_cosine(per_adduct[ad], sp)
                if n >= 6 and s >= tau and s > best.get(key, (0.0, ""))[0]:
                    best[key] = (s, str(r.normalized_smiles))
        ranked = sorted(best.values(), reverse=True)[:top]
        if ranked:
            out[m] = [(smi, s) for s, smi in ranked]
    return out, stats


def candidate_keys(lists, molecules):
    cache, out = {}, {}
    for m in molecules:
        keys = set()
        for smi in lists.get(m, [])[:25]:
            if smi not in cache:
                cache[smi] = inchikey14(smi)
            if cache[smi]:
                keys.add(cache[smi])
        out[m] = keys
    return out


def load_train(inp, keys):
    paths = sorted(glob.glob(inp + "/**/train.parquet", recursive=True), key=lambda p: ("mass-spectra" not in p.lower(), len(p)))
    if not paths or not keys:
        return pd.DataFrame(columns=["inchikey14", "adduct", "precursor_mz", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"])
    import pyarrow.parquet as pq

    cols = ["inchikey14", "adduct", "precursor_mz", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"]
    table = pq.read_table(paths[0], columns=cols, filters=[("inchikey14", "in", sorted(keys)), ("adduct", "in", list(ADDUCTS))])
    return table.to_pandas()


def raw_query_spectra(te):
    out = {}
    for r in te.itertuples(index=False):
        out.setdefault(str(r.molecule_id), []).append((r.ms2_mzs, r.ms2_normalized_intensities))
    return out


def run(mode, work="/kaggle/working", inp="/kaggle/input", LAM=0.35, TAU=0.6, ANCHOR_W=3.0, budget_s=780.0):
    """mode 'anchor' or 'trainlib'. Writes submission.csv only at the end; raises on any problem."""
    t0 = time.time()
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
    fp = Fingerprints()
    lib_max = read_lib_max(work)
    info = dict(mode=mode, lib_max_known=len(lib_max))
    anchors, train = {}, {}
    if mode == "anchor":
        hits = ext_hits(ext_queries(te), load_ext_refs(inp), lib_max, deadline=t0 + budget_s)
        anchors = anchor_map(lists, lib_max, hits)
        linked = {b for v in edges.values() for b, _ in v}
        info.update(anchors=len(anchors), anchors_lib=sum(lib_max.get(m, 0.0) >= LIB_TAU for m in anchors),
                    anchors_ext=len(hits), anchors_with_edges=len(set(anchors) & linked))
    elif mode == "trainlib":
        gated = [m for m in spectra if lib_max.get(m, 0.0) < LIB_TAU]
        ck = candidate_keys(lists, gated)
        tr = load_train(inp, set().union(*ck.values()) if ck else set())
        _check(t0 + budget_s)
        train, st = train_neighbors({m: spectra[m] for m in gated}, raw_query_spectra(te), ck, tr, deadline=t0 + budget_s)
        info.update(gated=len(gated), train_rows=len(tr), train_neighbors=sum(len(v) for v in train.values()),
                    molecules_with_train=len(train), **st)
    else:
        raise ValueError(mode)
    _check(t0 + budget_s)
    ref = rerank_all(lists, edges, fp, LAM)
    new = rerank_all(lists, edges, fp, LAM, anchors, ANCHOR_W, train)
    nch = sum(new[m] != lists[m] for m in lists)
    nt1 = sum(new[m][:1] != lists[m][:1] for m in lists)
    vs_ref = sum(new[m][:1] != ref[m][:1] for m in lists)
    sub["smiles"] = [";".join(new[m]) if new[m] is not lists[m] else s for m, s in zip(sub.molecule_id.astype(str), sub.smiles)]
    tmp = os.path.join(work, "submission.n1c.tmp.csv")
    sub.to_csv(tmp, index=False)
    os.replace(tmp, sp)
    info.update(LAM=LAM, TAU=TAU, ANCHOR_W=ANCHOR_W, molecules=len(lists), with_spectra=len(keys), with_neighbors=len(edges),
                edges=sum(len(v) for v in edges.values()) // 2, changed_lists=nch, top1_changed_vs_pre=nt1,
                top1_changed_vs_s81_n1c=vs_ref, seconds=round(time.time() - t0, 1))
    print("[n1c] " + " ".join(f"{k}={v}" for k, v in info.items()), flush=True)
    return info
