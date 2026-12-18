"""Variant C of the N-1c network rerank: biotransformation bonus, no learning.

For a test edge (a, b) with the same adduct, if pr_a - pr_b matches a known
biotransformation t (+-0.003 Da, either sign), a candidate c of a gains
w * 1/rank_b(j) for every top-5 candidate j of b with formula(c) = formula(j) + t.
Final order: z(-log rank) + LAM * z(N) + LAM_BIO * z(bonus). Without any bonus spread
the order is exactly the N-1c order.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src import net_extend as ne

MONO = {"C": 12.0, "H": 1.00782503207, "O": 15.99491461956, "S": 31.97207100}
TRANSFORMS = {
    "O": {"O": 1},
    "2H": {"H": 2},
    "CH2": {"C": 1, "H": 2},
    "H2O": {"H": 2, "O": 1},
    "C6H10O5": {"C": 6, "H": 10, "O": 5},
    "CO2": {"C": 1, "O": 2},
    "SO3": {"S": 1, "O": 3},
    "C2H2O": {"C": 2, "H": 2, "O": 1},
}
TOL = 0.003


def delta_mass(delta):
    return sum(MONO[e] * n for e, n in delta.items())


def match_transform(dmz, tol=TOL):
    """Signed delta (a - b) -> (name, sign) or None."""
    for name, delta in TRANSFORMS.items():
        m = delta_mass(delta)
        for sign in (1, -1):
            if abs(dmz - sign * m) <= tol:
                return name, sign
    return None


def formula(smiles):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    c = Counter()
    for atom in mol.GetAtoms():
        c[atom.GetSymbol()] += 1
        c["H"] += atom.GetTotalNumHs()
    return frozenset(c.items())


def shift(f, name, sign):
    c = Counter(dict(f))
    for e, n in TRANSFORMS[name].items():
        c[e] += sign * n
    if any(v < 0 for v in c.values()):
        return None
    return frozenset((e, v) for e, v in c.items() if v)


def edges_with_adduct(spectra, tau):
    """Same edges as net_extend.test_edges, plus the adduct of the best cosine."""
    keys = sorted(spectra)
    edges, plain = {}, {}
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            best = None
            for ad in sorted(set(spectra[keys[x]]) & set(spectra[keys[y]])):
                s, n = ne.modified_cosine(spectra[keys[x]][ad], spectra[keys[y]][ad])
                if n >= 6 and s >= tau and (best is None or s > best[0]):
                    best = (s, ad)
            if best is not None:
                a, b = keys[x], keys[y]
                edges.setdefault(a, []).append((b, best[0], best[1]))
                edges.setdefault(b, []).append((a, best[0], best[1]))
    for m, v in edges.items():
        plain[m] = [(b, w) for b, w, _ in v]
    return plain, edges


def transform_edges(spectra, edges_ad):
    """molecule -> [(neighbour, w, name, sign)] where a = b + sign * transform."""
    out = {}
    for a, v in edges_ad.items():
        for b, w, ad in v:
            t = match_transform(spectra[a][ad][2] - spectra[b][ad][2])
            if t is not None:
                out.setdefault(a, []).append((b, w, t[0], t[1]))
    return out


def bio_bonus(lst, tedges, lists, fcache):
    def f(s):
        if s not in fcache:
            fcache[s] = formula(s)
        return fcache[s]

    B = np.zeros(len(lst))
    fa = [f(c) for c in lst]
    for b, w, name, sign in tedges:
        for j, cb in enumerate(lists.get(b, [])[:5]):
            fb = f(cb)
            target = shift(fb, name, sign) if fb is not None else None
            if target is None:
                continue
            for i, fc in enumerate(fa):
                if fc == target:
                    B[i] += w / (j + 1)
    return B


def rerank_bio(lists, edges, tedges, fp, lam, lam_bio, fcache=None):
    fcache = {} if fcache is None else fcache
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    out, spread = {}, 0
    for m, full in lists.items():
        lst = full[:25]
        nb = edges.get(m, [])
        if not nb or len(lst) <= 1:
            out[m] = full
            continue
        N = ne.network_score(lst, nb, lists, fp)
        B = bio_bonus(lst, tedges.get(m, []), lists, fcache) if m in tedges else np.zeros(len(lst))
        if np.ptp(B) > 0:
            spread += 1
            base = -np.log(np.arange(1, len(lst) + 1))
            order = np.argsort(-(z(base) + lam * z(N) + lam_bio * z(B)), kind="stable")
        else:
            order = ne.zmix_order(len(lst), N, lam)
        out[m] = [lst[i] for i in order]
    return out, spread
