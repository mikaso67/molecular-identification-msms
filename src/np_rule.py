"""Natural-product rule on a finished answer file (D-095 to D-097).

Each candidate is marked NP (found in COCONUT or in a natural-product source of the training file), PUBCHEM_ONLY (found in PubChem
and not NP) or NOWHERE. PUBCHEM_ONLY candidates move after all the others and every group keeps the order of version 21. Self-contained
(numpy, pandas, optional RDKit) so that the same source runs inside a Kaggle notebook cell.
"""

import time
from pathlib import Path

import numpy as np

NP, PUBCHEM_ONLY, NOWHERE = "NP", "PUBCHEM_ONLY", "NOWHERE"
MARKS = (NP, PUBCHEM_ONLY, NOWHERE)
LIBRARY_TIER = 0.9
PUBCHEM_PPM = 10.0
NP_TRAIN_SOURCE = "enveda-np-examples"
LOTUS_FILE = "natural_products.parquet"


def raw_key(smiles):
    """InChIKey14 of the structure as written."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    key = Chem.MolToInchiKey(mol) if mol is not None else None
    return key[:14] if key else None


def canonical_key(smiles):
    """Tautomer-canonical InChIKey14, the identity used by the competition metric."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    except Exception:
        pass
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def exact_mass(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(smiles)
    return Descriptors.ExactMolWt(mol) if mol is not None else None


def lotus_keys_from(path):
    """InChIKey14s of the LOTUS / NPAtlas table of version 21 (`ik14` and the competition `scorer_key`)."""
    import pandas as pd

    table = pd.read_parquet(path, columns=["ik14", "scorer_key"])
    return {key for column in table for key in table[column].dropna() if len(key) == 14}


def np_keys_from(pool_path, train_path, extra=(), lotus_path=None):
    """InChIKey14s of COCONUT (the in_coconut flag of the candidate pool), of the training structures from a natural-product source
    and, if lotus_path is given, of the LOTUS / NPAtlas table."""
    import pandas as pd

    pool = pd.read_parquet(pool_path, columns=["in_coconut", "inchikey14"])
    keys = set(pool.loc[pool["in_coconut"].astype(bool), "inchikey14"])
    train = pd.read_parquet(train_path, columns=["ingest_lib", "inchikey14"])
    keys.update(train.loc[train["ingest_lib"] == NP_TRAIN_SOURCE, "inchikey14"])
    if lotus_path is not None:
        keys.update(lotus_keys_from(lotus_path))
    for more in extra:
        keys.update(more)
    return keys


class PubchemIndex:
    """Mass-sorted PubChem index (arrays `mass` and `ik14`, memory-mapped); answers whether a key sits in a mass window."""

    def __init__(self, folder):
        folder = Path(folder)
        self.mass = np.load(folder / "mass.npy", mmap_mode="r")
        self.ik14 = np.load(folder / "ik14.npy", mmap_mode="r")

    def contains(self, mass, keys, ppm=PUBCHEM_PPM):
        tolerance = mass * ppm * 1e-6
        lo = int(np.searchsorted(self.mass, mass - tolerance, side="left"))
        hi = int(np.searchsorted(self.mass, mass + tolerance, side="right"))
        window = np.asarray(self.ik14[lo:hi])
        return any(bool(key) and bool((window == key.encode("ascii")).any()) for key in keys)


class Marker:
    """Marks a SMILES. The cache dicts may be filled in advance: key_cache[smiles] = {'raw', 'canon'}, pubchem_cache[smiles] = bool."""

    def __init__(self, np_keys, pubchem_index=None, v21_pubchem=(), key_cache=None, pubchem_cache=None):
        self.np_keys = np_keys
        self.pubchem_index = pubchem_index
        self.v21_pubchem = set(v21_pubchem)
        self.key_cache = {} if key_cache is None else key_cache
        self.pubchem_cache = {} if pubchem_cache is None else pubchem_cache

    def keys(self, smiles):
        if smiles not in self.key_cache:
            self.key_cache[smiles] = dict(raw=_safe(raw_key, smiles), canon=_safe(canonical_key, smiles))
        entry = self.key_cache[smiles]
        return entry.get("raw"), entry.get("canon")

    def in_pubchem_index(self, smiles):
        if smiles not in self.pubchem_cache:
            mass = _safe(exact_mass, smiles)
            found = self.pubchem_index is not None and mass is not None and self.pubchem_index.contains(mass, self.keys(smiles))
            self.pubchem_cache[smiles] = bool(found)
        return self.pubchem_cache[smiles]

    def mark(self, smiles, forced_nowhere=None):
        """forced_nowhere: a key whose structure must count as present nowhere (the truth of a class 3 harness run)."""
        raw, canon = self.keys(smiles)
        if forced_nowhere is not None and forced_nowhere in (raw, canon):
            return NOWHERE
        if (raw and raw in self.np_keys) or (canon and canon in self.np_keys):
            return NP
        if smiles in self.v21_pubchem or self.in_pubchem_index(smiles):
            return PUBCHEM_ONLY
        return NOWHERE


def _safe(function, *args):
    try:
        return function(*args)
    except Exception:
        return None


def rerank(candidates, marks, keep_rank1, soft=False):
    """PUBCHEM_ONLY candidates after all the others, every group in its original order; the first candidate stays first if asked.
    soft: only a PUBCHEM_ONLY first candidate is concerned; the first other candidate takes rank 1 and everything else keeps its order."""
    if soft:
        return _bar_rank1(candidates, marks, keep_rank1)
    head = list(candidates[:1]) if keep_rank1 else []
    rest = list(candidates[len(head):])
    rest_marks = list(marks[len(head):])
    kept = [s for s, m in zip(rest, rest_marks) if m != PUBCHEM_ONLY]
    demoted = [s for s, m in zip(rest, rest_marks) if m == PUBCHEM_ONLY]
    return head + kept + demoted


def _bar_rank1(candidates, marks, keep_rank1):
    result = list(candidates)
    if keep_rank1 or not result or marks[0] != PUBCHEM_ONLY:
        return result
    first_other = next((i for i, m in enumerate(marks) if m != PUBCHEM_ONLY), None)
    if first_other is not None:
        result.insert(0, result.pop(first_other))
    return result


def apply_np_rule(lists, lib_max, marker, always_keep_rank1, deadline=None, forced_nowhere=None, soft=False):
    """Re-ranks the lists of the molecules whose library score is known. Returns the new lists, the counts and one detail per changed list."""
    new, details = dict(lists), []
    stats = dict(candidates={mark: 0 for mark in MARKS}, rank1={mark: 0 for mark in MARKS}, molecules=0, lists_changed=0, rank1_changed=0,
                 rank1_kept=0)
    for mid, candidates in lists.items():
        if mid not in lib_max or not candidates:
            continue
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("np rule budget exceeded")
        truth_key = None if forced_nowhere is None else forced_nowhere.get(mid)
        marks = [marker.mark(s, truth_key) for s in candidates]
        keep = bool(always_keep_rank1 or lib_max[mid] >= LIBRARY_TIER)
        result = rerank(candidates, marks, keep, soft)
        assert sorted(result) == sorted(candidates) and (not keep or result[0] == candidates[0]), mid
        stats["molecules"] += 1
        stats["rank1_kept"] += int(keep)
        stats["rank1"][marks[0]] += 1
        for mark in marks:
            stats["candidates"][mark] += 1
        if result != candidates:
            new[mid] = result
            stats["lists_changed"] += 1
            stats["rank1_changed"] += int(result[0] != candidates[0])
            details.append(dict(molecule_id=mid, rank1_mark=marks[0], rank1_kept=keep, demoted=marks.count(PUBCHEM_ONLY),
                                rank1_changed=result[0] != candidates[0]))
    return new, stats, details
