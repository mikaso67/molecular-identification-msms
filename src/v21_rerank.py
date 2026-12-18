"""Reranker on the evidence version 21 writes for its own candidates (D-101 to D-103).

The notebook leaves `frozen_candidate_evidence.parquet`: for each candidate its ranks in five of its own channels, the ICE and GL
simulator scores and the library score. This module turns those rows into the features of T-082 / T-083, scores them with an RRF weight
dictionary (json) or a LightGBM model file, and re-orders the 25 candidates of each list. The rank 1 of a list stays where version 21
put it when its library score is 0.9 or more. Self-contained (numpy, pandas, RDKit, optional LightGBM) so that the same source runs
inside a Kaggle notebook cell, after chem.py and np_rule.py.
"""

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.chem import neutral_mass
from src.np_rule import canonical_key, exact_mass, raw_key

LIBRARY_TIER = 0.9
POPULARITY_PPM = 10.0
RRF_OFFSET = 3.0
RANK_CHANNELS = ("baseline", "main", "prefusion", "engine2", "pubchem")
RRF_COLUMNS = [f"rrf_{name}_rank" for name in RANK_CHANNELS] + ["z_ice", "z_gl", "proxy_gl_float"]
ALL_FEATURES = RRF_COLUMNS + ["pop", "in_coconut", "mass_error_ppm", "is_mode_formula"]
RRF_WEIGHTS = ("w_base", "w_main", "w_pref", "w_eng2", "w_pc", "w_ice", "w_gl")
ANION_ELECTRON = 0.00054858


def rrf_value(ranks):
    ranks = np.asarray(ranks, dtype=float)
    return np.where(ranks > 0, 1.0 / (RRF_OFFSET + ranks), 0.0)


def z_scores(values):
    """Sample z-scores of the finite values of one molecule; missing values and degenerate lists score 0."""
    values = np.asarray(values, dtype=float)
    out = np.zeros(len(values))
    finite = ~np.isnan(values)
    if finite.sum() < 2:
        return out
    spread = np.std(values[finite], ddof=1)
    if spread == 0 or not math.isfinite(spread):
        return out
    out[finite] = (values[finite] - np.mean(values[finite])) / spread
    return out


def target_masses(spectra):
    """Median neutral mass per molecule from the precursor of its spectra (`molecule_id`, `precursor_mz`, `adduct`)."""
    out = {}
    for mid, group in spectra.groupby("molecule_id"):
        masses = [_neutral(float(mz), adduct) for mz, adduct in zip(group["precursor_mz"], group["adduct"])]
        masses = [m for m in masses if m is not None and math.isfinite(m)]
        out[str(mid)] = float(np.median(masses)) if masses else float("nan")
    return out


def _neutral(precursor_mz, adduct):
    return precursor_mz + ANION_ELECTRON if adduct == "[M]-" else neutral_mass(precursor_mz, adduct)


class PopularityIndex:
    """Mass-sorted PubChem index (memory-mapped `mass`, `ik14`, `lsid`, `lpmid`): log popularity of a structure inside a mass window."""

    def __init__(self, folder):
        folder = Path(folder)
        self.mass, self.ik14, self.lsid, self.lpmid = (np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("mass", "ik14", "lsid", "lpmid"))

    def popularity(self, mass, keys, ppm=POPULARITY_PPM):
        tolerance = mass * ppm * 1e-6
        lo = int(np.searchsorted(self.mass, mass - tolerance, side="left"))
        hi = int(np.searchsorted(self.mass, mass + tolerance, side="right"))
        window = np.asarray(self.ik14[lo:hi])
        best = 0.0
        for key in keys:
            hits = np.where(window == key.encode("ascii"))[0] if key else []
            if len(hits):
                best = max(best, float(self.lsid[lo + hits[0]]) + float(self.lpmid[lo + hits[0]]))
        return best


def coconut_keys_from(pool_path):
    """InChIKey14s flagged `in_coconut` in the candidate pool."""
    import pandas as pd

    pool = pd.read_parquet(pool_path, columns=["in_coconut", "inchikey14"])
    return set(pool.loc[pool["in_coconut"].astype(bool), "inchikey14"].dropna())


class CandidateLookup:
    """Mass, formula, PubChem popularity and COCONUT membership of a SMILES, cached."""

    def __init__(self, popularity_index, coconut_keys):
        self.popularity_index = popularity_index
        self.coconut_keys = coconut_keys
        self.cache = {}

    def info(self, smiles):
        if smiles not in self.cache:
            self.cache[smiles] = self._compute(smiles)
        return self.cache[smiles]

    def _compute(self, smiles):
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula

        mol = Chem.MolFromSmiles(smiles)
        mass, formula = (float(exact_mass(smiles)), str(CalcMolFormula(mol))) if mol is not None else (float("nan"), "")
        keys = (_safe(raw_key, smiles), _safe(canonical_key, smiles))
        pop = self.popularity_index.popularity(mass, keys) if math.isfinite(mass) else 0.0
        in_coconut = int(any(key and key in self.coconut_keys for key in keys))
        return dict(mass=mass, formula=formula, pop=pop, in_coconut=in_coconut)


def _safe(function, *args):
    try:
        return function(*args)
    except Exception:
        return None


def molecule_features(group, lookup, target_mass):
    """Feature frame of one molecule: `group` holds its evidence rows sorted by baseline_rank."""
    import pandas as pd

    infos = [lookup.info(smiles) for smiles in group["smiles"]]
    formulas = [info["formula"] for info in infos]
    counts = Counter(formulas)
    mode = counts.most_common(1)[0][0] if counts else ""
    features = pd.DataFrame(index=group.index)
    for name in RANK_CHANNELS:
        features[f"rrf_{name}_rank"] = rrf_value(group[f"{name}_rank"])
    features["z_ice"] = z_scores(group["ice"])
    features["z_gl"] = z_scores(group["gl"])
    features["proxy_gl_float"] = group["proxy_gl"].astype(float).to_numpy()
    features["pop"] = [info["pop"] for info in infos]
    features["in_coconut"] = [info["in_coconut"] for info in infos]
    masses = np.array([info["mass"] for info in infos])
    features["mass_error_ppm"] = np.abs(masses - target_mass) / masses * 1e6
    features["is_mode_formula"] = [int(formula == mode and mode != "") for formula in formulas]
    return features[ALL_FEATURES]


def evidence_features(evidence, lookup, masses, deadline=None):
    """Features of every processed candidate row, in baseline order inside each molecule. Adds `molecule_id`, `smiles`, `library_max`."""
    import pandas as pd

    rows = evidence[evidence["processed"].astype(bool)]
    frames = []
    for mid, group in rows.groupby("molecule_id", sort=False):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("rerank budget exceeded")
        group = group.sort_values("baseline_rank")
        features = molecule_features(group, lookup, masses.get(str(mid), float("nan")))
        features.insert(0, "library_max", float(group["library_max"].iloc[0]))
        features.insert(0, "smiles", group["smiles"].to_numpy())
        features.insert(0, "molecule_id", str(mid))
        frames.append(features)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["molecule_id", "smiles", "library_max"] + ALL_FEATURES)


class RrfScorer:
    """Weighted sum of the rank, z-score and proxy columns; `weights` maps w_base ... w_gl to numbers (the proxy column weighs 0)."""

    kind = "rrf"

    def __init__(self, weights, keep_rank1=False):
        missing = [name for name in RRF_WEIGHTS if name not in weights]
        if missing:
            raise ValueError(f"missing RRF weights: {missing}")
        self.vector = np.array([float(weights[name]) for name in RRF_WEIGHTS] + [0.0])
        self.keep_rank1 = bool(keep_rank1)

    def score(self, features):
        return features[RRF_COLUMNS].to_numpy(dtype=float) @ self.vector


class LgbmScorer:
    """A LightGBM model file and the ordered names of its features."""

    kind = "lgbm"

    def __init__(self, model_path, feature_names, keep_rank1=False):
        import lightgbm

        self.booster = lightgbm.Booster(model_file=str(model_path))
        self.feature_names = list(feature_names)
        self.keep_rank1 = bool(keep_rank1)
        if self.booster.feature_name() != self.feature_names:
            raise ValueError("the model features differ from the feature list")
        unknown = [name for name in self.feature_names if name not in ALL_FEATURES]
        if unknown:
            raise ValueError(f"unknown features: {unknown}")

    def score(self, features):
        return self.booster.predict(features[self.feature_names].to_numpy(dtype=float))


def load_scorer(folder, kind):
    """Scorer from a config folder: `final_rrf.json` (key `weights`, optional `keep_rank1`) or `final_lgbm.txt` with `final_lgbm_features.json` (key `features`)."""
    folder = Path(folder)
    if kind == "rrf":
        config = json.loads((folder / "final_rrf.json").read_text(encoding="utf-8"))
        keep_rank1 = bool(config.get("keep_rank1", False))
        return RrfScorer(config.get("weights", config), keep_rank1=keep_rank1)
    if kind == "lgbm":
        features_data = json.loads((folder / "final_lgbm_features.json").read_text(encoding="utf-8"))
        features = features_data["features"]
        keep_rank1 = bool(features_data.get("keep_rank1", False))
        return LgbmScorer(folder / "final_lgbm.txt", features, keep_rank1=keep_rank1)
    raise ValueError(f"unknown reranker kind: {kind}")


def reorder(candidates, scores, library_max, keep_rank1=False):
    """New order of one list. scores: smiles -> (score, baseline_rank). The rank 1 stays when keep_rank1 is True, when the library
    score reaches the tier or when it has no score; candidates without a score follow the scored ones in their original order.
    Returns the new list and whether rank 1 was kept."""
    keep = keep_rank1 or library_max >= LIBRARY_TIER or candidates[0] not in scores
    head = candidates[:1] if keep else []
    scored = sorted((s for s in candidates[len(head):] if s in scores), key=lambda s: (-scores[s][0], scores[s][1]))
    unscored = [s for s in candidates[len(head):] if s not in scores]
    return head + scored + unscored, keep


def apply_rerank(lists, features, scorer, keep_rank1=False):
    """Re-orders the lists of the molecules that have processed evidence. Returns the new lists, the counts and one detail per changed list."""
    keep_rank1 = keep_rank1 or getattr(scorer, "keep_rank1", False)
    new, details = dict(lists), []
    stats = dict(reranker=scorer.kind, molecules=0, candidates_scored=0, lists_changed=0, rank1_changed=0, rank1_kept=0)
    if len(features) == 0:
        return new, stats, details
    scores = np.asarray(scorer.score(features), dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores")
    features = features.assign(score=scores, order=range(len(features)))
    for mid, group in features.groupby("molecule_id", sort=False):
        candidates = lists.get(mid)
        if not candidates:
            continue
        table = {s: (float(sc), int(i)) for s, sc, i in zip(group["smiles"], group["score"], group["order"])}
        result, kept = reorder(list(candidates), table, float(group["library_max"].iloc[0]), keep_rank1=keep_rank1)
        assert sorted(result) == sorted(candidates) and (not kept or result[0] == candidates[0]), mid
        stats["molecules"] += 1
        stats["candidates_scored"] += sum(s in table for s in candidates)
        stats["rank1_kept"] += int(kept)
        if result != candidates:
            new[mid] = result
            stats["lists_changed"] += 1
            stats["rank1_changed"] += int(result[0] != candidates[0])
            details.append(dict(molecule_id=mid, rank1_changed=result[0] != candidates[0], rank1_kept=kept,
                                positions_changed=sum(a != b for a, b in zip(candidates, result)), library_max=float(group["library_max"].iloc[0])))
    return new, stats, details
