"""Candidate lists and out-of-fold features for a CV-JOINT style ranker (no training here).

For a train structure, its candidates are the PubChem-tier and natural-product table isomers of its formula. Each candidate
gets the public features of the CV-JOINT ranker that need no model fitted on our side:
FPNet score from the fold-safe model that never saw the structure, PubChem documentation,
natural-product flags. The retrieval model (RT) and PX v2 have no public weights.
"""

import os
import sys
from dataclasses import dataclass

import numpy as np
import polars as pl

SEED = 42
CAP = 200
MASS_TOL = 5e-5
POP_WEIGHT = 0.25
K1 = 120
TIER_MASS_RANGE = (150.0, 1250.0)

FEATURES = [
    "fzz", "fz_gap", "lfz_rank", "fzz_g1",
    "rt", "rt_gap", "lrt_rank", "rt_g1",
    "ln",
    "chan", "chan_gap", "lchan_rank", "chan_g1",
    "isnp", "in_table", "in_tier", "np_coconut", "np_lotus", "np_npatlas",
]
RT_FEATURES = ["rt", "rt_gap", "lrt_rank", "rt_g1"]
COMPUTABLE = [f for f in FEATURES if f not in RT_FEATURES]


@dataclass
class Tier:
    mass: np.ndarray
    off: np.ndarray
    smiles: np.ndarray
    ik14: np.ndarray
    lsid: np.ndarray
    lpmid: np.ndarray
    np_bits: np.ndarray

    def window(self, mass: float, tol: float = MASS_TOL) -> tuple[int, int]:
        lo, hi = np.searchsorted(self.mass, [mass - tol, mass + tol])
        return int(lo), int(hi)

    def smiles_at(self, i: int) -> str:
        return bytes(self.smiles[self.off[i]:self.off[i + 1]]).decode("ascii", "ignore")

    def key_at(self, i: int) -> str:
        return bytes(self.ik14[i]).decode("ascii", "ignore")

    def pop_at(self, i: int) -> float:
        return float(np.float32(self.lsid[i]) + np.float32(self.lpmid[i]))


def load_tier(root: str) -> Tier:
    tdir = os.path.join(root, "casmi26-pubchem-tier")
    load = lambda d, f: np.load(os.path.join(d, f), mmap_mode="r")
    tier = Tier(load(tdir, "pc_mass.npy"), load(tdir, "pc_off.npy"), load(tdir, "pc_smiles.npy"),
                load(root, "pc_ik14.npy"), load(root, "pc_lsid.npy"), load(root, "pc_lpmid.npy"), load(root, "pc_np.npy"))
    assert len(tier.ik14) == len(tier.mass) == len(tier.np_bits) == len(tier.lsid)
    return tier


def sample_structures(structs: pl.DataFrame, hidden: set[str], n: int, seed: int = SEED) -> pl.DataFrame:
    """One structure per formula, n distinct formulas, none of them hidden (validation)."""
    ok = structs.filter(~pl.col("inchikey14").is_in(list(hidden)) & ~pl.col("scorer_key").is_in(list(hidden)))
    ok = ok.sort("inchikey14")
    rng = np.random.default_rng(seed)
    ok = ok.with_columns(pl.Series("r", rng.random(ok.height)))
    blocked = set(structs.filter(pl.col("inchikey14").is_in(list(hidden)))["formula"])
    one = ok.filter(~pl.col("formula").is_in(list(blocked))).sort("r").unique("formula", keep="first", maintain_order=True)
    return one.head(n).drop("r")


def formula_of(smiles: str) -> str | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if smiles else None
    return CalcMolFormula(m) if m is not None else None


def tier_entry(tier: Tier, i: int) -> dict:
    return dict(smiles=tier.smiles_at(i), key14=tier.key_at(i), pop=tier.pop_at(i), np_bits=int(tier.np_bits[i]), kind=1)


def table_entry(smiles: str, key: str) -> dict:
    return dict(smiles=smiles, key14=key, pop=0.0, np_bits=0, kind=-1)


def isomer_pool(tier: Tier, table: dict, formula: str, mass: float) -> dict:
    """InChIKey14 -> lazy entry: tier rows in the mass window first, then natural-product table rows of the formula."""
    lo, hi = tier.window(mass)
    pool = {}
    for i in range(lo, hi):
        pool.setdefault(tier.key_at(i), ("tier", i))
    for smi, key in table.get(formula, []):
        pool.setdefault(key, ("table", smi))
    return pool


def isomers(tier: Tier, table: dict, formula: str, mass: float, truth_keys: set[str], rng: np.random.Generator,
            cap: int = CAP) -> tuple[list[dict], dict]:
    """Up to cap same-formula candidates (tier + NP table), one per InChIKey14, random; the truth forced in if present."""
    pool = isomer_pool(tier, table, formula, mass)
    keys = sorted(pool)
    truth = [k for k in keys if k in truth_keys][:1]
    others = [k for k in keys if k not in truth_keys]
    rng.shuffle(others)
    out = []
    for k in truth + others:
        if len(out) >= cap:
            break
        src, ref = pool[k]
        e = tier_entry(tier, ref) if src == "tier" else table_entry(ref, k)
        if formula_of(e["smiles"]) == formula:
            out.append(dict(e, is_truth=k in truth_keys))
    info = dict(window_keys=len(pool), tier_keys=sum(v[0] == "tier" for v in pool.values()),
                truth_in_tier=any(pool[k][0] == "tier" for k in truth), truth_in_table=any(pool[k][0] == "table" for k in truth),
                truth_in_list=any(e["is_truth"] for e in out))
    return out, info


def table_by_formula(table: pl.DataFrame) -> dict:
    return {f: list(zip(g["smiles"], g["key14"])) for (f,), g in table.group_by(["formula"])}


def rank_desc(x: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(-x, kind="stable"), kind="stable") + 1


def joint_features(fz: np.ndarray, pop: np.ndarray, np_bits: np.ndarray, kind: np.ndarray,
                   in_np_table: np.ndarray) -> dict[str, np.ndarray]:
    """CV-JOINT features without RT, for every candidate; *_g1 relative to the stage-1 set (top K1 by channel)."""
    n = len(fz)
    fzz = (fz - fz.mean()) / (fz.std() + 1e-9)
    chan = fzz + POP_WEIGHT * pop
    sel = np.zeros(n, bool)
    sel[np.argsort(-chan, kind="stable")[:K1]] = True
    nb = np_bits.astype(np.int64)
    isnp = ((nb > 0) | (kind == -1) | in_np_table).astype(np.float64)
    return dict(
        fzz=fzz, fz_gap=fzz - fzz.max(), lfz_rank=np.log(rank_desc(fz)), fzz_g1=fzz - fzz[sel].max(),
        ln=np.full(n, np.log(n)),
        chan=chan, chan_gap=chan - chan.max(), lchan_rank=np.log(rank_desc(chan)), chan_g1=chan - chan[sel].max(),
        isnp=isnp, in_table=(kind == -1).astype(np.float64), in_tier=(kind >= 0).astype(np.float64),
        np_coconut=(nb >> 0) & 1, np_lotus=(nb >> 1) & 1, np_npatlas=(nb >> 2) & 1,
        in_sel=sel.astype(np.float64), pop=pop.astype(np.float64),
    )


def load_casmi(code_dir: str):
    """The public casmi package (chem, fpnet, spectra) of ahmedberatozer/casmi26-v3-models."""
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from casmi import chem, fpnet
    return chem, fpnet


def load_fpnet(fpnet, path: str, device: str):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = fpnet.FPNet(ck["nbits"], d=ck["d"], layers=ck["layers"], heads=ck.get("heads", 8))
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def spectrum_item(chem, fpnet, mz, it, prec: float, adduct: str, ce, mode: str) -> dict:
    """FPNet query item for one spectrum, as in the CV-JOINT cell (single spectrum = merged view)."""
    arr = np.asarray(ce if ce is not None else [], np.float64).ravel()
    known = arr.size > 0 and not np.all(np.isnan(arr))
    pm, pi = fpnet.prep_peaks(np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec))
    return dict(mz=pm, it=pi, prec=float(prec), adduct_ix=chem.adduct_index(str(adduct)),
                ce=float(np.nanmean(arr)) if known else 0.0, ce_known=1.0 if known else 0.0,
                n_merged=1, mode=1.0 if str(mode) == "positive" else -1.0)


def fpnet_logits(fpnet, model, items: list[dict], device: str, bs: int = 64) -> np.ndarray:
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(items), bs):
            z, _ = model(*fpnet.collate(items[s:s + bs], device))
            out.append(z.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.nbits), np.float32)


def candidate_bits(chem, bits: np.ndarray, smiles: str) -> np.ndarray | None:
    raw = chem.raw_fingerprint(smiles)
    return None if raw is None else raw[bits].astype(np.float32)
