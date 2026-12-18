"""Consensus voting logic for S47 (strict) and S48 (loose).

Scores candidates using multi-signal agreement:
1. same formula: formula(C2) == formula(L)
2. neural score: 0.5 * z_base(C2) + 0.5 * z_retrained(C2) > 0.5 * z_base(L) + 0.5 * z_retrained(L)
3. ICEBERG: ice(C2) > ice(L)
4. GLACIER: gl(C2) > gl(L)
5. frag_rescore: frag(C2) > frag(L)
6. popularity: pop(C2) >= pop(L)

Gated on leader having no spectral library match (spec_map == 0).
S47 (strict): all 6 signals must prefer C2 over L.
S48 (loose): neural must prefer C2, and at most 1 of the other 5 signals can miss (>= 4 of 5 true).
"""

from __future__ import annotations

import json
import math
import shutil
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def get_formula(smi: str) -> str | None:
    """Calculate Hill formula for a SMILES string."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        m = Chem.MolFromSmiles(str(smi)) if isinstance(smi, str) and smi else None
        return rdMolDescriptors.CalcMolFormula(m) if m is not None else None
    except Exception:
        return None


def to_k14(smi: str, idmap: dict[str, str] | None = None) -> str:
    """Calculate InChIKey14 with tautomer canonicalization and caching."""
    if idmap and smi in idmap:
        return idmap[smi]
    try:
        from rdkit import Chem
        from rdkit.Chem.MolStandardize import rdMolStandardize
        m = Chem.MolFromSmiles(str(smi)) if isinstance(smi, str) and smi else None
        if m is None:
            return ""
        Chem.RemoveStereochemistry(m)
        taut = rdMolStandardize.TautomerEnumerator()
        return Chem.MolToInchiKey(taut.Canonicalize(m))[:14]
    except Exception:
        return ""


def select_spectra(frame: pd.DataFrame, max_n: int = 12) -> list[dict]:
    """Select representative spectra for fragment explanation."""
    out = []
    by_bucket: dict[tuple, list] = {}
    for r in frame.itertuples(index=False):
        mz = np.asarray(getattr(r, "ms2_mzs", ()), dtype=float).ravel()
        it = np.asarray(getattr(r, "ms2_normalized_intensities", ()), dtype=float).ravel()
        n = min(len(mz), len(it))
        mz, it = mz[:n], it[:n]
        good = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if good.sum() < 5:
            continue
        order = np.argsort(it[good])[-120:]
        mz, it = mz[good][order], it[good][order]
        e = float(getattr(r, "collision_energy_ev", 30) or 30.0)
        if not math.isfinite(e):
            e = 30.0
        adduct = str(getattr(r, "adduct", "[M+H]+"))
        mode = 1 if str(getattr(r, "ionization_mode", "positive")).lower() == "positive" else -1
        prec = getattr(r, "precursor_mz", None)
        try:
            prec = float(prec) if prec is not None and math.isfinite(float(prec)) else float(mz.max())
        except (ValueError, TypeError):
            prec = float(mz.max())
        item = {"mz": mz, "it": it, "adduct": adduct, "prec": prec, "mode": mode}
        bucket = (adduct, round(e / 10))
        by_bucket.setdefault(bucket, []).append((int(good.sum()), item))
    for key in sorted(by_bucket):
        out += [v for _, v in sorted(by_bucket[key], key=lambda x: -x[0])[:2]]
    return out[:max_n]


def compute_z_scores(scores: list[float] | np.ndarray) -> np.ndarray:
    """Compute z-score of an array with 1e-6 std floor."""
    arr = np.asarray(scores, dtype=np.float64)
    mean = float(np.mean(arr))
    std = max(float(np.std(arr, ddof=0)), 1e-6)
    return (arr - mean) / std


def evaluate_molecule_signals(
    mid: str,
    candidates: list[str],
    neural_base_scores: dict[str, float],
    neural_ours_scores: dict[str, float],
    ice_scores: dict[str, float],
    gl_scores: dict[str, float],
    pop_map: dict[str, float],
    spec_map: dict[str, float],
    frag_module: Any | None,
    query_spectra: pd.DataFrame | None,
    idmap: dict[str, str] | None = None,
    frag_cache: dict | None = None,
) -> dict[str, Any]:
    """Evaluate consensus signals between Rank 1 (leader) and Rank 2 for one molecule."""
    if len(candidates) < 2:
        return {
            "eligible": False,
            "reason": "less_than_2_candidates",
            "spec_map_leader": None,
            "signals": {},
            "missing_signals": [],
            "leader": candidates[0] if candidates else "",
            "c2": "",
        }

    leader = candidates[0]
    c2 = candidates[1]

    # InChIKey14 lookups
    k14_lead = to_k14(leader, idmap)
    k14_c2 = to_k14(c2, idmap)

    # spec_map check on leader
    spec_lead = float(spec_map.get(k14_lead, 0.0))
    if spec_lead > 0.0:
        return {
            "eligible": False,
            "reason": "leader_in_spectral_library",
            "spec_map_leader": spec_lead,
            "signals": {},
            "missing_signals": [],
            "leader": leader,
            "c2": c2,
        }

    # 1. same formula
    form_lead = get_formula(leader)
    form_c2 = get_formula(c2)
    sig_formula = bool(form_lead is not None and form_lead == form_c2)

    # 2. neural score ensemble: mean of z-scores over the 25 candidates
    base_vals = [float(neural_base_scores.get(s, 0.0)) for s in candidates]
    ours_vals = [float(neural_ours_scores.get(s, 0.0)) for s in candidates]
    z_base = compute_z_scores(base_vals)
    z_ours = compute_z_scores(ours_vals)
    ensemble_scores = 0.5 * z_base + 0.5 * z_ours

    lead_neural = float(ensemble_scores[0])
    c2_neural = float(ensemble_scores[1])
    sig_neural = bool(c2_neural > lead_neural)

    # 3. ICEBERG
    ice_lead = ice_scores.get(leader)
    ice_c2 = ice_scores.get(c2)
    sig_ice = bool(
        ice_lead is not None
        and ice_c2 is not None
        and math.isfinite(ice_lead)
        and math.isfinite(ice_c2)
        and ice_c2 > ice_lead
    )

    # 4. GLACIER
    gl_lead = gl_scores.get(leader)
    gl_c2 = gl_scores.get(c2)
    sig_gl = bool(
        gl_lead is not None
        and gl_c2 is not None
        and math.isfinite(gl_lead)
        and math.isfinite(gl_c2)
        and gl_c2 > gl_lead
    )

    # 5. frag_rescore
    frag_lead = None
    frag_c2 = None
    sig_frag = False
    if frag_module is not None and query_spectra is not None and len(query_spectra) > 0:
        try:
            specs = select_spectra(query_spectra)
            if specs:
                scores = frag_module.score_molecule(specs, [leader, c2], cache=frag_cache)
                if scores and len(scores) == 2:
                    frag_lead = scores[0]
                    frag_c2 = scores[1]
                    if (
                        frag_lead is not None
                        and frag_c2 is not None
                        and math.isfinite(frag_lead)
                        and math.isfinite(frag_c2)
                    ):
                        sig_frag = bool(frag_c2 > frag_lead)
        except Exception:
            sig_frag = False

    # 6. popularity
    pop_lead = float(pop_map.get(k14_lead, 0.0))
    pop_c2 = float(pop_map.get(k14_c2, 0.0))
    sig_pop = bool(pop_c2 >= pop_lead)

    signals = {
        "same_formula": sig_formula,
        "neural": sig_neural,
        "iceberg": sig_ice,
        "glacier": sig_gl,
        "frag_rescore": sig_frag,
        "popularity": sig_pop,
    }

    missing = [k for k, v in signals.items() if not v]

    return {
        "eligible": True,
        "reason": "spec_map_0",
        "spec_map_leader": 0.0,
        "signals": signals,
        "missing_signals": missing,
        "leader": leader,
        "c2": c2,
        "metrics": {
            "formula_lead": form_lead,
            "formula_c2": form_c2,
            "neural_lead": lead_neural,
            "neural_c2": c2_neural,
            "ice_lead": ice_lead,
            "ice_c2": ice_c2,
            "gl_lead": gl_lead,
            "gl_c2": gl_c2,
            "frag_lead": frag_lead,
            "frag_c2": frag_c2,
            "pop_lead": pop_lead,
            "pop_c2": pop_c2,
        },
    }


def apply_consensus(
    sub_df: pd.DataFrame,
    df_public: pd.DataFrame,
    df_ours: pd.DataFrame,
    pop_map: dict[str, float],
    spec_map: dict[str, float],
    query_df: pd.DataFrame | None,
    frag_module: Any | None,
    mode: str = "strict",
    idmap: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply consensus voting (strict for S47, loose for S48) to submission DataFrame.

    mode: 'strict' (S47) or 'loose' (S48).
    """
    assert mode in ("strict", "loose"), f"Unknown mode: {mode}"

    # Build evidence index
    # df_public has baseline evidence, ice, gl, neural_score (base)
    # df_ours has neural_score (ours)
    base_scores: dict[tuple[str, str], float] = {}
    ours_scores: dict[tuple[str, str], float] = {}
    ice_scores: dict[tuple[str, str], float] = {}
    gl_scores: dict[tuple[str, str], float] = {}

    for r in df_public.itertuples(index=False):
        key = (str(r.molecule_id), str(r.smiles))
        base_scores[key] = float(getattr(r, "neural_score", 0.0) or 0.0)
        ice_val = getattr(r, "ice", None)
        if ice_val is not None:
            try:
                ice_scores[key] = float(ice_val)
            except (ValueError, TypeError):
                pass
        gl_val = getattr(r, "gl", None)
        if gl_val is not None:
            try:
                gl_scores[key] = float(gl_val)
            except (ValueError, TypeError):
                pass

    for r in df_ours.itertuples(index=False):
        key = (str(r.molecule_id), str(r.smiles))
        ours_scores[key] = float(getattr(r, "neural_score", 0.0) or 0.0)

    qmap = {str(mid): g for mid, g in query_df.groupby("molecule_id", sort=False)} if query_df is not None else {}
    frag_cache: dict[Any, Any] = {}

    new_rows = []
    audits = []
    swapped_mids = []
    missing_counts: dict[str, int] = {}
    spec_map_0_count = 0

    for r in sub_df.itertuples(index=False):
        mid = str(r.molecule_id)
        candidates = str(r.smiles).split(";")

        # Prepare per-molecule candidate score lookups
        mol_base = {s: base_scores.get((mid, s), 0.0) for s in candidates}
        mol_ours = {s: ours_scores.get((mid, s), 0.0) for s in candidates}
        mol_ice = {s: ice_scores.get((mid, s), float("nan")) for s in candidates}
        mol_gl = {s: gl_scores.get((mid, s), float("nan")) for s in candidates}
        mol_q = qmap.get(mid)

        eval_res = evaluate_molecule_signals(
            mid=mid,
            candidates=candidates,
            neural_base_scores=mol_base,
            neural_ours_scores=mol_ours,
            ice_scores=mol_ice,
            gl_scores=mol_gl,
            pop_map=pop_map,
            spec_map=spec_map,
            frag_module=frag_module,
            query_spectra=mol_q,
            idmap=idmap,
            frag_cache=frag_cache,
        )

        should_swap = False
        if eval_res["eligible"]:
            spec_map_0_count += 1
            sigs = eval_res["signals"]
            missing = eval_res["missing_signals"]
            for m in missing:
                missing_counts[m] = missing_counts.get(m, 0) + 1

            if mode == "strict":
                # All 6 signals must be True
                should_swap = len(missing) == 0
            elif mode == "loose":
                # Neural must be True, and at most 1 other signal missing (>= 4 of 5 true)
                other_sigs = [sigs["same_formula"], sigs["iceberg"], sigs["glacier"], sigs["frag_rescore"], sigs["popularity"]]
                should_swap = bool(sigs["neural"] and (sum(other_sigs) >= 4))

        if should_swap:
            new_cands = [candidates[1], candidates[0]] + candidates[2:]
            swapped_mids.append(mid)
            eval_res["swapped"] = True
            eval_res["leader_after"] = candidates[1]
        else:
            new_cands = candidates
            eval_res["swapped"] = False
            eval_res["leader_after"] = candidates[0] if candidates else ""

        new_rows.append({"molecule_id": mid, "smiles": ";".join(new_cands)})
        audits.append(eval_res)

    result_df = pd.DataFrame(new_rows)

    summary = {
        "mode": mode,
        "total_molecules": len(sub_df),
        "spec_map_zero_count": spec_map_0_count,
        "rank1_changed_count": len(swapped_mids),
        "swapped_molecules": swapped_mids,
        "missing_signal_counts": missing_counts,
        "details": audits,
    }

    return result_df, summary
