import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

# We test the standalone logic that will be embedded into the notebook cell
from src.consensus_vote import apply_consensus, compute_z_scores, get_formula, to_k14, select_spectra


def test_standalone_flow(tmp_path):
    root = tmp_path / "working"
    root.mkdir()
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    # Create dummy pool_popularity.csv
    pop_csv = input_dir / "pool_popularity.csv"
    pop_df = pd.DataFrame([
        {"inchikey14": "K1", "pop": 5.0, "src_spectral_library": 0},
        {"inchikey14": "K2", "pop": 10.0, "src_spectral_library": 0},
        {"inchikey14": "K3", "pop": 20.0, "src_spectral_library": 1},
    ])
    pop_df.to_csv(pop_csv, index=False)

    # Candidates:
    # m1: K1 (lead, spec_map=0) and K2 (c2, spec_map=0)
    # both C2H6O
    l = "CCO"
    c2 = "COC"
    cands = [l, c2] + [f"C{'C'*i}O" for i in range(23)]

    sub_file = root / "submission.csv"
    pd.DataFrame([{"molecule_id": "m1", "smiles": ";".join(cands)}]).to_csv(sub_file, index=False)

    # Parquets
    pub_rows = [{"molecule_id": "m1", "smiles": s, "neural_score": 0.1 if s == l else 0.9, "ice": 0.1 if s == l else 0.8, "gl": 0.1 if s == l else 0.8} for s in cands]
    ours_rows = [{"molecule_id": "m1", "smiles": s, "neural_score": 0.2 if s == l else 0.8} for s in cands]

    pd.DataFrame(pub_rows).to_parquet(root / "neural_public.parquet", index=False)
    pd.DataFrame(ours_rows).to_parquet(root / "neural_ours.parquet", index=False)

    # Effective query spectra (>= 5 peaks required by select_spectra filter)
    q_df = pd.DataFrame([{"molecule_id": "m1", "ms2_mzs": [10.0, 20.0, 30.0, 40.0, 50.0], "ms2_normalized_intensities": [1.0, 0.8, 0.5, 0.3, 0.1]}])
    q_df.to_parquet(root / "effective_query_spectra.parquet", index=False)

    # Create dummy frag_rescore.py in root
    frag_code = """
def score_molecule(spectra, smis, cache=None):
    return [0.1, 0.9]
"""
    (root / "frag_rescore.py").write_text(frag_code)

    # Load pop_map and spec_map
    p_df = pd.read_csv(pop_csv)
    pop_map = dict(zip(p_df["inchikey14"], p_df["pop"]))
    spec_map = dict(zip(p_df["inchikey14"], p_df["src_spectral_library"]))

    idmap = {l: "K1", c2: "K2"}

    # Mock import frag_rescore
    import importlib.util
    spec = importlib.util.spec_from_file_location("frag_rescore", root / "frag_rescore.py")
    frag = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frag)

    sub_df = pd.read_csv(sub_file, dtype=str)
    res_df, rep = apply_consensus(
        sub_df=sub_df,
        df_public=pd.read_parquet(root / "neural_public.parquet"),
        df_ours=pd.read_parquet(root / "neural_ours.parquet"),
        pop_map=pop_map,
        spec_map=spec_map,
        query_df=q_df,
        frag_module=frag,
        mode="strict",
        idmap=idmap,
    )

    assert rep["rank1_changed_count"] == 1
    assert res_df.loc[0, "smiles"].split(";")[0] == c2
    assert res_df.loc[0, "smiles"].split(";")[1] == l
