import numpy as np
import pandas as pd
import pytest

from src.consensus_vote import apply_consensus, compute_z_scores, evaluate_molecule_signals, get_formula


def test_get_formula():
    assert get_formula("CCO") == "C2H6O"
    assert get_formula("CCOCC") == "C4H10O"
    assert get_formula("invalid_smiles") is None


def test_compute_z_scores():
    scores = [1.0, 2.0, 3.0, 4.0, 5.0]
    z = compute_z_scores(scores)
    assert len(z) == 5
    assert np.isclose(np.mean(z), 0.0, atol=1e-5)
    assert np.isclose(np.std(z), 1.0, atol=1e-5)

    # Identical values floor at 1e-6 without division by zero
    zeros = [1.0] * 25
    z_zeros = compute_z_scores(zeros)
    assert len(z_zeros) == 25
    assert np.all(np.isfinite(z_zeros))


def test_evaluate_molecule_signals_spec_map_nonzero():
    # If leader has spec_map > 0, eligible is False
    cands = ["CCO", "CCOCC"]
    pop_map = {}
    spec_map = {"dummy_lead": 1.0}
    res = evaluate_molecule_signals(
        mid="m1",
        candidates=cands,
        neural_base_scores={"CCO": 1.0, "CCOCC": 2.0},
        neural_ours_scores={"CCO": 1.0, "CCOCC": 2.0},
        ice_scores={},
        gl_scores={},
        pop_map=pop_map,
        spec_map=spec_map,
        frag_module=None,
        query_spectra=None,
        idmap={"CCO": "dummy_lead"},
    )
    assert not res["eligible"]
    assert res["reason"] == "leader_in_spectral_library"


def test_evaluate_molecule_signals_all_true():
    # Two isomers: ethanol and dimethyl ether (C2H6O)
    l = "CCO"
    c2 = "COC"
    cands = [l, c2] + [f"C{'C'*i}O" for i in range(23)]

    # Make C2 have higher neural score, higher ICE, higher GL, higher pop
    base_scores = {l: 0.1, c2: 0.9}
    ours_scores = {l: 0.2, c2: 0.8}
    ice_scores = {l: 0.3, c2: 0.7}
    gl_scores = {l: 0.4, c2: 0.6}
    pop_map = {"k_lead": 5.0, "k_c2": 10.0}
    spec_map = {"k_lead": 0.0, "k_c2": 0.0}

    class MockFrag:
        @staticmethod
        def score_molecule(specs, smis, cache=None):
            return [0.2, 0.8]  # c2 > l

    q_df = pd.DataFrame([{"ms2_mzs": [10.0, 20.0, 30.0, 40.0, 50.0], "ms2_normalized_intensities": [1.0, 0.8, 0.5, 0.3, 0.1]}])

    res = evaluate_molecule_signals(
        mid="m1",
        candidates=cands,
        neural_base_scores=base_scores,
        neural_ours_scores=ours_scores,
        ice_scores=ice_scores,
        gl_scores=gl_scores,
        pop_map=pop_map,
        spec_map=spec_map,
        frag_module=MockFrag,
        query_spectra=q_df,
        idmap={l: "k_lead", c2: "k_c2"},
    )

    assert res["eligible"]
    sigs = res["signals"]
    assert sigs["same_formula"] is True
    assert sigs["neural"] is True
    assert sigs["iceberg"] is True
    assert sigs["glacier"] is True
    assert sigs["frag_rescore"] is True
    assert sigs["popularity"] is True
    assert res["missing_signals"] == []


def test_apply_consensus_strict_vs_loose():
    # Setup test with 2 molecules:
    # m1: all 6 signals True -> swaps in both strict and loose
    # m2: neural True, same formula True, ice True, gl True, frag True, BUT pop is lower (5 vs 10)
    # -> fails strict, passes loose!
    # m3: neural False -> fails both strict and loose

    # Use distinct SMILES for each molecule so SMILES-based idmap doesn't collide
    l1, c1_2 = "CCO", "COC"                  # C2H6O
    l2, c2_2 = "CCCO", "CC(C)O"              # C3H8O
    l3, c3_2 = "CCCCO", "CCC(C)O"            # C4H10O

    cands1 = [l1, c1_2] + [f"C{'C'*i}O" for i in range(23)]
    cands2 = [l2, c2_2] + [f"CC{'C'*i}O" for i in range(23)]
    cands3 = [l3, c3_2] + [f"CCC{'C'*i}O" for i in range(23)]

    sub_df = pd.DataFrame([
        {"molecule_id": "m1", "smiles": ";".join(cands1)},
        {"molecule_id": "m2", "smiles": ";".join(cands2)},
        {"molecule_id": "m3", "smiles": ";".join(cands3)},
    ])

    df_public = pd.DataFrame([
        # m1
        {"molecule_id": "m1", "smiles": l1, "neural_score": 0.1, "ice": 0.2, "gl": 0.2},
        {"molecule_id": "m1", "smiles": c1_2, "neural_score": 0.9, "ice": 0.8, "gl": 0.8},
        # m2
        {"molecule_id": "m2", "smiles": l2, "neural_score": 0.1, "ice": 0.2, "gl": 0.2},
        {"molecule_id": "m2", "smiles": c2_2, "neural_score": 0.9, "ice": 0.8, "gl": 0.8},
        # m3
        {"molecule_id": "m3", "smiles": l3, "neural_score": 0.9, "ice": 0.2, "gl": 0.2},
        {"molecule_id": "m3", "smiles": c3_2, "neural_score": 0.1, "ice": 0.8, "gl": 0.8},
    ])

    df_ours = pd.DataFrame([
        # m1
        {"molecule_id": "m1", "smiles": l1, "neural_score": 0.1},
        {"molecule_id": "m1", "smiles": c1_2, "neural_score": 0.9},
        # m2
        {"molecule_id": "m2", "smiles": l2, "neural_score": 0.1},
        {"molecule_id": "m2", "smiles": c2_2, "neural_score": 0.9},
        # m3
        {"molecule_id": "m3", "smiles": l3, "neural_score": 0.9},
        {"molecule_id": "m3", "smiles": c3_2, "neural_score": 0.1},
    ])

    pop_map = {
        "k_l1": 5.0, "k_c1_2": 10.0,  # pop higher for c1_2
        "k_l2": 10.0, "k_c2_2": 5.0,  # pop LOWER for c2_2 (missing signal!)
        "k_l3": 5.0, "k_c3_2": 10.0,
    }
    spec_map = {"k_l1": 0.0, "k_l2": 0.0, "k_l3": 0.0}
    idmap = {
        l1: "k_l1", c1_2: "k_c1_2",
        l2: "k_l2", c2_2: "k_c2_2",
        l3: "k_l3", c3_2: "k_c3_2",
    }

    class MockFrag:
        @staticmethod
        def score_molecule(specs, smis, cache=None):
            return [0.2, 0.8]

    q_df = pd.DataFrame([
        {"molecule_id": "m1", "ms2_mzs": [10.0, 20.0, 30.0, 40.0, 50.0], "ms2_normalized_intensities": [1.0, 0.8, 0.5, 0.3, 0.1]},
        {"molecule_id": "m2", "ms2_mzs": [10.0, 20.0, 30.0, 40.0, 50.0], "ms2_normalized_intensities": [1.0, 0.8, 0.5, 0.3, 0.1]},
        {"molecule_id": "m3", "ms2_mzs": [10.0, 20.0, 30.0, 40.0, 50.0], "ms2_normalized_intensities": [1.0, 0.8, 0.5, 0.3, 0.1]},
    ])

    # Test Strict (S47)
    res_strict, rep_strict = apply_consensus(
        sub_df=sub_df,
        df_public=df_public,
        df_ours=df_ours,
        pop_map=pop_map,
        spec_map=spec_map,
        query_df=q_df,
        frag_module=MockFrag,
        mode="strict",
        idmap=idmap,
    )
    assert rep_strict["rank1_changed_count"] == 1
    assert rep_strict["swapped_molecules"] == ["m1"]
    assert res_strict.loc[0, "smiles"].split(";")[0] == c1_2
    assert res_strict.loc[1, "smiles"].split(";")[0] == l2

    # Test Loose (S48)
    res_loose, rep_loose = apply_consensus(
        sub_df=sub_df,
        df_public=df_public,
        df_ours=df_ours,
        pop_map=pop_map,
        spec_map=spec_map,
        query_df=q_df,
        frag_module=MockFrag,
        mode="loose",
        idmap=idmap,
    )
    assert rep_loose["rank1_changed_count"] == 2
    assert rep_loose["swapped_molecules"] == ["m1", "m2"]
    assert res_loose.loc[0, "smiles"].split(";")[0] == c1_2
    assert res_loose.loc[1, "smiles"].split(";")[0] == c2_2
    assert res_loose.loc[2, "smiles"].split(";")[0] == l3

    # Check missing signals log
    # m1: no missing signals
    assert rep_loose["details"][0]["missing_signals"] == []
    # m2: popularity was missing
    assert rep_loose["details"][1]["missing_signals"] == ["popularity"]
    # m3: neural was missing (plus ice, gl since ice_scores not provided for m3)
    assert "neural" in rep_loose["details"][2]["missing_signals"]

