from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src import r1_ice, r1x

ROOT = Path(__file__).resolve().parents[1]
S92 = ROOT / "kaggle/community/msms-s92-r1-ice-t030/msms-s92-r1-ice-t030.ipynb"
S93 = ROOT / "kaggle/community/msms-s93-r1x/msms-s93-r1x.ipynb"

LISTS = {
    "m1": ["A", "B", "C", "D"],  # C best at k>=3 (gain 0.40), B gain 0.20
    "m2": ["E", "F", "G"],       # G gain 0.5 but no GL
    "m3": ["H", "I", "J"],       # rank 1 without ICE
    "m4": ["K", "L", "M"],       # library_max 0.95
    "m5": ["N", "O", "P"],       # rank 2 gain 0.40: R1 swap
}
ICE = {"m1": dict(A=0.1, B=0.3, C=0.5, D=0.9), "m2": dict(E=0.1, F=0.15, G=0.6), "m3": dict(I=0.9, J=0.9),
       "m4": dict(K=0.1, L=0.9), "m5": dict(N=0.1, O=0.5, P=0.2)}
GL = {"m1": dict(A=0.1, B=0.5, C=0.15, D=0.9), "m2": dict(E=0.1, F=0.5), "m3": {}, "m4": {},
      "m5": dict(N=0.1, O=0.5, P=0.1)}
LIB = {"m1": 0.5, "m2": 0.5, "m3": 0.5, "m4": 0.95, "m5": 0.2}


def _maps():
    ice = {(m, s): v for m, d in ICE.items() for s, v in d.items()}
    gl = {(m, s): v for m, d in GL.items() for s, v in d.items()}
    return ice, gl


def test_k_promotes_best_ice_and_shifts():
    ice, _ = _maps()
    out, st = r1x.promote_lists(LISTS, LIB, ice, set(), 3, 0.15)
    assert out["m1"] == ["C", "A", "B", "D"]
    assert out["m2"] == ["G", "E", "F"]
    assert out["m3"] == LISTS["m3"] and out["m4"] == LISTS["m4"]
    assert out["m5"] == ["O", "N", "P"]
    assert st == dict(gated=4, swaps=3)


def test_k2_matches_r1():
    ice, _ = _maps()
    for t in (0.15, 0.25, 0.35):
        a, _ = r1x.promote_lists(LISTS, LIB, ice, {"m5"}, 2, t)
        b, _ = r1_ice.swap_lists(LISTS, LIB, ice, {"m5"}, t)
        assert a == b


def test_consensus_needs_gl_on_both():
    ice, gl = _maps()
    out, _ = r1x.promote_lists(LISTS, LIB, ice, set(), 3, 0.15, gl, 0.15)
    assert out["m1"] == ["B", "A", "C", "D"]   # C fails GL, B passes both
    assert out["m2"] == LISTS["m2"]            # G has no GL
    assert out["m5"] == ["O", "N", "P"]


def _write(path, lists):
    pd.DataFrame(dict(molecule_id=list(lists), smiles=[";".join(v) for v in lists.values()])).to_csv(path, index=False)


def _setup(work):
    work.mkdir(parents=True, exist_ok=True)
    rows = [dict(molecule_id=m, smiles=s, library_max=LIB[m], ice=ICE[m].get(s), gl=GL[m].get(s))
            for m, lst in LISTS.items() for s in lst]
    pd.DataFrame(rows).to_parquet(work / "frozen_candidate_evidence.parquet", index=False)
    _write(work / "submission_pre_r1.csv", LISTS)
    _write(work / "submission.csv", dict(LISTS, m5=["O", "N", "P"]))  # S92 output


def _cells(path):
    if not path.exists():
        pytest.skip("kernel not built")
    return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]]


def test_s93_is_s92_plus_one_cell():
    base, new = _cells(S92), _cells(S93)
    i = next(j for j, s in enumerate(new) if s.startswith("# ===== R1x"))
    assert new[:i] + new[i + 1:] == base
    assert base[i - 1].startswith("# ===== R1 (") and "_R1X['run'](3, 0.25)" in new[i]


@pytest.mark.parametrize("broken", [False, True])
def test_s93_cell_runs_and_falls_back(tmp_path, broken, capsys):
    cell = next(s for s in _cells(S93) if s.startswith("# ===== R1x"))
    cell = cell.replace("/kaggle/working", tmp_path.as_posix())
    cell = cell.replace("_R1X['run'](3, 0.25)", f"_R1X['run'](3, 0.25, work={tmp_path.as_posix()!r})")
    if broken:
        cell = cell.replace("    sub[\"smiles\"] =", "    raise RuntimeError('boom')\n    sub[\"smiles\"] =")
    _setup(tmp_path)
    exec(cell, {})
    got = r1_ice.read_lists(tmp_path / "submission.csv")
    out = capsys.readouterr().out
    if broken:
        assert got == dict(LISTS, m5=["O", "N", "P"]) and "FAILED -> S92" in out
    else:
        assert got == dict(LISTS, m1=["C", "A", "B", "D"], m2=["G", "E", "F"], m5=["O", "N", "P"])
        assert "[r1x] k=3 t=0.25" in out and "swaps 3" in out
