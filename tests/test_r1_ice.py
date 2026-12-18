from __future__ import annotations


import pytest as _pytest
from pathlib import Path as _Path

_S81 = _Path(__file__).resolve().parents[1] / "kaggle" / "community" / "msms-s81-copy-0492-lam035" / "msms-s81-copy-0492-lam035.ipynb"
if not _S81.is_file():
    _pytest.skip("needs the private competition kernel, not published", allow_module_level=True)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import r1_ice

ROOT = Path(__file__).resolve().parents[1]
S81 = ROOT / "kaggle/community/msms-s81-copy-0492-lam035/msms-s81-copy-0492-lam035.ipynb"
SLUGS = {"msms-s91-r1-ice-t020": 0.20, "msms-s92-r1-ice-t030": 0.30}
PEAKS = [60.0, 85.0, 110.0, 135.0, 160.0]

LISTS = {
    "m1": ["A", "B", "C"],   # delta 0.25: swap at 0.20, not at 0.30
    "m2": ["D", "E"],        # delta 0.50 but library_max 0.95
    "m3": ["F", "G"],        # delta 0.50 but apex hit
    "m4": ["H", "I"],        # rank 2 without ICE
    "m5": ["J", "K"],        # delta exactly 0.20: no swap at 0.20
}
ICE = {"m1": {"A": 0.10, "B": 0.35, "C": 0.9}, "m2": {"D": 0.1, "E": 0.6}, "m3": {"F": 0.1, "G": 0.6},
       "m4": {"H": 0.1}, "m5": {"J": 0.25, "K": 0.45}}
LIB = {"m1": 0.5, "m2": 0.95, "m3": 0.2, "m4": 0.3, "m5": 0.1}


def _write_sub(path, lists):
    pd.DataFrame(dict(molecule_id=list(lists), smiles=[";".join(v) for v in lists.values()])).to_csv(path, index=False)


def _setup(work, with_evidence=True):
    work.mkdir(parents=True, exist_ok=True)
    _write_sub(work / "submission.csv", LISTS)
    pre = dict(LISTS, m3=["G", "F"])
    _write_sub(work / "submission_pre_apex_extlib.csv", pre)
    if with_evidence:
        rows = [dict(molecule_id=m, smiles=s, library_max=LIB[m], ice=ICE[m].get(s)) for m, lst in LISTS.items() for s in lst]
        pd.DataFrame(rows).to_parquet(work / "frozen_candidate_evidence.parquet", index=False)


def _lists(path):
    return r1_ice.read_lists(path)


def test_swap_rules():
    ice = {(m, s): v for m, d in ICE.items() for s, v in d.items()}
    out, st = r1_ice.swap_lists(LISTS, LIB, ice, {"m3"}, 0.20)
    assert out["m1"] == ["B", "A", "C"]
    assert out["m2"] == LISTS["m2"] and out["m3"] == LISTS["m3"] and out["m4"] == LISTS["m4"] and out["m5"] == LISTS["m5"]
    assert st == dict(gated=3, with_ice=2, swaps=1)
    out, st = r1_ice.swap_lists(LISTS, LIB, ice, {"m3"}, 0.30)
    assert out == LISTS and st["swaps"] == 0


def test_apex_hits_from_record_and_promotion(tmp_path):
    _setup(tmp_path)
    assert r1_ice.apex_hits(str(tmp_path), LISTS) == {"m3"}
    (tmp_path / "apex_extlib_hits.json").write_text(json.dumps(["m5"]))
    assert r1_ice.apex_hits(str(tmp_path), LISTS) == {"m3", "m5"}


def test_run_writes_swaps(tmp_path, capsys):
    _setup(tmp_path)
    r1_ice.run(0.20, work=str(tmp_path))
    got = _lists(tmp_path / "submission.csv")
    assert got == dict(LISTS, m1=["B", "A", "C"])
    assert _lists(tmp_path / "submission_pre_r1.csv") == LISTS
    assert "swaps 1" in capsys.readouterr().out


def test_run_without_evidence_is_noop(tmp_path, capsys):
    _setup(tmp_path, with_evidence=False)
    before = (tmp_path / "submission.csv").read_bytes()
    r1_ice.run(0.20, work=str(tmp_path))
    assert (tmp_path / "submission.csv").read_bytes() == before
    assert "unchanged swaps 0" in capsys.readouterr().out


def _nb(path):
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def _built(slug):
    path = ROOT / "kaggle/community" / slug / f"{slug}.ipynb"
    if not path.exists():
        pytest.skip("kernel not built")
    return _nb(path)


@pytest.mark.parametrize("slug", SLUGS)
def test_only_apex_and_r1_cells_differ(slug):
    base, new = _nb(S81), _built(slug)
    assert len(new) == len(base) + 1
    src = lambda c: "".join(c["source"])
    for i, c in enumerate(base):
        j = i if i <= 25 else i + 1
        if i != 25:
            assert src(new[j]) == src(c), i
    added = [line for line in src(new[25]).splitlines() if line not in src(base[25]).splitlines()]
    assert len(added) == 4 and all("hit_mids" in line or "apex_extlib_hits" in line for line in added)
    assert src(new[26]).startswith(f"# ===== R1 ({slug})")
    assert f"_R1['run']({SLUGS[slug]:.2f})" in src(new[26])


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("broken", [False, True])
def test_kernel_cell_runs_and_falls_back(tmp_path, slug, broken, capsys):
    cell = "".join(_built(slug)[26]["source"]).replace("/kaggle/working", tmp_path.as_posix())
    cell = cell.replace(f"_R1['run']({SLUGS[slug]:.2f})", f"_R1['run']({SLUGS[slug]:.2f}, work={tmp_path.as_posix()!r})")
    if broken:
        cell = cell.replace("    sub[\"smiles\"] =", "    raise RuntimeError('boom')\n    sub[\"smiles\"] =")
    _setup(tmp_path)
    exec(cell, {})
    got = _lists(tmp_path / "submission.csv")
    out = capsys.readouterr().out
    if broken:
        assert got == LISTS and "FAILED -> S81 submission unchanged" in out
    else:
        want = dict(LISTS, m1=["B", "A", "C"]) if SLUGS[slug] < 0.25 else LISTS
        assert got == want and "[r1-ice]" in out


def _apex_fn(cell_src):
    scope = {}
    exec(cell_src.split("try:\n    _apex_extlib_overlay()")[0], scope)
    return scope["_apex_extlib_overlay"]


def _apex_inputs(root):
    work, inp = root / "work", root / "inp" / "data"
    work.mkdir(parents=True)
    inp.mkdir(parents=True)
    ints = [0.2, 0.4, 0.6, 0.8, 1.0]
    te = pd.DataFrame([dict(molecule_id=m, ms2_mzs=PEAKS, ms2_normalized_intensities=ints, precursor_mz=p,
                            ionization_mode="positive", adduct="[M+H]+") for m, p in [("q1", 200.0), ("q2", 300.0), ("q3", 400.0)]])
    te.to_parquet(inp / "test.parquet")
    meta = pd.DataFrame(dict(ionization_mode=["positive", "positive"], precursor_mz=[200.0, 300.0],
                             normalized_smiles=["CCO", "CCN"], inchikey14=["", ""]))
    meta.to_parquet(inp / "ext_meta.parquet")
    np.save(inp / "ext_mz.npy", np.array([PEAKS, PEAKS]))
    np.save(inp / "ext_in.npy", np.array([ints, ints]))
    _write_sub(work / "submission.csv", {"q1": ["CC", "CCO"], "q2": ["CCN", "CC"], "q3": ["CCC", "CC"]})
    return work, root / "inp"


def test_patched_apex_matches_s81_and_records_hits(tmp_path):
    base = "".join(_nb(S81)[25]["source"])
    new = "".join(_built("msms-s91-r1-ice-t020")[25]["source"])
    outs = []
    for name, src in (("base", base), ("new", new)):
        work, inp = _apex_inputs(tmp_path / name)
        _apex_fn(src)(work=str(work), inp=str(inp))
        outs.append((work / "submission.csv").read_bytes())
    assert outs[0] == outs[1]
    got = r1_ice.read_lists(tmp_path / "new/work/submission.csv")
    assert got["q1"][0] == "CCO" and got["q2"][0] == "CCN"
    hits = json.loads((tmp_path / "new/work/apex_extlib_hits.json").read_text())
    assert sorted(hits) == ["q1", "q2"]
