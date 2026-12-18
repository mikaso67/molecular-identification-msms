from __future__ import annotations


import pytest as _pytest
from pathlib import Path as _Path

_S81 = _Path(__file__).resolve().parents[1] / "kaggle" / "community" / "msms-s81-copy-0492-lam035" / "msms-s81-copy-0492-lam035.ipynb"
if not _S81.is_file():
    _pytest.skip("needs the private competition kernel, not published", allow_module_level=True)

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import net_extend as ne

ROOT = Path(__file__).resolve().parents[1]
S81_NB = ROOT / "kaggle/community/msms-s81-copy-0492-lam035/msms-s81-copy-0492-lam035.ipynb"

PEAKS = [60.05, 75.02, 91.05, 105.07, 119.05, 133.06, 147.04, 161.06, 175.08, 189.09]
LIST_A = ["CCO", "CCCO", "CCCCO", "c1ccccc1O", "CC(=O)O"]
LIST_B = ["c1ccccc1O", "CCO", "CCN", "CCCC", "CC(C)O"]
LIST_C = ["CCCCO", "CCN", "c1ccccc1", "CCO", "OCCO"]


def _cell(i):
    nb = json.loads(S81_NB.read_text(encoding="utf-8"))
    return "".join(nb["cells"][i]["source"])


def _s81_n1c():
    src = _cell(24).split("try:\n    _n1c(")[0]
    scope = {}
    exec(src, scope)
    return scope["_n1c"]


def _spectrum(mid, prec, adduct="[M+H]+", peaks=PEAKS, scale=1.0):
    ints = [scale * (i + 1) / len(peaks) for i in range(len(peaks))]
    return dict(molecule_id=mid, spectrum_id=f"{mid}_{prec}", ms2_mzs=list(peaks), ms2_normalized_intensities=ints,
                base_peak_intensity=1.0, adduct=adduct, ionization_mode="positive", instrument_type="qtof",
                precursor_mz=prec, collision_energy_orig="20", collision_energy_ev=20.0, collision_energy_orig_units="eV")


def _setup(tmp_path, lists, rows, lib_max=None):
    work, inp = tmp_path / "work", tmp_path / "inp" / "mass-spectra"
    work.mkdir(parents=True)
    inp.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(inp / "test.parquet")
    pd.DataFrame(dict(molecule_id=list(lists), smiles=[";".join(v) for v in lists.values()])).to_csv(work / "submission.csv", index=False)
    if lib_max:
        ev = pd.DataFrame([dict(molecule_id=m, library_max=v) for m, v in lib_max.items()])
        ev.to_parquet(work / "frozen_candidate_evidence.parquet")
    return str(work), str(tmp_path / "inp")


def _rows():
    return [_spectrum("m_a", 200.0), _spectrum("m_b", 214.0), _spectrum("m_c", 230.0), _spectrum("m_d", 300.0, peaks=[50.0, 51.0])]


def test_anchor_mode_without_anchors_equals_s81(tmp_path):
    lists = dict(m_a=LIST_A, m_b=LIST_B, m_c=LIST_C, m_d=["CCO", "CCN"])
    work, inp = _setup(tmp_path, lists, _rows())
    shutil.copytree(work, tmp_path / "work81")
    _s81_n1c()(work=str(tmp_path / "work81"), inp=inp, LAM=0.35, TAU=0.6)
    info = ne.run("anchor", work=work, inp=inp, LAM=0.35, TAU=0.6)
    a = (tmp_path / "work81" / "submission.csv").read_bytes()
    b = (Path(work) / "submission.csv").read_bytes()
    assert a == b
    assert info["anchors"] == 0 and info["top1_changed_vs_s81_n1c"] == 0


def test_anchor_uses_rank1_only_with_weight():
    fp = ne.Fingerprints()
    lists = dict(m_a=LIST_A, m_b=LIST_B)
    plain = ne.network_score(LIST_A, [("m_b", 0.8)], lists, fp)
    anch = ne.network_score(LIST_A, [("m_b", 0.8)], lists, fp, anchors={"m_b": LIST_B[0]}, anchor_w=3.0)
    expected = [3.0 * 0.8 ** 4 * fp.tanimoto(fp(c), fp(LIST_B[0])) for c in LIST_A]
    assert np.allclose(anch, expected)
    assert not np.allclose(plain, anch)


def test_anchor_map_lib_and_ext_hits():
    lists = dict(m_a=LIST_A, m_b=LIST_B, m_c=LIST_C)
    anchors = ne.anchor_map(lists, {"m_a": 0.95, "m_b": 0.5}, {"m_b": "CCCl", "m_a": "CBr"})
    assert anchors == {"m_a": LIST_A[0], "m_b": "CCCl"}


def _write_ext(inp, refs):
    d = Path(inp) / "extlib"
    d.mkdir(parents=True)
    width = max(len(r[2]) for r in refs)
    mz = np.zeros((len(refs), width))
    it = np.zeros((len(refs), width))
    for k, r in enumerate(refs):
        mz[k, : len(r[2])] = r[2]
        it[k, : len(r[3])] = r[3]
    np.save(d / "ext_mz.npy", mz)
    np.save(d / "ext_in.npy", it)
    meta = pd.DataFrame([dict(precursor_mz=r[0], normalized_smiles=r[1], inchikey14="", ionization_mode="positive") for r in refs])
    meta.to_parquet(d / "ext_meta.parquet")
    pd.DataFrame(dict(exact_mass=[r[0] - 1.007276 for r in refs])).to_parquet(d / "ext_mass.parquet")


def test_ext_hits_match_apex_overlay(tmp_path):
    lists = dict(m_a=LIST_A, m_b=LIST_B, m_c=LIST_C, m_d=["CCO", "CCN"])
    work, inp = _setup(tmp_path, lists, _rows(), lib_max={"m_a": 0.2, "m_b": 0.95, "m_c": 0.1, "m_d": 0.0})
    ints = [(i + 1) / len(PEAKS) for i in range(len(PEAKS))]
    _write_ext(inp, [(200.0, "CCCCCl", PEAKS, ints), (214.0, "CCBr", PEAKS, ints), (230.0, "CCCO", PEAKS[:3], ints[:3])])
    queries = ne.ext_queries(pd.read_parquet(Path(inp) / "mass-spectra" / "test.parquet"))
    hits = ne.ext_hits(queries, ne.load_ext_refs(inp), ne.read_lib_max(work))
    scope = {}
    exec(_cell(25).split("try:\n    _apex_extlib_overlay()")[0], scope)
    scope["_apex_extlib_overlay"](work=work, inp=inp)
    out = pd.read_csv(Path(work) / "submission.csv", dtype=str, keep_default_na=False)
    promoted = {m: s.split(";")[0] for m, s in zip(out.molecule_id, out.smiles) if s.split(";")[0] != lists[m][0]}
    assert hits == {"m_a": "CCCCCl"}
    assert promoted == hits


def _train(rows):
    return pd.DataFrame(rows, columns=["inchikey14", "adduct", "precursor_mz", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"])


def test_train_neighbors_filters():
    te = pd.DataFrame([_spectrum("m_a", 200.0)])
    lists = dict(m_a=LIST_A)
    spectra = ne.test_spectra(te, lists)
    ints = [(i + 1) / len(PEAKS) for i in range(len(PEAKS))]
    shifted = [p + 0.5 for p in PEAKS]
    ck = {"m_a": {"KEYPROPANOL", "KEYPHENOL"}}
    train = _train([
        ("KEYPROPANOL", "[M+H]+", 200.0, "CCCO", PEAKS, ints),
        ("KEYPHENOL", "[M+H]+", 180.0, "c1ccccc1O", PEAKS, [x * 0.9 for x in ints][::-1]),
        ("KEYOTHER", "[M+H]+", 200.0, "CCCl", PEAKS, ints),
        ("KEYPHENOL", "[M-H]-", 198.0, "c1ccccc1O", PEAKS, ints),
        ("KEYPROPANOL", "[M+H]+", 201.0, "CCCO", shifted, ints),
        ("KEYPROPANOL", "[M+H]+", 200.0, "CCCO", PEAKS, ints[:-2] + [ints[-1], ints[-2]]),
    ])
    out, st = ne.train_neighbors(spectra, ne.raw_query_spectra(te), ck, train)
    assert st["identical_skipped"] == 1
    smiles = [s for s, _ in out.get("m_a", [])]
    assert "CCCl" not in smiles
    assert smiles.count("CCCO") == 1
    assert all(c >= 0.70 for _, c in out.get("m_a", []))


def test_trainlib_score_weight_one():
    fp = ne.Fingerprints()
    n = ne.network_score(LIST_A, [], {}, fp, train=[("CCCO", 0.9)])
    expected = [0.9 ** 4 * fp.tanimoto(fp(c), fp("CCCO")) for c in LIST_A]
    assert np.allclose(n, expected)


def test_rerank_all_reorders_molecule_with_train_neighbors_only():
    fp = ne.Fingerprints()
    lists = dict(m_a=["CCO", "c1ccc2ccccc2c1"] + ["C" * k + "N" for k in range(2, 25)])
    out = ne.rerank_all(lists, {}, fp, 0.35, train={"m_a": [("c1ccc2ccccc2c1", 1.0)]})
    assert out["m_a"][0] == "c1ccc2ccccc2c1"
    assert sorted(out["m_a"]) == sorted(lists["m_a"])
    assert ne.rerank_all(lists, {}, fp, 0.35)["m_a"] is lists["m_a"]


@pytest.mark.parametrize("slug", ["msms-s88-net-anchor", "msms-s89-net-trainlib"])
def test_kernel_differs_from_s81_in_cell_24_only(slug):
    d = ROOT / "kaggle/community" / slug
    if not d.exists():
        pytest.skip("kernel not built")
    nb81 = json.loads(S81_NB.read_text(encoding="utf-8"))
    nb = json.loads((d / f"{slug}.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == f"mikaso67/{slug}" and meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    assert len(nb["cells"]) == len(nb81["cells"])
    for i, (a, b) in enumerate(zip(nb81["cells"], nb["cells"])):
        if i != 24:
            assert a["source"] == b["source"], i
    c24 = "".join(nb["cells"][24]["source"])
    s81_def = _cell(24).split("try:\n    _n1c(")[0]
    assert c24.startswith(s81_def.rstrip("\n"))
    module = (ROOT / "src/net_extend.py").read_text(encoding="utf-8").replace("from __future__ import annotations\n", "")
    assert module in c24
    assert "_n1c(LAM=0.35, TAU=0.6)" in c24
    mode = "anchor" if "anchor" in slug else "trainlib"
    assert c24.count("_NE['run'](") == 1 and f"_NE['run']('{mode}', LAM=0.35, TAU=0.6" in c24
    compile(c24, slug, "exec")


def _kernel_cell(slug, work, inp, break_mode=False):
    nb = json.loads((ROOT / "kaggle/community" / slug / f"{slug}.ipynb").read_text(encoding="utf-8"))
    work, inp = work.replace("\\", "/"), inp.replace("\\", "/")
    src ="".join(nb["cells"][24]["source"]).replace("/kaggle/working", work)
    src = src.replace("budget_s=780.0)\nexcept", f"budget_s=780.0, work={work!r}, inp={inp!r})\nexcept")
    src = src.replace("_n1c(LAM=0.35, TAU=0.6)\n    except", f"_n1c(work={work!r}, inp={inp!r}, LAM=0.35, TAU=0.6)\n    except")
    if break_mode:
        src = src.replace("_NE['run']('", "_NE['run']('broken_")
    return src


@pytest.mark.parametrize("slug", ["msms-s88-net-anchor", "msms-s89-net-trainlib"])
@pytest.mark.parametrize("broken", [False, True])
def test_kernel_cell_runs_and_falls_back(tmp_path, slug, broken, capsys):
    if not (ROOT / "kaggle/community" / slug).exists():
        pytest.skip("kernel not built")
    lists = dict(m_a=LIST_A, m_b=LIST_B, m_c=LIST_C, m_d=["CCO", "CCN"])
    work, inp = _setup(tmp_path, lists, _rows())
    shutil.copytree(work, tmp_path / "work81")
    _s81_n1c()(work=str(tmp_path / "work81"), inp=inp, LAM=0.35, TAU=0.6)
    exec(_kernel_cell(slug, work, inp, broken), {})
    log = capsys.readouterr().out
    assert ("extension FAILED -> S81 N-1c" in log) == broken
    assert (tmp_path / "work81" / "submission.csv").read_bytes() == (Path(work) / "submission.csv").read_bytes()
