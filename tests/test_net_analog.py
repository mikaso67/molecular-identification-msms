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

from src import net_analog as na
from src import net_extend as ne
from tests.test_net_extend import LIST_A, LIST_B, LIST_C, PEAKS, _kernel_cell, _rows, _s81_n1c, _setup, _spectrum

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(42)


def _random_spectrum(prec, n):
    mz = np.sort(RNG.uniform(40, prec - 1, n))
    it = RNG.uniform(0.01, 1.0, n)
    return mz, it


def test_process_batch_equals_process_peaks():
    specs = [_random_spectrum(p, n) for p, n in [(300.0, 20), (500.0, 200), (250.0, 3), (400.0, 0), (180.0, 50)]]
    precs = np.array([300.0, 500.0, 250.0, 400.0, 180.0])
    offsets = np.r_[0, np.cumsum([len(m) for m, _ in specs])]
    spec, b, w = na.process_batch(np.concatenate([m for m, _ in specs]), np.concatenate([i for _, i in specs]), offsets, precs)
    for k, (mz, it) in enumerate(specs):
        ref = ne.process_peaks([mz], [it], precs[k]) if len(mz) else None
        got = spec == k
        if ref is None:
            assert not got.any()
            continue
        order = np.argsort(b[got])
        assert np.allclose(b[got][order] * na.BIN, ref[0])
        assert np.allclose(w[got][order], ref[1], atol=1e-6)


def test_bound_is_upper_bound_of_modified_cosine():
    n_cols = 400_000
    for trial in range(60):
        pq_, pt = 300.0 + RNG.uniform(0, 50), 300.0 + RNG.uniform(-80, 80)
        qm, qi = _random_spectrum(pq_, 30)
        tm, ti = _random_spectrum(pt, 30)
        if trial % 2:
            k = RNG.choice(30, 15, replace=False)
            tm[k] = qm[k] + (pt - pq_) * (trial % 4 == 1) + RNG.uniform(-0.004, 0.004, 15)
            tm.sort()
        q = ne.process_peaks([qm], [qi], pq_)
        t = ne.process_peaks([tm], [ti], pt)
        qmats = na.query_matrices({"m": {"[M+H]+": q}}, n_cols)
        _, qf, ql = qmats["[M+H]+"]
        spec, b, w = na.process_batch(tm, ti, np.array([0, len(tm)]), np.array([pt]))
        nl = np.rint((pt - b * na.BIN) / na.BIN).astype(np.int64)
        bound = (na._bin_matrix(spec, b, w, 1, n_cols) @ qf + na._bin_matrix(spec, nl, w, 1, n_cols) @ ql).toarray()[0, 0]
        s, _ = ne.modified_cosine(q, t)
        assert bound >= s - 1e-5, (trial, bound, s)


def _write_train(path, rows):
    cols = ["inchikey14", "adduct", "precursor_mz", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities"]
    pd.DataFrame(rows, columns=cols).to_parquet(path, row_group_size=3)


def test_train_analogs_rules(tmp_path):
    te = pd.DataFrame([_spectrum("m_a", 200.0)])
    spectra = ne.test_spectra(te, {"m_a": LIST_A})
    ints = [(i + 1) / len(PEAKS) for i in range(len(PEAKS))]
    swapped = ints[:-2] + [ints[-1], ints[-2]]
    shifted = [p + 14.0 for p in PEAKS[:5]] + PEAKS[5:]
    rows = [("KEYIDENT", "[M+H]+", 200.0, "CCCO", PEAKS, ints),
            ("KEYANALOG", "[M+H]+", 214.0, "c1ccc2ccccc2c1", shifted, ints),
            ("KEYCLOSE", "[M+H]+", 200.0, "CCCCl", PEAKS, swapped),
            ("KEYCLOSE", "[M+H]+", 200.0, "CCCCl", PEAKS, ints[::-1]),
            ("KEYNEG", "[M-H]-", 198.0, "CCBr", PEAKS, ints),
            ("KEYFAR", "[M+H]+", 200.0, "CCI", [55.0, 66.0, 77.0], [1.0, 1.0, 1.0])]
    path = tmp_path / "train.parquet"
    _write_train(path, rows)
    out, st = na.train_analogs(spectra, ne.raw_query_spectra(te), str(path))
    smiles = [s for s, _ in out["m_a"]]
    assert st["identical_skipped"] == 1
    assert "c1ccc2ccccc2c1" in smiles and "CCCCl" in smiles
    assert smiles.count("CCCCl") == 1
    assert "CCBr" not in smiles and "CCI" not in smiles and "CCCO" not in smiles
    out2, _ = na.train_analogs(spectra, ne.raw_query_spectra(te), str(path), exclude_keys=frozenset({"KEYANALOG"}))
    assert "c1ccc2ccccc2c1" not in [s for s, _ in out2["m_a"]]
    out3, _ = na.train_analogs(spectra, ne.raw_query_spectra(te), str(path), exclude_by_mol={"m_a": {"KEYCLOSE"}})
    assert "CCCCl" not in [s for s, _ in out3["m_a"]] and "c1ccc2ccccc2c1" in [s for s, _ in out3["m_a"]]


def test_run_analog_without_train_equals_s81(tmp_path):
    lists = dict(m_a=LIST_A, m_b=LIST_B, m_c=LIST_C, m_d=["CCO", "CCN"])
    work, inp = _setup(tmp_path, lists, _rows())
    shutil.copytree(work, tmp_path / "work81")
    _s81_n1c()(work=str(tmp_path / "work81"), inp=inp, LAM=0.35, TAU=0.6)
    info = na.run_analog(work=work, inp=inp)
    assert (tmp_path / "work81" / "submission.csv").read_bytes() == (Path(work) / "submission.csv").read_bytes()
    assert info["train_files"] == 0


SLUG = "msms-s90-net-trainlib-analog"


def test_s90_differs_from_s81_in_cell_24_only():
    d = ROOT / "kaggle/community" / SLUG
    if not d.exists():
        pytest.skip("kernel not built")
    s81 = json.loads((ROOT / "kaggle/community/msms-s81-copy-0492-lam035/msms-s81-copy-0492-lam035.ipynb").read_text(encoding="utf-8"))
    nb = json.loads((d / f"{SLUG}.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == f"mikaso67/{SLUG}" and meta["is_private"] and meta["enable_gpu"] and not meta["enable_internet"]
    for i, (a, b) in enumerate(zip(s81["cells"], nb["cells"])):
        if i != 24:
            assert a["source"] == b["source"], i
    c24 = "".join(nb["cells"][24]["source"])
    for mod in ("src/net_extend.py", "src/net_analog.py"):
        assert (ROOT / mod).read_text(encoding="utf-8").replace("from __future__ import annotations\n", "") in c24
    assert c24.count("_NE['run_analog'](") == 1
    compile(c24, SLUG, "exec")


@pytest.mark.parametrize("broken", [False, True])
def test_s90_cell_runs_and_falls_back(tmp_path, broken, capsys):
    if not (ROOT / "kaggle/community" / SLUG).exists():
        pytest.skip("kernel not built")
    lists = dict(m_a=LIST_A, m_b=LIST_B, m_c=LIST_C, m_d=["CCO", "CCN"])
    work, inp = _setup(tmp_path, lists, _rows())
    shutil.copytree(work, tmp_path / "work81")
    _s81_n1c()(work=str(tmp_path / "work81"), inp=inp, LAM=0.35, TAU=0.6)
    src = _kernel_cell(SLUG, work, inp, False)
    if broken:
        src = src.replace("_NE['run_analog'](", "_NE['run_analog_broken'](")
    exec(src, {})
    log = capsys.readouterr().out
    assert ("extension FAILED -> S81 N-1c" in log) == broken
    assert (tmp_path / "work81" / "submission.csv").read_bytes() == (Path(work) / "submission.csv").read_bytes()
