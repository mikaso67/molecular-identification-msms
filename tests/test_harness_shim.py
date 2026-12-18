import json
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import harness_shim as shim

SHIM_SOURCE = Path(shim.__file__)


@pytest.fixture(autouse=True)
def clean_state():
    saved = {k: (set(v) if isinstance(v, set) else v) for k, v in shim.STATE.items()}
    yield
    shim.STATE.clear()
    shim.STATE.update(saved)


def write_run_dir(tmp_path: Path, config: dict, modules: dict | None = None) -> Path:
    run = tmp_path / "shim"
    run.mkdir()
    (run / "harness_shim.py").write_text(SHIM_SOURCE.read_text())
    (run / "sitecustomize.py").write_text(shim.SITECUSTOMIZE)
    config = {**config, "log_path": str(tmp_path / "events.log")}
    (run / "config.json").write_text(json.dumps(config))
    for name, text in (modules or {}).items():
        (run / name).write_text(textwrap.dedent(text))
    return run


def run_python(run: Path, code: str) -> str:
    env = {"PYTHONPATH": str(run), shim.CONFIG_ENV: str(run / "config.json"), "PATH": ""}
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=env, cwd=run)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_redirect_returns_path_when_not_listed():
    shim.STATE["redirects"] = {str(Path("/a/test.parquet")): "/b/fake.parquet"}
    assert shim.redirect(str(Path("/a/test.parquet"))) == "/b/fake.parquet"
    assert shim.redirect(Path("/a/test.parquet")) == "/b/fake.parquet"
    assert shim.redirect("/a/train.parquet") == "/a/train.parquet"
    assert shim.redirect(12) == 12


def test_every_parquet_and_csv_reader_is_redirected_in_a_fresh_process(tmp_path):
    real, fake = tmp_path / "test.parquet", tmp_path / "fake.parquet"
    pd.DataFrame({"molecule_id": ["real"]}).to_parquet(real)
    pd.DataFrame({"molecule_id": ["fake"]}).to_parquet(fake)
    csv_real, csv_fake = tmp_path / "sample.csv", tmp_path / "fake.csv"
    csv_real.write_text("molecule_id\nreal\n")
    csv_fake.write_text("molecule_id\nfake\n")
    run = write_run_dir(tmp_path, {"redirects": {str(real): str(fake), str(csv_real): str(csv_fake)}})
    out = run_python(run, f"""
        import pandas as pd, pyarrow.parquet as pq
        p, c = {str(real)!r}, {str(csv_real)!r}
        print(pd.read_parquet(p).molecule_id[0], pq.read_table(p).column(0)[0], pq.ParquetFile(p).read().column(0)[0],
              pq.read_metadata(p).num_rows, pd.read_csv(c).molecule_id[0])
    """)
    assert out == "fake fake fake 1 fake"
    events = [json.loads(line)["event"] for line in (tmp_path / "events.log").read_text().splitlines()]
    assert events.count("redirect") >= 5 and "installed" in events


def test_no_config_means_no_patch(tmp_path):
    real = tmp_path / "real.csv"
    real.write_text("a\n1\n")
    run = tmp_path / "shim"
    run.mkdir()
    (run / "harness_shim.py").write_text(SHIM_SOURCE.read_text())
    (run / "sitecustomize.py").write_text(shim.SITECUSTOMIZE)
    done = subprocess.run([sys.executable, "-c", f"import pandas as pd; print(pd.read_csv({str(real)!r}).a[0])"],
                          capture_output=True, text=True, env={"PYTHONPATH": str(run), "PATH": ""})
    assert done.stdout.strip() == "1"


def test_drop_rows_keeps_arrays_aligned_and_rebuilds_the_index():
    keys = np.array(["A", "B", "C", "D"], dtype=object)
    pool = dict(fp=np.arange(8).reshape(4, 2), mass=np.array([1.0, 2.0, 3.0, 4.0]), keys=keys,
                smiles=np.array(["a", "b", "c", "d"], dtype=object), k2i=None)
    out = shim.drop_rows(pool, {"B", "D"})
    assert list(out["keys"]) == ["A", "C"] and list(out["smiles"]) == ["a", "c"]
    assert out["fp"].tolist() == [[0, 1], [4, 5]] and out["mass"].tolist() == [1.0, 3.0]
    assert out["k2i"].to_dict() == {"A": 0, "C": 1}


def test_drop_rows_without_match_returns_the_pool_unchanged():
    pool = dict(keys=np.array(["A"], dtype=object), mass=np.array([1.0]), smiles=np.array(["C"], dtype=object))
    assert shim.drop_rows(pool, {"Z"}) is pool


def test_main_pool_window_hides_removed_structures(tmp_path):
    module = """
        import numpy as np
        class Pool:
            def __init__(self):
                self.key = np.array(["A", "B", "C"], dtype=object)
                self.mass = np.array([1.0, 2.0, 3.0])
                self.smiles = np.array(["C", "CC", "CCC"], dtype=object)
            def window(self, target, ppm):
                return np.arange(3)
    """
    run = write_run_dir(tmp_path, {"redirects": {}, "remove_keys": ["B"]}, {"casmi_pkg_pool.py": module})
    shim.HOOKS["casmi_pkg_pool"] = shim.patch_main_pool
    out = run_python(run, """
        import sys, harness_shim
        harness_shim.HOOKS["casmi_pkg_pool"] = harness_shim.patch_main_pool
        import casmi_pkg_pool
        print(casmi_pkg_pool.Pool().window(1.0, 10.0).tolist())
    """)
    shim.HOOKS.pop("casmi_pkg_pool")
    assert out == "[0, 2]"


def test_pubchem_window_drops_rows_and_their_priors(tmp_path):
    module = """
        import numpy as np
        def _window_bundle(target):
            return ["CC", "CCO", "CCN"], {"ls": np.array([1.0, 2.0, 3.0])}
    """
    run = write_run_dir(tmp_path, {"redirects": {}, "remove_smiles": ["CCO"]}, {"probe_core2.py": module})
    out = run_python(run, """
        import probe_core2
        smiles, priors = probe_core2._window_bundle(300.0)
        print(smiles, priors["ls"].tolist())
    """)
    assert out == "['CC', 'CCN'] [1.0, 3.0]"


def test_engine_build_pool_is_filtered_after_import(tmp_path):
    module = """
        import numpy as np, pandas as pd
        def build_pool(library, workers):
            keys = np.array(["A", "B"], dtype=object)
            return dict(fp=np.zeros((2, 1)), mass=np.array([1.0, 2.0]), keys=keys, smiles=keys.copy(), k2i=None)
    """
    run = write_run_dir(tmp_path, {"redirects": {}, "remove_keys": ["A"]}, {"casmi_engine.py": module})
    out = run_python(run, "import casmi_engine; print(list(casmi_engine.build_pool(None, 1)['keys']))")
    assert out == "['B']"


def test_same_mass_rows_selects_only_rows_within_tolerance():
    mass = np.array([100.0, 200.00001, 200.5, 300.0])
    assert shim.same_mass_rows(mass, [200.0]).tolist() == [1]
    assert shim.same_mass_rows(mass, []).tolist() == []


def test_canonical_key_is_shared_by_tautomers_and_none_for_invalid_smiles():
    pytest.importorskip("rdkit")
    assert shim.canonical_key("O=C1CCCCC1") == shim.canonical_key("OC1=CCCCC1")
    assert shim.canonical_key("not a smiles") is None


def test_tautomer_rows_finds_the_same_structure_written_differently():
    pytest.importorskip("rdkit")
    shim.STATE["truth_masses"] = (98.073165,)
    shim.STATE["truth_match_keys"] = frozenset([shim.canonical_key("O=C1CCCCC1")])
    mass = np.array([98.073165, 98.073165, 120.0])
    smiles = np.array(["OC1=CCCCC1", "CC=CC=CC", "CCO"], dtype=object)
    assert shim.tautomer_rows(mass, smiles) == [0]


def test_tautomer_rows_is_empty_without_truth_masses():
    shim.STATE["truth_masses"] = ()
    assert shim.tautomer_rows(np.array([1.0]), np.array(["C"], dtype=object)) == []


def test_checkpoint_reads_are_swapped_by_file_name(tmp_path):
    module = """
        def load(f, *args, **kwargs):
            return f
    """
    swaps = {"final_model.pt": "best_validation_model.pt", "fpnet_full1.pt": "/models/fpnet_fold0.pt"}
    run = write_run_dir(tmp_path, {"redirects": {}, "model_swaps": swaps}, {"torch.py": module})
    out = run_python(run, """
        import torch
        import os
        print(torch.load("/in/bundle/final_model.pt") == os.path.join("/in/bundle", "best_validation_model.pt"), torch.load("/in/x/fpnet_full1.pt"), torch.load("/in/x/other.pt"), torch.load(3))
    """)
    assert out == "True /models/fpnet_fold0.pt /in/x/other.pt 3"
    events = [json.loads(line)["event"] for line in (tmp_path / "events.log").read_text().splitlines()]
    assert events.count("model_swapped") == 2


def test_no_model_swaps_leaves_torch_load_alone(tmp_path):
    run = write_run_dir(tmp_path, {"redirects": {}}, {"torch.py": "def load(f, *a, **k):\n    return f\n"})
    assert run_python(run, "import torch; print(torch.load('/in/final_model.pt'))") == "/in/final_model.pt"


def test_engine2_runs_without_fingerprint_models_when_asked(tmp_path):
    engine = """
        def build_pool(library, workers):
            return dict(fp=None, mass=[], keys=[], smiles=[], k2i=None)
        def blend_scores(first, second, weight):
            return weight
    """
    fp = """
        def load_fp_models(paths, dev):
            return ["net"], ["net"], 6930
    """
    run = write_run_dir(tmp_path, {"redirects": {}, "engine2_no_fp": True}, {"casmi_engine.py": engine, "pv_fp.py": fp})
    out = run_python(run, "import casmi_engine, pv_fp; print(pv_fp.load_fp_models(['a.pt'], 'cpu'), casmi_engine.blend_scores(1, 2, 0.88))")
    assert out == "([], [], None) 0.0"


def test_engine2_is_untouched_without_the_flag(tmp_path):
    engine = "def build_pool(library, workers):\n    return dict(fp=None, mass=[], keys=[], smiles=[], k2i=None)\ndef blend_scores(a, b, w):\n    return w\n"
    fp = "def load_fp_models(paths, dev):\n    return ['net'], [], 1\n"
    run = write_run_dir(tmp_path, {"redirects": {}}, {"casmi_engine.py": engine, "pv_fp.py": fp})
    assert run_python(run, "import casmi_engine, pv_fp; print(pv_fp.load_fp_models([], 'c'), casmi_engine.blend_scores(1, 2, 0.88))") == "(['net'], [], 1) 0.88"
