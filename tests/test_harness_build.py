import pytest as _pytest
from pathlib import Path as _Path

_S6 = _Path(__file__).resolve().parents[1] / "kaggle" / "community" / "msms-s6-base-v21" / "msms-s6-base-v21.ipynb"
if not _S6.is_file():
    _pytest.skip("needs the private competition kernel, not published", allow_module_level=True)

import ast
import importlib.util
import json
from pathlib import Path

import pytest

COMMUNITY = Path("kaggle/community")


def notebook(condition):
    name = f"msms-harness-v21-{condition}"
    return COMMUNITY / name / f"{name}.ipynb"


def builder():
    spec = importlib.util.spec_from_file_location("t076_build_harness", Path("scripts/t076_build_harness.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def copy_hash(cells):
    spec = importlib.util.spec_from_file_location("t073_build_copy", Path("scripts/t073_build_copy.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.cells_hash(cells)


@pytest.mark.parametrize("condition", ["c1", "c2", "c3"])
def test_the_ten_cells_of_version_21_are_kept_as_they_are(condition):
    builder().build(condition)
    cells = json.loads(notebook(condition).read_text(encoding="utf-8"))["cells"]
    recorded = json.loads((COMMUNITY / "msms-s6-base-v21/source_sha256.json").read_text())
    assert [c["id"] for c in cells[:3]] == ["harness-credits", "harness-how", "harness-setup"] and cells[-1]["id"] == "harness-scoring"
    assert copy_hash(cells[3:-1]) == recorded["original_cells_sha256"] and len(cells) - 4 == recorded["cells"]


@pytest.mark.parametrize("condition", ["c1", "c2", "c3"])
def test_setup_cell_carries_the_condition_and_the_module_sources(condition):
    builder().build(condition)
    cells = json.loads(notebook(condition).read_text(encoding="utf-8"))["cells"]
    setup = "".join(cells[2]["source"])
    assert f"HARNESS_CONDITION = '{condition}'" in setup
    namespace = {}
    for line in setup.splitlines():
        if line.startswith(("SHIM_SOURCE = ", "SCORE_SOURCE = ", "SITE_SOURCE = ")):
            name, value = line.split(" = ", 1)
            namespace[name] = ast.literal_eval(value)
    assert namespace["SHIM_SOURCE"] == Path("src/harness_shim.py").read_text(encoding="utf-8")
    assert namespace["SCORE_SOURCE"] == Path("src/harness_score.py").read_text(encoding="utf-8")
    assert "install_from_env" in namespace["SITE_SOURCE"]


@pytest.mark.parametrize("condition", ["c1", "c2", "c3"])
def test_metadata_is_the_one_of_s6_plus_the_harness_dataset(condition):
    builder().build(condition)
    folder = notebook(condition).parent
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    s6 = json.loads((COMMUNITY / "msms-s6-base-v21/kernel-metadata.json").read_text())
    assert {k for k in meta if meta[k] != s6.get(k)} == {"id", "title", "code_file", "dataset_sources"}
    assert meta["dataset_sources"] == s6["dataset_sources"] + ["mikaso67/msms-harness-v21-data"]
    assert meta["is_private"] is True and meta["enable_internet"] is False and meta["id"] == f"mikaso67/{folder.name}"
