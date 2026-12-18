"""T-073: build a kernel that is an unmodified copy of romantamrazov's public notebook, with one added credits cell (S5, S6).

Usage: t073_build_copy.py <s5|s6> <pulled folder holding the notebook and its kernel-metadata.json>
The cells of the original are kept as they are (same order, same content); the metadata is the original one with the kernel name and
privacy changed. The SHA-256 of the pulled notebook and of the kept cells is printed and written to source_sha256.json in the kernel folder.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROFILES = {
    "s5": dict(name="msms-s5-base-0472", title="msms s5 base 0472",
               copied="I copied the version that was the latest on 2026-10-27 (version 19 of 19 at the time; the version that scored 0.472 on the public board was version 17)."),
    "s6": dict(name="msms-s6-base-v21", title="msms s6 base v21",
               copied="I copied the current version, version 21 of 21, downloaded on 2026-10-27; the version that scored 0.472 on the public board was version 17."),
}

CREDITS = """# Credits and licences

This notebook is an unmodified copy of "CASMI 2026 | Spectral Parallax" by @romantamrazov (kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax), licensed Apache-2.0. {copied} The only change is this cell: the code, the settings and the credits of the original authors that follow are theirs, nothing in them is mine.

Datasets attached, all public on Kaggle and all used by the original notebook: dmitriigluzdov/casmi26-fold-safe-fpnet, casmi26-natural-product-knowledge-table, casmi26-natural-product-panel-benchmark, casmi26-pubchem-popularity-prior and casmi26-attributed-v4g-reproduction-assets; sanpier/casmi-spectrum-model-v1 and sanpier/catalogue-experiment-saner. Each keeps its own licence.

I run it unchanged to measure its score on this competition.
"""


def cells_hash(cells: list) -> str:
    return hashlib.sha256(json.dumps(cells, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build(profile: str, folder: str) -> dict:
    settings = PROFILES[profile]
    out = ROOT / "kaggle/community" / settings["name"]
    pulled = Path(folder)
    source = next(pulled.glob("*.ipynb"))
    notebook = json.loads(source.read_text(encoding="utf-8"))
    original = notebook["cells"]
    credits = {"cell_type": "markdown", "id": f"{profile}-credits", "metadata": {}, "source": CREDITS.format(copied=settings["copied"]).splitlines(keepends=True)}
    assert all(c.get("id") != credits["id"] for c in original)
    notebook["cells"] = [credits] + original
    out.mkdir(exist_ok=True)
    (out / f"{settings['name']}.ipynb").write_bytes(json.dumps(notebook, indent=1, ensure_ascii=False).encode("utf-8") + b"\n")
    metadata = json.loads((pulled / "kernel-metadata.json").read_text(encoding="utf-8"))
    metadata.pop("id_no", None)
    metadata.update(id=f"mikaso67/{settings['name']}", title=settings["title"], code_file=f"{settings['name']}.ipynb", is_private=True)
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    sha = dict(source_notebook_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), original_cells_sha256=cells_hash(original), cells=len(original))
    (out / "source_sha256.json").write_text(json.dumps(sha, indent=2) + "\n", encoding="utf-8")
    return dict(sha, datasets=len(metadata["dataset_sources"]), folder=str(out))


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1], sys.argv[2])))
