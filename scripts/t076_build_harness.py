"""T-076: build the harness kernel (mikaso67/msms-harness-v21) for one condition.

The notebook is: a credits cell, a setup cell (fake test, filtered inputs, shim), the ten cells of version 21 of the pinned
public notebook exactly as they are in msms-s6-base-v21, and a scoring cell. One kernel version is pushed per condition.

Usage: t076_build_harness.py <c1|c2|c3>
"""

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import harness_shim  # noqa: E402

COMMUNITY = ROOT / "kaggle/community"
S6 = COMMUNITY / "msms-s6-base-v21"
BASE_NAME = "msms-harness-v21"
DATA_SLUG = "mikaso67/msms-harness-v21-data"
CONDITIONS = {
    "c1": "c1: the fake test as it is; every library and pool is untouched.",
    "c2": "c2: the spectra of the 150 molecules are removed from every library that version 21 searches (train.parquet and what is built from it).",
    "c3": "c3: c2, and the 150 structures are removed from every candidate pool (train and COCONUT pool, the second engine's pool, PubChem tier).",
}

CREDITS = """# Credits and licences

The ten cells that follow the setup cell are an unmodified copy of "CASMI 2026 | Spectral Parallax" by @romantamrazov (kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax), licensed Apache-2.0, version 21 of 21, as copied in msms-s6-base-v21. Their code, settings and the credits of the original authors are theirs. The datasets attached are the seven of that notebook (public, by @dmitriigluzdov and @sanpier) plus my own `msms-harness-v21-data` (150 natural products taken from the competition train file).

This notebook is a validation harness, not a submission. It runs that notebook on a fake test made of real train spectra, then scores the result. My additions are the setup cell (before) and the scoring cell (after); nothing in the original cells is edited. Condition of this version: %s
"""

HOW = """## What the setup cell does

The original cells read the competition files and build their candidate pools from public datasets that cannot be edited. A small module (`harness_shim`, loaded by every Python process the notebook starts) redirects the reads of `test.parquet` and `sample_submission.csv` to the fake test, `train.parquet` to a filtered copy, and hides the 150 structures from the pools when they are built. Every redirect and every removal is logged in `logs/hooks.log`.
"""

SETUP = r'''# ── Harness setup: fake test, filtered inputs and shim. The cells below are not edited. ──────────────
import glob, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

HARNESS_CONDITION = '__CONDITION__'
HX_T0 = time.time()
HX = Path('/kaggle/working/harness'); HX.mkdir(parents=True, exist_ok=True)
DATA_DIR = Path(sorted(glob.glob('/kaggle/input/**/msms-harness-v21-data', recursive=True), key=len)[0])
REAL = Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra')
assert (REAL / 'train.parquet').is_file() and (DATA_DIR / 'fake_test.parquet').is_file()
SHIM_DIR = HX / 'shim'; SHIM_DIR.mkdir(exist_ok=True)
SHIM_SOURCE = __SHIM_SOURCE__
SCORE_SOURCE = __SCORE_SOURCE__
SITE_SOURCE = __SITE_SOURCE__
(SHIM_DIR / 'harness_shim.py').write_text(SHIM_SOURCE)
(SHIM_DIR / 'harness_score.py').write_text(SCORE_SOURCE)
(SHIM_DIR / 'sitecustomize.py').write_text(SITE_SOURCE)

selection = json.loads((DATA_DIR / 'selection.json').read_text())
SUFFIX = '_c3'   # 149 molecules for every condition: the second engine returns no list for m_d52e13, which stops the pipeline
truth = pd.read_csv(DATA_DIR / f'truth{SUFFIX}.csv')
SETUP_INFO = {'condition': HARNESS_CONDITION, 'molecules': int(len(truth))}
redirects = {str(REAL / 'test.parquet'): str(DATA_DIR / f'fake_test{SUFFIX}.parquet'),
             str(REAL / 'sample_submission.csv'): str(DATA_DIR / f'fake_sample_submission{SUFFIX}.csv')}
config = dict(condition=HARNESS_CONDITION, redirects=redirects, remove_keys=[], remove_smiles=[],
              truth_masses=[], truth_match_keys=[], log_path=str(HX / 'hooks.log'))


def write_filtered_train(source, target, ik14s):
    """train.parquet without the rows of the removed molecules, row group by row group."""
    wanted = pa.array(sorted(ik14s))
    file = pq.ParquetFile(source)
    removed = total = 0
    with pq.ParquetWriter(target, file.schema_arrow) as writer:
        for group in range(file.num_row_groups):
            table = file.read_row_group(group)
            mask = pc.is_in(table.column('inchikey14'), value_set=wanted)
            removed += int(pc.sum(pc.cast(mask, pa.int64())).as_py() or 0); total += table.num_rows
            writer.write_table(table.filter(pc.invert(mask)))
    return removed, total


def tier_rows(popularity_dir):
    """SMILES of the PubChem tier rows (main tier, legacy delta, growth) whose InChIKey14 is one of the removed variants."""
    probe = np.array(sorted(selection['remove_ik14']), dtype='S14')
    tier = Path(sorted(glob.glob(str(popularity_dir / '**/pc_off.npy'), recursive=True), key=len)[0]).parent
    stores = [('tier', popularity_dir / 'pc_ik14.npy', tier / 'pc_off.npy', tier / 'pc_smiles.npy')]
    stores += [(p, popularity_dir / (p + '_ik14.npy'), popularity_dir / (p + '_off.npy'), popularity_dir / (p + '_smiles.npy'))
               for p in ('delta_pc', 'growth_pc')]
    found, counts = set(), {}
    for name, ik_path, off_path, buf_path in stores:
        ik = np.load(ik_path, mmap_mode='r'); off = np.load(off_path, mmap_mode='r'); buf = np.load(buf_path, mmap_mode='r')
        assert len(off) == len(ik) + 1, (name, len(off), len(ik))
        rows = []
        for start in range(0, len(ik), 8_000_000):
            part = np.asarray(ik[start:start + 8_000_000]).astype('S14')
            rows.extend((np.nonzero(np.isin(part, probe))[0] + start).tolist())
        counts[name] = len(rows)
        found.update(bytes(buf[int(off[r]):int(off[r + 1])]).decode('ascii') for r in rows)
    return sorted(found), counts


if HARNESS_CONDITION in ('c2', 'c3'):
    t0 = time.time()
    target = HX / 'train_filtered.parquet'
    removed, total = write_filtered_train(REAL / 'train.parquet', target, selection['remove_ik14'])
    redirects[str(REAL / 'train.parquet')] = str(target)
    SETUP_INFO.update(train_rows=total, train_rows_removed=removed, train_filter_seconds=round(time.time() - t0, 1))
    assert removed > 0, 'no train spectrum removed'
if HARNESS_CONDITION == 'c3':
    t0 = time.time()
    popularity = Path(sorted(glob.glob('/kaggle/input/**/casmi26-pubchem-popularity-prior', recursive=True), key=len)[0])
    smiles, counts = tier_rows(popularity)
    config.update(remove_keys=selection['remove_keys'], remove_smiles=smiles, truth_masses=truth.mass.tolist(),
                  truth_match_keys=sorted(set(truth.match_key)))
    SETUP_INFO.update(tier_rows_removed=counts, tier_smiles_removed=len(smiles), tier_seconds=round(time.time() - t0, 1))
    assert counts['tier'] >= len(truth) // 2, counts

config['redirects'] = redirects
(HX / 'config.json').write_text(json.dumps(config))
os.environ['HARNESS_CONFIG'] = str(HX / 'config.json')
os.environ['PYTHONPATH'] = str(SHIM_DIR) + os.pathsep + os.environ.get('PYTHONPATH', '')
sys.path.insert(0, str(SHIM_DIR))
import harness_shim
harness_shim.install(config)
SETUP_INFO['setup_seconds'] = round(time.time() - HX_T0, 1)
(HX / 'setup.json').write_text(json.dumps(SETUP_INFO, indent=1))
print('HARNESS SETUP', json.dumps(SETUP_INFO), flush=True)
'''

SCORING = r'''# ── Harness scoring: MRR@25 on the tautomer-canonical InChIKey14, leak audit, run time. ──────────────
import collections, json, shutil, subprocess, sys, time, traceback
from pathlib import Path
import pandas as pd

LOGS = ROOT / 'logs'; LOGS.mkdir(exist_ok=True)
HARNESS_RESULT = {'condition': HARNESS_CONDITION, 'setup': SETUP_INFO}
try:
    HARNESS_RESULT['seconds_notebook'] = round(time.time() - NB_T0, 1)
    HARNESS_RESULT['stages'] = [(name, round(sec, 1), status) for name, sec, status in STAGES]
    channels = {}
    final = pd.read_csv(ROOT / 'submission.csv', dtype=str, keep_default_na=False)
    channels['final'] = {r.molecule_id: r.smiles.split(';') for r in final.itertuples()}
    for name, path, field in [('engine2', ROOT / 'eng_lists.json', 'smiles'), ('pubchem', ROOT / 'pc_lists.json', 'pc')]:
        if path.is_file():
            channels[name] = {mid: v.get(field, []) for mid, v in json.loads(path.read_text()).items()}
    (HX / 'channels.json').write_text(json.dumps(channels))
    env = {k: v for k, v in os.environ.items() if k != 'HARNESS_CONFIG'}
    done = subprocess.run([sys.executable, str(SHIM_DIR / 'harness_score.py'), str(ROOT / 'submission.csv'), str(DATA_DIR / f'truth{SUFFIX}.csv'),
                           str(SHIM_DIR), str(LOGS / f'harness_{HARNESS_CONDITION}_score.json'), str(HX / 'channels.json')],
                          env=env, capture_output=True, text=True, timeout=3600)
    print(done.stdout[-2000:], done.stderr[-2000:])
    done.check_returncode()
    HARNESS_RESULT['score'] = json.loads((LOGS / f'harness_{HARNESS_CONDITION}_score.json').read_text())
    HARNESS_RESULT['leak_audit'] = {k: {'molecules_with_truth': v['molecules_with_truth']} for k, v in
                                    json.loads((LOGS / f'harness_{HARNESS_CONDITION}_score.json.audit.json').read_text()).items()}
    events = [json.loads(line) for line in (HX / 'hooks.log').read_text().splitlines()]
    HARNESS_RESULT['hook_events'] = dict(collections.Counter(e['event'] for e in events))
    HARNESS_RESULT['hook_processes'] = sorted({e['proc'] for e in events})
    HARNESS_RESULT['hook_removed'] = {name: sum(x.get('removed', 0) + x.get('hidden', 0) for x in events if x['event'] == name)
                                      for name in {e['event'] for e in events if e['event'].endswith(('removed', 'hidden'))}}
    receipt = json.loads((ROOT / 'v43_execution_receipt.json').read_text())
    HARNESS_RESULT['receipt'] = {k: receipt.get(k) for k in ('processed_molecules', 'scoring_rerun', 'placeholder_rows', 'main_errors', 'elapsed_seconds')}
    shutil.copy(HX / 'hooks.log', LOGS / 'hooks.log')
    shutil.copy(HX / 'setup.json', LOGS / 'setup.json')
except Exception:
    HARNESS_RESULT['error'] = traceback.format_exc()[-3000:]
    print(HARNESS_RESULT['error'])
(LOGS / f'harness_{HARNESS_CONDITION}.json').write_text(json.dumps(HARNESS_RESULT, indent=1, default=str))
for heavy in ('harness/train_filtered.parquet', 'work', 'numba_cache', 'p2s_code', 'ice_work', 'gl_work', 'eng'):
    path = ROOT / heavy
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()
print('HARNESS RESULT', json.dumps({k: HARNESS_RESULT.get(k) for k in ('condition', 'score', 'leak_audit', 'seconds_notebook', 'error')}, default=str)[:3000], flush=True)
'''


def lines(text: str) -> list:
    return text.splitlines(keepends=True)


def cell(kind: str, cell_id: str, source: str) -> dict:
    base = {"cell_type": kind, "id": cell_id, "metadata": {}, "source": lines(source)}
    return base if kind == "markdown" else {**base, "execution_count": None, "outputs": []}


def setup_source(condition: str) -> str:
    shim = (ROOT / "src/harness_shim.py").read_text(encoding="utf-8")
    score = (ROOT / "src/harness_score.py").read_text(encoding="utf-8")
    return (SETUP.replace("__CONDITION__", condition).replace("__SHIM_SOURCE__", repr(shim))
            .replace("__SCORE_SOURCE__", repr(score)).replace("__SITE_SOURCE__", repr(harness_shim.SITECUSTOMIZE)))


def kernel_name(condition: str) -> str:
    """One kernel per condition: Kaggle keeps only the latest version of a kernel running and downloadable."""
    return f"{BASE_NAME}-{condition}"


def build(condition: str) -> dict:
    name = kernel_name(condition)
    out = COMMUNITY / name
    notebook = json.loads((S6 / "msms-s6-base-v21.ipynb").read_text(encoding="utf-8"))
    original = notebook["cells"][1:]
    cells = [cell("markdown", "harness-credits", CREDITS % CONDITIONS[condition]), cell("markdown", "harness-how", HOW),
             cell("code", "harness-setup", setup_source(condition))] + original + [cell("code", "harness-scoring", SCORING)]
    for c in cells:
        if c["cell_type"] == "code":
            ast.parse("".join(c["source"]))
    notebook["cells"] = cells
    out.mkdir(exist_ok=True)
    (out / f"{name}.ipynb").write_bytes(json.dumps(notebook, indent=1, ensure_ascii=False).encode("utf-8") + b"\n")
    meta = json.loads((S6 / "kernel-metadata.json").read_text(encoding="utf-8"))
    meta.update(id=f"mikaso67/{name}", title=f"msms harness v21 {condition}", code_file=f"{name}.ipynb", is_private=True)
    meta["dataset_sources"] = meta["dataset_sources"] + [DATA_SLUG]
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return dict(condition=condition, cells=len(cells), datasets=len(meta["dataset_sources"]))


if __name__ == "__main__":
    print(json.dumps(build(sys.argv[1])))
