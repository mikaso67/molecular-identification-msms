"""Input redirects and pool filters for the clean validation harness (T-076).

A pinned notebook is run on a fake test without editing any of its cells: reads of the competition files are redirected to
other files, and the molecules of the fake test are removed from the candidate pools it builds. The module has no project
imports so that it can be written as is next to the notebook and loaded by every Python process it starts (sitecustomize).

Config (JSON, path in the HARNESS_CONFIG environment variable):
  redirects       {path read by the notebook: path to read instead}
  remove_keys     keys of the structures removed from the pools (canonical keys and raw InChIKey14 variants)
  remove_smiles   SMILES of the PubChem tier rows removed from the PubChem channel
  truth_masses    exact masses of the removed structures; pool rows of the same mass are compared by canonical key
  truth_match_keys  tautomer-canonical InChIKey14 of the removed structures
  model_swaps     {basename of a checkpoint read with torch.load: replacement path, absolute or relative to the original folder}
  engine2_no_fp   true: the second engine runs without its fingerprint models and ranks with its fingerprint-free ranker only
  log_path        file where every process appends one JSON line per event
"""

import functools
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
import time

CONFIG_ENV = "HARNESS_CONFIG"
STATE = {"redirects": {}, "remove_keys": frozenset(), "remove_smiles": frozenset(), "truth_masses": (), "truth_match_keys": frozenset(),
         "model_swaps": {}, "engine2_no_fp": False, "log_path": None, "patched": set()}
MASS_TOLERANCE = 1e-4
HOOKS = {}
_BUSY = set()


def log_event(event: str, **data) -> None:
    path = STATE["log_path"]
    if not path:
        return
    line = json.dumps(dict(t=round(time.time(), 1), pid=os.getpid(), proc=os.path.basename(sys.argv[0] or "-"), event=event, **data))
    with open(path, "a") as handle:
        handle.write(line + "\n")


def redirect(path):
    """The replacement for a path read by the notebook, or the path itself."""
    table = STATE["redirects"]
    if not table or not isinstance(path, (str, os.PathLike)):
        return path
    text = os.fspath(path)
    target = table.get(text) or table.get(os.path.realpath(text))
    if target is None:
        return path
    log_event("redirect", source=text, target=target)
    return target


def first_arg_redirected(func):
    @functools.wraps(func)
    def inner(source, *args, **kwargs):
        return func(redirect(source), *args, **kwargs)

    return inner


def patch_parquet(module) -> None:
    for name in ("read_table", "read_metadata", "read_schema"):
        setattr(module, name, first_arg_redirected(getattr(module, name)))
    original = module.ParquetFile.__init__

    @functools.wraps(original)
    def init(self, source, *args, **kwargs):
        original(self, redirect(source), *args, **kwargs)

    module.ParquetFile.__init__ = init


def patch_pandas(module) -> None:
    for name in ("read_parquet", "read_csv"):
        setattr(module, name, first_arg_redirected(getattr(module, name)))


def canonical_key(smiles: str):
    """Tautomer-canonical InChIKey14, the identity used by the competition metric."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    except Exception:
        pass
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def same_mass_rows(mass, masses, tolerance: float = MASS_TOLERANCE):
    """Rows of a mass-sorted array within the tolerance of any of the masses."""
    import numpy as np

    rows = [np.arange(np.searchsorted(mass, m - tolerance, "left"), np.searchsorted(mass, m + tolerance, "right")) for m in masses]
    return np.unique(np.concatenate(rows)) if rows else np.zeros(0, np.int64)


def tautomer_rows(mass, smiles) -> list:
    """Rows of a pool whose structure is one of the removed structures under another notation (same mass, same canonical key)."""
    keys = STATE["truth_match_keys"]
    if not keys or not len(STATE["truth_masses"]):
        return []
    try:
        near = same_mass_rows(mass, STATE["truth_masses"])
        return [int(r) for r in near if canonical_key(smiles[r]) in keys]
    except ImportError:
        log_event("tautomer_rows_skipped", reason="no rdkit")
        return []


def drop_rows(pool: dict, names) -> dict:
    """Engine pool dict (fp, mass, keys, smiles, k2i) without the rows whose key is in names."""
    import numpy as np
    import pandas as pd

    keep = ~pd.Series(pool["keys"]).isin(names).values
    keep[tautomer_rows(pool["mass"], pool["smiles"])] = False
    removed = int((~keep).sum())
    log_event("engine_pool_rows_removed", removed=removed, total=int(len(keep)))
    if removed == 0:
        return pool
    for field in ("fp", "mass", "keys", "smiles"):
        pool[field] = pool[field][keep]
    index = pd.Series(np.arange(len(pool["keys"])), index=pool["keys"])
    pool["k2i"] = index[~index.index.duplicated()]
    return pool


def patch_engine_pool(module) -> None:
    original = module.build_pool

    @functools.wraps(original)
    def build_pool(library, workers):
        return drop_rows(original(library, workers), STATE["remove_keys"])

    module.build_pool = build_pool


def swapped(path):
    """The replacement checkpoint for a path read with torch.load, or the path itself."""
    swaps = STATE["model_swaps"]
    if not swaps or not isinstance(path, (str, os.PathLike)):
        return path
    text = os.fspath(path)
    target = swaps.get(os.path.basename(text))
    if target is None:
        return path
    if not os.path.isabs(target):
        target = os.path.join(os.path.dirname(text), target)
    log_event("model_swapped", source=text, target=target)
    return target


def patch_torch(module) -> None:
    original = module.load

    @functools.wraps(original)
    def load(f, *args, **kwargs):
        return original(swapped(f), *args, **kwargs)

    module.load = load


def patch_pv_fp(module) -> None:
    if not STATE["engine2_no_fp"]:
        return

    def load_fp_models(paths, dev):
        log_event("engine2_fp_models_removed", paths=len(list(paths)))
        return [], [], None

    module.load_fp_models = load_fp_models


def patch_engine2(module) -> None:
    patch_engine_pool(module)
    if not STATE["engine2_no_fp"]:
        return
    original = module.blend_scores

    @functools.wraps(original)
    def blend_scores(first, second, weight):
        log_event("engine2_blend_weight_zero", asked=float(weight))
        return original(first, second, 0.0)

    module.blend_scores = blend_scores


def patch_main_pool(module) -> None:
    import pandas as pd

    cls = module.Pool
    init, window = cls.__init__, cls.window

    @functools.wraps(init)
    def new_init(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.hidden = pd.Series(self.key).isin(STATE["remove_keys"]).to_numpy(copy=True)
        self.hidden[tautomer_rows(self.mass, self.smiles)] = True
        log_event("main_pool_rows_hidden", hidden=int(self.hidden.sum()), total=int(len(self.hidden)))

    @functools.wraps(window)
    def new_window(self, target, ppm):
        rows = window(self, target, ppm)
        hidden = getattr(self, "hidden", None)
        if hidden is None or not hidden[rows].any():
            return rows
        return rows[~hidden[rows]]

    cls.__init__, cls.window = new_init, new_window


def patch_pubchem_channel(module) -> None:
    import numpy as np

    original = module._window_bundle

    @functools.wraps(original)
    def window_bundle(target):
        smiles, priors = original(target)
        gone = STATE["remove_smiles"]
        if not gone:
            return smiles, priors
        keep = np.fromiter((s not in gone for s in smiles), bool, len(smiles))
        if keep.all():
            return smiles, priors
        log_event("pubchem_rows_removed", removed=int((~keep).sum()), window=int(len(keep)))
        return [s for s, k in zip(smiles, keep) if k], {name: values[keep] for name, values in priors.items()}

    module._window_bundle = window_bundle


HOOKS.update({
    "pyarrow.parquet": patch_parquet,
    "pandas": patch_pandas,
    "casmi.pool": patch_main_pool,
    "casmi_engine": patch_engine2,
    "probe_core2": patch_pubchem_channel,
    "pv_fp": patch_pv_fp,
    "torch": patch_torch,
})


def apply_hook(name: str, module) -> None:
    if name not in STATE["patched"]:
        STATE["patched"].add(name)
        HOOKS[name](module)
        log_event("patched", module=name)


class HookFinder(importlib.abc.MetaPathFinder):
    """Runs the patch of a module right after the module has been imported."""

    def find_spec(self, name, path, target=None):
        if name not in HOOKS or name in STATE["patched"] or name in _BUSY:
            return None
        _BUSY.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            _BUSY.discard(name)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        execute = loader.exec_module

        def exec_module(module):
            execute(module)
            apply_hook(name, module)

        loader.exec_module = exec_module
        return spec


def install(config: dict) -> None:
    STATE["redirects"] = {os.path.realpath(k): v for k, v in config["redirects"].items()}
    STATE["redirects"].update(config["redirects"])
    STATE["remove_keys"] = frozenset(config.get("remove_keys", ()))
    STATE["remove_smiles"] = frozenset(config.get("remove_smiles", ()))
    STATE["truth_masses"] = tuple(sorted(config.get("truth_masses", ())))
    STATE["truth_match_keys"] = frozenset(config.get("truth_match_keys", ()))
    STATE["model_swaps"] = dict(config.get("model_swaps", {}))
    STATE["engine2_no_fp"] = bool(config.get("engine2_no_fp", False))
    STATE["log_path"] = config.get("log_path")
    if not any(isinstance(f, HookFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, HookFinder())
    for name in HOOKS:
        if name in sys.modules and name not in STATE["patched"]:
            apply_hook(name, sys.modules[name])
    log_event("installed", redirects=len(STATE["redirects"]), remove_keys=len(STATE["remove_keys"]), remove_smiles=len(STATE["remove_smiles"]),
              model_swaps=len(STATE["model_swaps"]), engine2_no_fp=STATE["engine2_no_fp"])


def install_from_env() -> None:
    path = os.environ.get(CONFIG_ENV)
    if path:
        with open(path) as handle:
            install(json.load(handle))


def chain_next_sitecustomize(own_dir: str) -> None:
    rest = [p for p in sys.path if os.path.realpath(p or ".") != os.path.realpath(own_dir)]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.loader is not None:
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


SITECUSTOMIZE = '''import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if os.path.dirname(os.path.abspath(__file__)) not in sys.path else None
import harness_shim
harness_shim.install_from_env()
harness_shim.chain_next_sitecustomize(os.path.dirname(os.path.abspath(__file__)))
'''
