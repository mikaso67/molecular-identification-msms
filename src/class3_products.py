"""Class 3 products (T-063 to T-065): biotransformation products of spectral analogs, merged by rule R3.

Seeds are the library structures whose spectra are closest to the query (shifted modified cosine). A seed gets the
one- or two-operation sequences whose mass delta matches the query mass minus the seed mass; products must be valid,
have one of the 3 closest inferred formulas and be absent from PubChem. They are capped at 200 per molecule and merged
into a ranked list by R3: common ICEBERG + GLACIER z-scale, margin 0.5 z, at most 5 insertions, ranks 1 and 2 kept
when the library tier fired. Every parameter is the one measured in T-064.
"""

import math
import multiprocessing as mp
import re
import signal
import time
from collections import Counter
from itertools import product as cartesian
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

SEEDS = 20
PPM = 10.0
TOP_FORMULAS = 3
FORMULA_CANDIDATES = 5
CAP = 200
MAX_PRODUCTS_PER_STEP = 400
KNOWN_WINDOW_PPM = 2.0
KEY_TIMEOUT = 20
TOP = 25
MAX_INSERT = 5
MARGIN = 0.5
PROTECTED_RANKS = 2
LIBRARY_TIER = 0.9
MIN_PRECURSOR = 50.0
MAX_PRECURSOR = 2500.0
MAX_SPECTRA = 64

FORMULA_PART = re.compile(r"([A-Z][a-z]?)(\d*)")
INDEX_FILES = ("mass", "off", "smiles", "ik14", "cid", "lsid", "lpmid", "lcid")
TABLE = Chem.GetPeriodicTable()
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()

HEXOSE = "C1OC(CO)C(O)C(O)C1O"
PENTOSE = "C1OCC(O)C(O)C1O"
DEOXYHEXOSE = "C1OC(C)C(O)C(O)C1O"
GLUCURONIDE = "C1OC(C(=O)O)C(O)C(O)C1O"
RING_END = "[CX4;R]1[OX2;R]{tail}[CX4;R]([OH])[CX4;R]([OH])[CX4;R]1[OH]"


def parse_formula(text: str) -> Counter:
    return Counter({el: int(n or 1) for el, n in FORMULA_PART.findall(text)})


def formula_mass(formula: str) -> float:
    return sum(TABLE.GetMostCommonIsotopeMass(el) * n for el, n in parse_formula(formula).items())


def counts_mass(counts) -> float:
    return sum(n * TABLE.GetMostCommonIsotopeMass(el) for el, n in counts.items())


def clean_counter(counts: Counter) -> Counter:
    return Counter({el: n for el, n in counts.items() if n})


def formula_counts(mol) -> Counter:
    counts = Counter()
    for atom in Chem.AddHs(mol).GetAtoms():
        counts[atom.GetSymbol()] += 1
    return counts


def smiles_formula(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else rdMolDescriptors.CalcMolFormula(mol)


def sugar_loss(tail: str) -> str:
    return f"[#6:1][OX2:2]{RING_END.format(tail=tail)}>>[#6:1][OH:2]"


OPS = {
    "hydroxylation": ("O", ["[cH:1]>>[c:1]O", "[CX4;!H0;!$(C[OX2,NX3,SX2]):1]>>[C:1]O"]),
    "O-methylation": ("CH2", ["[#6:2][OX2H1:1]>>[#6:2][O:1]C"]),
    "N-methylation": ("CH2", ["[NX3;H1,H2;!$(N[CX3]=O):1]>>[N:1]C", "[nH:1]>>[n:1]C"]),
    "demethylation": ("-CH2", ["[CH3][OX2:1][#6:2]>>[OH:1][#6:2]", "[CH3][NX3;!$(N[CX3]=O):1]>>[NH:1]"]),
    "dehydration": ("-H2O", ["[CX4;!H0:1][CX4:2][OX2H1]>>[C:1]=[C:2]"]),
    "desaturation": ("-H2", ["[CX4;!H0:1][CX4;!H0:2]>>[C:1]=[C:2]"]),
    "alcohol-oxidation": ("-H2", ["[#6:3][CX4;H1:1]([#6:4])[OX2H1:2]>>[#6:3][C:1](=[O:2])[#6:4]"]),
    "reduction": ("H2", ["[CX3;!$(C=O):1]=[CX3;!$(C=O):2]>>[C:1][C:2]", "[#6:3][CX3:1](=[O:2])[#6:4]>>[#6:3][C:1]([OH:2])[#6:4]"]),
    "hexosylation": ("C6H10O5", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{HEXOSE}"]),
    "pentosylation": ("C5H8O4", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{PENTOSE}"]),
    "deoxyhexosylation": ("C6H10O4", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{DEOXYHEXOSE}"]),
    "glucuronidation": ("C6H8O6", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{GLUCURONIDE}"]),
    "hexose-loss": ("-C6H10O5", [sugar_loss("[CX4;R]([CH2][OH])")]),
    "pentose-loss": ("-C5H8O4", [sugar_loss("[CH2;R]")]),
    "deoxyhexose-loss": ("-C6H10O4", [sugar_loss("[CX4;R]([CH3])")]),
    "glucuronide-loss": ("-C6H8O6", [sugar_loss("[CX4;R]([CX3](=O)[OH])")]),
    "acetylation": ("C2H2O", ["[#6:2][OX2H1:1]>>[#6:2][O:1]C(C)=O", "[NX3;H1,H2;!$(N[CX3]=O):1]>>[N:1]C(C)=O"]),
    "sulfation": ("SO3", ["[#6:2][OX2H1:1]>>[#6:2][O:1]S(=O)(=O)[OH]"]),
    "prenylation": ("C5H8", ["[#6:2][OX2H1:1]>>[#6:2][O:1]CC=C(C)C", "[cH:1]>>[c:1]CC=C(C)C"]),
}


def op_delta(text: str) -> Counter:
    counts = parse_formula(text.lstrip("-"))
    return Counter({el: -n for el, n in counts.items()}) if text.startswith("-") else counts


DELTAS = {name: op_delta(text) for name, (text, _) in OPS.items()}
REACTIONS = {name: [AllChem.ReactionFromSmarts(s) for s in smarts] for name, (_, smarts) in OPS.items()}


def clean(mol):
    try:
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        return Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
    except Exception:
        return None


def apply_op(mol, name: str) -> set[str]:
    out = set()
    for reaction in REACTIONS[name]:
        for products in reaction.RunReactants((mol,), maxProducts=MAX_PRODUCTS_PER_STEP):
            made = clean(products[0])
            if made is not None:
                out.add(Chem.MolToSmiles(made, isomericSmiles=False))
    return out


def sequence_table() -> list[tuple[tuple[str, ...], float]]:
    """Every one- and two-operation sequence with its monoisotopic mass delta."""
    table = [((name,), counts_mass(DELTAS[name])) for name in OPS]
    for first, second in cartesian(OPS, OPS):
        total = Counter(DELTAS[first])
        total.update(DELTAS[second])
        table.append(((first, second), counts_mass(total)))
    return table


SEQUENCES = sequence_table()


def matching_sequences(diff: float, tolerance: float) -> list[tuple[str, ...]]:
    return [sequence for sequence, delta in SEQUENCES if abs(delta - diff) <= tolerance]


def run_sequence(base_smiles: str, sequence) -> set[str]:
    layer = {base_smiles}
    for name in sequence:
        layer = {p for s in layer for p in apply_op(Chem.MolFromSmiles(s), name)}
    return layer


def target_sets(formulas: list[str]) -> set:
    return {frozenset(clean_counter(parse_formula(f)).items()) for f in formulas[:TOP_FORMULAS]}


def check_deadline(deadline: float | None, stage: str = "") -> None:
    """Raise TimeoutError once the absolute time `deadline` (time.time()) has passed; None means no limit."""
    if deadline is not None and time.time() > deadline:
        raise TimeoutError(f"time budget passed {stage}".strip())


def add_products(products: dict, seed_smiles: str, sequences, index: int, targets: set, cosine: float, deadline: float | None = None) -> None:
    mol = Chem.MolFromSmiles(seed_smiles)
    mol = clean(mol) if mol is not None else None
    if mol is None:
        return
    base = Chem.MolToSmiles(mol, isomericSmiles=False)
    for sequence in sequences:
        check_deadline(deadline, "in enumeration")
        for smiles in sorted(run_sequence(base, sequence)):
            made = Chem.MolFromSmiles(smiles)
            if made is None or smiles == base:
                continue
            if frozenset(clean_counter(formula_counts(made)).items()) not in targets:
                continue
            best = products.get(smiles)
            if best is None or len(sequence) < best["steps"]:
                products[smiles] = {"steps": len(sequence), "ops": "+".join(sequence), "seed": index, "cosine": cosine}


def enumerate_products(seeds: list, mass: float, formulas: list[str], deadline: float | None = None) -> dict:
    """seeds: [(smiles, cosine)]. Products of the sequences whose delta matches the seed mass difference, formula in the top 3.
    Past `deadline` (time.time()) it raises TimeoutError."""
    tolerance = mass * PPM * 1e-6
    targets = target_sets(formulas)
    products = {}
    for index, (smiles, cosine) in enumerate(seeds):
        check_deadline(deadline, "in enumeration")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        sequences = matching_sequences(mass - Descriptors.ExactMolWt(mol), tolerance)
        if sequences:
            add_products(products, smiles, sequences, index, targets, cosine, deadline)
    return products


def top_formulas(mass: float, frequent: list) -> list[str]:
    """The 3 formulas closest in mass among the most frequent ones of the PubChem window ([[formula, count], ...])."""
    ranked = sorted(frequent, key=lambda fc: abs(formula_mass(fc[0]) - mass))
    return [formula for formula, _ in ranked[:TOP_FORMULAS]]


def cap_products(products: dict, limit: int = CAP) -> dict:
    """The `limit` products whose seed has the largest cosine (ties: fewer steps, then SMILES order)."""
    order = sorted((-info["cosine"], info["steps"], smiles) for smiles, info in products.items())
    return {smiles: products[smiles] for *_, smiles in order[:limit]}


# ------------------------------------------------------------------------------------------------ PubChem index

class Index:
    def __init__(self, folder):
        folder = Path(folder)
        for name in INDEX_FILES:
            setattr(self, name, np.load(folder / f"{name}.npy", mmap_mode="r"))

    def __len__(self):
        return len(self.mass)

    def smiles_at(self, row: int) -> str:
        return bytes(self.smiles[self.off[row]:self.off[row + 1]]).decode()


def index_window(index: Index, mass: float, ppm: float):
    """Row range [lo, hi) of the index within +-ppm of a neutral mass, and the SMILES of those rows."""
    tolerance = mass * ppm * 1e-6
    lo = int(np.searchsorted(index.mass, mass - tolerance, side="left"))
    hi = int(np.searchsorted(index.mass, mass + tolerance, side="right"))
    return lo, hi, [index.smiles_at(row) for row in range(lo, hi)]


def window_formulas(index: Index, mass: float, deadline: float | None = None) -> list[list]:
    _, _, smiles = index_window(index, mass, PPM)
    counts = Counter()
    for position, text in enumerate(smiles):
        if position % 2000 == 0:
            check_deadline(deadline, "in the formula window")
        formula = smiles_formula(text)
        if formula:
            counts[formula] += 1
    return [[formula, count] for formula, count in counts.most_common(FORMULA_CANDIDATES)]


def found_mask(index: Index, keys: list[str], chunk: int = 1 << 23, deadline: float | None = None) -> np.ndarray:
    wanted = np.unique(np.array(keys, dtype="S14"))
    hit = np.zeros(len(wanted), dtype=bool)
    for start in range(0, len(index), chunk):
        check_deadline(deadline, "in the PubChem scan")
        hit |= np.isin(wanted, np.asarray(index.ik14[start:start + chunk]))
    return np.isin(np.array(keys, dtype="S14"), wanted[hit])


def raw_key(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    key = Chem.MolToInchiKey(mol) if mol is not None else ""
    return key[:14] or None


def structure_key(smiles: str) -> str | None:
    """Connectivity block of the InChIKey after tautomer canonicalisation (the metric's key)."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
    if mol is None:
        return None
    try:
        mol = _TAUTOMERS.Canonicalize(mol)
    except Exception:
        pass
    return Chem.MolToInchiKey(mol)[:14] or None


def _timeout(signum, frame):
    raise TimeoutError


def _init_worker():
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _timeout)


def _arm_alarm(seconds: int) -> bool:
    """Arm a SIGALRM timeout; False where signals are unavailable (not the main thread, Windows)."""
    if not hasattr(signal, "SIGALRM"):
        return False
    try:
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(int(seconds))
    except (ValueError, OSError):
        return False
    return True


def pool_map(pool, func, items: list, chunksize: int, deadline: float | None = None) -> list:
    """Ordered pool.map that checks the deadline every few seconds; the caller's `with` block terminates the pool."""
    pending = pool.map_async(func, items, chunksize=chunksize)
    while True:
        try:
            return pending.get(timeout=5)
        except mp.TimeoutError:
            check_deadline(deadline, "in a worker pool")


def pool_collect(pool, func, jobs: list, deadline: float | None = None):
    """Results of func over jobs as they arrive, stopping at the deadline. Returns (results, finished); the caller's `with`
    block terminates the pool, so a job still running at the deadline is lost."""
    iterator = pool.imap_unordered(func, jobs, chunksize=1)
    out = []
    while len(out) < len(jobs):
        try:
            out.append(iterator.next(timeout=5))
        except mp.TimeoutError:
            if deadline is not None and time.time() > deadline:
                return out, False
    return out, True


def match_key(smiles: str) -> str | None:
    """Matching key; a structure whose key times out or fails keeps its plain InChIKey14, as in the key cache."""
    armed = _arm_alarm(KEY_TIMEOUT)
    try:
        key = structure_key(smiles)
    except BaseException:
        key = None
    finally:
        if armed:
            signal.alarm(0)
    return key or raw_key(smiles)


def match_keys(smiles_list: list[str], workers: int = 0, deadline: float | None = None) -> dict[str, str | None]:
    unique = list(dict.fromkeys(smiles_list))
    if workers > 1 and len(unique) > 200:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            keys = pool_map(pool, match_key, unique, 50, deadline)
    else:
        keys = []
        for position, smiles in enumerate(unique):
            if position % 50 == 0:
                check_deadline(deadline, "in the matching keys")
            keys.append(match_key(smiles))
    return dict(zip(unique, keys))


def heavy_skeleton(smiles: str) -> str | None:
    """Heavy atom graph without bond orders, charges or hydrogens: shared by all tautomers of a structure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    graph = Chem.RWMol()
    for atom in mol.GetAtoms():
        graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        graph.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    for atom in graph.GetAtoms():
        atom.SetNoImplicit(True)
    graph.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(graph)
    return Chem.MolToSmiles(graph, canonical=True)


_INDEX = {}


def enumerate_job(job):
    """Pool worker: (molecule id, seeds, mass, formulas[, seconds]) -> (molecule id, products); a failing molecule, or one
    that runs past its time budget, gets None."""
    mid, seeds, mass, formulas, *budget = job
    seconds = budget[0] if budget else None
    deadline = time.time() + seconds if seconds else None
    armed = _arm_alarm(seconds + 20) if seconds else False
    try:
        return mid, enumerate_products(seeds, mass, formulas, deadline)
    except BaseException:
        return mid, None
    finally:
        if armed:
            signal.alarm(0)


def _skeleton_rows(job):
    folder, formula, skeletons = job
    index = _INDEX.setdefault(folder, Index(folder))
    lo, _, smiles = index_window(index, formula_mass(formula), KNOWN_WINDOW_PPM)
    wanted = set(skeletons)
    return [(bytes(index.ik14[lo + i]).decode(), s) for i, s in enumerate(smiles) if heavy_skeleton(s) in wanted]


def known_in_pubchem(folder, candidates: list[str], workers: int = 0, deadline: float | None = None) -> set[str]:
    """Candidates in the PubChem index by raw InChIKey14, or by matching key of a row sharing their heavy atom graph."""
    index = _INDEX.setdefault(str(folder), Index(folder))
    raw = {s: raw_key(s) for s in candidates}
    usable = [s for s in candidates if raw[s]]
    hit = found_mask(index, [raw[s] for s in usable], deadline=deadline) if usable else np.zeros(0, dtype=bool)
    known = {s for s, h in zip(usable, hit) if h}
    keys = match_keys(candidates, workers, deadline)
    skeletons = {}
    for smiles in candidates:
        formula, skeleton = smiles_formula(smiles), heavy_skeleton(smiles)
        if formula and skeleton:
            skeletons.setdefault(formula, set()).add(skeleton)
    jobs = [(str(folder), formula, sorted(found)) for formula, found in skeletons.items()]
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(workers, initializer=_init_worker) as pool:
            parts = pool_map(pool, _skeleton_rows, jobs, 4, deadline)
    else:
        parts = []
        for job in jobs:
            check_deadline(deadline, "in the skeleton scan")
            parts.append(_skeleton_rows(job))
    rows = sorted({row for part in parts for row in part})
    row_keys = {k for k in match_keys([s for _, s in rows], workers, deadline).values() if k}
    return known | {s for s in candidates if keys[s] in row_keys}


def filter_products(folder, products_by_molecule: dict, workers: int = 0, deadline: float | None = None) -> dict:
    """Per molecule: valid products absent from PubChem, one per matching key (fewest steps), with their key.
    Past `deadline` (time.time()) it raises TimeoutError."""
    everything = sorted({s for products in products_by_molecule.values() for s in products})
    if not everything:
        return {mid: {} for mid in products_by_molecule}
    keys = match_keys(everything, workers, deadline)
    known = known_in_pubchem(folder, everything, workers, deadline)
    out = {}
    for mid, products in products_by_molecule.items():
        by_key = {}
        for smiles, info in sorted(products.items()):
            key = keys[smiles]
            if key is None or smiles in known:
                continue
            if key not in by_key or info["steps"] < by_key[key][1]["steps"]:
                by_key[key] = (smiles, {**info, "key": key})
        out[mid] = dict(by_key.values())
    return out


# ------------------------------------------------------------------------------------------------------ merge

def combined(smiles, ice: dict, gl: dict):
    """ICEBERG + GLACIER score of a candidate, None unless both are finite."""
    values = []
    for scores in (ice, gl):
        try:
            value = float(scores.get(smiles))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        values.append(value)
    return values[0] + values[1]


def z_scores(values: list) -> list:
    """pandas z (ddof=1) over the scored values; None stays None; fewer than 2 scored or no spread gives 0."""
    xs = [v for v in values if v is not None]
    if len(xs) < 2:
        return [None if v is None else 0.0 for v in values]
    mean = sum(xs) / len(xs)
    spread = math.sqrt(sum((x - mean) ** 2 for x in xs) / (len(xs) - 1))
    if not spread > 0:
        return [None if v is None else 0.0 for v in values]
    return [None if v is None else (v - mean) / spread for v in values]


def insert_products(pool: list, pool_z: list, products: list, tier: bool, margin: float = MARGIN) -> list:
    """products: [(item, z)] best first. Each (at most MAX_INSERT) goes just above the first pool candidate it beats by
    `margin`; with the library tier only candidates of rank 3 or lower can be beaten. Unscored items never move."""
    first = PROTECTED_RANKS if tier else 0
    inserts, placed = {}, 0
    for item, z in products:
        if placed == MAX_INSERT or z is None:
            continue
        for index in range(first, len(pool)):
            if pool_z[index] is not None and z > pool_z[index] + margin:
                inserts.setdefault(index, []).append(item)
                placed += 1
                break
    merged = []
    for index, entry in enumerate(pool):
        merged.extend(inserts.get(index, []))
        merged.append(entry)
    return merged[:TOP]


def rank_products(pool_smiles: list, pool_keys: list, products: dict, ice: dict, gl: dict):
    """Common z scale of a molecule: z of the pool candidates, and the products absent from the pool, best first as
    [(smiles, z)] (unscored last, ties by seed cosine)."""
    in_list = set(pool_keys)
    candidates = [(s, i) for s, i in products.items() if i["key"] not in in_list]
    scores = [combined(s, ice, gl) for s in pool_smiles] + [combined(s, ice, gl) for s, _ in candidates]
    z = z_scores(scores)
    pool_z, product_z = z[:len(pool_smiles)], z[len(pool_smiles):]
    order = sorted(range(len(candidates)), key=lambda i: (product_z[i] is None, -(product_z[i] or 0.0), -candidates[i][1]["cosine"], i))
    return pool_z, [(candidates[i][0], product_z[i]) for i in order]


def merge_r3(pool_smiles: list, pool_keys: list, products: dict, ice: dict, gl: dict, tier: bool):
    """R3 on one molecule. products: {smiles: {"key", "cosine", ...}}. Returns (new list, inserted product SMILES)."""
    pool_z, ranked = rank_products(pool_smiles, pool_keys, products, ice, gl)
    merged = insert_products(list(pool_smiles), pool_z, ranked, tier)
    listed = set(pool_smiles)
    return merged, [s for s in merged if s not in listed]


def merge_r1(pool_smiles: list, pool_keys: list, products: dict, ice: dict, gl: dict, tier: bool = False):
    """R1 (T-064) on one molecule: the MAX_INSERT best products take the last ranks of the top 25 and the list above them is
    untouched, so ranks 1 to 20 never change. `tier` is accepted and ignored. Returns (new list, inserted product SMILES)."""
    _, ranked = rank_products(pool_smiles, pool_keys, products, ice, gl)
    taken = [smiles for smiles, _ in ranked[:MAX_INSERT]]
    return list(pool_smiles[:TOP - len(taken)]) + taken, taken


# ------------------------------------------------------------------------------------------------ analog seeds

class NoSpectra(Exception):
    """A molecule without a usable test spectrum (not an error of the code: nothing to do for it)."""


class AnalogSeeds:
    """Shifted modified cosine search of test molecules against the library (all train spectra).

    The test spectra are appended to the peak store and are never allowed as references. The test frame must come from
    sanitize_test_frame (one row per usable spectrum, float peak arrays, known ionization mode)."""

    def __init__(self, train_path, test_frame, structures, work_dir):
        import polars as pl
        from src import analogs, chem, spectra

        self.analogs = analogs
        train = pl.read_parquet(train_path, columns=["precursor_mz", "adduct", "ionization_mode", "inchikey14"])
        store = spectra.build_peak_store(Path(train_path), Path(work_dir))
        frame = test_frame.reset_index(drop=True)
        lengths = np.array([len(v) for v in frame["ms2_mzs"]], dtype=np.int64)
        t_offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        t_mz = np.concatenate([np.asarray(v, dtype=np.float64) for v in frame["ms2_mzs"]])
        t_int = np.concatenate([np.asarray(v, dtype=np.float64) for v in frame["ms2_normalized_intensities"]])
        t_precursor = frame["precursor_mz"].to_numpy(dtype=np.float64)
        c_mz, c_int, c_offsets = spectra.clean_batch(t_mz, t_int, t_offsets, t_precursor)
        self.usable = np.diff(c_offsets) > 0
        self.known_adduct = frame["adduct"].isin(list(chem.ADDUCTS)).to_numpy()
        self.n_train = len(store["offsets"]) - 1
        self.store = {"mz": np.concatenate([store["mz"], c_mz]), "intensity": np.concatenate([store["intensity"], c_int]),
                      "offsets": np.concatenate([store["offsets"], c_offsets[1:] + store["offsets"][-1]])}
        adduct = pl.concat([train["adduct"], pl.Series("adduct", frame["adduct"].tolist())])
        mode = pl.concat([train["ionization_mode"], pl.Series("ionization_mode", frame["ionization_mode"].tolist())])
        precursor = np.concatenate([train["precursor_mz"].to_numpy().astype(np.float64), t_precursor])
        self.neutral = analogs.neutral_masses(precursor, adduct, mode)
        positive = (mode == "positive").to_numpy()
        self.structure_of_row = np.concatenate([analogs.structure_rows(train["inchikey14"], structures), np.full(len(frame), -1, np.int64)])
        self.allowed = np.zeros(len(precursor), dtype=bool)
        self.allowed[: self.n_train] = True
        self.search = analogs.AnalogSearch(self.store, precursor, self.neutral, positive)
        self.smiles = structures["smiles"].to_list()
        self.rows_of = {}
        for mid, rows in frame.groupby("molecule_id", sort=False).indices.items():
            rows = np.array(rows, dtype=np.int64)
            self.rows_of[str(mid)] = (self.n_train + rows[self.usable[rows]], rows[self.usable[rows]])

    def has_spectra(self, mid: str) -> bool:
        return len(self.rows_of.get(mid, ((), ()))[0]) > 0

    def mass(self, mid: str) -> float:
        """Median neutral mass over the spectra of known adducts (all of them when none is known)."""
        if not self.has_spectra(mid):
            raise NoSpectra(mid)
        rows, local = self.rows_of[mid]
        known = self.known_adduct[local]
        mass = float(np.median(self.neutral[rows[known] if known.any() else rows]))
        if not MIN_PRECURSOR <= mass <= MAX_PRECURSOR:
            raise NoSpectra(f"{mid}: neutral mass {mass}")
        return mass

    def seeds(self, mid: str) -> list:
        """[(smiles, cosine)]: the 20 library structures with the largest cosine to any spectrum of the molecule."""
        if not self.has_spectra(mid):
            raise NoSpectra(mid)
        rows = self.rows_of[mid][0]
        found_rows, sims = self.search.search(rows, self.allowed)
        structures, values = self.analogs.strongest_analogs(found_rows.ravel(), sims.ravel(), self.structure_of_row)
        keep = structures >= 0
        order = np.argsort(-values[keep], kind="stable")[:SEEDS]
        return [(self.smiles[int(structures[keep][i])], float(values[keep][i])) for i in order]


# --------------------------------------------------------------------------------------------- test data guards

def spectrum_peaks(mzs, intensities):
    """Finite positive peaks of one spectrum as two float64 arrays, or None when nothing usable is left."""
    try:
        mz = np.asarray(mzs, dtype=np.float64).ravel()
        weight = np.asarray(intensities, dtype=np.float64).ravel()
    except (TypeError, ValueError):
        return None
    size = min(len(mz), len(weight))
    mz, weight = mz[:size], weight[:size]
    keep = np.isfinite(mz) & np.isfinite(weight) & (mz > 0) & (weight > 0)
    return (mz[keep], weight[keep]) if keep.any() else None


def derived_mode(mode, adduct) -> str | None:
    """positive or negative from the mode column, else from the sign of the adduct, else None."""
    if mode in ("positive", "negative"):
        return mode
    if isinstance(adduct, str):
        return "negative" if adduct.endswith("-") else "positive" if adduct.endswith("+") else None
    return None


def sanitize_test_frame(frame: "pd.DataFrame", ids=None, max_spectra: int = MAX_SPECTRA):
    """Test rows the products step can use, and a report of what was dropped.

    Assumptions of the step, each guarded here: molecule_id, ms2_mzs, ms2_normalized_intensities and precursor_mz exist
    (adduct and ionization_mode are optional); a spectrum has at least one finite positive peak with equal-length m/z
    and intensity lists; the precursor m/z is finite and within [MIN_PRECURSOR, MAX_PRECURSOR] (the bins of the analog
    search stop at 2500); the ionization mode is positive or negative, taken from the adduct when absent; an unknown or
    missing adduct is allowed (the neutral mass falls back to the default adduct of the mode); at most `max_spectra`
    spectra per molecule are kept, those with the most peaks first. Other columns pass through unchanged."""
    report = dict(rows_in=len(frame), dropped={}, unknown_adduct_rows=0, molecules_capped=0, adducts={})
    for column in ("molecule_id", "ms2_mzs", "ms2_normalized_intensities", "precursor_mz"):
        if column not in frame.columns:
            raise KeyError(f"test column missing: {column}")
    drop = report["dropped"]
    rows = []
    for record in frame.to_dict("records"):
        mid = record["molecule_id"]
        mid = None if mid is None or (isinstance(mid, float) and math.isnan(mid)) else str(mid).strip()
        if not mid or (ids is not None and mid not in ids):
            drop["no_molecule_or_not_requested"] = drop.get("no_molecule_or_not_requested", 0) + 1
            continue
        peaks = spectrum_peaks(record["ms2_mzs"], record["ms2_normalized_intensities"])
        if peaks is None:
            drop["no_usable_peaks"] = drop.get("no_usable_peaks", 0) + 1
            continue
        try:
            precursor = float(record["precursor_mz"])
        except (TypeError, ValueError):
            precursor = math.nan
        if not MIN_PRECURSOR <= precursor <= MAX_PRECURSOR:
            drop["precursor_out_of_range"] = drop.get("precursor_out_of_range", 0) + 1
            continue
        adduct = record.get("adduct")
        adduct = adduct if isinstance(adduct, str) else ""
        mode = derived_mode(record.get("ionization_mode"), adduct)
        if mode is None:
            drop["no_ionization_mode"] = drop.get("no_ionization_mode", 0) + 1
            continue
        rows.append({**record, "molecule_id": mid, "ms2_mzs": peaks[0], "ms2_normalized_intensities": peaks[1],
                     "precursor_mz": precursor, "adduct": adduct, "ionization_mode": mode})
    from src.chem import ADDUCTS

    for row in rows:
        report["adducts"][row["adduct"]] = report["adducts"].get(row["adduct"], 0) + 1
        report["unknown_adduct_rows"] += row["adduct"] not in ADDUCTS
    by_molecule = {}
    for row in rows:
        by_molecule.setdefault(row["molecule_id"], []).append(row)
    kept = []
    for mid, group in by_molecule.items():
        if len(group) > max_spectra:
            report["molecules_capped"] += 1
            group = sorted(group, key=lambda r: (-len(r["ms2_mzs"]), str(r.get("spectrum_id", ""))))[:max_spectra]
        kept.extend(group)
    columns = list(frame.columns) + [c for c in ("adduct", "ionization_mode") if c not in frame.columns]
    out = pd.DataFrame(kept, columns=columns) if kept else pd.DataFrame({c: [] for c in columns})
    report.update(rows_out=len(out), molecules=len(by_molecule))
    return out.reset_index(drop=True), report


# ------------------------------------------------------------------------------------------- run order and outcome

def priority_order(active: list, lib_max: dict, tier: float = LIBRARY_TIER):
    """Molecules with lib_max below the library tier first (lowest lib_max first), then the others (lowest first), then those
    with an unknown or invalid lib_max; ties keep the input order. Returns (order, priority molecules)."""
    def value(mid):
        try:
            number = float(lib_max[mid])
        except (KeyError, TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    known = [(value(mid), position, mid) for position, mid in enumerate(active) if value(mid) is not None]
    unknown = [mid for mid in active if value(mid) is None]
    low = [mid for number, _, mid in sorted(known) if number < tier]
    high = [mid for number, _, mid in sorted(known) if number >= tier]
    return low + high + unknown, (low if low else list(active))
