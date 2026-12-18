"""T-037: hard negatives from PubChem mass windows, with Morgan fingerprints.

For every T-023 training or holdout structure: up to 32 isomers and 32 other members of its +-10 ppm window
of our PubChem index, never the truth, a tautomer of it, or a validation (np/control) matching key.
Stage `select` writes the choices, stage `fingerprint` writes bit and count fingerprints of the unique molecules.
"""

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from src import pubchem_index as pi
from src.match_keys import KeyCache
from src.metric import structure_key
from src.validation import hidden_structures

SEED = 42
WINDOW_PPM = 10.0
N_ISOMERS = 32
N_OTHERS = 32
MASS_TOL = 1e-4
FP_BITS = 2048
PACKED = FP_BITS // 8
CHUNK_ROWS = 1 << 18
MAX_BYTES = 20 * 10**9
DISK_MARGIN = 5 * 10**9
BATCH = 256
FP_BATCH = 1024
PROCESSED = ROOT / "data/processed"
INDEX_DIR = ROOT / "data/external/pubchem_own"
OUT_DIR = PROCESSED / "t037"
KIND_ISOMER, KIND_OTHER = 0, 1


@dataclass(frozen=True)
class Truth:
    ik14: bytes
    smiles: str
    mass: float
    key: str


@dataclass
class Blocked:
    """Validation structures that no negative may equal: plain keys, masses, and matching keys by InChI layer."""

    ik14: np.ndarray
    masses: np.ndarray
    by_layer: dict = field(default_factory=dict)
    keys: frozenset = frozenset()

    def near(self, mass):
        """Boolean array: the mass is within MASS_TOL of a blocked mass."""
        if len(self.masses) == 0:
            return np.zeros(np.shape(mass), dtype=bool)
        at = np.clip(np.searchsorted(self.masses, mass), 1, len(self.masses) - 1)
        gap = np.minimum(np.abs(mass - self.masses[at - 1]), np.abs(mass - self.masses[at]))
        return gap <= MASS_TOL


def connectivity_layer(mol):
    """(formula, heavy atom connectivity) from the InChI. Tautomers share it. None when InChI fails."""
    try:
        parts = Chem.MolToInchi(mol).split("/")
    except Exception:
        return None
    if len(parts) < 2:
        return None
    layer = next((p for p in parts[2:] if p.startswith("c")), "")
    return parts[1], layer


def parse(smiles):
    return Chem.MolFromSmiles(smiles) if smiles else None


def make_blocked(smiles, masses, ik14, keys):
    """Blocked set from the SMILES, masses, plain keys and matching keys of the validation structures."""
    blocked = Blocked(np.array(sorted(set(ik14)), dtype="S14"), np.sort(np.asarray(masses, dtype=np.float64)))
    blocked.keys = frozenset(keys)
    for text, key in zip(smiles, keys):
        mol = parse(text)
        layer = connectivity_layer(mol) if mol is not None else None
        if layer is not None:
            blocked.by_layer.setdefault(layer, set()).add(key)
    return blocked


def window_bounds(index, mass, ppm=WINDOW_PPM):
    delta = mass * ppm * 1e-6
    lo = int(np.searchsorted(index.mass, mass - delta, side="left"))
    hi = int(np.searchsorted(index.mass, mass + delta, side="right"))
    return lo, hi


def is_forbidden(mol, smiles, truth, truth_layer, blocked, suspect):
    """True when the candidate has the matching key of the truth or of a validation structure.

    Equal matching keys imply equal formula and connectivity, so the 35 ms key is computed only when the
    candidate shares its InChI layer with the truth or a blocked structure."""
    if not suspect:
        return False
    layer = connectivity_layer(mol)
    if layer is None:
        return structure_key(smiles) in blocked.keys | {truth.key}
    keys = set(blocked.by_layer.get(layer, ()))
    if layer == truth_layer:
        keys.add(truth.key)
    return bool(keys) and structure_key(smiles) in keys


def draw(index, rows, near, quota, accept):
    """First `quota` rows, in the given random order, that parse and pass `accept(mol, smiles, near)`."""
    chosen = []
    for row, is_near in zip(rows, near):
        if len(chosen) == quota:
            break
        smiles = index.smiles_at(int(row))
        mol = parse(smiles)
        if mol is not None and accept(mol, smiles, bool(is_near)):
            chosen.append(int(row))
    return chosen


def select_negatives(index, truth, blocked, rng, n_isomers=N_ISOMERS, n_others=N_OTHERS):
    """Index rows of the isomers and of the other window members chosen for one truth.

    Returns (isomer rows, other rows, window size) or None when the truth SMILES does not parse."""
    truth_mol = parse(truth.smiles)
    if truth_mol is None:
        return None
    formula = rdMolDescriptors.CalcMolFormula(truth_mol)
    truth_layer = connectivity_layer(truth_mol)
    lo, hi = window_bounds(index, truth.mass)
    rows = np.arange(lo, hi)
    mass = np.asarray(index.mass[lo:hi])
    ik = np.asarray(index.ik14[lo:hi])
    near = blocked.near(mass)
    drop = (ik == truth.ik14) | (near & np.isin(ik, blocked.ik14))
    rows, mass, near = rows[~drop], mass[~drop], near[~drop]
    same = np.abs(mass - truth.mass) <= MASS_TOL

    def accept_isomer(mol, smiles, is_near):
        if rdMolDescriptors.CalcMolFormula(mol) != formula:
            return False
        return not is_forbidden(mol, smiles, truth, truth_layer, blocked, True)

    def accept_other(mol, smiles, is_near):
        return not is_forbidden(mol, smiles, truth, truth_layer, blocked, is_near)

    order = rng.permutation(int(same.sum()))
    isomers = draw(index, rows[same][order], near[same][order], n_isomers, accept_isomer)
    order = rng.permutation(int((~same).sum()))
    others = draw(index, rows[~same][order], near[~same][order], n_others, accept_other)
    return isomers, others, hi - lo


def structure_rng(position):
    return np.random.default_rng([SEED, position])


_WORKER = {}


def _start_select(blocked):
    RDLogger.DisableLog("rdApp.*")
    _WORKER["index"] = pi.load_index(INDEX_DIR)
    _WORKER["blocked"] = blocked


def _select_batch(batch):
    out = []
    for position, ik14, smiles, mass, key in batch:
        truth = Truth(ik14.encode(), smiles, mass, key or structure_key(smiles))
        found = select_negatives(_WORKER["index"], truth, _WORKER["blocked"], structure_rng(position))
        out.append((position, found))
    return out


def load_structures():
    """Train then holdout structures of T-023 with SMILES, mass and matching key."""
    splits = np.load(PROCESSED / "t023_splits.npz", allow_pickle=True)
    wanted = np.concatenate([splits["train_struct_iks"], splits["val_struct_iks"]])
    flag = np.concatenate([np.zeros(len(splits["train_struct_iks"]), np.uint8), np.ones(len(splits["val_struct_iks"]), np.uint8)])
    table = pl.read_parquet(PROCESSED / "train_structures.parquet").unique("inchikey14")
    table = pl.DataFrame({"inchikey14": wanted}).join(table, on="inchikey14", how="left", maintain_order="left")
    keys = KeyCache(PROCESSED / "match_key_cache.parquet", workers=0).mapping()
    table = table.with_columns(pl.col("inchikey14").replace_strict(keys, default=None).alias("key"))
    return table.with_columns(pl.Series("split", flag), pl.int_range(pl.len()).alias("position")), keys


def validation_blocked(structures, keys):
    queries = pl.read_parquet(PROCESSED / "validation_queries.parquet")
    ids = queries["molecule_id"].unique().to_list()
    hidden = hidden_structures(ids, keys)
    table = pl.read_parquet(PROCESSED / "train_structures.parquet").filter(pl.col("inchikey14").is_in(hidden))
    matching = [keys.get(ik, ik) for ik in table["inchikey14"]]
    return make_blocked(table["smiles"], table["exact_mass"], table["inchikey14"], matching)


def check_disk(path, planned_bytes):
    free = shutil.disk_usage(path).free
    if free < planned_bytes + DISK_MARGIN:
        raise RuntimeError(f"{free / 1e9:.1f} GB free, need {(planned_bytes + DISK_MARGIN) / 1e9:.1f} GB")
    return free


def check_written(total_bytes):
    if total_bytes > MAX_BYTES:
        raise RuntimeError(f"output is {total_bytes / 1e9:.1f} GB, above the {MAX_BYTES / 1e9:.0f} GB limit")
    return total_bytes


def run_select(limit=None, workers=6):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.time()
    structures, keys = load_structures()
    if limit:
        structures = structures.sample(limit, seed=SEED).sort("position")
    blocked = validation_blocked(structures, keys)
    print(f"{len(structures)} structures, blocked: {len(blocked.ik14)} keys, {len(blocked.by_layer)} layers", flush=True)
    positions = structures["position"].to_list()
    rows = list(zip(positions, structures["inchikey14"], structures["smiles"], structures["exact_mass"], structures["key"]))
    batches = [rows[i : i + BATCH] for i in range(0, len(rows), BATCH)]
    results = {}
    with ProcessPoolExecutor(workers, initializer=_start_select, initargs=(blocked,)) as pool:
        for number, part in enumerate(pool.map(_select_batch, batches), 1):
            results.update(part)
            if number % 20 == 0:
                print(f"  {number * BATCH} structures, {time.time() - start:.0f} s", flush=True)
    save_selection(structures, positions, results, time.time() - start)


def save_selection(structures, positions, results, seconds):
    keep = [p for p in positions if results[p] is not None and (results[p][0] or results[p][1])]
    sub = structures.filter(pl.col("position").is_in(keep))
    rows, kinds, counts = [], [], []
    for position in sub["position"]:
        isomers, others, _ = results[position]
        rows += isomers + others
        kinds += [KIND_ISOMER] * len(isomers) + [KIND_OTHER] * len(others)
        counts.append(len(isomers) + len(others))
    window = [results[p][2] for p in sub["position"]]
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    np.savez(
        OUT_DIR / "selection.npz",
        ik14=sub["inchikey14"].to_numpy().astype("S14"),
        split=sub["split"].to_numpy(),
        n_window=np.array(window, dtype=np.int64),
        n_isomers=np.array([len(results[p][0]) for p in sub["position"]], dtype=np.int64),
        offsets=offsets,
        index_rows=np.array(rows, dtype=np.int64),
        kinds=np.array(kinds, dtype=np.uint8),
    )
    unparsable = sum(1 for p in positions if results[p] is None)
    n_unique = len(np.unique(rows))
    print(
        f"selected {len(sub)} structures (unparsable truth {unparsable}), {len(rows)} negatives, "
        f"{n_unique} unique, {seconds:.0f} s",
        flush=True,
    )
    print(f"fingerprint table: {len(sub) + n_unique} rows", flush=True)


def fingerprint_smiles(smiles, generator):
    """Packed bits (n, 256) and count fingerprints (n, 2048), counts clipped at 255. Raises on a bad SMILES."""
    bits = np.zeros((len(smiles), PACKED), dtype=np.uint8)
    counts = np.zeros((len(smiles), FP_BITS), dtype=np.uint8)
    for position, text in enumerate(smiles):
        mol = parse(text)
        if mol is None:
            raise ValueError(f"cannot parse {text}")
        bits[position] = np.packbits(generator.GetFingerprintAsNumPy(mol).astype(np.uint8))
        counts[position] = np.minimum(generator.GetCountFingerprintAsNumPy(mol), 255)
    return bits, counts


def to_sparse(counts):
    """Row lengths, bit indices (uint16) and counts (uint8) of the non zero entries of dense count fingerprints."""
    rows, bits = np.nonzero(counts)
    return np.bincount(rows, minlength=len(counts)).astype(np.int32), bits.astype(np.uint16), counts[rows, bits]


def _fingerprint_batch(smiles):
    if "generator" not in _WORKER:
        RDLogger.DisableLog("rdApp.*")
        _WORKER["generator"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    return to_sparse(fingerprint_smiles(smiles, _WORKER["generator"])[1])


def write_chunk(folder, chunk, parts):
    """Write one chunk of sparse rows: ptr (rows + 1, int64), idx (uint16), cnt (uint8). Returns the bytes written."""
    lengths = np.concatenate([part[0] for part in parts])
    ptr = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    arrays = {"ptr": ptr, "idx": np.concatenate([part[1] for part in parts]), "cnt": np.concatenate([part[2] for part in parts])}
    for name, values in arrays.items():
        np.save(Path(folder) / f"{name}_{chunk:03d}.npy", values)
    return sum(values.nbytes for values in arrays.values())


class SparseStore:
    """Memory mapped sparse fingerprints; `dense` rebuilds the dense vectors of a batch of table rows."""

    def __init__(self, folder, chunk_rows=CHUNK_ROWS):
        self.folder, self.chunk_rows = Path(folder), chunk_rows
        count = len(list(self.folder.glob("ptr_*.npy")))
        self.chunks = [
            tuple(np.load(self.folder / f"{name}_{number:03d}.npy", mmap_mode="r") for name in ("ptr", "idx", "cnt"))
            for number in range(count)
        ]

    def __len__(self):
        return sum(len(chunk[0]) - 1 for chunk in self.chunks)

    def dense(self, rows, bits=False):
        """(len(rows), 2048) uint8: counts clipped at 255, or 0/1 bits when `bits` is true."""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.zeros((len(rows), FP_BITS), dtype=np.uint8)
        which = rows // self.chunk_rows
        for number in np.unique(which):
            pick = np.flatnonzero(which == number)
            ptr, idx, cnt = self.chunks[number]
            local = rows[pick] - number * self.chunk_rows
            low, lengths = np.asarray(ptr[local]), np.asarray(ptr[local + 1]) - np.asarray(ptr[local])
            ends = np.cumsum(lengths)
            flat = np.repeat(low - ends + lengths, lengths) + np.arange(ends[-1] if len(ends) else 0)
            out[np.repeat(pick, lengths), np.asarray(idx[flat])] = 1 if bits else np.asarray(cnt[flat])
        return out


def table_smiles(index, truth_smiles, unique_rows):
    for text in truth_smiles:
        yield text
    for row in unique_rows:
        yield index.smiles_at(int(row))


def run_fingerprint(workers=6):
    start = time.time()
    with np.load(OUT_DIR / "selection.npz") as stored:
        chosen = {name: stored[name] for name in stored.files}
    unique_rows = np.unique(chosen["index_rows"])
    n_truth = len(chosen["ik14"])
    n_rows = n_truth + len(unique_rows)
    check_disk(OUT_DIR, MAX_BYTES)
    structures = pl.read_parquet(PROCESSED / "train_structures.parquet").unique("inchikey14")
    truth_smiles = pl.DataFrame({"inchikey14": chosen["ik14"].astype(str)}).join(structures, on="inchikey14", how="left", maintain_order="left")["smiles"]
    index = pi.load_index(INDEX_DIR)
    smiles = table_smiles(index, truth_smiles, unique_rows)
    written = 0
    with ProcessPoolExecutor(workers) as pool:
        for chunk, first in enumerate(range(0, n_rows, CHUNK_ROWS)):
            size = min(CHUNK_ROWS, n_rows - first)
            texts = [next(smiles) for _ in range(size)]
            parts = list(pool.map(_fingerprint_batch, [texts[i : i + FP_BATCH] for i in range(0, size, FP_BATCH)]))
            written = check_written(written + write_chunk(OUT_DIR, chunk, parts))
            print(f"  chunk {chunk}: {first + size}/{n_rows} rows, {written / 1e9:.2f} GB, {time.time() - start:.0f} s", flush=True)
    write_index(chunk_count=chunk + 1, chosen=chosen, unique_rows=unique_rows, index=index, seconds=time.time() - start, fp_bytes=written)


def write_index(chunk_count, chosen, unique_rows, index, seconds, fp_bytes):
    n_truth = len(chosen["ik14"])
    table_rows = n_truth + np.searchsorted(unique_rows, chosen["index_rows"])
    np.savez(
        OUT_DIR / "structures.npz",
        ik14=chosen["ik14"],
        split=chosen["split"],
        truth_row=np.arange(n_truth, dtype=np.int64),
        neg_offsets=chosen["offsets"],
        neg_rows=table_rows.astype(np.int64),
        neg_kind=chosen["kinds"],
        n_window=chosen["n_window"],
        n_isomers=chosen["n_isomers"],
    )
    np.savez(
        OUT_DIR / "molecules.npz",
        index_row=np.concatenate([np.full(n_truth, -1, np.int64), unique_rows]),
        cid=np.concatenate([np.zeros(n_truth, np.uint32), np.asarray(index.cid[unique_rows])]),
    )
    size = sum(f.stat().st_size for f in OUT_DIR.iterdir())
    manifest = {
        "seed": SEED, "structures": n_truth, "negatives": int(len(chosen["index_rows"])),
        "unique_negatives": int(len(unique_rows)), "rows": int(n_truth + len(unique_rows)),
        "chunk_rows": CHUNK_ROWS, "chunks": chunk_count, "fingerprint_bytes": int(fp_bytes), "folder_bytes": size,
        "seconds": seconds,
        "files": "ptr_NNN.npy (rows + 1) int64 offsets, idx_NNN.npy uint16 bit indices, cnt_NNN.npy uint8 counts clipped at 255; "
        "bits are the indices, SparseStore(folder).dense(rows, bits=False) rebuilds the (n, 2048) vectors",
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(manifest, flush=True)


def audit_structure(task):
    """Full matching keys of every negative of one structure, compared with the truth and the blocked keys."""
    truth_smiles, truth_key, rows, kinds, blocked_keys = task
    index = _WORKER["index"]
    formula = rdMolDescriptors.CalcMolFormula(parse(truth_smiles))
    bad = {"truth_key": 0, "blocked_key": 0, "isomer_formula": 0, "other_formula": 0}
    for row, kind in zip(rows, kinds):
        smiles = index.smiles_at(int(row))
        key = structure_key(smiles)
        bad["truth_key"] += key == truth_key
        bad["blocked_key"] += key in blocked_keys
        same = rdMolDescriptors.CalcMolFormula(parse(smiles)) == formula
        bad["isomer_formula"] += kind == KIND_ISOMER and not same
        bad["other_formula"] += kind == KIND_OTHER and same
    return len(rows), bad


def run_audit(count=100, workers=6):
    """Recompute the full tautomer matching key of every negative of a random sample of structures."""
    structures, keys = load_structures()
    blocked = validation_blocked(structures, keys)
    with np.load(OUT_DIR / "selection.npz") as stored:
        chosen = {name: stored[name] for name in stored.files}
    lookup = dict(zip(structures["inchikey14"], zip(structures["smiles"], structures["key"])))
    picks = np.random.default_rng(SEED).choice(len(chosen["ik14"]), min(count, len(chosen["ik14"])), replace=False)
    tasks = []
    for number in picks:
        smiles, key = lookup[chosen["ik14"][number].decode()]
        low, high = chosen["offsets"][number], chosen["offsets"][number + 1]
        tasks.append((smiles, key or structure_key(smiles), chosen["index_rows"][low:high], chosen["kinds"][low:high], blocked.keys))
    total, bad = 0, {}
    with ProcessPoolExecutor(workers, initializer=_start_select, initargs=(blocked,)) as pool:
        for n, counts in pool.map(audit_structure, tasks):
            total += n
            bad = {name: bad.get(name, 0) + value for name, value in counts.items()}
    print(f"audit of {len(tasks)} structures, {total} negatives: violations {bad}", flush=True)
    return total, bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["select", "fingerprint", "audit"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.stage == "select":
        run_select(args.limit, args.workers)
    elif args.stage == "audit":
        run_audit(args.limit or 100, args.workers)
    else:
        run_fingerprint(args.workers)


if __name__ == "__main__":
    main()
