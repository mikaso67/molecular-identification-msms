"""Structure-dependent class 2 masks and leaderboard calibration.

Run with ``python -m src.hard_validation``. Only train metadata and processed
artifacts are read. Per-molecule checkpoints make interrupted runs resumable.
"""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange, set_num_threads

from src import analogs
from src.candidates import CandidatePool, molecule_masses
from src.inference import rank_with_analogs
from src.legacy import analogs_prefilter as legacy
from src.library_search import LibrarySearch, ReferenceIndex
from src.match_keys import KeyCache
from src.spectra import ENTROPY, TOLERANCE
from src.validation import library_mask

TAUS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6)
LEADERBOARD = {"v1": 0.187, "v2": 0.238}
POPCOUNT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


@njit(parallel=True, cache=True)
def truth_similarities(truth, fingerprints):
    """Float64 Tanimoto to every packed training fingerprint, in parquet order."""
    out = np.zeros(len(fingerprints), np.float64)
    for row in prange(len(fingerprints)):
        shared, union = 0, 0
        for byte in range(fingerprints.shape[1]):
            shared += POPCOUNT[truth[byte] & fingerprints[row, byte]]
            union += POPCOUNT[truth[byte] | fingerprints[row, byte]]
        if union:
            out[row] = shared / union
    return out


def hard_mask(base, structure_of_row, similarities, tau):
    """Class 2 plus truth-dependent hiding; tau=1 is exactly the base mask.

    The explicit endpoint keeps fingerprint collisions between distinct matching
    keys from altering the ordinary class 2 scenario. Other thresholds are inclusive.
    """
    if not 0 < tau <= 1:
        raise ValueError("tau must be in (0, 1]")
    if np.any(structure_of_row < 0) or np.any(structure_of_row >= len(similarities)):
        raise ValueError("every spectrum must map to a training structure")
    if tau == 1:
        return base.copy()
    return base & (similarities[structure_of_row] < tau)


def nearest_neighbor(similarities, visible_structures):
    """Nearest training relative after the split-wide matching-key class 2 mask."""
    values = similarities[visible_structures]
    return float(values.max()) if len(values) else None


def scaffold_mask(base, structure_of_row, scaffolds, truth_row):
    """Hide identical nonempty Bemis-Murcko scaffolds; keep acyclic relatives."""
    target = scaffolds[truth_row]
    if not target:
        return base.copy()
    return base & (scaffolds[structure_of_row] != target)


def training_scaffolds(structures, path):
    """Canonical non-stereo Murcko scaffolds in train_structures row order."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if path.exists():
        table = pl.read_parquet(path)
        if table["inchikey14"].to_list() != structures["inchikey14"].to_list():
            raise ValueError("scaffold cache row alignment differs")
        return table["scaffold"].to_numpy()
    RDLogger.DisableLog("rdApp.warning")
    labels = []
    start = time.perf_counter()
    for smiles in structures["smiles"]:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError("invalid training structure in scaffold computation")
        labels.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False))
    structures.select("inchikey14").with_columns(pl.Series("scaffold", labels)).write_parquet(path)
    print(f"Training scaffolds: {time.perf_counter() - start:.1f}s", flush=True)
    return np.array(labels, dtype=object)


@njit(cache=True)
def _many_exact(acc, allowed, lo, rows, mz, intensity, offsets, precursor, query, kept):
    """Shared bound scan and cosine evaluations across several reference masks."""
    count = allowed.shape[0]
    values = np.full((count, kept), -1.0, np.float32)
    found = np.full((count, kept), -1, np.int64)
    filled = np.zeros(count, np.int64)
    worst = np.zeros(count, np.int64)
    candidates = np.flatnonzero(acc > 0)
    order = candidates[np.argsort(-acc[candidates], kind="mergesort")]
    q_mz = mz[offsets[query]:offsets[query + 1]].astype(np.float64)
    q_int = intensity[offsets[query]:offsets[query + 1]]
    for j in order:
        possible = False
        bound = min(acc[j], 1.0) + analogs.BOUND_SLACK
        for s in range(count):
            if filled[s] < kept or bound >= values[s, worst[s]]:
                possible = True
        if not possible:
            break
        needed = False
        for s in range(count):
            if allowed[s, lo + j] and (filled[s] < kept or bound >= values[s, worst[s]]):
                needed = True
        if not needed:
            continue
        ref = rows[lo + j]
        value = np.float32(analogs.modified_cosine(
            q_mz, q_int, mz[offsets[ref]:offsets[ref + 1]].astype(np.float64),
            intensity[offsets[ref]:offsets[ref + 1]], precursor[query] - precursor[ref], TOLERANCE,
        ))
        if value <= 0:
            continue
        for s in range(count):
            if not allowed[s, lo + j]:
                continue
            if filled[s] < kept:
                slot = filled[s]
                filled[s] += 1
            elif value > values[s, worst[s]] or (value == values[s, worst[s]] and ref < found[s, worst[s]]):
                slot = worst[s]
            else:
                continue
            values[s, slot], found[s, slot] = value, ref
            worst[s] = analogs._worst_slot(values[s], found[s], filled[s])
    out = np.full((count, kept), -1, np.int64)
    sims = np.zeros((count, kept), np.float32)
    for s in range(count):
        by_row = np.argsort(found[s, :filled[s]], kind="mergesort")
        by_value = np.argsort(-values[s, :filled[s]][by_row], kind="mergesort")
        final = by_row[by_value]
        out[s, :filled[s]] = found[s, :filled[s]][final]
        sims[s, :filled[s]] = values[s, :filled[s]][final]
    return out, sims


@njit(parallel=True, cache=True)
def _search_many(q_rows, q_lo, q_hi, mz, intensity, offsets, precursor, rows,
                 allowed, d_start, d_position, d_value, l_start, l_position, l_value, kept):
    count = allowed.shape[0]
    out = np.full((count, len(q_rows), kept), -1, np.int64)
    sims = np.zeros((count, len(q_rows), kept), np.float32)
    for i in prange(len(q_rows)):
        query = q_rows[i]
        q_mz = mz[offsets[query]:offsets[query + 1]]
        q_int = intensity[offsets[query]:offsets[query + 1]]
        acc = np.zeros(q_hi[i] - q_lo[i], np.float32)
        analogs._accumulate(acc, q_lo[i], q_hi[i], d_start, d_position, d_value,
                            q_mz, q_int, precursor[query], False, TOLERANCE)
        analogs._accumulate(acc, q_lo[i], q_hi[i], l_start, l_position, l_value,
                            q_mz, q_int, precursor[query], True, TOLERANCE)
        found, values = _many_exact(acc, allowed, q_lo[i], rows, mz, intensity, offsets, precursor, query, kept)
        out[:, i, :], sims[:, i, :] = found, values
    return out, sims


def exact_scenarios(search, query_rows, masks, kept=analogs.KEPT):
    """Exact top-k under each mask, reusing bounds and exact spectral cosines."""
    out = np.full((len(masks), len(query_rows), kept), -1, np.int64)
    sims = np.zeros(out.shape, np.float32)
    for positive in (True, False):
        at = np.flatnonzero(search.positive[query_rows] == positive)
        if not len(at):
            continue
        block = search.block(positive)
        rows = query_rows[at]
        lo, hi = block.windows(search.neutral[rows])
        out[:, at, :], sims[:, at, :] = _search_many(
            rows, lo, hi, search.store["mz"], search.store["intensity"], search.store["offsets"],
            search.precursor, block.rows, np.stack([mask[block.rows] for mask in masks]),
            *block.direct, *block.loss, kept,
        )
    return out, sims


def reciprocal_rank(target, keys):
    keys = list(keys)[:25]
    return 1.0 / (keys.index(target) + 1) if target in keys else 0.0


def calibration_table(scores, class1, tolerance=0.01):
    """Expected scores, signed LB errors and an explicit joint-fit tolerance.

    Class 1 always comes from np (D-004), including control projections.
    """
    records = []
    for split, scenario in scores.select("split", "scenario").unique().sort("split", "scenario").iter_rows():
        part = scores.filter((pl.col("split") == split) & (pl.col("scenario") == scenario))
        result = {"split": split, "scenario": scenario}
        for method in ("v1", "v2", "v3"):
            score = part.filter(pl.col("method") == method)["mrr"].item()
            result[method] = 0.1 * class1[method] + 0.45 * score
        for method, lb in LEADERBOARD.items():
            result[f"{method}_error"] = result[method] - lb
        result["joint_fit"] = all(abs(result[f"{m}_error"]) <= tolerance for m in LEADERBOARD)
        result["tolerance"] = tolerance
        records.append(result)
    return pl.DataFrame(records)


class HardValidation:
    """Resources and resumable evaluations, without changing shared artifacts."""

    def __init__(self, root, output):
        self.root, self.output = Path(root), Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        processed = self.root / "data/processed"
        self.meta = pl.read_parquet(self.root / "data/raw/train.parquet", columns=[
            "inchikey14", "adduct", "precursor_mz", "ionization_mode",
        ])
        self.structures = pl.read_parquet(processed / "train_structures.parquet")
        self.queries = pl.read_parquet(processed / "validation_queries.parquet")
        key_path = self.output / "match_key_cache.parquet"
        if not key_path.exists():
            shutil.copy2(processed / "match_key_cache.parquet", key_path)
        self.cache = KeyCache(key_path, workers=0)
        self.cache.get_many(self.structures["inchikey14"], self.structures["smiles"])
        self.match_keys = self.cache.mapping()
        table = pl.read_parquet(processed / "candidate_pool.parquet")
        self.pool = CandidatePool(table, key_cache=self.cache)
        self.fp_rows = analogs.pool_fingerprint_rows(table)
        self.train_fps = np.load(processed / "train_fps.npy", mmap_mode="r")
        self.pool_fps = np.load(processed / "pool_fps.npy", mmap_mode="r")
        assert self.train_fps.shape == (len(self.structures), 256)
        self.structure_of_row = analogs.structure_rows(self.meta["inchikey14"], self.structures)
        assert np.all(self.structure_of_row >= 0)
        self.structure_index = dict(zip(self.structures["inchikey14"], range(len(self.structures))))
        self.store = {name: np.load(processed / f"peaks_{name}.npy", mmap_mode="r")
                      for name in ("mz", "intensity", "offsets")}
        self.library = LibrarySearch(self.store, ReferenceIndex(self.meta["inchikey14"], self.meta["ionization_mode"]), self.pool)
        precursor = self.meta["precursor_mz"].to_numpy().astype(np.float64)
        neutral = analogs.neutral_masses(precursor, self.meta["adduct"], self.meta["ionization_mode"])
        positive = (self.meta["ionization_mode"] == "positive").to_numpy()
        self.exact = analogs.AnalogSearch(self.store, precursor, neutral, positive)
        self.prefilter = legacy.AnalogSearch(self.store, precursor, neutral, positive)
        spectra = self.queries.join(self.meta.with_row_index("row_idx"), on="row_idx")
        self.molecules = molecule_masses(spectra).join(
            self.queries.select("molecule_id", "split").unique(), on="molecule_id",
        ).sort("split", "molecule_id")
        self.rows_of = {key: np.array(rows, np.int64) for key, rows in
                        self.queries.group_by("molecule_id").agg(pl.col("row_idx").sort()).iter_rows()}
        self.check_manifest(processed)

    def check_manifest(self, processed):
        inputs = [processed / name for name in (
            "train_structures.parquet", "candidate_pool.parquet", "train_fps.npy", "pool_fps.npy",
            "validation_queries.parquet", "peaks_mz.npy", "peaks_intensity.npy", "peaks_offsets.npy",
        )] + [self.root / "data/raw/train.parquet"]
        manifest = {str(path.relative_to(self.root)): [path.stat().st_size, path.stat().st_mtime_ns] for path in inputs}
        for path in (Path(__file__), Path(analogs.__file__), Path(legacy.__file__)):
            manifest[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["matching_keys"] = hashlib.sha256(json.dumps(
            sorted((ik, self.match_keys[ik]) for ik in self.structures["inchikey14"]),
        ).encode()).hexdigest()
        target = self.output / "manifest.json"
        if target.exists() and json.loads(target.read_text()) != manifest:
            raise ValueError("inputs or code changed; use a fresh output directory")
        target.write_text(json.dumps(manifest, indent=2))

    def analog_channel(self, window, rows, sims):
        return analogs.molecule_analog_scores(window, self.fp_rows, rows, sims,
                                             self.structure_of_row, self.pool_fps, self.train_fps)

    def verify_prefilter(self):
        """Reproduce every archived class 2 candidate score before calibration."""
        target = self.output / "prefilter_verification.json"
        if target.exists():
            report = json.loads(target.read_text())
            if not report["passed"]:
                raise ValueError("archived prefilter reproduction failed")
            return report
        reports = []
        for split in ("np", "control"):
            start = time.perf_counter()
            base = library_mask(self.meta, self.queries, split, "class2", self.match_keys)
            queries = self.queries.filter(pl.col("split") == split).sort("row_idx")
            query_rows = queries["row_idx"].to_numpy().astype(np.int64)
            refs, sims = self.prefilter.search(query_rows, base)
            positions = {int(row): at for at, row in enumerate(query_rows)}
            archived = pl.read_parquet(self.root / f"data/processed/channels/analog_{split}_class2_prefilter.parquet")
            parts = {mid[0]: part for mid, part in archived.group_by("molecule_id")}
            maximum, comparisons = 0.0, 0
            for mid, mass in self.molecules.filter(pl.col("split") == split).select("molecule_id", "mass").iter_rows():
                window = self.pool.window(mass)
                if not len(window):
                    continue
                at = [positions[int(row)] for row in self.rows_of[mid]]
                scores = self.analog_channel(window, refs[at], sims[at])
                part = parts[mid]
                if not np.array_equal(window, part["pool_idx"].to_numpy()):
                    raise ValueError(f"archived candidate alignment differs for {mid}")
                maximum = max(maximum, float(np.max(np.abs(scores - part["analog_score"].to_numpy()))))
                comparisons += len(scores)
            np.savez(self.output / f"prefilter_{split}_class2.npz", rows=query_rows, refs=refs, sims=sims)
            reports.append({"split": split, "candidate_scores": comparisons, "max_abs_error": maximum,
                            "seconds": time.perf_counter() - start})
            print("prefilter reproduction", reports[-1], flush=True)
        report = {"passed": all(r["max_abs_error"] <= 1e-6 for r in reports), "splits": reports}
        target.write_text(json.dumps(report, indent=2))
        if not report["passed"]:
            raise ValueError("archived prefilter reproduction failed; do not calibrate v2")
        return report

    def evaluate_molecule(self, mid, mass, names, masks, extra=None):
        start = time.perf_counter()
        unique_masks, groups = [], {}
        for name, mask in zip(names, masks):
            key = np.packbits(mask).tobytes()
            if key not in groups:
                groups[key] = (len(unique_masks), [])
                unique_masks.append(mask)
            groups[key][1].append(name)
        rows = self.rows_of[mid]
        window = self.pool.window(mass)
        ref_rows, exact_sims = exact_scenarios(self.exact, rows, unique_masks)
        records = []
        for at, aliases in groups.values():
            mask = unique_masks[at]
            library = self.library.candidate_scores(window, rows, mask, ENTROPY)
            legacy_rows, legacy_sims = self.prefilter.search(rows, mask)
            channels = {"v2": self.analog_channel(window, legacy_rows, legacy_sims),
                        "v3": self.analog_channel(window, ref_rows[at], exact_sims[at])}
            ranked = {"v1": self.library.rank_hybrid(mass, window, library)}
            ranked.update({method: rank_with_analogs(self.pool, mass, window, library, channel)
                           for method, channel in channels.items()})
            for method, indices in ranked.items():
                keys = self.pool.keys_of(indices).tolist()
                records.extend({"scenario": name, "method": method,
                                "rr": reciprocal_rank(self.match_keys[mid], keys), "keys": keys}
                               for name in aliases)
            for found in (legacy_rows, ref_rows[at]):
                present = found[found >= 0]
                if not np.all(mask[present]):
                    raise AssertionError("hidden reference returned")
        return {"molecule_id": mid, "records": records, "seconds": time.perf_counter() - start, **(extra or {})}

    def run_split(self, split):
        base = library_mask(self.meta, self.queries, split, "class2", self.match_keys)
        visible = np.unique(self.structure_of_row[base])
        scaffolds = training_scaffolds(self.structures, self.output / "scaffolds.parquet")
        part = self.molecules.filter(pl.col("split") == split)
        directory = self.output / split
        directory.mkdir(exist_ok=True)
        for number, (mid, mass) in enumerate(part.select("molecule_id", "mass").iter_rows(), 1):
            target = directory / f"{mid}.json"
            if target.exists():
                continue
            start = time.perf_counter()
            truth = self.train_fps[self.structure_index[mid]]
            sims = truth_similarities(truth, self.train_fps)
            masks = [hard_mask(base, self.structure_of_row, sims, tau) for tau in TAUS]
            names = [str(tau) for tau in TAUS] + ["scaffold"]
            masks.append(scaffold_mask(base, self.structure_of_row, scaffolds, self.structure_index[mid]))
            result = self.evaluate_molecule(mid, mass, names, masks, {
                "nearest_tanimoto": nearest_neighbor(sims, visible),
                "hidden_rows": {name: int((~mask).sum()) for name, mask in zip(names, masks)},
                "empty_scaffold": not bool(scaffolds[self.structure_index[mid]]),
                "neighbor_seconds": time.perf_counter() - start,
            })
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(result))
            temporary.replace(target)
            self.cache.flush()
            if number % 10 == 0 or number == 1:
                print(f"{split}: {number}/{len(part)}; last molecule {result['seconds']:.1f}s", flush=True)

    def run_class1(self):
        base = library_mask(self.meta, self.queries, "np", "class1", self.match_keys)
        directory = self.output / "class1"
        directory.mkdir(exist_ok=True)
        part = self.molecules.filter(pl.col("split") == "np")
        for number, (mid, mass) in enumerate(part.select("molecule_id", "mass").iter_rows(), 1):
            target = directory / f"{mid}.json"
            if not target.exists():
                result = self.evaluate_molecule(mid, mass, ["class1"], [base])
                target.write_text(json.dumps(result))
            if number % 50 == 0:
                print(f"np class1: {number}/{len(part)}", flush=True)

    def summarize(self):
        records, neighbors = [], []
        for split in ("np", "control"):
            paths = sorted((self.output / split).glob("*.json"))
            expected = self.molecules.filter(pl.col("split") == split).height
            if len(paths) != expected:
                raise ValueError(f"{split}: {len(paths)} of {expected} molecules complete")
            for path in paths:
                result = json.loads(path.read_text())
                neighbors.append({"split": split, "molecule_id": result["molecule_id"], "nearest_tanimoto": result["nearest_tanimoto"]})
                records.extend({"split": split, "molecule_id": result["molecule_id"], **record} for record in result["records"])
        frame = pl.DataFrame(records)
        frame.write_parquet(self.output / "per_molecule.parquet")
        neighbors = pl.DataFrame(neighbors)
        neighbors.write_parquet(self.output / "nearest_neighbors.parquet")
        scores = frame.group_by("split", "scenario", "method").agg(
            pl.len().alias("molecules"), pl.col("rr").mean().alias("mrr"),
            (pl.col("rr") == 1).mean().alias("top1"), (pl.col("rr") > 0).mean().alias("hit_at_25"),
        ).sort("split", "scenario", "method")
        scores.write_csv(self.output / "scores.csv")
        class1_records = [record for path in sorted((self.output / "class1").glob("*.json"))
                          for record in json.loads(path.read_text())["records"]]
        if len(class1_records) != 250 * 3:
            raise ValueError("class1 incomplete")
        class1 = {method: float(np.mean([r["rr"] for r in class1_records if r["method"] == method]))
                  for method in ("v1", "v2", "v3")}
        (self.output / "class1.json").write_text(json.dumps(class1, indent=2))
        for tolerance in (0.0005, 0.005, 0.01):
            calibration_table(scores, class1, tolerance).write_csv(self.output / f"calibration_{tolerance}.csv")
        return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("verify", "run", "summary"), default="run")
    args = parser.parse_args()
    set_num_threads(6)
    np.random.seed(42)
    output = args.output or args.root / "data/processed/hard_validation"
    start = time.perf_counter()
    run = HardValidation(args.root, output)
    try:
        run.verify_prefilter()
        if args.stage == "run":
            run.run_class1()
            run.run_split("np")
            run.run_split("control")
        if args.stage != "verify":
            print(run.summarize().write_csv())
    finally:
        run.cache.close()
        elapsed = time.perf_counter() - start
        with (output / "runs.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": args.stage, "seconds": elapsed}) + "\n")
        print(f"Elapsed: {elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
