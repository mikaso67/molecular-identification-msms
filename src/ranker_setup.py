"""Data for the learned ranker: resources, training molecules and the three validation configurations."""

from pathlib import Path

import numpy as np
import polars as pl
import torch

from src.analogs import AnalogSearch, neutral_masses, pool_fingerprint_rows, structure_rows
from src.candidates import CandidatePool, molecule_masses
from src.fp_model import SpectrumMLP, create_train_val_splits, extract_metadata_features
from src.library_search import LibrarySearch, ReferenceIndex
from src.match_keys import KeyCache
from src.ranker import Resources, mean_fingerprint_probabilities, scenario_frame
from src.validation import hidden_structures, library_mask, training_mask

MAX_QUERIES = 16
RANKER_SPLIT = "ranker"
VALIDATION_CONFIGURATIONS = [("np", "class1"), ("np", "class2"), ("control", "class2")]
META_COLUMNS = ["inchikey14", "adduct", "precursor_mz", "ionization_mode", "instrument_type", "collision_energy_ev"]


class Setup:
    """Everything loaded once from data/processed: metadata, peaks, pool, fingerprints, searches, fingerprint model."""

    def __init__(self, root: Path, model_path: Path, device: str = "cpu"):
        processed = root / "data/processed"
        self.processed, self.device = processed, device
        self.meta = pl.read_parquet(root / "data/raw/train.parquet", columns=META_COLUMNS)
        self.structures = pl.read_parquet(processed / "train_structures.parquet")
        self.queries = pl.read_parquet(processed / "validation_queries.parquet")
        self.cache = KeyCache(processed / "match_key_cache.parquet")
        self.match_key_of = self.cache.mapping()
        pool_table = pl.read_parquet(processed / "candidate_pool.parquet")
        pool = CandidatePool(pool_table, key_cache=self.cache)
        ordered = pool_table.drop_nulls("exact_mass").sort("exact_mass", "inchikey14")
        self.store = {name: np.load(processed / f"peaks_{name}.npy", mmap_mode="r") for name in ("mz", "intensity", "offsets")}
        precursor = self.meta["precursor_mz"].to_numpy().astype(np.float64)
        neutral = neutral_masses(precursor, self.meta["adduct"], self.meta["ionization_mode"])
        self.positive = (self.meta["ionization_mode"] == "positive").to_numpy()
        structure_of_row = structure_rows(self.meta["inchikey14"], self.structures)
        assert (structure_of_row >= 0).all()
        self.resources = Resources(
            pool=pool, fp_rows=pool_fingerprint_rows(pool_table),
            pool_fps=np.load(processed / "pool_fps.npy", mmap_mode="r"), train_fps=np.load(processed / "train_fps.npy", mmap_mode="r"),
            structure_of_row=structure_of_row,
            library=LibrarySearch(self.store, ReferenceIndex(self.meta["inchikey14"], self.meta["ionization_mode"]), pool),
            analog=AnalogSearch(self.store, precursor, neutral, self.positive),
            match_key_of=self.match_key_of,
            formulas=ordered["formula"].to_numpy(),
        )
        self.model = SpectrumMLP()
        self.model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        self.validation_mask = training_mask(self.meta, self.queries, self.match_key_of)

    def truth_keys(self, molecule_ids) -> dict[str, str]:
        return {m: self.match_key_of[m] for m in molecule_ids}

    def training_queries(self) -> pl.DataFrame:
        """Query rows of the ranker: up to 16 spectra of each fingerprint hold-out structure (D-010), without the
        validation structures and without the structures whose matching key also appears among the fingerprint
        training rows (D-014). Columns: row_idx, split, molecule_id."""
        holdout = pl.read_parquet(self.processed / "fp_holdout_structures.parquet")["inchikey14"]
        train_rows, val_rows = create_train_val_splits(self.meta, self.queries, self.match_key_of)
        derived = set(self.meta["inchikey14"][val_rows].unique().to_list())
        assert derived == set(holdout.to_list()), "fp_holdout_structures.parquet differs from create_train_val_splits"
        trained_keys = {self.match_key_of[ik] for ik in self.meta["inchikey14"][train_rows].unique().to_list()}
        kept = [ik for ik in holdout if self.match_key_of[ik] not in trained_keys]
        rows = (
            self.meta.with_row_index("row_idx").filter(pl.col("inchikey14").is_in(pl.Series(kept, dtype=pl.String).implode()))
            .with_columns(pl.int_range(pl.len()).over("inchikey14").alias("order")).filter(pl.col("order") < MAX_QUERIES)
        )
        print(f"{len(holdout)} hold-out structures, {len(kept)} kept after D-014 ({len(holdout) - len(kept)} dropped)", flush=True)
        return rows.select("row_idx", pl.lit(RANKER_SPLIT).alias("split"), pl.col("inchikey14").alias("molecule_id"))

    def molecules_of(self, queries: pl.DataFrame, split: str) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
        """Molecules of a split with their median neutral mass, and their query rows."""
        part = queries.filter(pl.col("split") == split)
        spectra = part.join(self.meta.with_row_index("row_idx").select("row_idx", "adduct", "precursor_mz"), on="row_idx")
        molecules = molecule_masses(spectra).drop_nulls("mass").sort("molecule_id")
        rows = dict(part.group_by("molecule_id").agg(pl.col("row_idx").sort()).iter_rows())
        return molecules, {m: np.array(rows[m], np.int64) for m in molecules["molecule_id"]}

    def fingerprint_probabilities(self, rows_of: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        all_rows = np.concatenate(list(rows_of.values()))
        subset = extract_metadata_features(self.meta[all_rows])
        features = np.zeros((len(self.meta), subset.shape[1]), np.float32)
        features[all_rows] = subset
        return mean_fingerprint_probabilities(
            self.model, rows_of, self.store["offsets"], self.store["mz"], self.store["intensity"], features, self.device,
        )

    def frame(self, queries: pl.DataFrame, split: str, scenario: str, allowed: np.ndarray) -> pl.DataFrame:
        molecules, rows_of = self.molecules_of(queries, split)
        return scenario_frame(
            self.resources, molecules, rows_of, allowed, self.truth_keys(molecules["molecule_id"]),
            self.fingerprint_probabilities(rows_of), self.positive, scenario, split,
        )

    def validation_frame(self, split: str, scenario: str) -> pl.DataFrame:
        allowed = library_mask(self.meta, self.queries, split, scenario, self.match_key_of)
        return self.frame(self.queries, split, scenario, allowed)

    def training_builders(self, queries: pl.DataFrame) -> dict:
        """Builders of the training frames: class2 for every training structure; class1 for those that keep spectra outside the queries.
        Spectra of the validation structures stay hidden in both."""
        ranker = queries.filter(pl.col("split") == RANKER_SPLIT)
        hidden_rows = np.zeros(len(self.meta), bool)
        hidden_rows[ranker["row_idx"].to_numpy()] = True
        class1_mask = ~hidden_rows & self.validation_mask
        hidden = hidden_structures(ranker["molecule_id"].unique(), self.match_key_of)
        class2_mask = ~self.meta["inchikey14"].is_in(pl.Series(hidden, dtype=pl.String).implode()).to_numpy() & self.validation_mask
        total = self.meta.group_by("inchikey14").len()
        spare = ranker.group_by("molecule_id").len().join(total, left_on="molecule_id", right_on="inchikey14", suffix="_all")
        with_spare = spare.filter(pl.col("len_all") > pl.col("len"))["molecule_id"]
        print(f"ranker structures: {ranker['molecule_id'].n_unique()} for class2, {len(with_spare)} for class1", flush=True)
        class1_queries = ranker.filter(pl.col("molecule_id").is_in(with_spare.implode()))
        return {
            "class2": lambda: self.frame(queries, RANKER_SPLIT, "class2", class2_mask),
            "class1": lambda: self.frame(class1_queries, RANKER_SPLIT, "class1", class1_mask),
        }
