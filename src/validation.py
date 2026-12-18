"""Validation sets and the masks that simulate the three novelty classes.

np:       the 250 enveda-np-examples structures, closest to the test set.
control:  2000 enveda-180 structures, a larger and more stable check; each keeps
          its first 16 spectra in file order.

Scenario class1: only the query spectra are hidden, the structure keeps its
other spectra in the reference library.
Scenario class2: every spectrum of every validation structure is hidden, but
the structures stay in the candidate pool.
Class 3 (structure absent from the pool) scores 0 for any retrieval method.
"""

from collections.abc import Mapping

import numpy as np
import polars as pl

SEED = 42
NP_LIBRARY = "enveda-np-examples"
CONTROL_LIBRARY = "enveda-180"
CONTROL_SIZE = 2000
MAX_SPECTRA_PER_MOLECULE = 16

# share of the hidden test assumed in each class: about 10% class 1, the rest split evenly
CLASS_WEIGHTS = {"class1": 0.10, "class2": 0.45, "class3": 0.45}


def build_queries(meta: pl.DataFrame, seed: int = SEED) -> pl.DataFrame:
    """One row per query spectrum: row_idx, split, molecule_id (inchikey14)."""
    meta = meta.with_row_index("row_idx")
    np_rows = meta.filter(pl.col("ingest_lib") == NP_LIBRARY)
    np_keys = np_rows["inchikey14"].unique()

    control_pool = (
        meta.filter((pl.col("ingest_lib") == CONTROL_LIBRARY) & ~pl.col("inchikey14").is_in(np_keys.implode()))
        ["inchikey14"].unique().sort()
    )
    rng = np.random.default_rng(seed)
    control_keys = pl.Series(rng.choice(control_pool.to_numpy(), CONTROL_SIZE, replace=False))
    control_rows = (
        meta.filter((pl.col("ingest_lib") == CONTROL_LIBRARY) & pl.col("inchikey14").is_in(control_keys.implode()))
        .with_columns(pl.int_range(pl.len()).over("inchikey14").alias("order"))
        .filter(pl.col("order") < MAX_SPECTRA_PER_MOLECULE)
        .drop("order")
    )
    return pl.concat([
        np_rows.select("row_idx", pl.lit("np").alias("split"), pl.col("inchikey14").alias("molecule_id")),
        control_rows.select("row_idx", pl.lit("control").alias("split"), pl.col("inchikey14").alias("molecule_id")),
    ])


def hidden_structures(molecule_ids, match_key_of: Mapping[str, str] | None) -> list[str]:
    """Raw inchikey14 to hide: the validation structures and every structure sharing their matching key."""
    ids = set(molecule_ids)
    if match_key_of is None:
        return list(ids)
    keys = {match_key_of.get(mid, mid) for mid in ids}
    return list(ids | {ik for ik, key in match_key_of.items() if key in keys})


def library_mask(
    meta: pl.DataFrame, queries: pl.DataFrame, split: str, scenario: str,
    match_key_of: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Boolean array over train rows: True if the row may be used as reference data.

    match_key_of (inchikey14 -> matching key) makes class 2 hide the tautomers of the
    validation structures too; without it only the raw inchikey14 is hidden.
    """
    split_queries = queries.filter(pl.col("split") == split)
    if scenario == "class1":
        hidden = np.zeros(len(meta), dtype=bool)
        hidden[split_queries["row_idx"].to_numpy()] = True
        return ~hidden
    if scenario == "class2":
        hidden = hidden_structures(split_queries["molecule_id"].unique(), match_key_of)
        return ~meta["inchikey14"].is_in(pl.Series(hidden, dtype=pl.String).implode()).to_numpy()
    raise ValueError(f"unknown scenario {scenario}")


def training_mask(meta: pl.DataFrame, queries: pl.DataFrame, match_key_of: Mapping[str, str] | None = None) -> np.ndarray:
    """Rows any trained model may see: no spectrum of any validation structure or of its tautomers."""
    hidden = hidden_structures(queries["molecule_id"].unique(), match_key_of)
    return ~meta["inchikey14"].is_in(pl.Series(hidden, dtype=pl.String).implode()).to_numpy()


def weighted_score(scores: dict[str, float]) -> float:
    """Expected test MRR from per-class scores; class 3 is 0 unless provided."""
    return sum(weight * scores.get(name, 0.0) for name, weight in CLASS_WEIGHTS.items())
