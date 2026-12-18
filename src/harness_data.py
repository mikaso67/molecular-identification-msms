"""Clean validation harness (T-076): molecule selection, fake test and removal sets.

The fake test is made of real train spectra of molecules that the fold-safe FPNet and the MassSpecGym-trained simulators
have not seen. The removal sets tell the shim what to hide from the libraries (c2) and from the candidate pools (c3).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SEED = 42
N_MOLECULES = 150
MAX_SPECTRA = 4
POOL_FLAGS = ("in_coconut", "in_bio", "in_pubchemlite")
TEST_COLUMNS = ["spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct",
                "ionization_mode", "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
                "collision_energy_orig_units"]


@dataclass
class Selection:
    table: pd.DataFrame
    removed_ik14: dict[str, list[str]]


def eligible(table: pd.DataFrame) -> pd.Series:
    """Not seen by the MassSpecGym-trained simulators, not in the external reference spectra, and present in every pool."""
    in_engine2_pools = table[list(POOL_FLAGS)].any(axis=1)
    return (~table.in_massspecgym & ~table.ext_reference_sid & table.in_pool_meta & table.in_pubchem_tier
            & in_engine2_pools & (table.n_spec >= 1) & table.match_key.notna())


def select(table: pd.DataFrame, n: int = N_MOLECULES, seed: int = SEED) -> pd.DataFrame:
    """Natural-product examples first, then the other natural products, one molecule per matching key, fixed seed."""
    pool = table[eligible(table)].drop_duplicates("match_key")
    order = pool.assign(rank=np.random.default_rng(seed).permutation(len(pool)))
    order = order.sort_values(["np_example", "rank"], ascending=[False, True])
    return order.head(n).drop(columns="rank").reset_index(drop=True)


def removed_ik14(chosen: pd.DataFrame, structs: pd.DataFrame) -> dict[str, list[str]]:
    """match_key -> every raw InChIKey14 standing for the molecule: its tautomers and the train structures sharing its key."""
    by_key = structs.groupby("key").inchikey14.apply(set).to_dict()
    out = {}
    for row in chosen.itertuples():
        same = set(row.taut_ik14) | by_key.get(row.key, set()) | {row.ik14}
        out[row.match_key] = sorted(same)
    return out


def spectra_of(train_path: str, ik14s: set[str]) -> pd.DataFrame:
    """All train spectra whose InChIKey14 is in the set (reads the file row group by row group)."""
    parts = []
    file = pq.ParquetFile(train_path)
    wanted = pa.array(sorted(ik14s))
    for group in range(file.num_row_groups):
        table = file.read_row_group(group, columns=["inchikey14"] + TEST_COLUMNS[1:])
        mask = pc.is_in(table.column("inchikey14"), value_set=wanted)
        if pc.any(mask).as_py():
            parts.append(table.filter(mask))
    return pa.concat_tables(parts).to_pandas()


def query_rows(spectra: pd.DataFrame, owner: dict[str, str], seed: int = SEED, cap: int = MAX_SPECTRA) -> pd.DataFrame:
    """At most `cap` spectra per molecule, drawn with a fixed seed; `owner` maps InChIKey14 to match_key."""
    spectra = spectra.assign(match_key=spectra.inchikey14.map(owner)).dropna(subset=["match_key"])
    rng = np.random.default_rng(seed)
    kept = []
    for _, group in spectra.groupby("match_key", sort=True):
        take = rng.permutation(len(group))[:cap]
        kept.append(group.iloc[np.sort(take)])
    return pd.concat(kept, ignore_index=True)


def new_ids(n: int, prefix: str, seed: int = SEED) -> list[str]:
    values = np.random.default_rng(seed).choice(16 ** 6, size=n, replace=False)
    return [f"{prefix}_{v:06x}" for v in values]


def fake_test(queries: pd.DataFrame, schema: pa.Schema) -> tuple[pa.Table, pd.DataFrame]:
    """Test table in the schema of the real test file, and the molecule table (id, match_key) in its order."""
    keys = sorted(queries.match_key.unique())
    ids = dict(zip(keys, new_ids(len(keys), "m")))
    sids = new_ids(len(queries), "s", seed=SEED + 1)
    frame = queries.assign(molecule_id=queries.match_key.map(ids), spectrum_id=sids)
    frame = frame.sort_values(["molecule_id", "spectrum_id"]).reset_index(drop=True)
    columns = [name for name in schema.names]
    table = pa.Table.from_pandas(frame[columns], schema=schema, preserve_index=False)
    return table, pd.DataFrame({"molecule_id": list(ids.values()), "match_key": keys}).sort_values("molecule_id").reset_index(drop=True)


def placeholder_sample(molecule_ids: list[str], placeholder: str = "CCO", length: int = 25) -> pd.DataFrame:
    return pd.DataFrame({"molecule_id": molecule_ids, "smiles": ";".join([placeholder] * length)})


def without_molecules(test: pa.Table, sample: pd.DataFrame, truth: pd.DataFrame, ids: list[str]):
    """Fake test, sample and truth without some molecules (those left with no candidate in a pool once their structure is removed)."""
    keep = pc.invert(pc.is_in(test.column("molecule_id"), value_set=pa.array(ids)))
    return test.filter(keep), sample[~sample.molecule_id.isin(ids)].reset_index(drop=True), truth[~truth.molecule_id.isin(ids)].reset_index(drop=True)
