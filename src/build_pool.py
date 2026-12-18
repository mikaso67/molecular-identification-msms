"""Build the candidate pool: training structures plus COCONUT natural products.

Run from the project root: python -m src.build_pool
"""

from pathlib import Path

import polars as pl

PROCESSED = Path("data/processed")
COCONUT_CSV = Path("data/external/coconut/coconut_csv_lite-10-2026.csv")


def load_coconut(path: Path = COCONUT_CSV) -> pl.DataFrame:
    coconut = pl.read_csv(
        path,
        columns=["canonical_smiles", "standard_inchi_key", "molecular_formula", "exact_molecular_weight"],
        schema_overrides={"exact_molecular_weight": pl.Float64},
    )
    return (
        coconut.select(
            pl.col("standard_inchi_key").str.slice(0, 14).alias("inchikey14"),
            pl.col("canonical_smiles").alias("smiles"),
            pl.col("molecular_formula").alias("formula"),
            pl.col("exact_molecular_weight").alias("exact_mass"),
        )
        .drop_nulls()
        .unique("inchikey14", keep="first", maintain_order=True)
    )


def build_pool(train_structures: pl.DataFrame, coconut: pl.DataFrame) -> pl.DataFrame:
    """One row per structure key; the training SMILES wins when both sources have it."""
    train = train_structures.select("inchikey14", "smiles", "formula", "exact_mass").with_columns(in_train=pl.lit(True))
    coconut_keys = coconut["inchikey14"].implode()
    extra = coconut.filter(~pl.col("inchikey14").is_in(train["inchikey14"].implode())).with_columns(in_train=pl.lit(False))
    return (
        pl.concat([train, extra])
        .with_columns(in_coconut=pl.col("inchikey14").is_in(coconut_keys))
        .sort("exact_mass")
    )


if __name__ == "__main__":
    pool = build_pool(pl.read_parquet(PROCESSED / "train_structures.parquet"), load_coconut())
    pool.write_parquet(PROCESSED / "candidate_pool.parquet")
    print(pool.shape, pool.select(pl.col("in_train").sum(), pl.col("in_coconut").sum()).to_dicts())
