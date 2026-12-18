"""T-117 phase 2b: out-of-fold LightGBM lambdarank (FULL, SPEC, PRIOR) against the channel on the T-117 lists.

Folds: fold_identity of the query structure (the FPNet fold-safe folds). MRR@25 with exact tie expectation,
lists without the truth count 0. Writes data/processed/t117/{rank_results.json, oof_scores.parquet}.
With --data DIR it runs on another candidate folder (phase 1: data/processed/t116).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src import cvjoint_data as cj  # noqa: E402
from src import cvjoint_rank as cr  # noqa: E402

FEATURE_SETS = dict(full=cj.COMPUTABLE, spec=cr.SPEC, prior=cr.PRIOR)
KEEP = ["query", "key14", "is_truth", "fz"] + sorted(set(cj.COMPUTABLE) | set(cr.PRIOR))


def load(data: Path) -> pl.DataFrame:
    files = sorted(data.glob("candidates_*.parquet")) or [data / "candidates.parquet"]
    df = pl.concat([pl.read_parquet(f, columns=KEEP) for f in files])
    folds = pl.read_parquet(data / "queries.parquet", columns=["inchikey14", "fold_identity"])
    df = df.join(folds.rename({"inchikey14": "query", "fold_identity": "fold"}), on="query", how="left", maintain_order="left")
    assert df["fold"].null_count() == 0
    df = df.with_columns(pl.col(c).cast(pl.Float64) for c in sorted(set(cj.COMPUTABLE) | set(cr.PRIOR)))
    return cr.shuffle_within(df)


def main():
    import lightgbm
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/t117"))
    data = Path(ap.parse_args().data).resolve()
    t0 = time.time()
    df = load(data)
    rr = cr.list_rr(df, "chan").rename({"rr": "chan"})
    rr = rr.join(cr.list_rr(df, "fz").rename({"rr": "fpnet"}), on="query")
    rounds, scores = {}, {}
    for name, feats in FEATURE_SETS.items():
        s, rounds[name] = cr.oof_scores(df, feats)
        scores[name] = s
        rr = rr.join(cr.list_rr(df.with_columns(pl.Series("s", s)), "s").rename({"rr": name}), on="query")
        print(name, round(rr[name].mean(), 4), rounds[name], flush=True)
    methods = ["chan", "fpnet", "full", "spec", "prior"]
    table = cr.mrr_table(rr, cr.strata(df), methods)
    overall = {m: round(float(rr[m].mean()), 4) for m in methods}
    res = dict(
        data=str(data.relative_to(ROOT)), lists=rr.height, rows=df.height, lightgbm=lightgbm.__version__,
        params=cr.PARAMS, max_rounds=cr.MAX_ROUNDS, early_stop=cr.EARLY_STOP, feature_sets=FEATURE_SETS,
        best_rounds=rounds, mrr25=overall, criteria=cr.criteria(overall),
        table=table.with_columns(pl.col(m).round(4) for m in methods).to_dicts(), seconds=round(time.time() - t0, 1),
    )
    res["pass"] = all(res["criteria"].values())
    (data / "rank_results.json").write_text(json.dumps(res, indent=1))
    df.select("query", "key14", "is_truth", "fold").with_columns(
        pl.Series(f"oof_{k}", v) for k, v in scores.items()).write_parquet(data / "oof_scores.parquet")
    with pl.Config(tbl_rows=40, tbl_cols=10):
        print(table)
    print(json.dumps({k: res[k] for k in ["lists", "mrr25", "criteria", "pass", "best_rounds", "seconds"]}, indent=1))


if __name__ == "__main__":
    main()
