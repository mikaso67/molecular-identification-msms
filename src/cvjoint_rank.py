"""Out-of-fold LightGBM lambdarank on the CV-JOINT candidate lists (T-117).

Each list belongs to the identity fold of its query structure. The ranker of fold k is fitted on the lists of the
four other folds, so every structure is scored by a model that never saw it (and its FPNet features already come from
the fold-safe model that never saw it). Reciprocal ranks use the exact expectation over random tie breaks.
"""

import numpy as np
import polars as pl

SEED = 42
TOP = 25
SPEC = ["fzz", "fz_gap", "lfz_rank"]
PRIOR = ["pop", "ln", "isnp", "in_table", "in_tier", "np_coconut", "np_lotus", "np_npatlas"]
PARAMS = dict(
    objective="lambdarank", metric="ndcg", eval_at=[25], lambdarank_truncation_level=30,
    learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9,
    bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
    seed=SEED, deterministic=True, force_row_wise=True, num_threads=8, verbose=-1,
)
MAX_ROUNDS = 2000
EARLY_STOP = 100
INNER_VALID = 0.1


def expected_rr(score: np.ndarray, truth: np.ndarray, top: int = TOP) -> float:
    """Expected 1/rank of the truth under random tie breaks, 0 beyond top or without truth."""
    if not truth.any():
        return 0.0
    s = score[np.argmax(truth)]
    above = int((score > s).sum())
    ties = int((score == s).sum())
    ranks = np.arange(above + 1, above + ties + 1)
    return float(np.where(ranks <= top, 1.0 / ranks, 0.0).mean())


def list_rr(df: pl.DataFrame, score_col: str) -> pl.DataFrame:
    """One row per query: expected reciprocal rank of the truth by score_col (higher is better)."""
    rows = []
    for (q,), g in df.group_by(["query"], maintain_order=True):
        rows.append((q, expected_rr(g[score_col].to_numpy(), g["is_truth"].to_numpy())))
    return pl.DataFrame(rows, schema=["query", "rr"], orient="row")


def group_sizes(df: pl.DataFrame) -> np.ndarray:
    """Run lengths of consecutive equal queries; every query must form one contiguous block."""
    runs = df.select(pl.col("query").rle()).unnest("query")
    assert runs.height == df["query"].n_unique(), "query rows are not contiguous"
    return runs["len"].to_numpy()


def shuffle_within(df: pl.DataFrame, seed: int = SEED) -> pl.DataFrame:
    """Random row order inside each list (the truth is written first), queries kept contiguous."""
    r = np.random.default_rng(seed).random(df.height)
    return df.with_columns(pl.Series("_r", r)).sort(["query", "_r"]).drop("_r")


def with_truth(df: pl.DataFrame) -> pl.DataFrame:
    has = df.filter(pl.col("is_truth"))["query"].unique()
    return df.filter(pl.col("query").is_in(has.implode()))


def inner_split(df: pl.DataFrame, frac: float = INNER_VALID, seed: int = SEED) -> tuple[pl.DataFrame, pl.DataFrame]:
    queries = np.array(sorted(df["query"].unique().to_list()))
    rng = np.random.default_rng(seed)
    val = set(rng.choice(queries, int(round(frac * len(queries))), replace=False).tolist())
    is_val = pl.col("query").is_in(list(val))
    return df.filter(~is_val), df.filter(is_val)


def fit(train: pl.DataFrame, features: list[str]):
    """Lambdarank on lists that hold the truth; rounds chosen on an inner 10 % of the training queries."""
    import lightgbm as lgb
    fit_df, val_df = inner_split(with_truth(train))
    mk = lambda d: lgb.Dataset(d.select(features).to_numpy(), d["is_truth"].cast(pl.Int32).to_numpy(),
                               group=group_sizes(d), feature_name=features, free_raw_data=False)
    dtrain = mk(fit_df)
    dval = mk(val_df)
    return lgb.train(PARAMS, dtrain, MAX_ROUNDS, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False)])


def oof_scores(df: pl.DataFrame, features: list[str], fold_col: str = "fold") -> tuple[np.ndarray, dict]:
    """Score of every row by the ranker fitted without its fold; also the best iteration per fold."""
    out = np.full(df.height, np.nan)
    rounds = {}
    idx = df.with_row_index("_i")
    for k in sorted(df[fold_col].unique().to_list()):
        train = idx.filter(pl.col(fold_col) != k)
        test = idx.filter(pl.col(fold_col) == k)
        model = fit(train, features)
        rounds[int(k)] = int(model.best_iteration)
        out[test["_i"].to_numpy()] = model.predict(test.select(features).to_numpy(), num_iteration=model.best_iteration)
    assert not np.isnan(out).any()
    return out, rounds


def size_bin(n: int) -> str:
    return "2-49" if n < 50 else ("50-199" if n < 200 else "200 (cap)")


def strata(df: pl.DataFrame) -> pl.DataFrame:
    """Per query: fold, list size bin, truth status (absent / NP / not NP)."""
    agg = df.group_by("query", maintain_order=True).agg(
        pl.col("fold").first(), pl.len().alias("n"), pl.col("is_truth").any().alias("has"),
        (pl.col("is_truth") & (pl.col("isnp") > 0)).any().alias("truth_np"),
    )
    truth = pl.when(~pl.col("has")).then(pl.lit("absent")).when(pl.col("truth_np")).then(pl.lit("NP")).otherwise(pl.lit("not NP"))
    return agg.with_columns(truth.alias("truth"), pl.col("n").map_elements(size_bin, return_dtype=pl.String).alias("size"))


def mrr_table(rr: pl.DataFrame, st: pl.DataFrame, methods: list[str]) -> pl.DataFrame:
    """MRR@25 per method, global and per stratum; rr has one column per method."""
    d = rr.join(st, on="query")
    rows = [dict(stratum="all", n=d.height, **{m: d[m].mean() for m in methods})]
    for col in ["truth", "size", "fold"]:
        for (v,), g in d.group_by([col], maintain_order=True):
            rows.append(dict(stratum=f"{col}={v}", n=g.height, **{m: g[m].mean() for m in methods}))
    return pl.DataFrame(rows).sort("stratum")


def criteria(m: dict, margin: float = 0.02) -> dict:
    return dict(full_ge_chan_plus_margin=m["full"] >= m["chan"] + margin, spec_ge_chan=m["spec"] >= m["chan"],
                prior_lt_chan=m["prior"] < m["chan"])
