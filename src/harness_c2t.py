"""Condition c2t of the validation harness (T-087): the bench molecules are no longer train structures anywhere.

c2 removes the spectra of the bench molecules from every library. The main pool (train structures U COCONUT) and its popularity table
still list them as train structures, which a class-2 molecule of the real test is not. c2t keeps a bench molecule in the pool only when
COCONUT lists it (as a COCONUT row, without its train link) and takes it out of the pool and of the popularity table otherwise, so that it is
left to the PubChem tier. Self-contained (numpy, pandas) so that the same source runs inside a Kaggle notebook cell.

src of a pool row (ahmedberatozer/casmi26-v2-pool): 1 train only, 2 COCONUT only, 3 both.
"""

import numpy as np

TRAIN_ONLY, COCONUT_ONLY, BOTH = 1, 2, 3
SENTINEL = "C2T{:011d}"


def convert_pool_meta(meta, keys):
    """Pool table for c2t: rows of the given keys with src 3 become COCONUT rows without train link; rows with src 1 get a sentinel key.
    Returns (table, info); info['hidden_keys'] are the sentinels, info['kept'] / info['gone'] the original keys of the two kinds."""
    out = meta.copy()
    hit = out["key"].isin(set(keys))
    both = hit & (out["src"] == BOTH)
    train_only = hit & (out["src"] == TRAIN_ONLY)
    out.loc[both, "src"] = COCONUT_ONLY
    out.loc[both, "train_sid"] = -1
    sentinels = [SENTINEL.format(int(pid)) for pid in out.loc[train_only, "pid"]]
    kept = set(meta.loc[both, "key"])
    gone = set(meta.loc[train_only, "key"]) - kept
    out.loc[train_only, "key"] = sentinels
    return out, dict(coconut_rows=int(both.sum()), removed_rows=int(train_only.sum()), hidden_keys=sentinels, kept=sorted(kept), gone=sorted(gone))


def drop_popularity_rows(table, keys, columns=("inchikey14", "key")):
    """Popularity table without the rows of the given keys (the table lists the pool structures only)."""
    mask = np.zeros(len(table), bool)
    for column in columns:
        if column in table.columns:
            mask |= table[column].isin(set(keys)).to_numpy()
    return table.loc[~mask], int(mask.sum())
