"""Scoring of a harness run (T-076): MRR@25 on the tautomer-canonical InChIKey14, per condition, and the weighted score.

Self-contained (pandas and an injected key function) so that it can be written next to the notebook and run in the kernel.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

TOP_K = 25
WEIGHTS = {"c1": 0.10, "c2": 0.45, "c3": 0.45}
REFERENCE_SCORE = 0.472


def reciprocal_rank(truth_key: str, keys: list, k: int = TOP_K) -> float:
    for rank, key in enumerate(keys[:k], start=1):
        if key == truth_key:
            return 1.0 / rank
    return 0.0


def rank_of(truth_key: str, keys: list, k: int = TOP_K) -> int:
    for rank, key in enumerate(keys[:k], start=1):
        if key == truth_key:
            return rank
    return 0


def split_cell(cell: str) -> list:
    return [s.strip() for s in str(cell).split(";") if s.strip()]


def keys_of(smiles_lists: dict, key_fn, workers: int = 1) -> dict:
    """molecule_id -> list of keys, in list order (None for an unreadable SMILES)."""
    flat = [(mid, s) for mid, smiles in smiles_lists.items() for s in smiles]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            values = list(pool.map(key_fn, [s for _, s in flat], chunksize=64))
    else:
        values = [key_fn(s) for _, s in flat]
    out = {mid: [] for mid in smiles_lists}
    for (mid, _), key in zip(flat, values):
        out[mid].append(key)
    return out


def score(submission: pd.DataFrame, truth: pd.DataFrame, key_fn, workers: int = 1) -> pd.DataFrame:
    """One row per molecule: rank of the truth (0 = absent from the top 25) and its reciprocal rank."""
    lists = {r.molecule_id: split_cell(r.smiles) for r in submission.itertuples()}
    keys = keys_of({mid: lists.get(mid, []) for mid in truth.molecule_id}, key_fn, workers)
    rows = []
    for row in truth.itertuples():
        found = keys[row.molecule_id]
        rows.append(dict(molecule_id=row.molecule_id, group=getattr(row, "group", None) or ("np_example" if row.np_example else "other_np"), n_candidates=len(found),
                         rank=rank_of(row.match_key, found), rr=reciprocal_rank(row.match_key, found)))
    return pd.DataFrame(rows)


def summarize(per_molecule: pd.DataFrame) -> dict:
    by_group = per_molecule.groupby("group").rr.agg(["mean", "size"])
    return dict(mrr25=float(per_molecule.rr.mean()), top1=float((per_molecule["rank"] == 1).mean()),
                top25=float((per_molecule["rank"] > 0).mean()), molecules=int(len(per_molecule)),
                by_group={g: dict(mrr25=float(r["mean"]), molecules=int(r["size"])) for g, r in by_group.iterrows()})


def weighted(mrr: dict) -> float:
    return sum(WEIGHTS[c] * mrr[c] for c in WEIGHTS)


def leak_audit(truth: pd.DataFrame, lists: dict, key_fn, workers: int = 1) -> dict:
    """For each channel list (molecule_id -> SMILES list): number of molecules whose truth appears in it."""
    out = {}
    for channel, smiles_lists in lists.items():
        keys = keys_of({mid: smiles_lists.get(mid, []) for mid in truth.molecule_id}, key_fn, workers)
        hits = [mid for row in truth.itertuples() for mid in [row.molecule_id] if row.match_key in keys[mid]]
        out[channel] = dict(molecules_with_truth=len(hits), ids=sorted(hits))
    return out


def main(argv: list) -> None:
    submission_path, truth_path, key_module, out_path = argv[:4]
    sys.path.insert(0, key_module)
    from harness_shim import canonical_key

    submission = pd.read_csv(submission_path, dtype=str, keep_default_na=False)
    truth = pd.read_csv(truth_path)
    per_molecule = score(submission, truth, canonical_key, workers=4)
    per_molecule.to_csv(out_path + ".molecules.csv", index=False)
    json.dump(summarize(per_molecule), open(out_path, "w"), indent=1)
    if len(argv) > 4:
        audit = leak_audit(truth, json.load(open(argv[4])), canonical_key, workers=4)
        json.dump(audit, open(out_path + ".audit.json", "w"), indent=1)
    print(json.dumps(summarize(per_molecule)))


if __name__ == "__main__":
    main(sys.argv[1:])
