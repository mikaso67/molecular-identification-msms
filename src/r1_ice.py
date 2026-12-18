"""Rule R1: swap ranks 1 and 2 when ICE(rank 2) - ICE(rank 1) > threshold.

Runs last on a finished submission.csv. ICE comes from frozen_candidate_evidence.parquet (frozen final-25
lists), matched by exact SMILES. Skipped when library_max >= 0.90 or when rank 1 is an apex-extlib hit.
"""

import json
import os
import shutil
import time

import pandas as pd

LIB_GATE = 0.90


def load_evidence(path):
    ev = pd.read_parquet(path, columns=["molecule_id", "smiles", "library_max", "ice"])
    ev["molecule_id"] = ev.molecule_id.astype(str)
    lib = {m: float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    ok = ev[ev.ice.notna()]
    ice = {(m, s): float(v) for m, s, v in zip(ok.molecule_id, ok.smiles, ok.ice)}
    return lib, ice


def read_lists(path):
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    return {str(m): [x for x in s.split(";") if x] for m, s in zip(sub.molecule_id, sub.smiles)}


def apex_hits(work, lists):
    """Molecules whose rank 1 came from apex-extlib: recorded hits, plus any rank 1 the overlay changed."""
    hits = set()
    rec = os.path.join(work, "apex_extlib_hits.json")
    if os.path.exists(rec):
        with open(rec, encoding="utf-8") as f:
            hits |= {str(m) for m in json.load(f)}
    pre = os.path.join(work, "submission_pre_apex_extlib.csv")
    if os.path.exists(pre):
        before = read_lists(pre)
        hits |= {m for m, lst in lists.items() if lst and before.get(m) and before[m][0] != lst[0]}
    return hits


def swap_lists(lists, lib, ice, hits, threshold):
    out, stats = {}, dict(gated=0, with_ice=0, swaps=0)
    for m, lst in lists.items():
        out[m] = lst
        if len(lst) < 2 or lib.get(m, 0.0) >= LIB_GATE or m in hits:
            continue
        stats["gated"] += 1
        a, b = ice.get((m, lst[1])), ice.get((m, lst[0]))
        if a is None or b is None:
            continue
        stats["with_ice"] += 1
        if a - b > threshold:
            out[m] = [lst[1], lst[0]] + lst[2:]
            stats["swaps"] += 1
    return out, stats


def run(threshold, work="/kaggle/working"):
    t0 = time.time()
    sp = os.path.join(work, "submission.csv")
    ev = os.path.join(work, "frozen_candidate_evidence.parquet")
    if not os.path.exists(sp) or not os.path.exists(ev):
        print(f"[r1-ice] T={threshold} no submission or evidence -> unchanged swaps 0", flush=True)
        return
    shutil.copy(sp, os.path.join(work, "submission_pre_r1.csv"))
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lists = read_lists(sp)
    lib, ice = load_evidence(ev)
    hits = apex_hits(work, lists)
    new, st = swap_lists(lists, lib, ice, hits, threshold)
    sub["smiles"] = [";".join(new[str(m)]) for m in sub.molecule_id]
    assert all(sorted(new[m]) == sorted(lists[m]) for m in lists)
    tmp = os.path.join(work, "submission.r1.tmp.csv")
    sub.to_csv(tmp, index=False)
    os.replace(tmp, sp)
    print(f"[r1-ice] T={threshold} molecules {len(lists)} apex_hits {len(hits)} gated {st['gated']} "
          f"with_ice {st['with_ice']} swaps {st['swaps']} {time.time() - t0:.1f}s", flush=True)
