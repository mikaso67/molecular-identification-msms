"""Rule R1 extended: promote the best ICE candidate of ranks 2..k to rank 1.

A candidate c of ranks 2..k qualifies when ICE(c) - ICE(r1) > t (and, in consensus mode,
GL(c) - GL(r1) > t_gl). The qualifier with the highest ICE moves to rank 1, the others shift down.
Candidates without ICE (or without GL in consensus mode) are ignored. Same gates as R1:
library_max < 0.90 and rank 1 not an apex-extlib hit. k = 2 without GL is rule R1.
"""

import os
import shutil
import time

import pandas as pd

from src.r1_ice import LIB_GATE, apex_hits, read_lists  # noqa: F401  (replaced inline in the kernel)


def load_evidence(path):
    ev = pd.read_parquet(path, columns=["molecule_id", "smiles", "library_max", "ice", "gl"])
    ev["molecule_id"] = ev.molecule_id.astype(str)
    lib = {m: float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    return lib, _score_map(ev, "ice"), _score_map(ev, "gl")


def _score_map(ev, col):
    ok = ev[ev[col].notna()]
    return {(m, s): float(v) for m, s, v in zip(ok.molecule_id, ok.smiles, ok[col])}


def pick(m, lst, ice, k, t, gl=None, t_gl=None):
    """Index (1..k-1) of the candidate to promote, or None."""
    base = ice.get((m, lst[0]))
    if base is None:
        return None
    base_gl = gl.get((m, lst[0])) if gl is not None else None
    if gl is not None and base_gl is None:
        return None
    best, best_ice = None, None
    for i in range(1, min(k, len(lst))):
        v = ice.get((m, lst[i]))
        if v is None or not (v - base > t):
            continue
        if gl is not None:
            g = gl.get((m, lst[i]))
            if g is None or not (g - base_gl > t_gl):
                continue
        if best_ice is None or v > best_ice:
            best, best_ice = i, v
    return best


def promote_lists(lists, lib, ice, hits, k, t, gl=None, t_gl=None):
    out, stats = {}, dict(gated=0, swaps=0)
    for m, lst in lists.items():
        out[m] = lst
        if len(lst) < 2 or lib.get(m, 0.0) >= LIB_GATE or m in hits:
            continue
        stats["gated"] += 1
        i = pick(m, lst, ice, k, t, gl, t_gl)
        if i is not None:
            out[m] = [lst[i]] + lst[:i] + lst[i + 1:]
            stats["swaps"] += 1
    return out, stats


def run(k, t, t_gl=None, work="/kaggle/working"):
    t0 = time.time()
    tag = f"k={k} t={t} t_gl={t_gl}"
    sp = os.path.join(work, "submission.csv")
    ev = os.path.join(work, "frozen_candidate_evidence.parquet")
    if not os.path.exists(sp) or not os.path.exists(ev):
        print(f"[r1x] {tag} no submission or evidence -> unchanged swaps 0", flush=True)
        return
    shutil.copy(sp, os.path.join(work, "submission_pre_r1x.csv"))
    sub = pd.read_csv(sp, dtype=str, keep_default_na=False)
    lists = read_lists(sp)
    lib, ice, gl = load_evidence(ev)
    hits = apex_hits(work, lists)
    new, st = promote_lists(lists, lib, ice, hits, k, t, gl if t_gl is not None else None, t_gl)
    sub["smiles"] = [";".join(new[str(m)]) for m in sub.molecule_id]
    assert all(sorted(new[m]) == sorted(lists[m]) for m in lists)
    tmp = os.path.join(work, "submission.r1x.tmp.csv")
    sub.to_csv(tmp, index=False)
    os.replace(tmp, sp)
    print(f"[r1x] {tag} molecules {len(lists)} apex_hits {len(hits)} gated {st['gated']} "
          f"swaps {st['swaps']} {time.time() - t0:.1f}s", flush=True)
