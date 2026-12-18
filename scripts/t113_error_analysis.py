"""T-113: descriptive error analysis of the final lists, no learned model, no kernel.

Sets:
- bench: 612 molecules of the T-102 bench (S65 lists of both shards, c2t: truth removed from library, pool and popularity table).
- c2: 149 train molecules of the T-076 harness (V21 lists, truth removed from the library).
Outputs data/processed/t113/error_analysis.json.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from src import net_extend as ne  # noqa: E402
from src import rr_data as rd  # noqa: E402
from src.metric import structure_key  # noqa: E402
from src.v21_rerank import CandidateLookup, PopularityIndex, coconut_keys_from  # noqa: E402
from t111_local_control import read_lists  # noqa: E402

OUT = ROOT / "data/processed/t113"
BENCH = ROOT / "data/processed/t102_bench"
BENCH_DATA = ROOT / "kaggle/datasets/msms-t102-bench-data"
C2 = ROOT / "data/processed/t076/results/c2_out"
C2_DATA = ROOT / "kaggle/datasets/msms-harness-v21-data"
PUBCHEM = ROOT / "data/external/pubchem_own"
POOL = ROOT / "data/processed/candidate_pool.parquet"
LAM, TAU = 0.35, 0.60
BUCKETS = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-5", 4, 5), ("6-10", 6, 10), ("11-25", 11, 25)]
RANK_COLS = ("baseline_rank", "main_rank", "prefusion_rank", "engine2_rank", "pubchem_rank")
# signal name -> +1 if higher is better, -1 if lower is better
SIGNALS = {
    "pop": 1, "in_coconut": 1, "ice": 1, "gl": 1, "frag_explained": 1, "n1c": 1,
    "neural_score": 1, "neural_cos": 1, "neural_fp": 1,
    **{c: -1 for c in RANK_COLS},
}


def keyer(evidence):
    known = dict(zip(evidence.smiles, evidence.metric_key))
    return lambda s: known.get(s) or structure_key(s)


def truth_rank(lst, key, t):
    keys = [key(s) for s in lst[:25]]
    return keys.index(t) + 1 if t in keys else None


def bucket(r):
    if r is None:
        return "absent"
    return next(name for name, lo, hi in BUCKETS if lo <= r <= hi)


def rank_table(ranks):
    n = len(ranks)
    rr = [1 / r if r else 0.0 for r in ranks.values()]
    out = {"molecules": n, "mrr": sum(rr) / n, "buckets": {}}
    for name in [b[0] for b in BUCKETS] + ["absent"]:
        sel = [r for r in ranks.values() if bucket(r) == name]
        got = sum(1 / r for r in sel if r)
        out["buckets"][name] = dict(
            count=len(sel), share=len(sel) / n, mrr_now=got / n,
            mrr_lost_vs_rank1=(len(sel) - got) / n,
        )
    return out


def frag_explained(spectra, smiles, cache):
    if smiles not in cache:
        neutral = rd.neutral_fragment_masses(smiles)
        vals = []
        for pol, mz, it in spectra:
            ions = rd.ionic_fragment_masses(neutral, pol)
            vals.append(rd.explained_intensity(mz, it, ions) if len(mz) else 0.0)
        cache[smiles] = float(np.mean(vals)) if vals else float("nan")
    return cache[smiles]


def clean_spectra(te):
    out = {}
    for r in te.itertuples(index=False):
        mz, it = rd.clean_rr_spectrum(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float), float(r.precursor_mz))
        out.setdefault(r.molecule_id, []).append((r.ionization_mode, mz.astype(np.float64), it.astype(np.float64)))
    return out


def n1c_scores(lists, te):
    fp = ne.Fingerprints()
    spectra = ne.test_spectra(te, lists)
    _, edges = ne.test_edges(spectra, TAU)
    scores = {}
    for m, nb in edges.items():
        lst = lists[m][:25]
        scores[m] = dict(zip(lst, ne.network_score(lst, nb, lists, fp)))
    return scores, sum(len(v) for v in edges.values()) // 2


def candidate_row(m, s, ev, lookup, spectra, fcache, n1c):
    info = lookup.info(s)
    e = ev.get((m, s), {})
    row = dict(pop=info["pop"], in_coconut=float(info["in_coconut"]), pubchem_channel=float(e.get("pubchem_rank", 0) > 0))
    for c in ("ice", "gl", "neural_score", "neural_cos", "neural_fp"):
        v = e.get(c)
        row[c] = float(v) if v is not None and not pd.isna(v) else float("nan")
    for c in RANK_COLS:
        v = e.get(c, 0)
        row[c] = float(v) if v and v > 0 else math.inf
    row["frag_explained"] = frag_explained(spectra.get(m, []), s, fcache)
    row["n1c"] = n1c[m].get(s, 0.0) if m in n1c else float("nan")
    return row


def compare(a, b, sign):
    """+1 if a better than b, -1 if worse, 0 tie, None if either missing."""
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return None
    if a == b:
        return 0
    return 1 if (a - b) * sign > 0 else -1


def pair_stats(pairs, sign_of):
    """pairs: list of (challenger_row, rank1_row). Share where the challenger beats rank 1, per signal."""
    out = {}
    for sig, sign in sign_of.items():
        res = [compare(c[sig], r[sig], sign) for c, r in pairs]
        res = [x for x in res if x is not None]
        diffs = [c[sig] - r[sig] for c, r in pairs if compare(c[sig], r[sig], sign) is not None and math.isfinite(c[sig] - r[sig])]
        out[sig] = dict(
            n=len(res), better=_share(res, 1), tie=_share(res, 0), worse=_share(res, -1),
            median_diff=float(np.median(diffs)) if diffs else None,
        )
    return out


def _share(res, v):
    return round(sum(x == v for x in res) / len(res), 3) if res else None


def analyse(name, lists, truth, key, ev, te, lib_max, np_flag):
    t0 = time.time()
    ids = sorted(lists)
    ranks = {m: truth_rank(lists[m], key, truth[m]) for m in ids}
    pidx = PopularityIndex(PUBCHEM)
    lookup = CandidateLookup(pidx, coconut_keys_from(POOL))
    spectra = clean_spectra(te)
    n1c, n_edges = n1c_scores(lists, te)
    fcache = {}
    rows = {}
    for m in ids:
        lst = lists[m]
        r = ranks[m]
        need = {0, 1, 2} | ({r - 1} if r else set())
        for i in sorted(need):
            if i < len(lst):
                rows[(m, i + 1)] = candidate_row(m, lst[i], ev, lookup, spectra, fcache, n1c)
    groups = {
        "truth_rank2": [m for m in ids if ranks[m] == 2],
        "truth_rank3": [m for m in ids if ranks[m] == 3],
        "correct_rank1": [m for m in ids if ranks[m] == 1],
    }
    pairs = {
        "truth2_vs_rank1": [(rows[(m, 2)], rows[(m, 1)]) for m in groups["truth_rank2"]],
        "truth3_vs_rank1": [(rows[(m, 3)], rows[(m, 1)]) for m in groups["truth_rank3"]],
        "correct_rank2_vs_rank1": [(rows[(m, 2)], rows[(m, 1)]) for m in groups["correct_rank1"] if (m, 2) in rows],
        "correct_rank3_vs_rank1": [(rows[(m, 3)], rows[(m, 1)]) for m in groups["correct_rank1"] if (m, 3) in rows],
    }
    by_lib = {}
    for g, ms in groups.items():
        v = [lib_max.get(m, 0.0) for m in ms]
        by_lib[g] = dict(n=len(v), median_lib_max=float(np.median(v)) if v else None, share_ge_090=_share([x >= 0.9 for x in v], True))
    by_np = {}
    for flag in (True, False):
        sub = {m: ranks[m] for m in ids if np_flag.get(m) == flag}
        if sub:
            by_np["np" if flag else "not_np"] = rank_table(sub)
    res = dict(
        set=name, rank_distribution=rank_table(ranks), by_np_truth=by_np,
        n1c=dict(edges=n_edges, molecules_with_neighbors=len(n1c)),
        groups={g: len(v) for g, v in groups.items()},
        library_max_by_group=by_lib,
        signals={p: pair_stats(v, SIGNALS) for p, v in pairs.items()},
        seconds=round(time.time() - t0, 1),
    )
    return res, ranks, rows, groups


# ---------- rules ----------

def rule_effect(rows, ranks, ids, sig, margin):
    """Swap ranks 1 and 2 when rank 2 beats rank 1 on `sig` by more than `margin` (signed by direction)."""
    sign = SIGNALS[sig]
    gain = loss = 0
    d_rr = 0.0
    fired = 0
    for m in ids:
        a, b = rows.get((m, 2)), rows.get((m, 1))
        if a is None or b is None:
            continue
        va, vb = a[sig], b[sig]
        if any(isinstance(v, float) and math.isnan(v) for v in (va, vb)):
            continue
        delta = (va - vb) * sign
        if not (delta > margin) or (math.isinf(va) and math.isinf(vb)):
            continue
        fired += 1
        r = ranks[m]
        if r == 2:
            gain += 1
            d_rr += 0.5
        elif r == 1:
            loss += 1
            d_rr -= 0.5
    return dict(fired=fired, rank1_gained=gain, rank1_lost=loss, delta_mrr=d_rr / len(ids))


MARGINS = {
    "pop": [0, 1, 2, 3, 4, 6], "in_coconut": [0], "ice": [0, 0.05, 0.1, 0.2], "gl": [0, 0.05, 0.1, 0.2],
    "frag_explained": [0, 0.05, 0.1, 0.2], "neural_score": [0, 0.25, 0.5, 1.0], "neural_cos": [0, 0.02, 0.05],
    "neural_fp": [0, 0.01, 0.02], "n1c": [0, 0.1, 0.5],
    **{c: [0, 2, 5] for c in RANK_COLS},
}


PROPOSED = ("ice>0.2", "pop>3")


def rule_scan(sets):
    out = {}
    for sig, margins in MARGINS.items():
        for mg in margins:
            out[f"{sig}>{mg}"] = {name: rule_effect(rows, ranks, sorted(ranks), sig, mg) for name, (ranks, rows) in sets.items()}
    return out


# ---------- pool membership of absent truths ----------

def pubchem_depth(pidx, smiles, ppm=10.0):
    """Rank of the structure by PubChem popularity (lsid + lpmid) inside a +-ppm mass window, and window size."""
    from src.np_rule import canonical_key, exact_mass, raw_key

    mass = float(exact_mass(smiles))
    tol = mass * ppm * 1e-6
    lo = int(np.searchsorted(pidx.mass, mass - tol, side="left"))
    hi = int(np.searchsorted(pidx.mass, mass + tol, side="right"))
    win = np.asarray(pidx.ik14[lo:hi])
    pop = np.asarray(pidx.lsid[lo:hi], np.float32) + np.asarray(pidx.lpmid[lo:hi], np.float32)
    for k in {raw_key(smiles), canonical_key(smiles)}:
        hit = np.where(win == (k or "").encode("ascii"))[0]
        if len(hit):
            p = pop[hit[0]]
            return dict(in_pubchem=True, pop=float(p), pop_rank=int((pop > p).sum()) + 1, window=int(hi - lo))
    return dict(in_pubchem=False, window=int(hi - lo))


def absent_bench(ranks, truth_df, pidx):
    rows = []
    for t in truth_df.itertuples(index=False):
        if ranks[t.molecule_id] is None:
            d = pubchem_depth(pidx, t.smiles)
            rows.append(dict(molecule_id=t.molecule_id, in_coconut=bool(t.in_coconut), in_pubchem_flag=bool(t.in_pubchem), **d))
    return summarize_absent(rows, "bench"), rows


def absent_c2(ranks, truth_df, pidx, key):
    outs = pd.read_parquet(C2 / "outsider_evidence.parquet")
    pc = json.loads((C2 / "pc_lists.json").read_text(encoding="utf-8"))
    eng = json.loads((C2 / "eng_lists.json").read_text(encoding="utf-8"))
    rows = []
    for t in truth_df.itertuples(index=False):
        m = t.molecule_id
        if m not in ranks or ranks[m] is not None:
            continue
        o = outs[(outs.molecule_id == m) & (outs.metric_key == t.match_key)]
        pk = [key(s) for s in pc.get(m, {}).get("pc", [])]
        ek = [key(s) for s in eng.get(m, {}).get("smiles", [])]
        d = pubchem_depth(pidx, t.smiles)
        rows.append(dict(
            molecule_id=m, np_example=bool(t.np_example),
            outsider_source=o.source.iloc[0] if len(o) else None, outsider_baseline_rank=int(o.baseline_rank.iloc[0]) if len(o) else None,
            pubchem_list_rank=pk.index(t.match_key) + 1 if t.match_key in pk else None,
            engine_list_rank=ek.index(t.match_key) + 1 if t.match_key in ek else None,
            **d,
        ))
    return summarize_absent(rows, "c2"), rows


def mass_offsets(te, truth_df, ranks, ppm=20.0):
    """Molecules whose median target neutral mass is more than `ppm` from the truth mass, split by truth present / absent."""
    from src.np_rule import exact_mass
    from src.v21_rerank import target_masses

    tm = target_masses(te)
    out = dict(present_off=0, absent_off=0, present=0, absent=0)
    for m, smi in zip(truth_df.molecule_id, truth_df.smiles):
        if m not in ranks:
            continue
        mass = float(exact_mass(smi))
        tag = "present" if ranks[m] else "absent"
        out[tag] += 1
        out[tag + "_off"] += abs(tm.get(m, float("nan")) - mass) / mass * 1e6 > ppm
    return out


def summarize_absent(rows, name):
    n = len(rows)
    s = dict(absent=n, in_pubchem_index=sum(r["in_pubchem"] for r in rows))
    pr = [r["pop_rank"] for r in rows if r.get("pop_rank")]
    if pr:
        s["pubchem_pop_rank_in_10ppm_window"] = dict(
            median=float(np.median(pr)), le_25=sum(x <= 25 for x in pr), le_100=sum(x <= 100 for x in pr), gt_100=sum(x > 100 for x in pr))
    if name == "bench":
        s["in_coconut_kept_in_pool"] = sum(r["in_coconut"] for r in rows)
        s["unreachable_pool_and_pubchem"] = sum(not r["in_coconut"] and not r["in_pubchem"] for r in rows)
    else:
        s["in_outsiders_26_plus"] = sum(r["outsider_source"] is not None for r in rows)
        s["outsider_sources"] = pd.Series([r["outsider_source"] for r in rows if r["outsider_source"]]).value_counts().to_dict()
        s["in_pubchem_channel_list"] = sum(r["pubchem_list_rank"] is not None for r in rows)
        s["in_engine_list"] = sum(r["engine_list_rank"] is not None for r in rows)
    return s


# ---------- set loaders ----------

def load_bench():
    lists, tes, truths, evs = {}, [], [], []
    for s in ("s1", "s2"):
        lists.update(read_lists(BENCH / f"k_{s}" / "submission_s65.csv"))
        tes.append(pd.read_parquet(BENCH_DATA / f"fake_test_{s}.parquet"))
        truths.append(pd.read_csv(BENCH_DATA / f"truth_{s}.csv"))
        evs.append(pd.read_parquet(BENCH / f"k_{s}" / "frozen_candidate_evidence.parquet"))
    return lists, pd.concat(tes, ignore_index=True), pd.concat(truths, ignore_index=True), pd.concat(evs, ignore_index=True)


def load_c2():
    truth = pd.read_csv(C2_DATA / "truth.csv")
    lists = read_lists(C2 / "submission.csv", sorted(truth.molecule_id))
    te = pd.read_parquet(C2 / "effective_query_spectra.parquet")
    ev = pd.read_parquet(C2 / "neural_candidate_features.parquet")
    return lists, te, truth, ev


def ev_index(ev):
    ev = ev.drop_duplicates(["molecule_id", "smiles"])
    return {(m, s): r for m, s, r in zip(ev.molecule_id, ev.smiles, ev.to_dict("records"))}


def check_ranks(ranks, path_csvs):
    ref = pd.concat([pd.read_csv(p) for p in path_csvs])
    mine = ref.molecule_id.map(lambda m: ranks.get(m) or 0)
    return int((mine.values != ref["rank"].fillna(0).astype(int).values).sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pidx = PopularityIndex(PUBCHEM)
    report = dict(lam=LAM, tau=TAU, signals_direction=SIGNALS, sets={}, absent={}, rules={})
    rule_sets = {}

    lists, te, truth, ev = load_bench()
    key = keyer(ev)
    tmap = dict(zip(truth.molecule_id, truth.match_key))
    lib = ev.groupby("molecule_id").library_max.first().to_dict()
    res, ranks, rows, _ = analyse("bench", lists, tmap, key, ev_index(ev), te, lib, dict(zip(truth.molecule_id, truth.in_coconut)))
    res["rank_mismatch_vs_kernel_score"] = check_ranks(ranks, [BENCH / f"k_{s}/logs/score_s65.json.molecules.csv" for s in ("s1", "s2")])
    report["sets"]["bench"] = res
    report["absent"]["bench"], absent_rows_b = absent_bench(ranks, truth, pidx)
    report["absent"]["bench"]["target_mass_off_20ppm"] = mass_offsets(te, truth, ranks)
    rule_sets["bench"] = (ranks, rows)
    print(json.dumps(res["rank_distribution"], indent=1), flush=True)

    lists, te, truth, ev = load_c2()
    key = keyer(pd.concat([ev, pd.read_parquet(C2 / "outsider_evidence.parquet")]))
    tmap = dict(zip(truth.molecule_id, truth.match_key))
    lib = ev.groupby("molecule_id").library_max.first().to_dict()
    res, ranks, rows, _ = analyse("c2", lists, tmap, key, ev_index(ev), te, lib, dict(zip(truth.molecule_id, truth.np_example)))
    res["rank_mismatch_vs_kernel_score"] = check_ranks(ranks, [C2 / "logs/harness_c2_score.json.molecules.csv"])
    report["sets"]["c2"] = res
    report["absent"]["c2"], absent_rows_c = absent_c2(ranks, truth, pidx, key)
    report["absent"]["c2"]["target_mass_off_20ppm"] = mass_offsets(te, truth, ranks)
    rule_sets["c2"] = (ranks, rows)
    print(json.dumps(res["rank_distribution"], indent=1), flush=True)

    report["rules"] = rule_scan(rule_sets)
    report["proposed_rules"] = {k: report["rules"][k] for k in PROPOSED}
    report["absent_rows"] = dict(bench=absent_rows_b, c2=absent_rows_c)
    (OUT / "error_analysis.json").write_text(json.dumps(report, indent=1, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


if __name__ == "__main__":
    main()
