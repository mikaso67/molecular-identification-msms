"""Push, monitor, download, and aggregate results of T-102 benchmark shards s1 and s2 on Kaggle GPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metric import reciprocal_rank, structure_key  # noqa: E402

TOKEN_FILE = Path.home() / ".kaggle" / "access_token.txt"
if TOKEN_FILE.is_file():
    os.environ["KAGGLE_USERNAME"] = "mikaso67"
    os.environ["KAGGLE_KEY"] = TOKEN_FILE.read_text(encoding="utf-8").strip()

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest  # noqa: E402

SHARDS = [
    {
        "shard": "s1",
        "slug": "msms-t102-bench-s1",
        "folder": ROOT / "kaggle/community/msms-t102-bench-s1",
        "truth_path": ROOT / "kaggle/datasets/msms-t102-bench-data/truth_s1.csv",
        "out_dir": ROOT / "data/processed/t102_bench/k_s1",
    },
    {
        "shard": "s2",
        "slug": "msms-t102-bench-s2",
        "folder": ROOT / "kaggle/community/msms-t102-bench-s2",
        "truth_path": ROOT / "kaggle/datasets/msms-t102-bench-data/truth_s2.csv",
        "out_dir": ROOT / "data/processed/t102_bench/k_s2",
    },
]

WANT_FILES = {
    "submission.csv",
    "submission_s65.csv",
    "submission_a025.csv",
    "submission_a050.csv",
    "submission_a100.csv",
    "submission_pre_apex_extlib.csv",
    "audit_a025.json",
    "audit_a050.json",
    "audit_a100.json",
    "bench_summary.json",
    "apex_extlib_audit.json",
    "v8_report.json",
    "merge_report.json",
    "frozen_candidate_evidence.parquet",
    "logs/hooks.log",
    "logs/setup.json",
    "logs/score_s65.json",
    "logs/score_a025.json",
    "logs/score_a050.json",
    "logs/score_a100.json",
    "logs/score_s65.json.molecules.csv",
    "logs/score_a025.json.molecules.csv",
    "logs/score_a050.json.molecules.csv",
    "logs/score_a100.json.molecules.csv",
}


def get_gpu_quota_h(api: KaggleApi) -> float:
    q = api.quota_view()
    g = q.gpu_quota
    rem_s = max(0.0, g.total_time_allowed.total_seconds() - g.time_used.total_seconds())
    return round(rem_s / 3600.0, 4)


def download_outputs(api: KaggleApi, kernel_slug: str, out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded: dict[str, int] = {}
    with api.build_kaggle_client() as kaggle:
        page_token = None
        while True:
            time.sleep(1.0)
            req = ApiListKernelSessionOutputRequest()
            req.user_name = "mikaso67"
            req.kernel_slug = kernel_slug
            req.page_size = 100
            if page_token:
                api._set_paging(req, 100, page_token)
            for attempt in range(5):
                try:
                    res = kaggle.kernels.kernels_api_client.list_kernel_session_output(req)
                    break
                except Exception as e:
                    print(f"Attempt {attempt + 1} failed: {e}", flush=True)
                    time.sleep(5)
            else:
                raise RuntimeError(f"Failed to list outputs for {kernel_slug}")

            for f in (res.files or []):
                norm = f.file_name.replace("\\", "/")
                if norm in WANT_FILES:
                    r = requests.get(f.url, timeout=60)
                    target = out_dir / norm
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(r.content)
                    downloaded[norm] = len(r.content)

            if getattr(res, "log", None):
                (out_dir / f"{kernel_slug}.log").write_text(res.log, encoding="utf-8")
                downloaded[f"{kernel_slug}.log"] = len(res.log)

            page_token = res.next_page_token
            if not page_token:
                break
    return downloaded


def _mol_formula(smi: str) -> str | None:
    m = Chem.MolFromSmiles(smi) if smi else None
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def verify_and_aggregate() -> dict:
    """Recompute combined MRR@25 across s1 + s2 locally with src.metric and check all invariants."""
    truths = pd.concat([pd.read_csv(s["truth_path"]) for s in SHARDS], ignore_index=True)
    truth_map = dict(zip(truths["molecule_id"].astype(str), truths["smiles"].astype(str)))
    nspec_map = dict(zip(truths["molecule_id"].astype(str), truths["n_query_spectra"].astype(int)))

    lib_max_all: dict[str, float] = {}
    for s in SHARDS:
        ev_p = s["out_dir"] / "frozen_candidate_evidence.parquet"
        if ev_p.is_file():
            ev = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            for mid, val in ev.groupby("molecule_id", sort=False).library_max.max().items():
                lib_max_all[str(mid)] = float(val)

    tags = ["s65", "a025", "a050", "a100"]
    subs: dict[str, dict[str, list[str]]] = {t: {} for t in tags}
    for t in tags:
        fname = "submission_s65.csv" if t == "s65" else f"submission_{t}.csv"
        df = pd.concat([pd.read_csv(s["out_dir"] / fname, dtype=str, keep_default_na=False) for s in SHARDS], ignore_index=True)
        for mid, smis in zip(df["molecule_id"].astype(str), df["smiles"].astype(str)):
            subs[t][mid] = [x for x in smis.split(";") if x]

    mids = sorted(truth_map)
    rr_by_tag: dict[str, np.ndarray] = {}
    top1_by_tag: dict[str, np.ndarray] = {}
    top25_by_tag: dict[str, np.ndarray] = {}
    weights = np.array([nspec_map[m] for m in mids], dtype=np.float64)

    for t in tags:
        rrs = np.array([reciprocal_rank(truth_map[m], subs[t][m], k=25) for m in mids], dtype=np.float64)
        rr_by_tag[t] = rrs
        top1_by_tag[t] = (rrs == 1.0).astype(np.float64)
        top25_by_tag[t] = (rrs > 0.0).astype(np.float64)

    # Check invariants vs S65
    invariants = {}
    for t in ("a025", "a050", "a100"):
        rank1_diff = 0
        diff_formula_moved = 0
        set_changed = 0
        touched = 0
        for m in mids:
            base = subs["s65"][m]
            cand = subs[t][m]
            if cand != base:
                touched += 1
            if cand[0] != base[0]:
                rank1_diff += 1
            if set(cand) != set(base) or len(cand) != len(base):
                set_changed += 1
            f0 = _mol_formula(base[0])
            for b_s, c_s in zip(base, cand):
                if _mol_formula(b_s) != f0 and c_s != b_s:
                    diff_formula_moved += 1
        invariants[t] = {
            "touched": touched,
            "rank1_modified": rank1_diff,
            "diff_formula_moved": diff_formula_moved,
            "candidate_set_changed": set_changed,
        }

    # Audit aggregation across s1 + s2
    audits_agg: dict[str, dict] = {}
    for t in ("a025", "a050", "a100"):
        a_list = [json.loads((s["out_dir"] / f"audit_{t}.json").read_text(encoding="utf-8")) for s in SHARDS]
        audits_agg[t] = {
            "molecules_total": sum(int(a["molecules_total"]) for a in a_list),
            "molecules_evaluated": sum(int(a["molecules_evaluated"]) for a in a_list),
            "molecules_touched": sum(int(a["molecules_touched"]) for a in a_list),
            "rank1_modified": sum(int(a["rank1_modified"]) for a in a_list),
            "skipped_library": sum(int(a["skipped_library"]) for a in a_list),
            "skipped_no_spectra": sum(int(a["skipped_no_spectra"]) for a in a_list),
            "skipped_group": sum(int(a["skipped_group"]) for a in a_list),
            "skipped_short_or_frozen": sum(int(a["skipped_short_or_frozen"]) for a in a_list),
            "timed_out": sum(int(a["timed_out"]) for a in a_list),
            "elapsed_s_sum": round(sum(float(a["elapsed_s"]) for a in a_list), 2),
        }

    rng = np.random.default_rng(42)
    n = len(mids)
    boot_idx = rng.integers(0, n, size=(5000, n))

    gated_mask = np.array([lib_max_all.get(m, 1.0) < 0.90 for m in mids], dtype=bool)
    changed_masks = {t: np.array([subs[t][m] != subs["s65"][m] for m in mids], dtype=bool) for t in ("a025", "a050", "a100")}

    metrics = {}
    base_rr = rr_by_tag["s65"]
    for t in tags:
        rr = rr_by_tag[t]
        delta = rr - base_rr
        ci = [float(np.quantile(delta[boot_idx].mean(axis=1), 0.025)), float(np.quantile(delta[boot_idx].mean(axis=1), 0.975))]
        metrics[t] = {
            "mrr25": round(float(rr.mean()), 6),
            "delta_mrr25": round(float(delta.mean()), 6),
            "delta_ci95": [round(ci[0], 6), round(ci[1], 6)],
            "spec_weighted_mrr25": round(float(np.average(rr, weights=weights)), 6),
            "top1": round(float(top1_by_tag[t].mean()), 6),
            "top25": round(float(top25_by_tag[t].mean()), 6),
            "gated_n": int(gated_mask.sum()),
            "gated_mrr25": round(float(rr[gated_mask].mean()), 6) if gated_mask.any() else None,
            "up_vs_s65": int((rr > base_rr + 1e-12).sum()),
            "down_vs_s65": int((rr < base_rr - 1e-12).sum()),
            "touched_mrr25": round(float(rr[changed_masks[t]].mean()), 6) if t != "s65" and changed_masks[t].any() else None,
            "touched_base_mrr25": round(float(base_rr[changed_masks[t]].mean()), 6) if t != "s65" and changed_masks[t].any() else None,
        }

    alpha_map = {"a025": 0.25, "a050": 0.5, "a100": 1.0}
    best_tag = max(("a025", "a050", "a100"), key=lambda k: metrics[k]["mrr25"])
    beats_s65 = metrics[best_tag]["mrr25"] > metrics["s65"]["mrr25"]

    return {
        "n_molecules": len(mids),
        "n_spectra": int(weights.sum()),
        "metrics": metrics,
        "invariants": invariants,
        "audits": audits_agg,
        "best_alpha": alpha_map[best_tag] if beats_s65 else None,
        "best_tag": best_tag if beats_s65 else None,
        "beats_s65": beats_s65,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-push", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--shards", nargs="+", choices=["s1", "s2"], default=["s1", "s2"])
    args = parser.parse_args()

    api = KaggleApi()
    api.authenticate()
    q_start = get_gpu_quota_h(api)
    print(f"GPU quota at start: {q_start:.4f} h", flush=True)

    if not args.aggregate_only:
        t0 = time.time()
        run_shards = [s for s in SHARDS if s["shard"] in args.shards]
        if not args.skip_push:
            for s in run_shards:
                print(f"Pushing {s['slug']}...", flush=True)
                api.kernels_push(str(s["folder"]))
                time.sleep(3)

        active = {s["slug"]: s for s in run_shards}
        final_statuses: dict[str, str] = {}
        while active:
            time.sleep(60)
            for slug in list(active.keys()):
                try:
                    st = api.kernels_status(f"mikaso67/{slug}")
                    status_raw = str(getattr(st, "status", st))
                    status_upper = status_raw.upper()
                    fail_msg = getattr(st, "failureMessage", None) or (st.get("failureMessage") if isinstance(st, dict) else None)
                    elapsed = time.time() - t0
                    print(f"[{elapsed:7.1f}s] {slug}: {status_raw}" + (f" ({fail_msg})" if fail_msg else ""), flush=True)
                    if "COMPLETE" in status_upper or "ERROR" in status_upper or "CANCEL" in status_upper:
                        final_statuses[slug] = status_upper
                        del active[slug]
                except Exception as exc:
                    print(f"Status poll error for {slug}: {exc}", flush=True)

        for s in run_shards:
            slug = s["slug"]
            st = final_statuses.get(slug, "UNKNOWN")
            if "COMPLETE" not in st:
                raise RuntimeError(f"Shard {slug} ended with status {st}")
            dl = download_outputs(api, slug, s["out_dir"])
            print(f"Downloaded {len(dl)} files for {slug}", flush=True)

    report = verify_and_aggregate()
    report["quota_end_h"] = get_gpu_quota_h(api)
    out_path = ROOT / "data/processed/t102_bench/t102_bench_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
