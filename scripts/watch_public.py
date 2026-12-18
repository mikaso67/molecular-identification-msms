#!/usr/bin/env python3
"""Watch public competition notebooks updated within N days with score >= threshold.

Outputs a formatted summary table and writes structured results to
data/processed/watch/<date>.json.
Token is authenticated via environment variables (never printed/logged).
"""

import argparse
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import re
import sys
from typing import Dict, List, Set, Tuple

import requests

sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
VM_URL = "https://www.kaggle.com/api/i/kernels.LegacyKernelsService/GetKernelViewModel"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Content-Type": "application/json",
}


def authenticate_kaggle():
    """Ensure Kaggle credentials are set in environment without ever printing them."""
    token_file = Path.home() / ".kaggle" / "access_token.txt"
    if token_file.is_file() and "KAGGLE_KEY" not in os.environ:
        token = token_file.read_text(encoding="utf-8").strip()
        os.environ["KAGGLE_KEY"] = token
        os.environ.setdefault("KAGGLE_USERNAME", "mikaso67")

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


class SourceChecker:
    """Verifies accessibility and subfolders of Kaggle datasets, kernels, and models."""

    def __init__(self, api):
        self.api = api
        self.dataset_cache: Dict[str, Tuple[bool, str, Set[str]]] = {}
        self.kernel_cache: Dict[str, Tuple[bool, str]] = {}
        self.model_cache: Dict[str, Tuple[bool, str]] = {}

    def check_dataset(self, ds_ref: str) -> Tuple[bool, str, Set[str]]:
        if not ds_ref:
            return False, "empty_ref", set()
        if ds_ref in self.dataset_cache:
            return self.dataset_cache[ds_ref]

        try:
            files_resp = self.api.dataset_list_files(ds_ref, page_size=100)
            files = [f.name for f in getattr(files_resp, "dataset_files", [])]
            subdirs = set(f.split("/")[0] for f in files if "/" in f)
            res = (True, "public", subdirs)
            self.dataset_cache[ds_ref] = res
            return res
        except Exception as e:
            err = str(e)
            st = "private (403)" if "403" in err else "inaccessible"
            res = (False, st, set())
            self.dataset_cache[ds_ref] = res
            return res

    def check_kernel(self, k_ref: str) -> Tuple[bool, str]:
        if not k_ref:
            return False, "empty_ref"
        if k_ref in self.kernel_cache:
            return self.kernel_cache[k_ref]

        parts = k_ref.split("/")
        if len(parts) != 2:
            res = (False, "invalid_ref")
            self.kernel_cache[k_ref] = res
            return res

        u, s = parts
        try:
            r = requests.post(
                VM_URL,
                headers=HEADERS,
                json={"authorUserName": u, "kernelSlug": s, "kernelVersionId": 0},
                timeout=8,
            )
            if r.status_code == 200:
                d = r.json()
                is_priv = d.get("kernel", {}).get("isPrivate", False)
                res = (not is_priv, "public" if not is_priv else "private")
            else:
                res = (False, f"HTTP {r.status_code}")
        except Exception as e:
            res = (False, f"error: {str(e)[:25]}")

        self.kernel_cache[k_ref] = res
        return res

    def check_model(self, m_ref: str) -> Tuple[bool, str]:
        if not m_ref:
            return False, "empty_ref"
        if m_ref in self.model_cache:
            return self.model_cache[m_ref]

        try:
            self.api.model_get(m_ref)
            res = (True, "public")
        except Exception as e:
            res = (False, "private")
        self.model_cache[m_ref] = res
        return res


def scan_kernel_view_model(author: str, slug: str) -> dict:
    """Fetch kernel view model containing score and metadata."""
    try:
        r = requests.post(
            VM_URL,
            headers=HEADERS,
            json={"authorUserName": author, "kernelSlug": slug, "kernelVersionId": 0},
            timeout=8,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {}


def analyze_notebook(
    kaggle_client, checker: SourceChecker, author: str, slug: str, vm_data: dict, last_run: datetime
) -> dict:
    """Audit all sources of a single notebook and decide if it is copiable or blocked."""
    from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest

    # Score extraction
    score_raw = (
        vm_data.get("kernel", {}).get("bestPublicScore")
        or vm_data.get("submission", {}).get("scoreFormatted")
    )
    score = float(score_raw) if score_raw else 0.0

    # Version count
    versions = (
        vm_data.get("totalVersionCount")
        or vm_data.get("currentVersionNumber")
        or 1
    )

    # Detailed metadata & blob from API
    req = ApiGetKernelRequest()
    req.user_name = author
    req.kernel_slug = slug
    try:
        k_res = kaggle_client.kernels.kernels_api_client.get_kernel(req)
        meta = k_res.metadata
        dataset_sources = list(getattr(meta, "dataset_data_sources", []))
        kernel_sources = list(getattr(meta, "kernel_data_sources", []))
        model_sources = list(getattr(meta, "model_data_sources", []))
        blob_source = getattr(getattr(k_res, "blob", None), "source", "")
    except Exception:
        dataset_sources, kernel_sources, model_sources, blob_source = [], [], [], ""

    all_subdirs = set()
    blocked_by = []
    ds_details = []

    for ds in dataset_sources:
        ok, st, subdirs = checker.check_dataset(ds)
        all_subdirs.update(subdirs)
        ds_details.append({"ref": ds, "status": st, "subdirs": sorted(list(subdirs))})
        if not ok:
            blocked_by.append(ds)

    ks_details = []
    for ks in kernel_sources:
        ok, st = checker.check_kernel(ks)
        ks_details.append({"ref": ks, "status": st})
        if not ok:
            blocked_by.append(ks)

    ms_details = []
    for ms in model_sources:
        ok, st = checker.check_model(ms)
        ms_details.append({"ref": ms, "status": st})
        if not ok:
            blocked_by.append(ms)

    # Inspect code for unattached or missing source paths
    if blob_source:
        input_refs = set(re.findall(r"/kaggle/input/([a-zA-Z0-9_\-\.]+)", blob_source))
        if "casmi26-m5" in blob_source:
            input_refs.add("casmi26-m5")

        for ref in input_refs:
            ref_low = ref.lower()
            if ref_low in ["competitions", "datasets"] or "enveda-casmi26" in ref_low or "rdkit" in ref_low:
                continue

            # Check if covered by attached dataset, subfolder, or kernel
            is_covered = False
            for ds in dataset_sources:
                if ref == ds or ref == ds.split("/")[-1] or ref in all_subdirs:
                    is_covered = True
                    break
            for ks in kernel_sources:
                if ref == ks or ref == ks.split("/")[-1]:
                    is_covered = True
                    break

            if not is_covered:
                # Check if accessible on Kaggle as a public dataset
                ok1, st1, _ = checker.check_dataset(f"{author}/{ref}")
                if ok1:
                    is_covered = True
                else:
                    ok2, st2, _ = checker.check_dataset(ref)
                    if ok2:
                        is_covered = True
                    else:
                        blocked_source = f"{author}/{ref}" if "403" in st1 else ref
                        if blocked_source not in blocked_by:
                            blocked_by.append(blocked_source)

    verdict = "copiable" if not blocked_by else f"bloqué par {', '.join(blocked_by)}"

    return {
        "author": author,
        "slug": slug,
        "score": score,
        "date": last_run.strftime("%Y-%m-%d %H:%M"),
        "versions": versions,
        "sources": {
            "datasets": ds_details,
            "kernels": ks_details,
            "models": ms_details,
        },
        "verdict": verdict,
    }


def run_watch(days: int = 2, min_score: float = 0.490, output_file: Path = None):
    """Run watch logic and return list of analyzed notebook records."""
    api = authenticate_kaggle()
    checker = SourceChecker(api)

    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)

    kernels = api.kernels_list(
        competition="enveda-CASMI26-molecule-id-mass-spectra",
        sort_by="scoreDescending",
        page_size=100,
    )

    qualifying_kernels = []
    for k in (kernels or []):
        last_run = k.last_run_time
        if not last_run:
            continue
        if last_run.tzinfo is None:
            last_run = last_run.replace(tzinfo=timezone.utc)
        if last_run < cutoff_date:
            continue

        parts = k.ref.split("/")
        if len(parts) != 2:
            continue
        author, slug = parts

        vm_data = scan_kernel_view_model(author, slug)
        if not vm_data:
            continue

        score_raw = (
            vm_data.get("kernel", {}).get("bestPublicScore")
            or vm_data.get("submission", {}).get("scoreFormatted")
        )
        if not score_raw:
            continue
        try:
            score = float(score_raw)
        except (ValueError, TypeError):
            continue

        if score >= min_score:
            qualifying_kernels.append((author, slug, score, last_run, vm_data))

    analyzed_notebooks = []
    with api.build_kaggle_client() as kaggle_client:
        for author, slug, score, last_run, vm_data in qualifying_kernels:
            nb_info = analyze_notebook(kaggle_client, checker, author, slug, vm_data, last_run)
            analyzed_notebooks.append(nb_info)

    # Sort results by score desc, then date desc
    analyzed_notebooks.sort(key=lambda x: (x["score"], x["date"]), reverse=True)

    # Print table
    headers = ["Auteur", "Slug", "Score", "Date (UTC)", "Vers.", "Sources", "Verdict"]
    col_widths = [16, 42, 7, 16, 6, 20, 35]

    row_fmt = " | ".join(f"{{:<{w}}}" for w in col_widths)
    sep_line = "-+-".join("-" * w for w in col_widths)

    print()
    print(row_fmt.format(*headers))
    print(sep_line)

    for nb in analyzed_notebooks:
        ds_n = len(nb["sources"]["datasets"])
        ks_n = len(nb["sources"]["kernels"])
        src_summary = f"{ds_n} ds" + (f", {ks_n} kern" if ks_n else "")
        print(
            row_fmt.format(
                nb["author"][: col_widths[0]],
                nb["slug"][: col_widths[1]],
                f"{nb['score']:.3f}",
                nb["date"][: col_widths[3]],
                f"v{nb['versions']}",
                src_summary[: col_widths[5]],
                nb["verdict"][: col_widths[6]],
            )
        )
    print()

    # Save JSON
    today_str = datetime.now().strftime("%Y-%m-%d")
    if output_file is None:
        out_dir = ROOT / "data" / "processed" / "watch"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_file = out_dir / f"{today_str}.json"
    else:
        output_file.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "date": today_str,
        "days": days,
        "min_score": min_score,
        "total_found": len(analyzed_notebooks),
        "notebooks": analyzed_notebooks,
    }

    output_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Rapport sauvegardé dans {output_file.relative_to(ROOT)}")

    return analyzed_notebooks


def main():
    parser = argparse.ArgumentParser(description="Veille notebooks publics Kaggle.")
    parser.add_argument("--days", type=int, default=2, help="Nombre de jours depuis la dernière mise à jour (défaut: 2)")
    parser.add_argument("--min-score", type=float, default=0.490, help="Score minimum (défaut: 0.490)")
    parser.add_argument("--output", type=Path, default=None, help="Chemin du fichier JSON de sortie")
    args = parser.parse_args()

    run_watch(days=args.days, min_score=args.min_score, output_file=args.output)


if __name__ == "__main__":
    main()
