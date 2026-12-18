"""Train the spectrum-free prior of the reranker, cross-fitted by formula (T-108)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

from scripts.train_rr import (
    PRIOR_TABLE_NAME,
    SEED,
    FrozenPrior,
    MemmapSplit,
    _batch_to_device,
    batch_truth_ranks,
    iter_prefetched_batches,
    mrr_from_ranks,
    random_order_mrr,
    sample_epoch_spectra,
    set_all_seeds,
)
from src.rr_model import PriorModel, save_model_bundle

ScoreFn = Callable[[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def formula_folds(train_dir: Path, n_folds: int, seed: int = SEED) -> np.ndarray:
    """Fold of every train spectrum, in cache order. All spectra of a formula share one fold."""
    parts = sorted(train_dir.glob("part_*.parquet"))
    formulas = pl.concat([pl.read_parquet(p, columns=["formula"]) for p in parts])["formula"].to_list()
    unique = sorted(set(formulas))
    draws = np.random.default_rng(seed).integers(0, n_folds, size=len(unique))
    fold_of = dict(zip(unique, draws.tolist()))
    return np.array([fold_of[f] for f in formulas], dtype=np.int8)


def lists_mrr(split: MemmapSplit, order: np.ndarray, batch_size: int, device: torch.device, score_fn: ScoreFn) -> float:
    """MRR@25 of a candidate-only score function over the given lists."""
    ranks: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in iter_prefetched_batches(split, order, batch_size):
            _, _, _, cmask, fp_u8, _, _, flat_mz, cand_idx, targets = _batch_to_device(batch, device)
            scores = score_fn(batch["spec_indices"], fp_u8, flat_mz, cand_idx)
            ranks.append(batch_truth_ranks(scores, cmask, targets).cpu().numpy())
    return mrr_from_ranks(np.concatenate(ranks))


def model_score_fn(model: PriorModel, device: torch.device) -> ScoreFn:
    def score(_spec: np.ndarray, fp: torch.Tensor, flat_mz: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            return model(fp, flat_mz, cand_idx=cand_idx).float()

    return score


def train_prior_epoch(
    model: PriorModel,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    split: MemmapSplit,
    order: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> float:
    """One epoch of listwise softmax loss on candidate features alone."""
    model.train()
    loss_sum, n_lists = 0.0, 0
    for batch in iter_prefetched_batches(split, order, batch_size):
        _, _, _, cmask, fp_u8, _, _, flat_mz, cand_idx, targets = _batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(fp_u8, flat_mz, cand_idx=cand_idx)
        loss = F.cross_entropy(logits.float().masked_fill(~cmask, -1e9), targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        loss_sum += float(loss.detach()) * len(targets)
        n_lists += len(targets)
    return loss_sum / max(1, n_lists)


def train_fold(
    fold: int,
    train_split: MemmapSplit,
    val_split: MemmapSplit,
    spec_fold: np.ndarray,
    val_subset: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    """Train one prior without the formulas of its fold; keep the epoch with the best val MRR."""
    set_all_seeds(SEED + fold)
    model = PriorModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_mrr, best_epoch, best_state, history = -1.0, 0, None, []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = sample_epoch_spectra(train_split, epoch=epoch)
        order = order[spec_fold[order] != fold]
        loss = train_prior_epoch(model, optimizer, scaler, train_split, order, device, args.batch_size)
        scheduler.step()
        model.eval()
        val_mrr = lists_mrr(val_split, val_subset, args.batch_size, device, model_score_fn(model, device))
        history.append({"epoch": epoch, "train_loss": round(loss, 5), "val_subset_mrr25": round(val_mrr, 6)})
        print(
            f"[fold {fold}] epoch {epoch} | {len(order)} lists | loss {loss:.4f} | "
            f"val subset MRR@25 {val_mrr:.6f} | {time.time() - t0:.0f}s",
            flush=True,
        )
        if val_mrr > best_mrr:
            best_mrr, best_epoch = val_mrr, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    save_model_bundle(model.eval(), Path(args.out_dir) / f"fold_{fold}")
    return {"fold": fold, "best_epoch": best_epoch, "best_val_subset_mrr25": round(best_mrr, 6), "history": history}


def evaluate_prior(
    prior: FrozenPrior, train_split: MemmapSplit, val_split: MemmapSplit, args: argparse.Namespace, device: torch.device
) -> dict:
    """Val MRR of the fold mean, and held-out against in-fold MRR on a train sample."""
    n_folds = len(prior.models)
    train_sample = sample_epoch_spectra(train_split, epoch=0)[: args.train_check_lists]
    val_order = np.random.default_rng(SEED).permutation(val_split.n_spectra)

    def seen(spec: np.ndarray, fp: torch.Tensor, flat_mz: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
        stacked = prior._all_folds(fp, flat_mz, cand_idx)
        folds = torch.from_numpy((prior.spec_fold[spec].astype(np.int64) + 1) % n_folds).to(device)
        return stacked.gather(0, folds.view(1, -1, 1).expand(1, stacked.shape[1], stacked.shape[2])).squeeze(0)

    return {
        "val_n_lists": int(val_split.n_spectra),
        "val_random_mrr25": round(random_order_mrr(val_split.n_candidates), 6),
        "val_fold_mean_mrr25": round(
            lists_mrr(val_split, val_order, args.batch_size, device, lambda _s, *x: prior.mean_logits(*x)), 6
        ),
        "train_sample_n_lists": int(len(train_sample)),
        "train_sample_random_mrr25": round(random_order_mrr(train_split.n_candidates[train_sample]), 6),
        "train_sample_held_out_mrr25": round(
            lists_mrr(train_split, train_sample, args.batch_size, device, prior.held_out_logits), 6
        ),
        "train_sample_in_fold_mrr25": round(lists_mrr(train_split, train_sample, args.batch_size, device, seen), 6),
    }


def unique_list_spectra(split: MemmapSplit, spec_fold: np.ndarray) -> np.ndarray:
    """One spectrum per distinct (candidate list, polarity, fold)."""
    ids = np.asarray(split.cand_ids)
    seen: set[int] = set()
    keep: list[int] = []
    for spec in range(split.n_spectra):
        chunk = ids[split.cand_ptr[spec] : split.cand_ptr[spec + 1]].tobytes()
        key = hash((chunk, int(split.polarity_sign[spec]), int(spec_fold[spec])))
        if key not in seen:
            seen.add(key)
            keep.append(spec)
    return np.array(keep, dtype=np.int64)


def missing_spectra(split: MemmapSplit, spec_fold: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Train spectra with at least one candidate that has no score in the table."""
    counts = np.diff(split.cand_ptr)
    pol = np.repeat((split.polarity_sign > 0).astype(np.int64), counts)
    fold = np.repeat(spec_fold.astype(np.int64), counts)
    gap = np.isnan(table[np.asarray(split.cand_ids), pol, fold])
    return np.flatnonzero(np.add.reduceat(gap, split.cand_ptr[:-1]) > 0)


def fill_prior_table(
    table: np.ndarray, prior: FrozenPrior, split: MemmapSplit, spectra: np.ndarray, batch_size: int, device: torch.device
) -> None:
    """Score the given train lists, each with the fold model that did not train on its formula."""
    for fold, model in enumerate(prior.models):
        order = spectra[prior.spec_fold[spectra] == fold]
        score = model_score_fn(model, device)
        with torch.inference_mode():
            for batch in iter_prefetched_batches(split, order, batch_size):
                fp_u8, flat_mz, cand_idx = (_batch_to_device(batch, device)[i] for i in (4, 7, 8))
                scores = score(batch["spec_indices"], fp_u8, flat_mz, cand_idx).cpu().numpy()
                for row, spec in enumerate(batch["spec_indices"]):
                    lo, n = int(split.cand_ptr[spec]), int(batch["n_cands"][row])
                    table[split.cand_ids[lo : lo + n], int(split.polarity_sign[spec] > 0), fold] = scores[row, :n]
        print(f"[table] fold {fold}: {len(order)} lists scored", flush=True)


def build_prior_table(prior_dir: Path, split: MemmapSplit, batch_size: int, device: torch.device) -> dict:
    """Held-out prior score of every train candidate, by (candidate, polarity, fold)."""
    t0 = time.time()
    prior = FrozenPrior(prior_dir, device)
    table = np.full((len(split.frag_ptr) - 1, 2, len(prior.models)), np.nan, dtype=np.float32)
    pending = unique_list_spectra(split, prior.spec_fold)
    n_unique = int(len(pending))
    print(f"[table] {n_unique} distinct lists out of {split.n_spectra} train spectra", flush=True)
    while len(pending):
        fill_prior_table(table, prior, split, pending, batch_size, device)
        pending = missing_spectra(split, prior.spec_fold, table)
    np.save(prior_dir / PRIOR_TABLE_NAME, table)
    return {
        "distinct_lists": n_unique,
        "scored_entries": int(np.isfinite(table).sum()),
        "seconds": round(time.time() - t0, 1),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    train_split = MemmapSplit(cache_dir, "train")
    if args.table_only:
        print(json.dumps(build_prior_table(out_dir, train_split, args.batch_size, device)), flush=True)
        return
    val_split = MemmapSplit(cache_dir, "val")

    spec_fold = formula_folds(Path(args.data_dir) / "train", args.folds)
    assert len(spec_fold) == train_split.n_spectra, "train parquet and cache are not aligned"
    np.save(out_dir / "train_spec_fold.npy", spec_fold)
    print(f"Folds: {np.bincount(spec_fold).tolist()} train spectra", flush=True)

    val_subset = np.random.default_rng(SEED + 7).permutation(val_split.n_spectra)[: args.val_check_lists]
    folds = [train_fold(k, train_split, val_split, spec_fold, val_subset, args, device) for k in range(args.folds)]
    report = {
        "seed": SEED,
        "n_folds": args.folds,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "n_params": sum(p.numel() for p in PriorModel().parameters()),
        "folds": folds,
        "evaluation": evaluate_prior(FrozenPrior(out_dir, device), train_split, val_split, args, device),
    }
    (out_dir / "prior_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["evaluation"], indent=2), flush=True)
    print(json.dumps(build_prior_table(out_dir, train_split, args.batch_size, device)), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the cross-fitted spectrum-free prior.")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data/processed/rr_data_v2"))
    parser.add_argument("--cache-dir", type=str, default=str(ROOT / "data/processed/rr_model_v2_cache"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data/processed/rr_prior_v6"))
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--val-check-lists", type=int, default=30000)
    parser.add_argument("--train-check-lists", type=int, default=30000)
    parser.add_argument("--table-only", action="store_true", help="Only rebuild the held-out score table")
    return parser.parse_args()


if __name__ == "__main__":
    main()
