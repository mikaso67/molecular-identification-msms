"""T-038: Contrastive Spectrum-Structure Ranker Training.

- Spectrum encoder: Transformer body initialized from models/fp_transformer_val_w.pt
  with a linear projection to 256 d.
- Structure encoder: MLP on [Morgan bits, log1p Morgan counts] (4096 -> 1024 -> 256).
- Score: cosine similarity / learned temperature.
- Loss: InfoNCE over true structure and its mined negatives (T-037).
- One spectrum per step sampled per structure with x3 domain weight on timsTOF
  and natural-product libraries (gnps, riken, enveda-np-examples).
- Early stopping on T-023 holdout (5,266 structures).
- Artifacts:
  - Checkpoint per epoch: models/contrastive_val_epoch{epoch}.pt
  - Best model: models/contrastive_val.pt
  - Resume state: models/contrastive_val_checkpoint.pt
  - Training log: .ai/experiments/t038_training_log.json
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from numba import njit, prange
import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.t037_mine import SparseStore
from src.fp_transformer import (
    MAX_PEAKS,
    META_FEAT_DIM,
    SpectrumTransformer,
    extract_batch_peaks,
    extract_metadata_features,
)

SEED = 42
BATCH_SIZE = 128
DEFAULT_EPOCHS = 6
LR = 5e-4
WEIGHT_DECAY = 1e-4
INITIAL_LOGIT_SCALE = 2.65926  # ln(1 / 0.07) ~ 14.28


@njit(parallel=True)
def fast_dense_chunk(ptr, idx, cnt, local_rows, pick, out):
    """Fills out array with non-zero counts from sparse store chunks."""
    n = len(local_rows)
    for i in prange(n):
        r = pick[i]
        loc = local_rows[i]
        start = ptr[loc]
        end = ptr[loc + 1]
        for j in range(start, end):
            out[r, idx[j]] = cnt[j]


def extract_sparse_counts(store: SparseStore, rows: np.ndarray) -> np.ndarray:
    """Extract (len(rows), 2048) uint8 counts from SparseStore using parallel numba."""
    rows = np.asarray(rows, dtype=np.int64)
    out = np.zeros((len(rows), 2048), dtype=np.uint8)
    which = rows // store.chunk_rows
    for number in np.unique(which):
        pick = np.flatnonzero(which == number)
        ptr, idx, cnt = store.chunks[number]
        local = rows[pick] - number * store.chunk_rows
        fast_dense_chunk(ptr, idx, cnt, local, pick, out)
    return out


@njit(parallel=True)
def sample_spectrum_per_struct(offsets, flat_rows, flat_weights, random_floats, out_rows):
    """Samples one spectrum per structure according to domain weights."""
    n = len(offsets) - 1
    for i in prange(n):
        start = offsets[i]
        end = offsets[i + 1]
        k = end - start
        if k == 1:
            out_rows[i] = flat_rows[start]
        else:
            w_sum = 0.0
            for j in range(start, end):
                w_sum += flat_weights[j]
            target = random_floats[i] * w_sum
            cur = 0.0
            chosen = start
            for j in range(start, end):
                cur += flat_weights[j]
                if cur >= target:
                    chosen = j
                    break
            out_rows[i] = flat_rows[chosen]


class ContrastiveRanker(nn.Module):
    """Contrastive Spectrum-to-Structure Model."""

    def __init__(self, pretrained_val_path: str | Path | None = None, d_model: int = 256, proj_dim: int = 256):
        super().__init__()
        base = SpectrumTransformer()
        if pretrained_val_path:
            state = torch.load(pretrained_val_path, map_location="cpu")
            # Load body weights, ignoring classification head
            base_state = {k: v for k, v in state.items() if not k.startswith("head.")}
            missing, unexpected = base.load_state_dict(base_state, strict=False)
            print(f"Loaded pretrained spectrum encoder body. Missing keys: {missing}, Unexpected: {unexpected}", flush=True)

        self.sin_enc = base.sin_enc
        self.peak_proj = base.peak_proj
        self.precursor_proj = base.precursor_proj
        self.transformer = base.transformer

        self.spec_proj = nn.Linear(d_model, proj_dim)

        self.struct_mlp = nn.Sequential(
            nn.Linear(4096, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, proj_dim),
        )

        self.logit_scale = nn.Parameter(torch.tensor(INITIAL_LOGIT_SCALE, dtype=torch.float32))

    def encode_spectrum(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_meta: torch.Tensor,
    ) -> torch.Tensor:
        """Encode spectra to normalized embeddings of shape (B, 256)."""
        B = peak_mz.shape[0]
        loss_mz = torch.clamp(prec_mz - peak_mz, min=0.0)
        mz_enc = self.sin_enc(peak_mz)
        loss_enc = self.sin_enc(loss_mz)
        log_int = torch.log(peak_int.clamp(min=1e-5)).unsqueeze(-1)
        peak_feats = torch.cat([mz_enc, loss_enc, log_int], dim=-1)
        peak_tokens = self.peak_proj(peak_feats)

        prec_enc = self.sin_enc(prec_mz)
        prec_feats = torch.cat([prec_enc.squeeze(1), prec_meta], dim=-1)
        prec_token = self.precursor_proj(prec_feats).unsqueeze(1)

        tokens = torch.cat([prec_token, peak_tokens], dim=1)
        prec_pad = torch.zeros((B, 1), dtype=torch.bool, device=tokens.device)
        peak_pad = ~peak_mask
        key_padding_mask = torch.cat([prec_pad, peak_pad], dim=1)

        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        cls_token = encoded[:, 0]
        z_spec = F.normalize(self.spec_proj(cls_token), p=2, dim=-1)
        return z_spec

    def encode_structure(self, bits: torch.Tensor, log1p_counts: torch.Tensor) -> torch.Tensor:
        """Encode structures to normalized embeddings of shape (N, 256)."""
        x = torch.cat([bits, log1p_counts], dim=-1)
        z_struct = F.normalize(self.struct_mlp(x), p=2, dim=-1)
        return z_struct

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_meta: torch.Tensor,
        bits_flat: torch.Tensor,
        counts_flat: torch.Tensor,
        cand_counts: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass for InfoNCE loss over true structure + mined negatives.

        Returns (logits, targets).
        """
        B = peak_mz.shape[0]
        z_spec = self.encode_spectrum(peak_mz, peak_int, peak_mask, prec_mz, prec_meta)  # (B, 256)
        z_struct_flat = self.encode_structure(bits_flat, counts_flat)  # (total_cands, 256)

        max_cands = max(cand_counts)
        z_struct_padded = torch.zeros((B, max_cands, 256), dtype=z_spec.dtype, device=z_spec.device)
        cand_mask = torch.zeros((B, max_cands), dtype=torch.bool, device=z_spec.device)

        offset = 0
        for b, count in enumerate(cand_counts):
            z_struct_padded[b, :count] = z_struct_flat[offset : offset + count]
            cand_mask[b, :count] = True
            offset += count

        scale = self.logit_scale.clamp(max=np.log(100.0)).exp()
        logits = torch.einsum("bd,bcd->bc", z_spec, z_struct_padded) * scale
        logits.masked_fill_(~cand_mask, -1e4)

        targets = torch.zeros(B, dtype=torch.long, device=z_spec.device)
        return logits, targets


def train_contrastive_model(epochs: int = DEFAULT_EPOCHS, batch_size: int = BATCH_SIZE, lr: float = LR, resume: bool = False):
    processed_dir = ROOT / "data/processed"
    raw_dir = ROOT / "data/raw"
    models_dir = ROOT / "models"
    experiments_dir = ROOT / ".ai/experiments"
    models_dir.mkdir(parents=True, exist_ok=True)
    experiments_dir.mkdir(parents=True, exist_ok=True)

    print("--- T-038 Contrastive Spectrum-Structure Ranker Training ---", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0)})", flush=True)

    # 1. Load splits and structures
    print("Loading T-023 splits and T-037 mined structures...", flush=True)
    splits = np.load(processed_dir / "t023_splits.npz")
    train_rows = splits["train_rows"]
    val_rows = splits["val_rows"]

    s = np.load(processed_dir / "t037/structures.npz")
    ik14_all = s["ik14"].astype(str)
    split_all = s["split"]
    truth_row_all = s["truth_row"]
    neg_offsets = s["neg_offsets"]
    neg_rows = s["neg_rows"]

    train_struct_idx = np.flatnonzero(split_all == 0)
    val_struct_idx = np.flatnonzero(split_all == 1)
    n_train_structs = len(train_struct_idx)
    n_val_structs = len(val_struct_idx)
    print(f"Honest train structures: {n_train_structs:,} | Holdout val structures: {n_val_structs:,}", flush=True)

    # 2. Load spectrum metadata and peak stores
    print("Loading spectrum metadata and peak arrays...", flush=True)
    meta = pl.read_parquet(
        raw_dir / "train.parquet",
        columns=["inchikey14", "adduct", "precursor_mz", "ionization_mode", "instrument_type", "collision_energy_ev", "ingest_lib"],
    )
    precursor_mzs, meta_features = extract_metadata_features(meta)

    offsets = np.load(processed_dir / "peaks_offsets.npy")
    mz = np.load(processed_dir / "peaks_mz.npy", mmap_mode="r")
    intensity = np.load(processed_dir / "peaks_intensity.npy", mmap_mode="r")

    # Domain weights
    is_timstof = (meta["instrument_type"] == "timsTOF").fill_null(False).to_numpy()
    is_np_lib = meta["ingest_lib"].is_in(["gnps", "riken", "enveda-np-examples"]).fill_null(False).to_numpy()
    weights_all = np.where(is_timstof | is_np_lib, 3.0, 1.0).astype(np.float32)

    # 3. Prebuild contiguous structure-to-spectra mapping for train
    print("Building structure-to-spectra sampling tables (timsTOF & NP libraries x3)...", flush=True)
    train_meta = meta[train_rows].with_columns([
        pl.Series("row", train_rows),
        pl.Series("weight", weights_all[train_rows]),
    ])

    grouped = {
        ik: (r, w)
        for ik, r, w in train_meta.group_by("inchikey14").agg([
            pl.col("row"),
            pl.col("weight"),
        ]).iter_rows()
    }

    struct_offsets = [0]
    flat_spec_rows = []
    flat_spec_weights = []
    for s_idx in train_struct_idx:
        ik = ik14_all[s_idx]
        r, w = grouped[ik]
        flat_spec_rows.extend(r)
        flat_spec_weights.extend(w)
        struct_offsets.append(len(flat_spec_rows))

    flat_spec_rows = np.array(flat_spec_rows, dtype=np.int64)
    flat_spec_weights = np.array(flat_spec_weights, dtype=np.float32)
    struct_offsets = np.array(struct_offsets, dtype=np.int64)
    print(f"Sampling tables ready: {len(flat_spec_rows):,} spectra across {len(struct_offsets)-1:,} train structures.", flush=True)

    # Fixed representative spectrum for validation structures (reproducible across epochs)
    val_meta = meta[val_rows].with_columns([
        pl.Series("row", val_rows),
        pl.Series("weight", weights_all[val_rows]),
    ])
    val_grouped = {
        ik: (r, w)
        for ik, r, w in val_meta.group_by("inchikey14").agg([
            pl.col("row"),
            pl.col("weight"),
        ]).iter_rows()
    }
    rng_val = np.random.default_rng(SEED)
    val_sampled_spectra = np.zeros(n_val_structs, dtype=np.int64)
    for i, s_idx in enumerate(val_struct_idx):
        ik = ik14_all[s_idx]
        r, w = val_grouped[ik]
        p = np.array(w, dtype=np.float64) / sum(w)
        val_sampled_spectra[i] = rng_val.choice(r, p=p)

    # 4. SparseStore for candidate fingerprints
    print("Loading SparseStore from data/processed/t037...", flush=True)
    store = SparseStore(processed_dir / "t037")
    print(f"SparseStore loaded: {len(store):,} rows across {len(store.chunks)} chunks.", flush=True)

    # 5. Initialize Contrastive Model
    val_model_path = models_dir / "fp_transformer_val_w.pt"
    if not val_model_path.exists():
        raise FileNotFoundError(f"Missing validation model {val_model_path}! Never train on full-data model.")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = ContrastiveRanker(pretrained_val_path=val_model_path).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_val_acc = 0.0
    best_val_mrr = 0.0
    start_epoch = 1

    checkpoint_path = models_dir / "contrastive_val_checkpoint.pt"
    best_model_path = models_dir / "contrastive_val.pt"
    log_path = experiments_dir / "t038_training_log.json"

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_mrr": [],
        "lr": [],
        "temperature": [],
        "epoch_sec": [],
        "total_sec": [],
    }

    if resume and checkpoint_path.exists():
        print(f"Resuming from checkpoint {checkpoint_path}...", flush=True)
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        best_val_mrr = ckpt.get("best_val_mrr", 0.0)
        print(f"Resumed at epoch {start_epoch} (best val acc: {best_val_acc:.4f}, best val mrr: {best_val_mrr:.4f})", flush=True)
        if log_path.exists():
            try:
                history = json.loads(log_path.read_text())
            except Exception:
                pass

    n_train_batches = (n_train_structs + batch_size - 1) // batch_size
    n_val_batches = (n_val_structs + batch_size - 1) // batch_size

    # Reusable buffers for batch building
    mz_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    int_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    mask_buf = np.zeros((batch_size, MAX_PEAKS), dtype=bool)

    t_training_start = time.time()
    print(f"\n{'='*75}\nStarting Contrastive Spectrum-Structure Ranker Training ({epochs} epochs)...\n{'='*75}", flush=True)

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()
        model.train()

        # Step A: Sample one spectrum per structure for this epoch (timsTOF/NP x3 weighted)
        rng_epoch = np.random.default_rng(SEED + epoch)
        random_floats = rng_epoch.random(n_train_structs, dtype=np.float32)
        train_sampled_spectra = np.zeros(n_train_structs, dtype=np.int64)
        sample_spectrum_per_struct(struct_offsets, flat_spec_rows, flat_spec_weights, random_floats, train_sampled_spectra)

        # Shuffle structures for this epoch
        struct_perm = rng_epoch.permutation(n_train_structs)

        train_loss_sum = 0.0
        train_acc_sum = 0.0
        n_processed = 0

        for b_idx in range(n_train_batches):
            b_start = b_idx * batch_size
            b_end = min(b_start + batch_size, n_train_structs)
            batch_struct_indices = struct_perm[b_start:b_end]
            B = len(batch_struct_indices)

            # 1. Spectrum batch
            sub_spectra = train_sampled_spectra[batch_struct_indices]
            mz_buf[:B].fill(0.0)
            int_buf[:B].fill(0.0)
            mask_buf[:B].fill(False)

            extract_batch_peaks(offsets, mz, intensity, sub_spectra, mz_buf[:B], int_buf[:B], mask_buf[:B])

            p_mz = torch.from_numpy(mz_buf[:B]).to(device, non_blocking=True)
            p_int = torch.from_numpy(int_buf[:B]).to(device, non_blocking=True)
            p_mask = torch.from_numpy(mask_buf[:B]).to(device, non_blocking=True)
            prec_mz = torch.from_numpy(precursor_mzs[sub_spectra, None]).to(device, non_blocking=True)
            prec_meta = torch.from_numpy(meta_features[sub_spectra]).to(device, non_blocking=True)

            # 2. Candidate structures for each structure in batch (true structure + mined negatives)
            batch_orig_s_idx = train_struct_idx[batch_struct_indices]
            cand_rows_list = []
            cand_counts = []

            for s_idx in batch_orig_s_idx:
                t_row = truth_row_all[s_idx]
                lo = neg_offsets[s_idx]
                hi = neg_offsets[s_idx + 1]
                cand_rows_list.append(t_row)
                cand_rows_list.extend(neg_rows[lo:hi])
                cand_counts.append(1 + (hi - lo))

            cand_rows_arr = np.array(cand_rows_list, dtype=np.int64)
            cand_counts_uint8 = extract_sparse_counts(store, cand_rows_arr)

            bits_np = (cand_counts_uint8 > 0).astype(np.float32)
            counts_log1p_np = np.log1p(cand_counts_uint8.astype(np.float32))

            bits_t = torch.from_numpy(bits_np).to(device, non_blocking=True)
            counts_t = torch.from_numpy(counts_log1p_np).to(device, non_blocking=True)

            # 3. Model forward + backward
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits, targets = model(p_mz, p_int, p_mask, prec_mz, prec_meta, bits_t, counts_t, cand_counts)
                loss = F.cross_entropy(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_loss = loss.item()
            batch_acc = (logits.argmax(dim=-1) == 0).float().mean().item()
            train_loss_sum += batch_loss
            train_acc_sum += batch_acc
            n_processed += 1

            if (b_idx + 1) % 200 == 0 or (b_idx + 1) == n_train_batches:
                elapsed_cur = time.time() - epoch_start
                rate = (b_idx + 1) * batch_size / elapsed_cur
                cur_scale = model.logit_scale.clamp(max=np.log(100.0)).exp().item()
                cur_temp = 1.0 / cur_scale
                print(
                    f"Epoch {epoch:02d}/{epochs} | Batch {b_idx + 1:04d}/{n_train_batches} ({(b_idx + 1)/n_train_batches:.1%}) | "
                    f"Loss: {train_loss_sum/n_processed:.4f} | Acc: {train_acc_sum/n_processed:.4f} | "
                    f"Temp: {cur_temp:.4f} | Rate: {rate:.0f} struct/s | Elapsed: {elapsed_cur:.1f}s",
                    flush=True,
                )

        train_loss = train_loss_sum / max(1, n_processed)
        train_acc = train_acc_sum / max(1, n_processed)

        # Step B: Evaluation on Holdout Validation Structures (5,266 structures)
        print(f"\nEvaluating on {n_val_structs:,} holdout validation structures...", flush=True)
        model.eval()
        val_loss_sum = 0.0
        val_acc_sum = 0.0
        val_mrr_sum = 0.0
        val_processed = 0

        with torch.no_grad():
            for b_idx in range(n_val_batches):
                b_start = b_idx * batch_size
                b_end = min(b_start + batch_size, n_val_structs)
                batch_val_indices = np.arange(b_start, b_end)
                B = len(batch_val_indices)

                sub_spectra = val_sampled_spectra[batch_val_indices]
                mz_buf[:B].fill(0.0)
                int_buf[:B].fill(0.0)
                mask_buf[:B].fill(False)

                extract_batch_peaks(offsets, mz, intensity, sub_spectra, mz_buf[:B], int_buf[:B], mask_buf[:B])

                p_mz = torch.from_numpy(mz_buf[:B]).to(device, non_blocking=True)
                p_int = torch.from_numpy(int_buf[:B]).to(device, non_blocking=True)
                p_mask = torch.from_numpy(mask_buf[:B]).to(device, non_blocking=True)
                prec_mz = torch.from_numpy(precursor_mzs[sub_spectra, None]).to(device, non_blocking=True)
                prec_meta = torch.from_numpy(meta_features[sub_spectra]).to(device, non_blocking=True)

                batch_orig_s_idx = val_struct_idx[batch_val_indices]
                cand_rows_list = []
                cand_counts = []

                for s_idx in batch_orig_s_idx:
                    t_row = truth_row_all[s_idx]
                    lo = neg_offsets[s_idx]
                    hi = neg_offsets[s_idx + 1]
                    cand_rows_list.append(t_row)
                    cand_rows_list.extend(neg_rows[lo:hi])
                    cand_counts.append(1 + (hi - lo))

                cand_rows_arr = np.array(cand_rows_list, dtype=np.int64)
                cand_counts_uint8 = extract_sparse_counts(store, cand_rows_arr)

                bits_np = (cand_counts_uint8 > 0).astype(np.float32)
                counts_log1p_np = np.log1p(cand_counts_uint8.astype(np.float32))

                bits_t = torch.from_numpy(bits_np).to(device, non_blocking=True)
                counts_t = torch.from_numpy(counts_log1p_np).to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    logits, targets = model(p_mz, p_int, p_mask, prec_mz, prec_meta, bits_t, counts_t, cand_counts)
                    v_loss = F.cross_entropy(logits, targets)

                val_loss_sum += v_loss.item() * B

                # Ranking accuracy and MRR
                # Truth is at index 0. We compute rank of index 0 among valid candidates.
                ranks = (logits > logits[:, 0:1]).sum(dim=-1) + 1  # 1-indexed rank
                val_acc_sum += (ranks == 1).float().sum().item()
                val_mrr_sum += (1.0 / ranks.float()).sum().item()
                val_processed += B

        val_loss = val_loss_sum / max(1, val_processed)
        val_acc = val_acc_sum / max(1, val_processed)
        val_mrr = val_mrr_sum / max(1, val_processed)

        epoch_sec = time.time() - epoch_start
        total_sec = time.time() - t_training_start
        cur_lr = optimizer.param_groups[0]["lr"]
        cur_scale = model.logit_scale.clamp(max=np.log(100.0)).exp().item()
        cur_temp = 1.0 / cur_scale

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_mrr"].append(val_mrr)
        history["lr"].append(cur_lr)
        history["temperature"].append(cur_temp)
        history["epoch_sec"].append(epoch_sec)
        history["total_sec"].append(total_sec)

        log_path.write_text(json.dumps(history, indent=2))

        print(
            f"\n>>> Epoch {epoch:02d}/{epochs} SUMMARY:\n"
            f"    Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}\n"
            f"    Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.4f} | Val MRR: {val_mrr:.4f}\n"
            f"    Temp:       {cur_temp:.4f} | LR: {cur_lr:.6f} | Epoch time: {epoch_sec:.1f}s ({epoch_sec/60:.1f}m)\n",
            flush=True,
        )

        scheduler.step()

        # Save checkpoint at EVERY epoch
        epoch_ckpt_path = models_dir / f"contrastive_val_epoch{epoch}.pt"
        print(f"Saving epoch {epoch} checkpoint to {epoch_ckpt_path}...", flush=True)
        torch.save(model.state_dict(), epoch_ckpt_path)

        # Save running state for resume
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
                "best_val_acc": best_val_acc,
                "best_val_mrr": best_val_mrr,
            },
            checkpoint_path,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_mrr = val_mrr
            print(f"  [+] New best val acc: {best_val_acc:.4f} (MRR: {best_val_mrr:.4f})! Saving to {best_model_path}...", flush=True)
            torch.save(model.state_dict(), best_model_path)

    print(f"\nTraining completed in {time.time() - t_training_start:.1f}s.", flush=True)
    print(f"Best model saved to {best_model_path} (best val acc: {best_val_acc:.4f}, val MRR: {best_val_mrr:.4f}).", flush=True)
    return best_model_path, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Contrastive Spectrum-Structure Ranker")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LR, help="Learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    args = parser.parse_args()
    train_contrastive_model(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, resume=args.resume)
