"""Spectrum-to-fingerprint MLP model, batch generation, training and candidate scoring."""

import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from numba import njit, prange

from src.chem import ADDUCTS, neutral_mass
from src.fingerprints import unpack_fingerprints
from src.validation import training_mask

# Dimensions and constants
BIN_RES = 0.1
MAX_MZ = 1000.0
NUM_PEAK_BINS = int(MAX_MZ / BIN_RES)  # 10000
TEST_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+Cl]-", "[M+K]+"]
NUM_ADDUCT_FEATURES = len(TEST_ADDUCTS) + 1  # 8
NUM_META_FEATURES = 1 + NUM_ADDUCT_FEATURES + 1 + 1 + 1  # 12 (mass, adduct, mode, timstof, ce)
INPUT_DIM = NUM_PEAK_BINS + NUM_META_FEATURES  # 10012
FP_DIM = 2048

DEFAULT_ADDUCT = {"positive": "[M+H]+", "negative": "[M-H]-"}
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "fp_model.pt"


@njit(parallel=True)
def bin_peaks_batch(
    offsets: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    batch_indices: np.ndarray,
    out: np.ndarray,
) -> None:
    """Bin peaks at 0.1 Da up to 1000 Da taking the max intensity per bin.

    out must be a pre-zeroed array of shape (len(batch_indices), 10000) float32.
    """
    n = len(batch_indices)
    for b in prange(n):
        idx = batch_indices[b]
        lo = offsets[idx]
        hi = offsets[idx + 1]
        for p in range(lo, hi):
            m = mz[p]
            if 0.0 <= m < MAX_MZ:
                k = int(m * 10.0)
                val = intensity[p]
                if val > out[b, k]:
                    out[b, k] = val


def extract_metadata_features(meta: pl.DataFrame) -> np.ndarray:
    """Precompute the 12 metadata features for all rows in meta.

    Features:
    0: precursor neutral mass (float32)
    1-8: adduct one-hot (7 test adducts + other)
    9: ionization mode (1.0 for positive, 0.0 for negative)
    10: timsTOF flag (1.0 if instrument_type == 'timsTOF' else 0.0)
    11: collision energy mean (float32, or -1.0 if missing/null)
    """
    n = len(meta)
    out = np.zeros((n, NUM_META_FEATURES), dtype=np.float32)

    # 1. Precursor neutral mass
    mzs = meta["precursor_mz"].to_numpy()
    adducts = meta["adduct"].to_list()
    modes = meta["ionization_mode"].to_list()

    neutral_masses = np.empty(n, dtype=np.float32)
    for i in range(n):
        add = adducts[i]
        mz_val = mzs[i]
        mass = neutral_mass(mz_val, add) if add is not None else None
        if mass is None:
            def_add = DEFAULT_ADDUCT.get(modes[i], "[M+H]+")
            mass = neutral_mass(mz_val, def_add)
        neutral_masses[i] = mass if mass is not None else -1.0
    out[:, 0] = neutral_masses

    # 2. Adduct one-hot (8 features)
    for col_idx, add_name in enumerate(TEST_ADDUCTS):
        is_add = meta["adduct"] == add_name
        out[:, 1 + col_idx] = is_add.fill_null(False).cast(pl.Float32).to_numpy()
    is_test_adduct = meta["adduct"].is_in(pl.Series(TEST_ADDUCTS).implode()).fill_null(False)
    out[:, 1 + len(TEST_ADDUCTS)] = (~is_test_adduct).cast(pl.Float32).to_numpy()

    # 3. Ionization mode
    out[:, 9] = (meta["ionization_mode"] == "positive").fill_null(False).cast(pl.Float32).to_numpy()

    # 4. timsTOF flag
    out[:, 10] = (meta["instrument_type"] == "timsTOF").fill_null(False).cast(pl.Float32).to_numpy()

    # 5. Collision energy mean
    ce_means = meta["collision_energy_ev"].list.mean().fill_null(-1.0).cast(pl.Float32).to_numpy()
    out[:, 11] = ce_means

    return out


class SpectrumMLP(nn.Module):
    """MLP mapping spectrum features (10012) -> 1024 -> 1024 -> 2048 bit probabilities."""

    def __init__(
        self,
        in_features: int = INPUT_DIM,
        hidden_dim: int = 1024,
        out_features: int = FP_DIM,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape (B, 2048)."""
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Returns sigmoid probabilities of shape (B, 2048)."""
        return torch.sigmoid(self.forward(x))


def soft_tanimoto(p: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Soft Tanimoto similarity between predicted probabilities p and binary fingerprints b.

    p: (2048,) array of probabilities in [0, 1].
    b: (K, 2048) array of binary bits in {0, 1} or float.
    Returns: (K,) array of soft Tanimoto similarities in [0, 1].
    Formula: sum(p*b) / (sum(p) + sum(b) - sum(p*b))
    """
    dot = b @ p  # shape (K,)
    sum_p = p.sum()
    sum_b = b.sum(axis=-1)
    denom = sum_p + sum_b - dot
    denom = np.where(denom <= 0.0, 1.0, denom)
    return np.where(denom <= 0.0, 0.0, dot / denom)


def bernoulli_log_likelihood(p: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Bernoulli log-likelihood between predicted probabilities p and binary fingerprints b.

    p: (2048,) array of probabilities in [0, 1].
    b: (K, 2048) array of binary bits in {0, 1}.
    Returns: (K,) array of log-likelihood scores.
    Formula: sum(b * log(p) + (1 - b) * log(1 - p))
    """
    p_clamped = np.clip(p, eps, 1.0 - eps)
    log_p = np.log(p_clamped)
    log_1_p = np.log(1.0 - p_clamped)
    return b @ log_p + (1.0 - b) @ log_1_p


class BatchGenerator:
    """Generates dense (B, 10012) feature tensors and (B, 2048) target tensors."""

    def __init__(
        self,
        row_indices: np.ndarray,
        struct_indices: np.ndarray,
        offsets: np.ndarray,
        mz: np.ndarray,
        intensity: np.ndarray,
        meta_features: np.ndarray,
        packed_fps: np.ndarray,
        batch_size: int = 1024,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.row_indices = row_indices
        self.struct_indices = struct_indices
        self.offsets = offsets
        self.mz = mz
        self.intensity = intensity
        self.meta_features = meta_features
        self.packed_fps = packed_fps
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.n_samples = len(row_indices)

    def __len__(self) -> int:
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        order = self.rng.permutation(self.n_samples) if self.shuffle else np.arange(self.n_samples)
        X_buf = np.zeros((self.batch_size, INPUT_DIM), dtype=np.float32)
        y_buf = np.zeros((self.batch_size, FP_DIM), dtype=np.float32)

        for start in range(0, self.n_samples, self.batch_size):
            batch_slice = order[start : start + self.batch_size]
            B = len(batch_slice)
            sub_rows = self.row_indices[batch_slice]

            # 1. Peaks
            X_buf[:B, :NUM_PEAK_BINS].fill(0)
            bin_peaks_batch(self.offsets, self.mz, self.intensity, sub_rows, X_buf[:B, :NUM_PEAK_BINS])

            # 2. Metadata
            X_buf[:B, NUM_PEAK_BINS:] = self.meta_features[sub_rows]

            # 3. Target fingerprints
            batch_struct = self.struct_indices[sub_rows]
            batch_packed = self.packed_fps[batch_struct]
            y_buf[:B] = unpack_fingerprints(batch_packed)

            yield torch.from_numpy(X_buf[:B].copy()), torch.from_numpy(y_buf[:B].copy())


def create_train_val_splits(
    meta: pl.DataFrame,
    queries: pl.DataFrame,
    match_key_of: dict[str, str],
    holdout_frac: float = 0.02,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split rows into train and validation sets by structure.

    Validation structures are held out (2%) from allowed training structures.
    """
    mask = training_mask(meta, queries, match_key_of)
    allowed_indices = np.where(mask)[0]
    allowed_meta = meta[allowed_indices]

    unique_structs = np.array(sorted(allowed_meta["inchikey14"].unique()))
    rng = np.random.default_rng(seed)
    shuffled_structs = rng.permutation(unique_structs)

    n_val_structs = int(len(unique_structs) * holdout_frac)
    val_struct_set = set(shuffled_structs[:n_val_structs])

    is_val = allowed_meta["inchikey14"].is_in(pl.Series(list(val_struct_set), dtype=pl.String).implode()).to_numpy()
    val_rows = allowed_indices[is_val]
    train_rows = allowed_indices[~is_val]

    return train_rows, val_rows


def export_holdout_structures(
    meta: pl.DataFrame,
    queries: pl.DataFrame,
    match_key_of: dict[str, str],
    out_path: Path = Path("data/processed/fp_holdout_structures.parquet"),
    holdout_frac: float = 0.02,
    seed: int = 42,
) -> pl.DataFrame:
    """Export the 2% hold-out structure list (inchikey14) for ranker training (D-010)."""
    mask = training_mask(meta, queries, match_key_of)
    allowed_indices = np.where(mask)[0]
    allowed_meta = meta[allowed_indices]

    unique_structs = np.array(sorted(allowed_meta["inchikey14"].unique()))
    rng = np.random.default_rng(seed)
    shuffled_structs = rng.permutation(unique_structs)

    n_val_structs = int(len(unique_structs) * holdout_frac)
    val_struct_set = shuffled_structs[:n_val_structs]

    df = pl.DataFrame({"inchikey14": sorted(val_struct_set)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path)
    print(f"Exported {len(df)} holdout structures to {out_path}")
    return df


def train_spectrum_model(
    model: SpectrumMLP,
    train_gen: BatchGenerator,
    val_gen: BatchGenerator,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 4,
    time_budget_sec: float = 7200.0,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
    save_path: Path = MODEL_PATH,
    tims_weight: float = 1.0,
    lr_scheduler: str | None = None,
) -> dict:
    """Train the MLP with BCE loss, AdamW, early stopping and time budget."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    criterion = nn.BCEWithLogitsLoss(reduction="none" if tims_weight != 1.0 else "mean")
    val_criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    patience_counter = 0

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "elapsed_sec": [],
        "lr": [],
    }

    t0 = time.time()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Training on device: {device} | Max epochs: {epochs} | Time budget: {time_budget_sec:.0f}s")
    if tims_weight != 1.0:
        print(f"  -> timsTOF sample weight: {tims_weight}x")
    if lr_scheduler is not None:
        print(f"  -> LR scheduler: {lr_scheduler}")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        elapsed_total = epoch_start - t0
        if elapsed_total >= time_budget_sec:
            print(f"Time budget of {time_budget_sec}s reached ({elapsed_total:.1f}s). Stopping training.")
            break

        # Train
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        for X_batch, y_batch in train_gen:
            if time.time() - t0 >= time_budget_sec:
                break
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(X_batch)

            if tims_weight != 1.0:
                is_timstof = X_batch[:, NUM_PEAK_BINS + 10]
                w = torch.where(is_timstof == 1.0, float(tims_weight), 1.0)
                loss_per_elem = criterion(logits, y_batch)
                loss = (loss_per_elem.mean(dim=-1) * w).sum() / w.sum()
            else:
                loss = criterion(logits, y_batch)

            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            n_train_batches += 1

        train_loss = train_loss_sum / max(1, n_train_batches)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for X_val, y_val in val_gen:
                X_val = X_val.to(device, non_blocking=True)
                y_val = y_val.to(device, non_blocking=True)
                logits = model(X_val)
                loss = val_criterion(logits, y_val)
                val_loss_sum += loss.item()
                n_val_batches += 1

        val_loss = val_loss_sum / max(1, n_val_batches)
        elapsed_epoch = time.time() - epoch_start
        total_time = time.time() - t0
        current_lr = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["elapsed_sec"].append(total_time)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | lr: {current_lr:.6f} | Epoch: {elapsed_epoch:.1f}s | Total: {total_time:.1f}s"
        )

        if scheduler is not None:
            scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_weights, save_path)
            print(f"  -> Best model saved to {save_path} (val loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered after {epoch} epochs (best epoch {best_epoch}: {best_val_loss:.4f}).")
                break

    if best_weights is not None:
        model.load_state_dict(best_weights)
        print(f"Loaded best weights from epoch {best_epoch} with val loss {best_val_loss:.4f}")

    return history


def predict_query_spectra(
    model: SpectrumMLP,
    query_row_indices: np.ndarray,
    offsets: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    meta_features: np.ndarray,
    batch_size: int = 1024,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
) -> np.ndarray:
    """Predict 2048 bit probabilities for the specified query spectrum rows."""
    model = model.to(device)
    model.eval()

    n = len(query_row_indices)
    preds = np.empty((n, FP_DIM), dtype=np.float32)

    binned_buf = np.zeros((batch_size, NUM_PEAK_BINS), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sub_rows = query_row_indices[start:end]
            B = len(sub_rows)

            if B == batch_size:
                binned_buf.fill(0)
                bin_peaks_batch(offsets, mz, intensity, sub_rows, binned_buf)
                batch_binned = binned_buf
            else:
                curr_binned = np.zeros((B, NUM_PEAK_BINS), dtype=np.float32)
                bin_peaks_batch(offsets, mz, intensity, sub_rows, curr_binned)
                batch_binned = curr_binned

            batch_meta = meta_features[sub_rows]
            X = np.hstack([batch_binned[:B], batch_meta])
            X_tensor = torch.from_numpy(X).to(device)

            probs = model.predict_proba(X_tensor).cpu().numpy()
            preds[start:end] = probs

    return preds


def predict_molecules(
    model_path: str | Path,
    query_rows_by_molecule: dict[str, list[int] | np.ndarray],
    offsets: np.ndarray | None = None,
    mz: np.ndarray | None = None,
    intensity: np.ndarray | None = None,
    meta_features: np.ndarray | None = None,
    meta_path: str | Path | None = None,
    processed_dir: str | Path = Path("data/processed"),
    batch_size: int = 1024,
    device: str | torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Predict mean 2048 bit probabilities per molecule.

    model_path: path to saved SpectrumMLP state_dict (.pt).
    query_rows_by_molecule: mapping molecule_id -> list of train/query spectrum row indices.
    Returns: dict mapping molecule_id -> (2048,) float32 array of bit probabilities.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(model_path, weights_only=True, map_location=device)
    hidden_dim = ckpt["net.0.weight"].shape[0] if "net.0.weight" in ckpt else 1024
    in_features = ckpt["net.0.weight"].shape[1] if "net.0.weight" in ckpt else INPUT_DIM
    out_features = ckpt["net.6.weight"].shape[0] if "net.6.weight" in ckpt else FP_DIM

    model = SpectrumMLP(in_features=in_features, hidden_dim=hidden_dim, out_features=out_features)
    model.load_state_dict(ckpt)
    model.to(device)
    model.eval()

    processed = Path(processed_dir)
    if offsets is None:
        offsets = np.load(processed / "peaks_offsets.npy")
    if mz is None:
        mz = np.load(processed / "peaks_mz.npy")
    if intensity is None:
        intensity = np.load(processed / "peaks_intensity.npy")
    if meta_features is None:
        if meta_path is None:
            meta_path = Path("data/raw/train.parquet")
        meta = pl.read_parquet(
            meta_path,
            columns=["inchikey14", "adduct", "precursor_mz", "ionization_mode", "instrument_type", "collision_energy_ev"],
        )
        meta_features = extract_metadata_features(meta)

    all_rows = []
    for rows in query_rows_by_molecule.values():
        all_rows.extend(rows)
    unique_rows = np.unique(np.asarray(all_rows, dtype=np.int64))

    if len(unique_rows) == 0:
        return {mid: np.zeros(out_features, dtype=np.float32) for mid in query_rows_by_molecule}

    preds = predict_query_spectra(
        model, unique_rows, offsets, mz, intensity, meta_features, batch_size=batch_size, device=device
    )
    row_to_pred = {r: p for r, p in zip(unique_rows, preds)}

    mol_preds = {}
    for mid, rows in query_rows_by_molecule.items():
        if len(rows) == 0:
            mol_preds[mid] = np.zeros(out_features, dtype=np.float32)
        else:
            mol_preds[mid] = np.mean([row_to_pred[r] for r in rows], axis=0)

    return mol_preds



def evaluate_fp_model(
    model: SpectrumMLP,
    pool,
    pool_fps: np.ndarray,
    queries: pl.DataFrame,
    meta: pl.DataFrame,
    structures: pl.DataFrame,
    offsets: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    meta_features: np.ndarray,
    scoring: str = "soft_tanimoto",
    k: int = 25,
    compute_isomer: bool = True,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
    fp_rows: np.ndarray | None = None,
    pool_structures: pl.DataFrame | None = None,
) -> dict[str, dict[str, float]]:
    """Evaluate spectrum-to-fingerprint model on both 'np' and 'control' validation sets.

    scoring: 'soft_tanimoto' or 'bernoulli'
    Returns: dict mapping split name ('np', 'control') to metric dict ('mrr', 'top1', 'hit_at_25', 'molecules', and optionally isomer MRR).
    """
    from src.analogs import pool_fingerprint_rows
    from src.candidates import molecule_masses, top_unique
    from src.evaluation import evaluate_keys

    scoring_fn = soft_tanimoto if scoring == "soft_tanimoto" else bernoulli_log_likelihood

    if fp_rows is None:
        if pool_structures is None:
            pool_structures = pl.read_parquet("data/processed/candidate_pool.parquet")
        fp_rows = pool_fingerprint_rows(pool_structures)

    pool_formulas = None
    if compute_isomer:
        if pool_structures is not None and "formula" in pool_structures.columns:
            pool_formulas = pool_structures["formula"].to_numpy()
        else:
            pool_formulas = pl.read_parquet("data/processed/candidate_pool.parquet", columns=["formula"])["formula"].to_numpy()

    query_row_indices = queries["row_idx"].to_numpy()
    query_preds = predict_query_spectra(
        model, query_row_indices, offsets, mz, intensity, meta_features, batch_size=1024, device=device
    )
    row_idx_to_pred = {r_idx: pred for r_idx, pred in zip(query_row_indices, query_preds)}

    spectra = queries.join(meta.with_row_index("row_idx"), on="row_idx")
    struct_cols = ["exact_mass", "smiles"]
    if "formula" in structures.columns:
        struct_cols.append("formula")
    molecules = (
        molecule_masses(spectra)
        .join(queries.select("molecule_id", "split").unique(), on="molecule_id")
        .join(structures.select(pl.col("inchikey14").alias("molecule_id"), *struct_cols), on="molecule_id")
        .sort("split", "molecule_id")
    )

    truth_keys = dict(zip(molecules["molecule_id"], pool.key_cache.get_many(molecules["molecule_id"], molecules["smiles"])))
    query_rows_by_mol = dict(queries.group_by("molecule_id").agg(pl.col("row_idx")).iter_rows())

    results = {}
    for split in ["np", "control"]:
        split_mols = molecules.filter(pl.col("split") == split)
        pred_keys = {}
        iso_rr_list = []
        rand_rr_list = []
        iso_rr_all_list = []
        rand_rr_all_list = []

        for row in split_mols.iter_rows(named=True):
            mid = row["molecule_id"]
            mass = row["mass"]
            target_key = truth_keys[mid]
            spec_rows = query_rows_by_mol[mid]
            p_mol = np.mean([row_idx_to_pred[r] for r in spec_rows], axis=0)

            cand_idx = pool.window(mass, ppm=10.0)
            if len(cand_idx) == 0:
                pred_keys[mid] = []
                if compute_isomer:
                    iso_rr_list.append(0.0)
                    iso_rr_all_list.append(0.0)
                    rand_rr_list.append(0.0)
                    rand_rr_all_list.append(0.0)
                continue

            cand_packed = pool_fps[fp_rows[cand_idx]]
            cand_bits = np.unpackbits(cand_packed, axis=-1).astype(np.float32)
            scores = scoring_fn(p_mol, cand_bits)
            ranked_idx = cand_idx[np.argsort(-scores)]
            top25_idx = top_unique(pool, ranked_idx, k=k)
            pred_keys[mid] = pool.keys_of(top25_idx)

            if compute_isomer and pool_formulas is not None and "formula" in row:
                target_formula = row["formula"]
                cand_forms = pool_formulas[fp_rows[cand_idx]]
                iso_mask = (cand_forms == target_formula)
                iso_cand_idx = cand_idx[iso_mask]
                iso_scores = scores[iso_mask]
                ranked_iso_idx = iso_cand_idx[np.argsort(-iso_scores)]

                ranked_iso_keys = pool.keys_of(ranked_iso_idx)
                seen_iso = set()
                unique_ranked_iso_keys = []
                for rk in ranked_iso_keys:
                    if rk not in seen_iso:
                        seen_iso.add(rk)
                        unique_ranked_iso_keys.append(rk)

                M = len(unique_ranked_iso_keys)
                if target_key in seen_iso:
                    rank = unique_ranked_iso_keys.index(target_key) + 1
                    iso_rr = 1.0 / rank if rank <= k else 0.0
                    iso_rr_all = 1.0 / rank
                    H_k = sum(1.0 / r for r in range(1, min(M, k) + 1))
                    rand_rr = H_k / M
                    H_all = sum(1.0 / r for r in range(1, M + 1))
                    rand_rr_all = H_all / M
                else:
                    iso_rr = 0.0
                    iso_rr_all = 0.0
                    rand_rr = 0.0
                    rand_rr_all = 0.0

                iso_rr_list.append(iso_rr)
                iso_rr_all_list.append(iso_rr_all)
                rand_rr_list.append(rand_rr)
                rand_rr_all_list.append(rand_rr_all)

        split_truth = {m: truth_keys[m] for m in split_mols["molecule_id"]}
        metrics = evaluate_keys(split_truth, pred_keys, k=k)
        if compute_isomer and iso_rr_list:
            metrics["isomer_mrr"] = float(np.mean(iso_rr_list))
            metrics["isomer_random_mrr"] = float(np.mean(rand_rr_list))
            metrics["isomer_mrr_all"] = float(np.mean(iso_rr_all_list))
            metrics["isomer_random_mrr_all"] = float(np.mean(rand_rr_all_list))
        results[split] = metrics

    return results
