"""Spectrum-to-fingerprint Peak Transformer model and utilities.

Architecture (per T-023 spec):
- Peak tokens: one token per peak (top 100 by intensity from cleaned store).
  Features: m/z with sinusoidal encoding at 0.01 Da resolution (112 dims),
            log intensity (1 dim),
            neutral loss to precursor with same sinusoidal encoding (112 dims).
- Precursor token: precursor m/z (112 dims sinusoidal) + metadata
  (adduct one-hot, ionization mode, timsTOF flag, collision energy).
- Encoder: Transformer encoder with d_model=256, 4 layers, 8 heads, dropout=0.1.
- Head: 2-layer MLP to 2048 Morgan bits, BCE loss.
- Molecule prediction: mean of per-spectrum probabilities.
"""

from pathlib import Path
import time
from typing import Mapping

from numba import njit, prange
import numpy as np
import polars as pl
import torch
import torch.nn as nn

from src.chem import ADDUCTS, neutral_mass
from src.fingerprints import unpack_fingerprints

FP_DIM = 2048
MAX_PEAKS = 100
MIN_WAVELENGTH = 0.01
MAX_WAVELENGTH = 2000.0
SIN_NUM_FREQS = 56  # 56 sin + 56 cos = 112 dims
PEAK_FEAT_DIM = 112 + 112 + 1  # mz + neutral_loss + log_intensity = 225
META_FEAT_DIM = 8 + 1 + 1 + 1  # adduct (8) + mode (1) + timsTOF (1) + ce (1) = 11
PREC_FEAT_DIM = 112 + META_FEAT_DIM  # 123
D_MODEL = 256

TEST_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+Cl]-", "[M+K]+"]
DEFAULT_ADDUCT = {"positive": "[M+H]+", "negative": "[M-H]-"}


@njit(parallel=True)
def extract_batch_peaks(
    offsets: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    sub_rows: np.ndarray,
    out_mz: np.ndarray,
    out_intensity: np.ndarray,
    out_mask: np.ndarray,
) -> None:
    """Extract flat peak slices for a batch into pre-allocated buffers.

    out_mz: (B, 100) float32
    out_intensity: (B, 100) float32
    out_mask: (B, 100) bool, True where a peak exists
    """
    n = len(sub_rows)
    for b in prange(n):
        idx = sub_rows[b]
        lo = offsets[idx]
        hi = offsets[idx + 1]
        k = hi - lo
        if k > MAX_PEAKS:
            k = MAX_PEAKS
        for p in range(k):
            out_mz[b, p] = mz[lo + p]
            out_intensity[b, p] = intensity[lo + p]
            out_mask[b, p] = True


def extract_metadata_features(meta: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Precompute precursor neutral masses / mzs and metadata features.

    Returns:
    - precursor_mzs: (N,) float32
    - meta_features: (N, 11) float32
      0-7: adduct one-hot (7 test adducts + other)
      8: ionization mode (1.0 for positive, 0.0 for negative)
      9: timsTOF flag (1.0 if instrument_type == 'timsTOF' else 0.0)
      10: collision energy mean (rescaled float32, or -1.0 if missing/null)
    """
    n = len(meta)
    mzs = meta["precursor_mz"].to_numpy().astype(np.float32)

    meta_out = np.zeros((n, META_FEAT_DIM), dtype=np.float32)

    # Adduct one-hot (8 features)
    for col_idx, add_name in enumerate(TEST_ADDUCTS):
        is_add = meta["adduct"] == add_name
        meta_out[:, col_idx] = is_add.fill_null(False).cast(pl.Float32).to_numpy()
    is_test_adduct = meta["adduct"].is_in(pl.Series(TEST_ADDUCTS).implode()).fill_null(False)
    meta_out[:, len(TEST_ADDUCTS)] = (~is_test_adduct).cast(pl.Float32).to_numpy()

    # Ionization mode
    meta_out[:, 8] = (meta["ionization_mode"] == "positive").fill_null(False).cast(pl.Float32).to_numpy()

    # timsTOF flag
    if "instrument_type" in meta.columns:
        meta_out[:, 9] = (meta["instrument_type"] == "timsTOF").fill_null(False).cast(pl.Float32).to_numpy()

    # Collision energy mean (normalized by 100.0)
    if "collision_energy_ev" in meta.columns:
        ce_means = meta["collision_energy_ev"].list.mean().fill_null(-1.0).cast(pl.Float32).to_numpy()
        meta_out[:, 10] = np.where(ce_means >= 0.0, ce_means / 100.0, -1.0)

    return mzs, meta_out


class SinusoidalEncoding(nn.Module):
    """Sinusoidal value encoding covering min_wavelength (0.01 Da) to max_wavelength (2000 Da)."""

    def __init__(
        self,
        num_freqs: int = SIN_NUM_FREQS,
        min_wavelength: float = MIN_WAVELENGTH,
        max_wavelength: float = MAX_WAVELENGTH,
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.dim = num_freqs * 2
        # Angular frequencies omega_k = 2 * pi / lambda_k
        freqs = torch.exp(
            torch.linspace(
                np.log(2 * np.pi / max_wavelength),
                np.log(2 * np.pi / min_wavelength),
                num_freqs,
            )
        )
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: tensor of shape (..., 1) or (...) -> returns (..., 2 * num_freqs)."""
        if x.ndim == 0 or x.shape[-1] != 1:
            x = x.unsqueeze(-1)
        angles = x * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class SpectrumTransformer(nn.Module):
    """Peak Transformer model mapping MS/MS peak sequences and precursor info to 2048 Morgan bits."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        out_features: int = FP_DIM,
    ):
        super().__init__()
        self.d_model = d_model
        self.sin_enc = SinusoidalEncoding(num_freqs=SIN_NUM_FREQS)

        # Projections to d_model
        self.peak_proj = nn.Linear(PEAK_FEAT_DIM, d_model)
        self.precursor_proj = nn.Linear(PREC_FEAT_DIM, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, 1024),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(1024, out_features),
        )

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_meta: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        peak_mz: (B, 100) float32
        peak_int: (B, 100) float32
        peak_mask: (B, 100) bool (True where peak exists, False where padded)
        prec_mz: (B, 1) float32
        prec_meta: (B, 11) float32
        Returns: logits of shape (B, 2048)
        """
        B = peak_mz.shape[0]

        # 1. Neutral losses: max(0, precursor_mz - peak_mz)
        loss_mz = torch.clamp(prec_mz - peak_mz, min=0.0)

        # 2. Sinusoidal encodings
        mz_enc = self.sin_enc(peak_mz)  # (B, 100, 112)
        loss_enc = self.sin_enc(loss_mz)  # (B, 100, 112)
        log_int = torch.log(peak_int.clamp(min=1e-5)).unsqueeze(-1)  # (B, 100, 1)

        peak_feats = torch.cat([mz_enc, loss_enc, log_int], dim=-1)  # (B, 100, 225)
        peak_tokens = self.peak_proj(peak_feats)  # (B, 100, d_model)

        # 3. Precursor token (precursor m/z + metadata)
        prec_enc = self.sin_enc(prec_mz)  # (B, 1, 112)
        prec_feats = torch.cat([prec_enc.squeeze(1), prec_meta], dim=-1)  # (B, 123)
        prec_token = self.precursor_proj(prec_feats).unsqueeze(1)  # (B, 1, d_model)

        # 4. Sequence concatenation: [precursor_token, peak_tokens]
        tokens = torch.cat([prec_token, peak_tokens], dim=1)  # (B, 101, d_model)

        # 5. Key padding mask (True indicates padding to be ignored)
        # Precursor token at index 0 is never padded
        prec_pad = torch.zeros((B, 1), dtype=torch.bool, device=tokens.device)
        peak_pad = ~peak_mask  # True where padded
        key_padding_mask = torch.cat([prec_pad, peak_pad], dim=1)  # (B, 101)

        # 6. Transformer encoder
        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)

        # 7. Readout from precursor token at index 0
        logits = self.head(encoded[:, 0])  # (B, 2048)
        return logits

    def predict_proba(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_meta: torch.Tensor,
    ) -> torch.Tensor:
        """Returns sigmoid probabilities of shape (B, 2048)."""
        return torch.sigmoid(self.forward(peak_mz, peak_int, peak_mask, prec_mz, prec_meta))


class TransformerBatchGenerator:
    """Fast generator of Transformer peak and metadata batches."""

    def __init__(
        self,
        row_indices: np.ndarray,
        struct_indices: np.ndarray,
        offsets: np.ndarray,
        mz: np.ndarray,
        intensity: np.ndarray,
        precursor_mzs: np.ndarray,
        meta_features: np.ndarray,
        packed_fps: np.ndarray,
        batch_size: int = 768,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.row_indices = row_indices
        self.struct_indices = struct_indices
        self.offsets = offsets
        self.mz = mz
        self.intensity = intensity
        self.precursor_mzs = precursor_mzs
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

        mz_buf = np.zeros((self.batch_size, MAX_PEAKS), dtype=np.float32)
        int_buf = np.zeros((self.batch_size, MAX_PEAKS), dtype=np.float32)
        mask_buf = np.zeros((self.batch_size, MAX_PEAKS), dtype=bool)
        prec_mz_buf = np.zeros((self.batch_size, 1), dtype=np.float32)
        prec_meta_buf = np.zeros((self.batch_size, META_FEAT_DIM), dtype=np.float32)
        y_buf = np.zeros((self.batch_size, FP_DIM), dtype=np.float32)

        for start in range(0, self.n_samples, self.batch_size):
            batch_slice = order[start : start + self.batch_size]
            B = len(batch_slice)
            sub_rows = self.row_indices[batch_slice]

            # 1. Reset buffers
            mz_buf[:B].fill(0.0)
            int_buf[:B].fill(0.0)
            mask_buf[:B].fill(False)

            # 2. Extract peaks with numba
            extract_batch_peaks(self.offsets, self.mz, self.intensity, sub_rows, mz_buf[:B], int_buf[:B], mask_buf[:B])

            # 3. Precursor metadata
            prec_mz_buf[:B, 0] = self.precursor_mzs[sub_rows]
            prec_meta_buf[:B] = self.meta_features[sub_rows]

            # 4. Target fingerprints
            batch_struct = self.struct_indices[sub_rows]
            batch_packed = self.packed_fps[batch_struct]
            y_buf[:B] = unpack_fingerprints(batch_packed)

            yield (
                torch.from_numpy(mz_buf[:B].copy()),
                torch.from_numpy(int_buf[:B].copy()),
                torch.from_numpy(mask_buf[:B].copy()),
                torch.from_numpy(prec_mz_buf[:B].copy()),
                torch.from_numpy(prec_meta_buf[:B].copy()),
                torch.from_numpy(y_buf[:B].copy()),
            )


def predict_query_spectra_transformer(
    model: SpectrumTransformer,
    query_row_indices: np.ndarray,
    offsets: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mzs: np.ndarray,
    meta_features: np.ndarray,
    batch_size: int = 1024,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
) -> np.ndarray:
    """Predict 2048 bit probabilities for specified spectrum row indices."""
    model = model.to(device)
    model.eval()

    n = len(query_row_indices)
    preds = np.empty((n, FP_DIM), dtype=np.float32)

    mz_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    int_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    mask_buf = np.zeros((batch_size, MAX_PEAKS), dtype=bool)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            sub_rows = query_row_indices[start:end]
            B = len(sub_rows)

            mz_buf[:B].fill(0.0)
            int_buf[:B].fill(0.0)
            mask_buf[:B].fill(False)

            extract_batch_peaks(offsets, mz, intensity, sub_rows, mz_buf[:B], int_buf[:B], mask_buf[:B])

            p_mz = torch.from_numpy(mz_buf[:B]).to(device)
            p_int = torch.from_numpy(int_buf[:B]).to(device)
            p_mask = torch.from_numpy(mask_buf[:B]).to(device)
            prec_mz = torch.from_numpy(precursor_mzs[sub_rows, None]).to(device)
            prec_meta = torch.from_numpy(meta_features[sub_rows]).to(device)

            with torch.amp.autocast("cuda", enabled=str(device).startswith("cuda")):
                probs = model.predict_proba(p_mz, p_int, p_mask, prec_mz, prec_meta)
            preds[start:end] = probs.cpu().numpy()

    return preds


def predict_molecules_transformer(
    model: SpectrumTransformer,
    query_rows_by_molecule: dict[str, list[int] | np.ndarray],
    offsets: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    precursor_mzs: np.ndarray,
    meta_features: np.ndarray,
    batch_size: int = 1024,
    device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict[str, np.ndarray]:
    """Predict mean 2048 bit probabilities per molecule."""
    all_rows = []
    for rows in query_rows_by_molecule.values():
        all_rows.extend(rows)
    unique_rows = np.unique(np.asarray(all_rows, dtype=np.int64))

    if len(unique_rows) == 0:
        return {mid: np.zeros(FP_DIM, dtype=np.float32) for mid in query_rows_by_molecule}

    preds = predict_query_spectra_transformer(
        model, unique_rows, offsets, mz, intensity, precursor_mzs, meta_features, batch_size=batch_size, device=device
    )
    row_to_pred = {r: p for r, p in zip(unique_rows, preds)}

    mol_preds = {}
    for mid, rows in query_rows_by_molecule.items():
        if len(rows) == 0:
            mol_preds[mid] = np.zeros(FP_DIM, dtype=np.float32)
        else:
            mol_preds[mid] = np.mean([row_to_pred[r] for r in rows], axis=0)

    return mol_preds


def predict_fingerprints_transformer(
    model_path: str | Path,
    query_rows_by_molecule: Mapping[str, np.ndarray],
    store: Mapping[str, np.ndarray],
    meta: pl.DataFrame,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Mean bit probabilities per molecule from a saved transformer. meta follows the rows of the store
    (precursor_mz, adduct, ionization_mode, instrument_type, collision_energy_ev)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SpectrumTransformer().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    precursor_mzs, meta_features = extract_metadata_features(meta)
    return predict_molecules_transformer(
        model, query_rows_by_molecule, offsets=store["offsets"], mz=store["mz"], intensity=store["intensity"],
        precursor_mzs=precursor_mzs, meta_features=meta_features, device=device,
    )
