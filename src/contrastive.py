"""Contrastive spectrum-structure ranker: model, loading and scoring of candidate structures (inference only).

Training lives in scripts/t038_train.py. The state dict keys here must stay identical to the trained checkpoint.
"""

from pathlib import Path
from typing import Mapping

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fp_transformer import (
    D_MODEL,
    MAX_PEAKS,
    SpectrumTransformer,
    extract_batch_peaks,
    extract_metadata_features,
)

PROJ_DIM = 256
COUNT_DIM = 2048
STRUCT_HIDDEN = 1024
SPECTRUM_BATCH = 1024
STRUCTURE_CHUNK = 2048


class ContrastiveRanker(nn.Module):
    """Spectrum encoder (peak transformer body) and structure encoder (MLP on Morgan bits and log counts)."""

    def __init__(self, d_model: int = D_MODEL, proj_dim: int = PROJ_DIM):
        super().__init__()
        base = SpectrumTransformer()
        self.sin_enc = base.sin_enc
        self.peak_proj = base.peak_proj
        self.precursor_proj = base.precursor_proj
        self.transformer = base.transformer
        self.spec_proj = nn.Linear(d_model, proj_dim)
        self.struct_mlp = nn.Sequential(
            nn.Linear(2 * COUNT_DIM, STRUCT_HIDDEN),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(STRUCT_HIDDEN, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(2.65926, dtype=torch.float32))

    def encode_spectrum(
        self, peak_mz: torch.Tensor, peak_int: torch.Tensor, peak_mask: torch.Tensor,
        prec_mz: torch.Tensor, prec_meta: torch.Tensor,
    ) -> torch.Tensor:
        """Normalized embeddings (B, proj_dim) of a batch of spectra."""
        batch = peak_mz.shape[0]
        loss_mz = torch.clamp(prec_mz - peak_mz, min=0.0)
        log_int = torch.log(peak_int.clamp(min=1e-5)).unsqueeze(-1)
        peak_tokens = self.peak_proj(torch.cat([self.sin_enc(peak_mz), self.sin_enc(loss_mz), log_int], dim=-1))
        prec_feats = torch.cat([self.sin_enc(prec_mz).squeeze(1), prec_meta], dim=-1)
        tokens = torch.cat([self.precursor_proj(prec_feats).unsqueeze(1), peak_tokens], dim=1)
        padding = torch.cat([torch.zeros((batch, 1), dtype=torch.bool, device=tokens.device), ~peak_mask], dim=1)
        encoded = self.transformer(tokens, src_key_padding_mask=padding)
        return F.normalize(self.spec_proj(encoded[:, 0]), p=2, dim=-1)

    def encode_structure(self, bits: torch.Tensor, log1p_counts: torch.Tensor) -> torch.Tensor:
        """Normalized embeddings (N, proj_dim) of structures given as bits and log1p counts, both (N, 2048)."""
        return F.normalize(self.struct_mlp(torch.cat([bits, log1p_counts], dim=-1)), p=2, dim=-1)


def load_ranker(model_path: str | Path, device: str | torch.device = "cpu") -> ContrastiveRanker:
    model = ContrastiveRanker()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    return model.to(device).eval()


def spectrum_embeddings(
    model: ContrastiveRanker, rows: np.ndarray, store: Mapping[str, np.ndarray],
    precursor_mzs: np.ndarray, meta_features: np.ndarray, batch_size: int = SPECTRUM_BATCH,
) -> np.ndarray:
    """Normalized embeddings (len(rows), proj_dim) of the spectra at the given store rows."""
    device = next(model.parameters()).device
    out = np.empty((len(rows), PROJ_DIM), dtype=np.float32)
    mz_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    int_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    mask_buf = np.zeros((batch_size, MAX_PEAKS), dtype=bool)
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            sub = rows[start : start + batch_size]
            size = len(sub)
            mz_buf[:size], int_buf[:size], mask_buf[:size] = 0.0, 0.0, False
            extract_batch_peaks(store["offsets"], store["mz"], store["intensity"], sub, mz_buf[:size], int_buf[:size], mask_buf[:size])
            embedded = model.encode_spectrum(
                torch.from_numpy(mz_buf[:size]).to(device), torch.from_numpy(int_buf[:size]).to(device),
                torch.from_numpy(mask_buf[:size]).to(device), torch.from_numpy(precursor_mzs[sub, None]).to(device),
                torch.from_numpy(meta_features[sub]).to(device),
            )
            out[start : start + size] = embedded.cpu().numpy()
    return out


def molecule_embeddings(
    model_path: str | Path, rows_by_molecule: Mapping[str, np.ndarray], store: Mapping[str, np.ndarray],
    meta: pl.DataFrame, device: str | None = None,
) -> dict[str, np.ndarray]:
    """One unit vector per molecule: the normalized mean of the embeddings of its spectra.
    meta follows the rows of the store (precursor_mz, adduct, ionization_mode, instrument_type, collision_energy_ev)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_ranker(model_path, device)
    precursor_mzs, meta_features = extract_metadata_features(meta)
    wanted = np.unique(np.concatenate([np.asarray(rows, dtype=np.int64) for rows in rows_by_molecule.values()]))
    embedded = dict(zip(wanted.tolist(), spectrum_embeddings(model, wanted, store, precursor_mzs, meta_features)))
    result = {}
    for molecule, rows in rows_by_molecule.items():
        mean = np.mean([embedded[int(row)] for row in rows], axis=0)
        result[molecule] = (mean / max(float(np.linalg.norm(mean)), 1e-12)).astype(np.float32)
    return result


class StructureScorer:
    """Cosine score of a molecule embedding against Morgan count fingerprints (radius 2, 2048, clipped at 255)."""

    def __init__(self, model_path: str | Path, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = load_ranker(model_path, self.device)

    def scores(self, embedding: np.ndarray, counts: np.ndarray, chunk: int = STRUCTURE_CHUNK) -> np.ndarray:
        """counts: (N, 2048) uint8. Returns (N,) float32 cosine scores."""
        query = torch.from_numpy(np.asarray(embedding, dtype=np.float32)).to(self.device)
        out = np.zeros(len(counts), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(counts), chunk):
                part = torch.from_numpy(counts[start : start + chunk]).to(self.device)
                structure = self.model.encode_structure((part > 0).float(), torch.log1p(part.float()))
                out[start : start + chunk] = torch.mv(structure, query).cpu().numpy()
        return out
