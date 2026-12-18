"""Spectrum-fragment reranker model, matching block, evaluation, and export utilities."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

try:
    from src.rr_data import MAX_FRAG_MASSES, MAX_PEAKS, PROTON, TOP_K, ionic_fragment_masses, neutral_fragment_masses
except ImportError:
    from rr_data import MAX_FRAG_MASSES, MAX_PEAKS, PROTON, TOP_K, ionic_fragment_masses, neutral_fragment_masses

RDLogger.DisableLog("rdApp.*")

FP_DIM = 2048
MORGAN_RADIUS = 2
MIN_WAVELENGTH = 0.01
MAX_WAVELENGTH = 2000.0
NUM_FREQS = 64
D_MODEL = 256
N_HEADS = 8
N_LAYERS = 3
DIM_FEEDFORWARD = 1024
DROPOUT = 0.1
MATCH_TOLERANCES = (0.005, 0.01, 0.02)
MATCH_PROJ_DIM = 32
MATCH_VEC_DIM = 64
FRAG_EMB_DIM = 128
CAND_EMB_DIM = 256
COUNT_CLIP = 255
INTER_DIM = 256
CENTER_MOMENTUM = 0.01
BUCKET_ORDER = ("1", "2-5", "6-15", "16-30", "31-49", "50")


def default_model_config() -> dict[str, Any]:
    """Return canonical architecture configuration dictionary."""
    return {
        "fp_dim": FP_DIM,
        "morgan_radius": MORGAN_RADIUS,
        "max_peaks": MAX_PEAKS,
        "min_wavelength": MIN_WAVELENGTH,
        "max_wavelength": MAX_WAVELENGTH,
        "num_freqs": NUM_FREQS,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
        "dim_feedforward": DIM_FEEDFORWARD,
        "dropout": DROPOUT,
        "match_tolerances": list(MATCH_TOLERANCES),
        "match_proj_dim": MATCH_PROJ_DIM,
        "match_vec_dim": MATCH_VEC_DIM,
        "frag_emb_dim": FRAG_EMB_DIM,
        "cand_emb_dim": CAND_EMB_DIM,
        "canonicalize_tautomer": False,
        "cand_path": "additive",
        "inter_dim": INTER_DIM,
    }


class SinusoidalEncoding(nn.Module):
    """Sinusoidal m/z encoding with log-spaced periods down to min_wavelength."""

    def __init__(
        self,
        num_freqs: int = NUM_FREQS,
        min_wavelength: float = MIN_WAVELENGTH,
        max_wavelength: float = MAX_WAVELENGTH,
    ):
        super().__init__()
        self.num_freqs = num_freqs
        self.out_dim = num_freqs * 2
        freqs = torch.exp(
            torch.linspace(
                math.log(2.0 * math.pi / max_wavelength),
                math.log(2.0 * math.pi / min_wavelength),
                num_freqs,
                dtype=torch.float32,
            )
        )
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode scalar tensor (...) into (..., 2 * num_freqs) in float32 for phase precision."""
        with torch.amp.autocast(x.device.type, enabled=False):
            xf = x.float().unsqueeze(-1)
            angles = xf * self.freqs.float()
            return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class SpectrumEncoder(nn.Module):
    """3-layer Transformer encoder over up to 100 spectrum peaks."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        dim_feedforward: int = DIM_FEEDFORWARD,
        dropout: float = DROPOUT,
        sin_enc: SinusoidalEncoding | None = None,
    ):
        super().__init__()
        self.sin_enc = sin_enc or SinusoidalEncoding()
        in_dim = self.sin_enc.out_dim + 1
        self.peak_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (spec_emb (B, D), peak_hidden (B, P, D))."""
        bsz = peak_mz.shape[0]
        mz_emb = self.sin_enc(peak_mz).to(dtype=peak_int.dtype)
        peak_in = torch.cat([mz_emb, peak_int.unsqueeze(-1)], dim=-1)
        peak_tokens = self.peak_proj(peak_in)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        tokens = torch.cat([cls_tokens, peak_tokens], dim=1)
        cls_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=tokens.device)
        pad_mask = torch.cat([cls_pad, ~peak_mask], dim=1)
        encoded = self.transformer(tokens, src_key_padding_mask=pad_mask)
        spec_emb = self.out_norm(encoded[:, 0])
        return spec_emb, encoded[:, 1:]


class FragmentDeepSets(nn.Module):
    """DeepSets encoder over candidate fragment masses with sinusoidal embedding."""

    def __init__(
        self,
        out_dim: int = FRAG_EMB_DIM,
        sin_enc: SinusoidalEncoding | None = None,
    ):
        super().__init__()
        self.sin_enc = sin_enc or SinusoidalEncoding()
        in_dim = self.sin_enc.out_dim
        self.phi = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )
        self.out_dim = out_dim

    def forward_padded(self, frag_mz: torch.Tensor, frag_mask: torch.Tensor) -> torch.Tensor:
        """Encode padded fragment masses (N, F) with boolean mask (N, F) -> (N, out_dim)."""
        emb = self.sin_enc(frag_mz)
        h = self.phi(emb.to(dtype=self.phi[0].weight.dtype))
        mask_f = frag_mask.unsqueeze(-1).to(dtype=h.dtype)
        counts = mask_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (h * mask_f).sum(dim=1) / counts
        neg_fill = torch.finfo(h.dtype).min
        h_masked = h.masked_fill(~frag_mask.unsqueeze(-1), neg_fill)
        max_pool = h_masked.max(dim=1).values
        has_frags = frag_mask.any(dim=1, keepdim=True)
        max_pool = torch.where(has_frags, max_pool, torch.zeros_like(max_pool))
        return self.rho(torch.cat([mean_pool, max_pool], dim=-1))

    def forward_packed(
        self,
        frag_mz_flat: torch.Tensor,
        cand_idx: torch.Tensor,
        n_cands: int,
    ) -> torch.Tensor:
        """Encode packed 1D fragment masses (M,) mapped by cand_idx (M,) -> (n_cands, out_dim)."""
        device = frag_mz_flat.device
        dtype = self.phi[0].weight.dtype
        if frag_mz_flat.numel() == 0:
            return self.rho(torch.zeros((n_cands, self.out_dim * 2), device=device, dtype=dtype))
        emb = self.sin_enc(frag_mz_flat)
        h = self.phi(emb.to(dtype=dtype))
        sum_pool = torch.zeros((n_cands, self.out_dim), device=device, dtype=torch.float32)
        sum_pool.index_add_(0, cand_idx, h.float())
        counts = torch.zeros(n_cands, device=device, dtype=torch.float32)
        counts.index_add_(0, cand_idx, torch.ones(len(cand_idx), device=device, dtype=torch.float32))
        has_frags = counts > 0
        mean_pool = (sum_pool / counts.clamp(min=1.0).unsqueeze(-1)).to(dtype=dtype)
        max_pool = torch.full((n_cands, self.out_dim), torch.finfo(torch.float32).min, device=device, dtype=torch.float32)
        max_pool.scatter_reduce_(0, cand_idx.unsqueeze(-1).expand(-1, self.out_dim), h.float(), reduce="amax", include_self=True)
        max_pool = torch.where(has_frags.unsqueeze(-1), max_pool, torch.zeros_like(max_pool)).to(dtype=dtype)
        return self.rho(torch.cat([mean_pool, max_pool], dim=-1))


class CandidateEncoder(nn.Module):
    """Candidate encoder combining Morgan count MLP and fragment DeepSets."""

    def __init__(
        self,
        fp_dim: int = FP_DIM,
        cand_dim: int = CAND_EMB_DIM,
        frag_dim: int = FRAG_EMB_DIM,
        dropout: float = DROPOUT,
        sin_enc: SinusoidalEncoding | None = None,
    ):
        super().__init__()
        self.fp_mlp = nn.Sequential(
            nn.Linear(fp_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, cand_dim),
            nn.LayerNorm(cand_dim),
            nn.GELU(),
        )
        self.frag_encoder = FragmentDeepSets(out_dim=frag_dim, sin_enc=sin_enc)
        self.fuse = nn.Sequential(
            nn.Linear(cand_dim + frag_dim, cand_dim),
            nn.LayerNorm(cand_dim),
            nn.GELU(),
        )

    def forward(
        self,
        fp_counts: torch.Tensor,
        frag_mz: torch.Tensor,
        frag_mask: torch.Tensor | None = None,
        cand_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode candidates from counts (N, 2048) and either padded or packed fragments."""
        fp_feat = torch.log1p(fp_counts.float().clamp(min=0.0))
        fp_emb = self.fp_mlp(fp_feat)
        if cand_idx is not None:
            frag_emb = self.frag_encoder.forward_packed(frag_mz, cand_idx, fp_counts.shape[0])
        else:
            if frag_mask is None:
                frag_mask = frag_mz > 0
            frag_emb = self.frag_encoder.forward_padded(frag_mz, frag_mask)
        return self.fuse(torch.cat([fp_emb, frag_emb], dim=-1))


def compute_peak_fragment_indicators(
    peak_mz: torch.Tensor,
    peak_mask: torch.Tensor,
    frag_mz: torch.Tensor,
    frag_mask: torch.Tensor,
    tolerances: tuple[float, ...] = MATCH_TOLERANCES,
) -> torch.Tensor:
    """Compute binary tolerance indicators (B, C, P, T) for min |peak_mz - frag_mz| < tol."""
    bsz, n_peaks = peak_mz.shape
    n_cands, n_frags = frag_mz.shape[1], frag_mz.shape[2]
    device = peak_mz.device
    if n_frags == 0:
        return torch.zeros((bsz, n_cands, n_peaks, len(tolerances)), device=device, dtype=torch.float32)

    sorted_frags = frag_mz.float().masked_fill(~frag_mask, float("inf"))
    sorted_frags, _ = torch.sort(sorted_frags, dim=-1)
    queries = peak_mz.float().unsqueeze(1).expand(bsz, n_cands, n_peaks).contiguous()
    idx = torch.searchsorted(sorted_frags, queries)
    idx_hi = idx.clamp(max=n_frags - 1)
    idx_lo = (idx - 1).clamp(min=0)
    val_hi = torch.gather(sorted_frags, -1, idx_hi)
    val_lo = torch.gather(sorted_frags, -1, idx_lo)
    dist_hi = torch.abs(val_hi - queries)
    dist_lo = torch.abs(queries - val_lo)
    min_dist = torch.minimum(dist_hi, dist_lo)

    has_frag = frag_mask.any(dim=-1, keepdim=True)
    valid = peak_mask.unsqueeze(1) & has_frag
    min_dist = min_dist.masked_fill(~valid, float("inf"))
    inds = [min_dist < float(tol) for tol in tolerances]
    return torch.stack(inds, dim=-1).float()


class MatchingBlock(nn.Module):
    """Aggregate peak-fragment tolerance matches weighted by peak intensity."""

    def __init__(
        self,
        d_model: int = D_MODEL,
        tolerances: tuple[float, ...] = MATCH_TOLERANCES,
        proj_dim: int = MATCH_PROJ_DIM,
        out_dim: int = MATCH_VEC_DIM,
    ):
        super().__init__()
        self.tolerances = tuple(float(t) for t in tolerances)
        n_tol = len(self.tolerances)
        self.peak_proj = nn.Sequential(
            nn.Linear(d_model, proj_dim),
            nn.GELU(),
        )
        ctx_dim = out_dim - n_tol
        self.ctx_mlp = nn.Sequential(
            nn.Linear(n_tol * proj_dim, ctx_dim),
            nn.LayerNorm(ctx_dim),
            nn.GELU(),
        )

    def forward(
        self,
        peak_int: torch.Tensor,
        peak_hidden: torch.Tensor,
        peak_mask: torch.Tensor,
        indicators: torch.Tensor,
    ) -> torch.Tensor:
        """Aggregate indicators (B, C, P, T) weighted by peak_int (B, P) -> (B, C, out_dim)."""
        bsz, n_cands, _, n_tol = indicators.shape
        p_int = (peak_int * peak_mask.to(dtype=peak_int.dtype)).unsqueeze(1).unsqueeze(-1)
        weights = indicators.to(dtype=peak_int.dtype) * p_int
        tol_sums = weights.sum(dim=2)
        peak_ctx = self.peak_proj(peak_hidden)
        ctx_agg = torch.einsum("bcpt,bpd->bctd", weights.to(dtype=peak_ctx.dtype), peak_ctx)
        ctx_flat = ctx_agg.reshape(bsz, n_cands, n_tol * peak_ctx.shape[-1])
        ctx_vec = self.ctx_mlp(ctx_flat)
        return torch.cat([tol_sums.to(dtype=ctx_vec.dtype), ctx_vec], dim=-1)


class RunningCenter(nn.Module):
    """Subtract the mean over spectra: batch mean in training, running mean in eval."""

    def __init__(self, dim: int, momentum: float = CENTER_MOMENTUM):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("running_mean", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or x.shape[0] < 2:
            return x - self.running_mean
        mean = x.mean(dim=0)
        with torch.no_grad():
            self.running_mean.lerp_(mean.detach().float(), self.momentum)
        return x - mean


class CenteredInteraction(nn.Module):
    """Spectrum-candidate dot product whose mean over spectra is zero for every candidate.

    The candidate only enters through this product and through the peak matching block,
    so the model cannot hold a spectrum-free preference for one candidate over another.
    """

    def __init__(self, spec_dim: int, cand_dim: int, inter_dim: int = INTER_DIM):
        super().__init__()
        self.spec_proj = nn.Linear(spec_dim, inter_dim)
        self.center = RunningCenter(inter_dim)
        self.cand_proj = nn.Linear(cand_dim, inter_dim)

    def forward(
        self, spec_emb: torch.Tensor, cand_emb: torch.Tensor, shifts: tuple[int, ...] = ()
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return (B, C) scores, plus one (B, C) score per shift with spectra rolled along the batch."""
        spec_vec = self.center(self.spec_proj(spec_emb).float())
        cand_vec = F.normalize(self.cand_proj(cand_emb).float(), dim=-1)
        wrong = [torch.einsum("bd,bcd->bc", spec_vec.roll(k, dims=0), cand_vec) for k in shifts]
        return torch.einsum("bd,bcd->bc", spec_vec, cand_vec), wrong


class RerankerModel(nn.Module):
    """Full spectrum-candidate reranker with listwise scoring head."""

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__()
        cfg = default_model_config()
        if config:
            cfg.update(config)
        self.config = cfg
        sin_enc = SinusoidalEncoding(
            num_freqs=cfg["num_freqs"],
            min_wavelength=cfg["min_wavelength"],
            max_wavelength=cfg["max_wavelength"],
        )
        self.spectrum_encoder = SpectrumEncoder(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            sin_enc=sin_enc,
        )
        self.candidate_encoder = CandidateEncoder(
            fp_dim=cfg["fp_dim"],
            cand_dim=cfg["cand_emb_dim"],
            frag_dim=cfg["frag_emb_dim"],
            dropout=cfg["dropout"],
            sin_enc=sin_enc,
        )
        self.matching_block = MatchingBlock(
            d_model=cfg["d_model"],
            tolerances=tuple(cfg["match_tolerances"]),
            proj_dim=cfg["match_proj_dim"],
            out_dim=cfg["match_vec_dim"],
        )
        if cfg["cand_path"] not in ("additive", "centered"):
            raise ValueError(f"unknown cand_path: {cfg['cand_path']}")
        self.centered = cfg["cand_path"] == "centered"
        head_in = cfg["d_model"] + cfg["match_vec_dim"] + 1
        if self.centered:
            self.interaction = CenteredInteraction(cfg["d_model"], cfg["cand_emb_dim"], cfg["inter_dim"])
        else:
            head_in += cfg["cand_emb_dim"]
        self.head = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_mask: torch.Tensor,
        fp_counts: torch.Tensor,
        baseline_score: torch.Tensor,
        frag_mz: torch.Tensor,
        frag_mask: torch.Tensor | None = None,
        cand_idx: torch.Tensor | None = None,
        indicators: torch.Tensor | None = None,
        blind_shifts: tuple[int, ...] = (),
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Score (B, C) candidates per spectrum. fp_counts is (B, C, 2048).

        With blind_shifts (centered path only), also return the interaction scores of each list
        against the spectrum of another list of the batch.
        """
        bsz, n_cands = fp_counts.shape[0], fp_counts.shape[1]
        spec_emb, peak_hidden = self.spectrum_encoder(peak_mz, peak_int, peak_mask)
        fp_flat = fp_counts.reshape(bsz * n_cands, -1)

        if cand_idx is not None:
            cand_flat = self.candidate_encoder(fp_flat, frag_mz, cand_idx=cand_idx)
        else:
            if frag_mz.ndim == 3:
                f_flat = frag_mz.reshape(bsz * n_cands, -1)
                m_flat = None if frag_mask is None else frag_mask.reshape(bsz * n_cands, -1)
            else:
                f_flat = frag_mz
                m_flat = frag_mask
            cand_flat = self.candidate_encoder(fp_flat, f_flat, frag_mask=m_flat)
        cand_emb = cand_flat.reshape(bsz, n_cands, -1)

        if indicators is None:
            if frag_mz.ndim != 3:
                raise ValueError("indicators must be provided when using packed fragments")
            f_mask = (frag_mz > 0) if frag_mask is None else frag_mask
            indicators = compute_peak_fragment_indicators(
                peak_mz, peak_mask, frag_mz, f_mask, tolerances=tuple(self.config["match_tolerances"])
            )

        match_vec = self.matching_block(peak_int, peak_hidden, peak_mask, indicators)
        spec_exp = spec_emb.unsqueeze(1).expand(bsz, n_cands, -1)
        base_col = baseline_score.unsqueeze(-1).to(dtype=spec_exp.dtype)
        match_vec = match_vec.to(dtype=spec_exp.dtype)
        if self.centered:
            match_score = self.head(torch.cat([spec_exp, match_vec, base_col], dim=-1)).squeeze(-1)
            inter, wrong = self.interaction(spec_emb, cand_emb, blind_shifts)
            scores = match_score.float() + inter
            return (scores, wrong) if blind_shifts else scores
        joined = torch.cat([spec_exp, cand_emb.to(dtype=spec_exp.dtype), match_vec, base_col], dim=-1)
        return self.head(joined).squeeze(-1)


class PriorModel(nn.Module):
    """Spectrum-free scorer: Morgan counts and fragment masses of the candidate only.

    Trained alone, then frozen and added to the reranker logits during training, so the
    reranker has nothing to gain from learning which structures tend to be the truth.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__()
        cfg = default_model_config()
        if config:
            cfg.update(config)
        self.config = cfg
        sin_enc = SinusoidalEncoding(
            num_freqs=cfg["num_freqs"],
            min_wavelength=cfg["min_wavelength"],
            max_wavelength=cfg["max_wavelength"],
        )
        self.candidate_encoder = CandidateEncoder(
            fp_dim=cfg["fp_dim"],
            cand_dim=cfg["cand_emb_dim"],
            frag_dim=cfg["frag_emb_dim"],
            dropout=cfg["dropout"],
            sin_enc=sin_enc,
        )
        self.head = nn.Sequential(
            nn.Linear(cfg["cand_emb_dim"], 128),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        fp_counts: torch.Tensor,
        frag_mz: torch.Tensor,
        frag_mask: torch.Tensor | None = None,
        cand_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score (B, C) candidates from fp_counts (B, C, 2048) and padded or packed fragments."""
        bsz, n_cands = fp_counts.shape[0], fp_counts.shape[1]
        fp_flat = fp_counts.reshape(bsz * n_cands, -1)
        if cand_idx is not None:
            cand = self.candidate_encoder(fp_flat, frag_mz, cand_idx=cand_idx)
        else:
            f_flat = frag_mz.reshape(bsz * n_cands, -1)
            m_flat = None if frag_mask is None else frag_mask.reshape(bsz * n_cands, -1)
            cand = self.candidate_encoder(fp_flat, f_flat, frag_mask=m_flat)
        return self.head(cand).reshape(bsz, n_cands)


def load_prior_bundle(bundle_dir: Path, device: str | torch.device = "cpu") -> PriorModel:
    """Load a frozen PriorModel from state_dict.pt and config.json."""
    cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    model = PriorModel(cfg)
    model.load_state_dict(torch.load(bundle_dir / "state_dict.pt", map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    return model.to(device).eval()


def smiles_to_morgan_counts(smiles_list: list[str], radius: int = MORGAN_RADIUS, fp_dim: int = FP_DIM) -> np.ndarray:
    """Compute clipped uint8 Morgan count fingerprints (N, fp_dim) for SMILES."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_dim)
    out = np.zeros((len(smiles_list), fp_dim), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            out[i] = np.minimum(gen.GetCountFingerprintAsNumPy(mol), COUNT_CLIP)
    return out


_MODEL_TAUT_ENUMERATOR = None


def _get_model_taut_enumerator():
    global _MODEL_TAUT_ENUMERATOR
    if _MODEL_TAUT_ENUMERATOR is None:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        enum = rdMolStandardize.TautomerEnumerator()
        enum.SetMaxTautomers(64)
        enum.SetMaxTransforms(64)
        enum.SetReassignStereo(False)
        enum.SetRemoveSp3Stereo(False)
        _MODEL_TAUT_ENUMERATOR = enum
    return _MODEL_TAUT_ENUMERATOR


def canonicalize_smiles_tautomer(smiles: str) -> str:
    """Return tautomer-canonical non-isomeric SMILES using RDKit TautomerEnumerator."""
    if not isinstance(smiles, str) or not smiles:
        return ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    Chem.RemoveStereochemistry(mol)
    try:
        mol = _get_model_taut_enumerator().Canonicalize(mol)
    except Exception:
        pass
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def prepare_cpu_batch_from_smiles(
    peak_mz: np.ndarray,
    peak_int: np.ndarray,
    polarity: str,
    cand_smiles: list[str],
    canonicalize_tautomer: bool = False,
) -> dict[str, torch.Tensor]:
    """Build padded CPU model inputs, matching indicators, and baseline scores from SMILES."""
    if canonicalize_tautomer:
        cand_smiles = [canonicalize_smiles_tautomer(s) for s in cand_smiles]
    n_peaks = min(len(peak_mz), MAX_PEAKS)
    pmz = np.zeros((1, MAX_PEAKS), dtype=np.float32)
    pint = np.zeros((1, MAX_PEAKS), dtype=np.float32)
    pmask = np.zeros((1, MAX_PEAKS), dtype=bool)
    pmz[0, :n_peaks] = peak_mz[:n_peaks]
    pint[0, :n_peaks] = peak_int[:n_peaks]
    pmask[0, :n_peaks] = True

    pol_sign = 1.0 if str(polarity).lower().startswith("pos") else -1.0
    fp_counts = smiles_to_morgan_counts(cand_smiles)
    neu_lists = [neutral_fragment_masses(s) for s in cand_smiles]
    shifted_lists = []
    for neu in neu_lists:
        shifted = neu + np.float32(pol_sign * PROTON)
        shifted_lists.append(shifted[shifted > 0.0])

    max_frags = max((len(x) for x in shifted_lists), default=0)
    frag_arr = np.zeros((1, len(cand_smiles), max_frags), dtype=np.float32)
    frag_mask = np.zeros((1, len(cand_smiles), max_frags), dtype=bool)
    base_scores = np.zeros((1, len(cand_smiles)), dtype=np.float32)
    indicators = np.zeros((1, len(cand_smiles), MAX_PEAKS, len(MATCH_TOLERANCES)), dtype=np.float32)

    p_mz_1d = pmz[0, :n_peaks]
    p_int_1d = pint[0, :n_peaks]
    for c_idx, (neu, shifted) in enumerate(zip(neu_lists, shifted_lists)):
        nf = len(shifted)
        if nf > 0:
            frag_arr[0, c_idx, :nf] = shifted
            frag_mask[0, c_idx, :nf] = True
        ions = ionic_fragment_masses(neu, polarity, MAX_FRAG_MASSES)
        if len(ions) > 0 and n_peaks > 0:
            dists = np.min(np.abs(p_mz_1d[:, None] - ions[None, :]), axis=1)
            base_scores[0, c_idx] = float(p_int_1d[dists <= 0.01].sum())
            for t_idx, tol in enumerate(MATCH_TOLERANCES):
                indicators[0, c_idx, :n_peaks, t_idx] = (dists < tol).astype(np.float32)

    return {
        "peak_mz": torch.from_numpy(pmz),
        "peak_int": torch.from_numpy(pint),
        "peak_mask": torch.from_numpy(pmask),
        "fp_counts": torch.from_numpy(fp_counts).unsqueeze(0),
        "baseline_score": torch.from_numpy(base_scores),
        "frag_mz": torch.from_numpy(frag_arr),
        "frag_mask": torch.from_numpy(frag_mask),
        "indicators": torch.from_numpy(indicators),
    }


def z_scores_1d(values: np.ndarray) -> np.ndarray:
    """Per-list sample z-score matching src/v21_rerank.py; returns zeros when spread is 0 or n < 2."""
    arr = np.asarray(values, dtype=np.float64)
    out = np.zeros(len(arr), dtype=np.float64)
    finite = np.isfinite(arr)
    if int(finite.sum()) < 2:
        return out
    spread = float(np.std(arr[finite], ddof=1))
    if spread <= 0.0 or not math.isfinite(spread):
        return out
    out[finite] = (arr[finite] - float(np.mean(arr[finite]))) / spread
    return out


def freeze_rerank_order(
    base_scores: np.ndarray,
    rerank_scores: np.ndarray,
    in_train: np.ndarray,
) -> np.ndarray:
    """Keep in_train candidates at their baseline rank slots and reorder only the remaining candidates."""
    n = len(base_scores)
    base_order = np.argsort(-np.asarray(base_scores, dtype=np.float64), kind="mergesort")
    in_train_arr = np.asarray(in_train, dtype=bool)
    rerank_arr = np.asarray(rerank_scores, dtype=np.float64)

    result = np.empty(n, dtype=np.int64)
    free_slots: list[int] = []
    free_cands: list[int] = []
    for pos, idx in enumerate(base_order):
        idx_i = int(idx)
        if in_train_arr[idx_i]:
            result[pos] = idx_i
        else:
            free_slots.append(pos)
            free_cands.append(idx_i)

    if free_cands:
        free_scores = np.array([rerank_arr[i] for i in free_cands], dtype=np.float64)
        sub_order = np.argsort(-free_scores, kind="mergesort")
        for slot, sub_i in zip(free_slots, sub_order):
            result[slot] = free_cands[int(sub_i)]
    return result


def bucket_label(n_candidates: int) -> str:
    """Map candidate list length to T-099 bucket label."""
    if n_candidates <= 1:
        return "1"
    if n_candidates <= 5:
        return "2-5"
    if n_candidates <= 15:
        return "6-15"
    if n_candidates <= 30:
        return "16-30"
    if n_candidates <= 49:
        return "31-49"
    return "50"


def compute_mrr_metrics(
    n_candidates: np.ndarray,
    truth_ranks: np.ndarray,
    has_val_neg_in_train: np.ndarray | None = None,
    top_k: int = TOP_K,
) -> dict[str, Any]:
    """Compute global, bucketed, and has_val_neg_in_train MRR@25 and top-1 metrics."""
    rr = np.where((truth_ranks >= 1) & (truth_ranks <= top_k), 1.0 / np.maximum(truth_ranks, 1), 0.0)
    top1 = (truth_ranks == 1).astype(np.float64)

    by_bucket: dict[str, Any] = {}
    labels = np.array([bucket_label(int(n)) for n in n_candidates])
    for b in BUCKET_ORDER:
        m = labels == b
        if np.any(m):
            by_bucket[b] = {
                "n_spectra": int(m.sum()),
                "mrr_25": round(float(rr[m].mean()), 6),
                "top1": round(float(top1[m].mean()), 6),
            }

    out: dict[str, Any] = {
        "n_val_spectra": int(len(truth_ranks)),
        "mrr_25": round(float(rr.mean()), 6) if len(rr) else 0.0,
        "top1": round(float(top1.mean()), 6) if len(top1) else 0.0,
        "by_bucket": by_bucket,
    }
    if has_val_neg_in_train is not None:
        mask_t = np.asarray(has_val_neg_in_train, dtype=bool)
        for name, m in (("has_val_neg_in_train_true", mask_t), ("has_val_neg_in_train_false", ~mask_t)):
            out[name] = {
                "n_spectra": int(m.sum()),
                "mrr_25": round(float(rr[m].mean()), 6) if np.any(m) else 0.0,
                "top1": round(float(top1[m].mean()), 6) if np.any(m) else 0.0,
            }
    return out


def collect_versions() -> dict[str, str]:
    """Return runtime versions of python, torch, rdkit, and numpy."""
    import sys
    import rdkit

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "rdkit": rdkit.__version__,
        "numpy": np.__version__,
    }


def save_model_bundle(model: RerankerModel, out_dir: Path) -> None:
    """Save pure state_dict, config.json, and versions.json to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, out_dir / "state_dict.pt")
    (out_dir / "config.json").write_text(json.dumps(model.config, indent=2), encoding="utf-8")
    (out_dir / "versions.json").write_text(json.dumps(collect_versions(), indent=2), encoding="utf-8")


def load_model_bundle(bundle_dir: Path, device: str | torch.device = "cpu") -> RerankerModel:
    """Load RerankerModel from state_dict.pt and config.json."""
    cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    model = RerankerModel(cfg)
    state = torch.load(bundle_dir / "state_dict.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def benchmark_cpu_25_candidates(bundle_dir: Path, n_repeats: int = 10) -> dict[str, float]:
    """Measure CPU inference time for 1 spectrum and 25 candidates (forward-only and end-to-end SMILES)."""
    model = load_model_bundle(bundle_dir, device="cpu")
    use_canon = bool(model.config.get("canonicalize_tautomer", False))
    smiles_25 = ["CC(=O)Oc1ccccc1C(=O)O"] * 25
    pmz = np.linspace(60.0, 175.0, 25, dtype=np.float32)
    pint = np.full(25, 1.0 / 25.0, dtype=np.float32)

    t0 = time.perf_counter()
    for _ in range(n_repeats):
        batch = prepare_cpu_batch_from_smiles(pmz, pint, "positive", smiles_25, canonicalize_tautomer=use_canon)
    t_prep = (time.perf_counter() - t0) / n_repeats

    with torch.inference_mode():
        _ = model(**batch)
        t1 = time.perf_counter()
        for _ in range(n_repeats):
            _ = model(**batch)
        t_fwd = (time.perf_counter() - t1) / n_repeats

    return {
        "n_candidates": 25,
        "n_peaks": 25,
        "prep_ms": round(t_prep * 1000.0, 2),
        "forward_ms": round(t_fwd * 1000.0, 2),
        "total_e2e_ms": round((t_prep + t_fwd) * 1000.0, 2),
    }
