"""Rich fingerprint (8,359 raw bits, pruned to the kept bits) and its spectrum model: bit definition, candidate
fingerprints and the likelihood score of a candidate structure.

The bit layout and the pruning mask come from scripts/t046_build_fps.py. The mask (kept bit indices) is saved next
to the model and passed in, never recomputed here.
"""

from pathlib import Path
from typing import Mapping

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.DataStructs import ConvertToNumpyArray

from src.fp_transformer import MAX_PEAKS, SpectrumTransformer, extract_batch_peaks, extract_metadata_features

RAW_DIM = 2048 * 4 + 167
MACCS_BITS = 167
SCORE_CHUNK = 2048
SPECTRUM_BATCH = 1024
PROB_EPS = 1e-6


class RichFingerprinter:
    """Morgan r2, Morgan r3, RDKit path, atom pair (2048 bits each) and MACCS (167 bits), then the kept bits, packed."""

    def __init__(self, kept_indices: np.ndarray):
        self.kept = np.asarray(kept_indices, dtype=np.int64)
        self.packed_bytes = (len(self.kept) + 7) // 8
        self.morgan2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.morgan3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
        self.path = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048)
        self.atom_pair = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048)
        self.maccs = np.zeros(MACCS_BITS, dtype=np.uint8)

    def raw_bits(self, molecule) -> np.ndarray:
        raw = np.zeros(RAW_DIM, dtype=np.uint8)
        raw[:2048] = self.morgan2.GetFingerprintAsNumPy(molecule)
        raw[2048:4096] = self.morgan3.GetFingerprintAsNumPy(molecule)
        raw[4096:6144] = self.path.GetFingerprintAsNumPy(molecule)
        raw[6144:8192] = self.atom_pair.GetFingerprintAsNumPy(molecule)
        ConvertToNumpyArray(rdMolDescriptors.GetMACCSKeysFingerprint(molecule), self.maccs)
        raw[8192:] = self.maccs
        return raw

    def packed(self, smiles: list[str]) -> np.ndarray:
        """(n, packed_bytes) uint8, a row of zeros for an empty or unparsable SMILES."""
        out = np.zeros((len(smiles), self.packed_bytes), dtype=np.uint8)
        for position, text in enumerate(smiles):
            molecule = Chem.MolFromSmiles(text) if text else None
            if molecule is not None:
                out[position] = np.packbits(self.raw_bits(molecule)[self.kept])
        return out


def rich_log_likelihood(probs: np.ndarray, packed: np.ndarray, chunk: int = SCORE_CHUNK) -> np.ndarray:
    """Bernoulli log-likelihood sum(b log p + (1 - b) log(1 - p)) of packed candidate bits under the bit probabilities."""
    n_bits = len(probs)
    clipped = np.clip(probs, PROB_EPS, 1.0 - PROB_EPS)
    log_p, log_not_p = np.log(clipped), np.log(1.0 - clipped)
    out = np.empty(len(packed), dtype=np.float32)
    for start in range(0, len(packed), chunk):
        bits = np.unpackbits(packed[start : start + chunk], axis=1)[:, :n_bits].astype(np.float32)
        out[start : start + chunk] = bits @ log_p + (1.0 - bits) @ log_not_p
    return out


def load_rich_model(model_path: str | Path, n_bits: int, device: str | torch.device = "cpu") -> SpectrumTransformer:
    model = SpectrumTransformer(out_features=n_bits)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    return model.to(device).eval()


def spectrum_probabilities(
    model: SpectrumTransformer, rows: np.ndarray, store: Mapping[str, np.ndarray],
    precursor_mzs: np.ndarray, meta_features: np.ndarray, batch_size: int = SPECTRUM_BATCH,
) -> np.ndarray:
    """Bit probabilities (len(rows), n_bits) of the spectra at the given store rows."""
    device = next(model.parameters()).device
    n_bits = model.head[-1].out_features
    out = np.empty((len(rows), n_bits), dtype=np.float32)
    mz_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    int_buf = np.zeros((batch_size, MAX_PEAKS), dtype=np.float32)
    mask_buf = np.zeros((batch_size, MAX_PEAKS), dtype=bool)
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            sub = rows[start : start + batch_size]
            size = len(sub)
            mz_buf[:size], int_buf[:size], mask_buf[:size] = 0.0, 0.0, False
            extract_batch_peaks(store["offsets"], store["mz"], store["intensity"], sub, mz_buf[:size], int_buf[:size], mask_buf[:size])
            probs = model.predict_proba(
                torch.from_numpy(mz_buf[:size]).to(device), torch.from_numpy(int_buf[:size]).to(device),
                torch.from_numpy(mask_buf[:size]).to(device), torch.from_numpy(precursor_mzs[sub, None]).to(device),
                torch.from_numpy(meta_features[sub]).to(device),
            )
            out[start : start + size] = probs.cpu().numpy()
    return out


def molecule_probabilities(
    model_path: str | Path, kept_indices: np.ndarray, rows_by_molecule: Mapping[str, np.ndarray],
    store: Mapping[str, np.ndarray], meta: pl.DataFrame, device: str | None = None,
) -> dict[str, np.ndarray]:
    """Mean bit probabilities per molecule over its spectra. meta follows the rows of the store
    (precursor_mz, adduct, ionization_mode, instrument_type, collision_energy_ev)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_rich_model(model_path, len(kept_indices), device)
    precursor_mzs, meta_features = extract_metadata_features(meta)
    wanted = np.unique(np.concatenate([np.asarray(rows, dtype=np.int64) for rows in rows_by_molecule.values()]))
    predicted = dict(zip(wanted.tolist(), spectrum_probabilities(model, wanted, store, precursor_mzs, meta_features)))
    return {
        molecule: np.mean([predicted[int(row)] for row in rows], axis=0).astype(np.float32)
        for molecule, rows in rows_by_molecule.items()
    }
