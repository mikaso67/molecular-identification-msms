"""DreaMS analogs fused with a finished answer file (D-113).

The spectra of each test molecule are embedded with the released DreaMS model and matched, by cosine, to the 1.15 million precomputed
Enveda180 embeddings. The structures of the nearest spectra are the analogs of the molecule. Each candidate scores the best
cosine x Tanimoto (Morgan 2048, radius 2) over the analogs, and the answer list is re-ordered by a fixed RRF of its own rank and the
analog rank. Self-contained (numpy, pandas, torch, RDKit) so that the same source runs inside a Kaggle notebook cell.
"""

import importlib.util
import time
from pathlib import Path

import numpy as np

K_NEIGHBORS = 20
RRF_OFFSET = 3.0
DREAMS_WEIGHT = 0.5
LIBRARY_TIER = 0.9
MORGAN_RADIUS = 2
MORGAN_BITS = 2048
BLOCK_ROWS = 65536
EMBED_BATCH = 32
MODEL_FILE = "embedding_model_state_dict.pt"
CODE_FILE = "dreams_minimal_model.py"
EMBEDDINGS_FILE = "Enveda180_DreaMS_embeddings.npy"
INDEX_FILE = "Enveda180_DreaMS_index.parquet"
DREAMS_FILES = (MODEL_FILE, CODE_FILE, EMBEDDINGS_FILE, INDEX_FILE)


def find_folder(files, bases, slug):
    """Folder holding all `files`: `slug` under one of the base folders, else any sub-folder of them."""
    for base in bases:
        if all((Path(base) / slug / name).is_file() for name in files):
            return Path(base) / slug
    for base in bases:
        for hit in sorted(Path(base).glob(f"**/{files[0]}")):
            if all((hit.parent / name).is_file() for name in files):
                return hit.parent
    raise FileNotFoundError(slug)


def load_dreams_code(folder):
    """The `dreams_minimal_model` module of the dataset, imported from its file."""
    spec = importlib.util.spec_from_file_location("dreams_minimal_model", Path(folder) / CODE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preprocess_spectra(dreams, spectra):
    """Model inputs [n, 101, 2] of the usable spectra and their positions in `spectra` (mzs, intensities, precursor_mz); empty ones are skipped."""
    rows, kept = [], []
    for position, (mzs, intensities, precursor_mz) in enumerate(spectra):
        try:
            rows.append(dreams.preprocess_spectrum(mzs, intensities, precursor_mz))
        except ValueError:
            continue
        kept.append(position)
    batch = np.stack(rows) if rows else np.zeros((0, 101, 2), dtype=np.float32)
    return batch, np.array(kept, dtype=int)


def embed_batches(dreams, model, batch, size=EMBED_BATCH):
    """DreaMS embeddings [n, 1024] of preprocessed spectra, in batches of `size`."""
    parts = [dreams.embed_preprocessed(model, batch[start:start + size]) for start in range(0, len(batch), size)]
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros((0, 1024), dtype=np.float32)


def _unit(rows):
    return rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)


def knn_cosine(queries, references, k=K_NEIGHBORS, block_rows=BLOCK_ROWS, device=None):
    """Exact cosine top-k of every query among `references` (an array or a memory map), read by blocks of rows.
    Returns the row indices [n, k] and the cosines [n, k], best first."""
    import torch

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    k = min(k, len(references))
    q = _unit(torch.as_tensor(np.asarray(queries), dtype=torch.float32)).to(device)
    best_sim = torch.full((len(q), k), -float("inf"), device=device)
    best_idx = torch.full((len(q), k), -1, dtype=torch.long, device=device)
    for start in range(0, len(references), block_rows):
        block = torch.from_numpy(np.array(references[start:start + block_rows], dtype=np.float32)).to(device)
        sim, idx = torch.topk(q @ _unit(block).T, k=min(k, len(block)), dim=1)
        merged_sim, order = torch.topk(torch.cat([best_sim, sim], dim=1), k=k, dim=1)
        best_idx = torch.gather(torch.cat([best_idx, idx + start], dim=1), 1, order)
        best_sim = merged_sim
    return best_idx.cpu().numpy(), best_sim.cpu().numpy()


def molecule_neighbors(molecule_ids, indices, sims, reference_smiles):
    """Per molecule, {structure: best cosine over all its spectra and neighbors}. Rows of `indices` / `sims` follow `molecule_ids`."""
    out = {}
    for mid, row_indices, row_sims in zip(molecule_ids, indices, sims):
        found = out.setdefault(str(mid), {})
        for index, sim in zip(row_indices, row_sims):
            smiles = reference_smiles[index] if index >= 0 else None
            if isinstance(smiles, str) and smiles:
                found[smiles] = max(found.get(smiles, -1.0), float(sim))
    return out


class FingerprintCache:
    """Morgan bit vectors of SMILES, cached; None for a SMILES RDKit cannot read."""

    def __init__(self):
        from rdkit.Chem import rdFingerprintGenerator

        self.generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
        self.cache = {}

    def get(self, smiles):
        if smiles not in self.cache:
            from rdkit import Chem

            mol = Chem.MolFromSmiles(smiles)
            self.cache[smiles] = self.generator.GetFingerprint(mol) if mol is not None else None
        return self.cache[smiles]


def candidate_scores(candidates, neighbors, fingerprints):
    """Best cosine x Tanimoto over the analogs of each candidate; 0 when the candidate or every analog cannot be read."""
    from rdkit import DataStructs

    analogs = [(fingerprints.get(smiles), sim) for smiles, sim in neighbors.items()]
    analogs = [(fp, sim) for fp, sim in analogs if fp is not None]
    scores = np.zeros(len(candidates))
    if not analogs:
        return scores
    fps = [fp for fp, _ in analogs]
    cosines = np.array([sim for _, sim in analogs])
    for position, smiles in enumerate(candidates):
        fp = fingerprints.get(smiles)
        if fp is not None:
            scores[position] = float(np.max(cosines * np.array(DataStructs.BulkTanimotoSimilarity(fp, fps))))
    return scores


def analog_ranks(scores):
    """Rank 1.. of each candidate by descending score; ties keep the order of the list."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def fused_scores(analog_rank):
    """1 / (3 + rank in the list) + 0.5 / (3 + analog rank); the rank in the list is the position, 1 for the first candidate."""
    positions = np.arange(1, len(analog_rank) + 1)
    return 1.0 / (RRF_OFFSET + positions) + DREAMS_WEIGHT / (RRF_OFFSET + np.asarray(analog_rank))


def fuse_list(candidates, neighbors, keep_rank1, fingerprints):
    """New order of one list: the first candidate stays first when keep_rank1, the others follow by fused score, ties by list order."""
    fused = fused_scores(analog_ranks(candidate_scores(candidates, neighbors, fingerprints)))
    head = 1 if keep_rank1 else 0
    order = sorted(range(head, len(candidates)), key=lambda i: (-fused[i], i))
    return list(candidates[:head]) + [candidates[i] for i in order]


def apply_dreams(lists, neighbors, library_max, always_keep_rank1, fingerprints, deadline=None):
    """Re-orders the lists of the molecules that have analogs. Rank 1 stays when always_keep_rank1 or when its library score reaches the tier
    (a molecule without library score counts as 0). Returns the new lists, the counts and one detail per changed list."""
    new, details = dict(lists), []
    stats = dict(molecules=0, molecules_without_analogs=0, molecules_without_library_max=0, lists_changed=0, rank1_changed=0, rank1_kept=0)
    for mid, candidates in lists.items():
        if not candidates:
            continue
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("dreams budget exceeded")
        found = neighbors.get(mid)
        if not found:
            stats["molecules_without_analogs"] += 1
            continue
        stats["molecules_without_library_max"] += int(mid not in library_max)
        keep = bool(always_keep_rank1 or library_max.get(mid, 0.0) >= LIBRARY_TIER)
        result = fuse_list(candidates, found, keep, fingerprints)
        assert sorted(result) == sorted(candidates) and (not keep or result[0] == candidates[0]), mid
        stats["molecules"] += 1
        stats["rank1_kept"] += int(keep)
        if result != candidates:
            new[mid] = result
            stats["lists_changed"] += 1
            stats["rank1_changed"] += int(result[0] != candidates[0])
            details.append(dict(molecule_id=mid, rank1_changed=result[0] != candidates[0], rank1_kept=keep,
                                positions_changed=sum(a != b for a, b in zip(candidates, result)), analogs=len(found)))
    return new, stats, details
