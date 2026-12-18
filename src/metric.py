"""MRR@25 on tautomer-canonical InChIKey14, as described by the competition."""

from functools import lru_cache

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
TOP_K = 25
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=1_000_000)
def structure_key(smiles: str) -> str | None:
    """Connectivity block of the InChIKey after tautomer canonicalisation."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _TAUTOMERS.Canonicalize(mol)
    except Exception:
        pass
    inchikey = Chem.MolToInchiKey(mol)
    return inchikey[:14] if inchikey else None


def reciprocal_rank(true_smiles: str, ranked_smiles: list[str], k: int = TOP_K) -> float:
    target = structure_key(true_smiles)
    if target is None:
        return 0.0
    for rank, smiles in enumerate(ranked_smiles[:k], start=1):
        if structure_key(smiles) == target:
            return 1.0 / rank
    return 0.0


def mrr(truth: dict[str, str], predictions: dict[str, list[str]], k: int = TOP_K) -> float:
    """truth: molecule_id -> SMILES, predictions: molecule_id -> ranked SMILES."""
    scores = [reciprocal_rank(smi, predictions.get(mid, []), k) for mid, smi in truth.items()]
    return sum(scores) / len(scores) if scores else 0.0


def parse_cell(cell: str) -> list[str]:
    """Split one submission cell into its ranked SMILES."""
    if not isinstance(cell, str):
        return []
    return [s.strip() for s in cell.split(";") if s.strip()]
