"""Class 3 de novo generation: validation set selection, SMILES tokens, formula-conditioned decoder, sampling, filters.

Training lives in scripts/t047_train.py. Selection helpers come first, the model after.
"""

import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from src.fp_transformer import SpectrumTransformer
from src.pubchem_index import FORMULA_PATTERN, MASS_RANGE

FAVOURED_LIBRARIES = ("gnps", "riken", "enveda-np-examples")
MAX_OTHERS = 250
N_BILE = 50
TANIMOTO_EXCLUSION = 0.62
STEROID_CORE = Chem.MolFromSmarts("[#6]1~[#6]~[#6]~[#6]2~[#6](~[#6]~1)~[#6]~[#6]~[#6]1~[#6]~2~[#6]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~1~2")
CHOLANE_C20 = Chem.MolFromSmarts("[CH3][CH]([#6;R])[#6]")


# ---------------------------------------------------------------- validation set

def indexable(formula: str, mass: float, smiles: str, charge: int) -> bool:
    """True if a structure could be a row of our PubChem index (so that its absence means something)."""
    in_range = MASS_RANGE[0] <= mass <= MASS_RANGE[1]
    return in_range and charge == 0 and "." not in smiles and FORMULA_PATTERN.fullmatch(formula) is not None


def uniform_pick(n: int, size: int, seed: int = 42) -> np.ndarray:
    """Sorted indices of min(size, n) items drawn without replacement."""
    return np.sort(np.random.default_rng(seed).choice(n, size=min(size, n), replace=False))


def is_bile_acid(smiles: str) -> bool:
    """Cholane type steroid: steroid core with the C17 side chain CH(CH3)-C of bile acids and their conjugates."""
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None and mol.HasSubstructMatch(STEROID_CORE) and mol.HasSubstructMatch(CHOLANE_C20)


def jaccard_matrix(bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    """Tanimoto between every row of bits_a (n, d) and bits_b (m, d), both 0/1 float32."""
    inter = bits_a @ bits_b.T
    union = bits_a.sum(1)[:, None] + bits_b.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1.0), 0.0)


# ---------------------------------------------------------------- tokens and formula

SMILES_PATTERN = re.compile(r"(\[[^\]]+]|Br|Cl|%\d{2}|[A-Za-z]|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\d)")
PAD, BOS, EOS, UNK = 0, 1, 2, 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
MAX_LEN = 160
VARIANTS_PER_STRUCTURE = 4
ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
MAX_COUNT = 127
FORMULA_PART = re.compile(r"([A-Z][a-z]?)(\d*)")


def split_smiles(smiles: str) -> list[str]:
    return SMILES_PATTERN.findall(smiles)


class SmilesTokenizer:
    """Atom level tokens (a bracket atom or Cl / Br is one token) over a fixed vocabulary."""

    def __init__(self, tokens):
        self.itos = list(SPECIAL_TOKENS) + sorted(set(tokens) - set(SPECIAL_TOKENS))
        self.stoi = {token: i for i, token in enumerate(self.itos)}

    @classmethod
    def from_smiles(cls, smiles_list) -> "SmilesTokenizer":
        return cls({token for smiles in smiles_list for token in split_smiles(smiles)})

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, smiles: str) -> list[int]:
        return [self.stoi.get(token, UNK) for token in split_smiles(smiles)]

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            if i == EOS:
                break
            if i > UNK:
                out.append(self.itos[i])
        return "".join(out)


def formula_vector(formula: str) -> np.ndarray:
    """Counts of ELEMENTS in a molecular formula, capped at MAX_COUNT. Unknown elements are ignored."""
    counts = np.zeros(len(ELEMENTS), dtype=np.int64)
    for symbol, number in FORMULA_PART.findall(formula):
        if symbol in ELEMENTS:
            counts[ELEMENTS.index(symbol)] += int(number) if number else 1
    return np.minimum(counts, MAX_COUNT)


def smiles_formula(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else rdMolDescriptors.CalcMolFormula(mol)


def formula_mass(formula: str) -> float:
    """Monoisotopic mass of a molecular formula."""
    table = Chem.GetPeriodicTable()
    return sum(table.GetMostCommonIsotopeMass(symbol) * (int(number) if number else 1) for symbol, number in FORMULA_PART.findall(formula))


def heavy_skeleton(smiles: str) -> str | None:
    """Heavy atom graph without bond orders, charges or hydrogens: shared by all tautomers of a structure."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    graph = Chem.RWMol()
    for atom in mol.GetAtoms():
        graph.AddAtom(Chem.Atom(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        graph.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    for atom in graph.GetAtoms():
        atom.SetNoImplicit(True)
    graph.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(graph)
    return Chem.MolToSmiles(graph, canonical=True)


def pad_tokens(sequences, max_len: int = MAX_LEN) -> np.ndarray:
    """(n, max_len + 2) int array: BOS, tokens, EOS, PAD. Sequences longer than max_len are cut."""
    out = np.full((len(sequences), max_len + 2), PAD, dtype=np.int64)
    for row, ids in enumerate(sequences):
        ids = ids[:max_len]
        out[row, 0] = BOS
        out[row, 1 : 1 + len(ids)] = ids
        out[row, 1 + len(ids)] = EOS
    return out


# ---------------------------------------------------------------- model

class SpectrumEncoder(nn.Module):
    """T-024 peak transformer body returning every token of the sequence (precursor, then peaks)."""

    def __init__(self):
        super().__init__()
        base = SpectrumTransformer()
        self.sin_enc, self.peak_proj = base.sin_enc, base.peak_proj
        self.precursor_proj, self.transformer = base.precursor_proj, base.transformer

    def forward(self, peak_mz, peak_int, peak_mask, prec_mz, prec_meta):
        batch = peak_mz.shape[0]
        loss_mz = torch.clamp(prec_mz - peak_mz, min=0.0)
        log_int = torch.log(peak_int.clamp(min=1e-5)).unsqueeze(-1)
        peaks = self.peak_proj(torch.cat([self.sin_enc(peak_mz), self.sin_enc(loss_mz), log_int], dim=-1))
        prec = self.precursor_proj(torch.cat([self.sin_enc(prec_mz).squeeze(1), prec_meta], dim=-1)).unsqueeze(1)
        padding = torch.cat([torch.zeros((batch, 1), dtype=torch.bool, device=peaks.device), ~peak_mask], dim=1)
        return self.transformer(torch.cat([prec, peaks], dim=1), src_key_padding_mask=padding), padding

    def load_body(self, path) -> None:
        """Load a SpectrumTransformer checkpoint, dropping its fingerprint head."""
        state = torch.load(path, map_location="cpu")
        body = {k: v for k, v in state.items() if not k.startswith("head.")}
        _, unexpected = self.load_state_dict(body, strict=False)
        if unexpected:
            raise ValueError(f"unexpected keys {unexpected}")


class FormulaSmilesDecoder(nn.Module):
    """Causal transformer over SMILES tokens. The first len(ELEMENTS) positions are the formula
    (one token per element: element embedding + count embedding); the spectrum enters by cross attention."""

    def __init__(self, vocab: int, d_model: int = 256, nhead: int = 8, layers: int = 6, ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.n_prefix = len(ELEMENTS)
        self.token_emb = nn.Embedding(vocab, d_model, padding_idx=PAD)
        self.elem_emb = nn.Parameter(torch.randn(self.n_prefix, d_model) * 0.02)
        self.count_emb = nn.Embedding(MAX_COUNT + 1, d_model)
        self.pos_emb = nn.Embedding(self.n_prefix + MAX_LEN + 2, d_model)
        layer = nn.TransformerDecoderLayer(d_model, nhead, ff, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab)

    def attention_mask(self, length: int, device) -> torch.Tensor:
        """True = blocked. Causal, and the formula prefix can only see itself."""
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)
        mask[: self.n_prefix, : self.n_prefix] = False
        return mask

    def forward(self, memory, memory_padding, formula, tokens):
        """formula (B, 10) int, tokens (B, T) int starting with BOS. Returns logits (B, T, vocab)."""
        prefix = self.elem_emb[None] + self.count_emb(formula)
        x = torch.cat([prefix, self.token_emb(tokens)], dim=1)
        x = x + self.pos_emb(torch.arange(x.shape[1], device=x.device))[None]
        mask = self.attention_mask(x.shape[1], x.device)
        hidden = self.decoder(x, memory, tgt_mask=mask, memory_key_padding_mask=memory_padding)
        return self.out(self.norm(hidden[:, self.n_prefix :]))


class DeNovoModel(nn.Module):
    def __init__(self, vocab: int, **decoder_kwargs):
        super().__init__()
        self.encoder = SpectrumEncoder()
        self.decoder = FormulaSmilesDecoder(vocab, **decoder_kwargs)

    def forward(self, peak_mz, peak_int, peak_mask, prec_mz, prec_meta, formula, tokens):
        memory, padding = self.encoder(peak_mz, peak_int, peak_mask, prec_mz, prec_meta)
        return self.decoder(memory, padding, formula, tokens)


def sequence_loss(logits: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Next-token cross entropy: logits at positions [:-1] against tokens [1:], PAD ignored."""
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), ignore_index=PAD)


HEAVY_ELEMENTS = tuple(e for e in ELEMENTS if e != "H")
HEAVY_COLUMNS = [ELEMENTS.index(e) for e in HEAVY_ELEMENTS]
ATOM_TOKEN = re.compile(r"\d*(Br|Cl|se|as|[A-Z][a-z]?|[cnops])")
BLOCKED = -1e9


def token_heavy_atoms(token: str) -> np.ndarray | None:
    """Heavy atoms added by one SMILES token: counts over HEAVY_ELEMENTS plus a last column for any other
    element (never allowed). None for a token that is not an atom (bond, ring digit, parenthesis, special)."""
    body = token[1:-1] if token.startswith("[") else token
    match = ATOM_TOKEN.match(body)
    if token in SPECIAL_TOKENS or match is None or (token[0] != "[" and match.group(0) != token):
        return None
    counts = np.zeros(len(HEAVY_ELEMENTS) + 1, dtype=np.int64)
    symbol = match.group(1).capitalize()
    counts[HEAVY_ELEMENTS.index(symbol) if symbol in HEAVY_ELEMENTS else -1] = 1
    return counts


class FormulaConstraint:
    """Masks the next token of each sampled sequence so that the heavy atoms never exceed the target formula
    and the sequence cannot end while heavy atoms remain. Hydrogens are not tracked: they are implicit in SMILES,
    so the final formula is still checked with RDKit (screen_samples)."""

    def __init__(self, itos):
        rows = [token_heavy_atoms(token) for token in itos]
        self.atoms = torch.from_numpy(np.stack([r if r is not None else np.zeros(len(HEAVY_ELEMENTS) + 1, dtype=np.int64) for r in rows]))
        self.reachable = self.atoms.sum(0) > 0

    def start(self, formula: torch.Tensor, n: int) -> torch.Tensor:
        """Remaining heavy atoms (n, len(HEAVY_ELEMENTS) + 1) from a formula vector (1, len(ELEMENTS))."""
        remaining = torch.zeros(n, len(HEAVY_ELEMENTS) + 1, dtype=torch.long, device=formula.device)
        remaining[:, :-1] = formula[:, HEAVY_COLUMNS].long()
        return remaining

    def blocked(self, remaining: torch.Tensor) -> torch.Tensor:
        """(n, vocab) bool, True where the token is not allowed as next token."""
        atoms = self.atoms.to(remaining.device)
        mask = (atoms[None] > remaining[:, None]).any(dim=-1)
        pending = (remaining * self.reachable.to(remaining.device)).sum(dim=1) > 0
        mask[:, EOS] = pending
        return mask

    def consume(self, remaining: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        return remaining - self.atoms.to(remaining.device)[step]


@torch.no_grad()
def sample_tokens(model: DeNovoModel, memory, padding, formula, n: int, temperature: float = 1.0,
                  max_len: int = MAX_LEN, generator: torch.Generator | None = None,
                  constraint: FormulaConstraint | None = None) -> torch.Tensor:
    """n token sequences (n, <= max_len + 1) for one spectrum: memory (1, S, d), padding (1, S), formula (1, 10).
    Ancestral sampling at the given temperature, stopped at EOS (rows that ended are filled with PAD).
    With a constraint, the heavy atoms follow the formula (see FormulaConstraint)."""
    device = memory.device
    memory, padding, formula = memory.expand(n, -1, -1), padding.expand(n, -1), formula.expand(n, -1)
    tokens = torch.full((n, 1), BOS, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    remaining = constraint.start(formula[:1], n) if constraint is not None else None
    for _ in range(max_len + 1):
        logits = model.decoder(memory, padding, formula, tokens)[:, -1].float()
        logits[:, [PAD, BOS, UNK]] = BLOCKED
        if constraint is not None:
            logits.masked_fill_(constraint.blocked(remaining), BLOCKED)
        step = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator).squeeze(1)
        step = torch.where(done, torch.full_like(step, PAD), step)
        tokens = torch.cat([tokens, step[:, None]], dim=1)
        if constraint is not None:
            remaining = constraint.consume(remaining, step)
        done |= step == EOS
        if bool(done.all()):
            break
    return tokens[:, 1:]


# ---------------------------------------------------------------- filters and metrics

def screen_samples(samples, formula: str) -> dict:
    """Sampled SMILES -> counts and the unique non-isomeric canonical SMILES that parse and have `formula`.
    `counts` maps each kept SMILES to the number of samples that produced it."""
    valid, right, kept = 0, 0, {}
    for smiles in samples:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            continue
        valid += 1
        if rdMolDescriptors.CalcMolFormula(mol) != formula:
            continue
        right += 1
        canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
        kept[canonical] = kept.get(canonical, 0) + 1
    return {"total": len(samples), "valid": valid, "right_formula": right, "counts": kept}


def rank_metrics(ranks, ks=(1, 10, 25)) -> dict:
    """ranks: 1-based rank of the truth per molecule, None when it is not in the list. MRR is cut at 25."""
    n = max(len(ranks), 1)
    out = {f"top{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    out["mrr25"] = sum(1.0 / r for r in ranks if r is not None and r <= 25) / n
    return out
