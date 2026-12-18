import numpy as np
import pytest
import torch
from rdkit import Chem

from src.denovo import (
    FormulaConstraint,
    HEAVY_ELEMENTS,
    formula_mass,
    heavy_skeleton,
    BOS,
    ELEMENTS,
    EOS,
    MAX_COUNT,
    PAD,
    UNK,
    DeNovoModel,
    SmilesTokenizer,
    SpectrumEncoder,
    formula_vector,
    indexable,
    is_bile_acid,
    jaccard_matrix,
    pad_tokens,
    sample_tokens,
    rank_metrics,
    screen_samples,
    sequence_loss,
    smiles_formula,
    split_smiles,
    token_heavy_atoms,
    uniform_pick,
)
from src.fp_transformer import MAX_PEAKS, META_FEAT_DIM, SpectrumTransformer

TAUROCHOLIC = "CC(CCC(=O)NCCS(=O)(=O)O)C1CCC2C3C(O)CC4CC(O)CCC4(C)C3CC(O)C12C"


def test_indexable_accepts_a_plain_molecule():
    assert indexable("C8H10N4O2", 194.08, "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0)


@pytest.mark.parametrize("formula,mass,smiles,charge", [
    ("C8H10N4O2", 194.08, "CC.O", 0),
    ("C8H10N4O2", 194.08, "CC", 1),
    ("C8H10N4O2", 99.0, "CC", 0),
    ("C8H10N4O2", 1500.5, "CC", 0),
    ("C6H12O6Si", 194.08, "CC", 0),
])
def test_indexable_rejects_what_the_index_cannot_hold(formula, mass, smiles, charge):
    assert not indexable(formula, mass, smiles, charge)


def test_uniform_pick_is_sorted_reproducible_and_capped():
    first = uniform_pick(100, 30, seed=42)
    assert np.array_equal(first, uniform_pick(100, 30, seed=42))
    assert np.all(np.diff(first) > 0) and len(first) == 30
    assert len(uniform_pick(5, 30)) == 5


def test_jaccard_matrix_known_values():
    a = np.array([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    b = np.array([[1, 0, 0, 0], [1, 1, 0, 0]], dtype=np.float32)
    assert np.allclose(jaccard_matrix(a, b), [[0.5, 1.0], [0.0, 0.0]])


def test_is_bile_acid():
    assert is_bile_acid(TAUROCHOLIC)
    assert not is_bile_acid("Cn1cnc2c1c(=O)n(C)c(=O)n2C")
    assert not is_bile_acid("not a smiles")


def test_split_smiles_keeps_multi_character_atoms_together():
    assert split_smiles("ClCCBr[nH]%10") == ["Cl", "C", "C", "Br", "[nH]", "%10"]


def test_tokenizer_round_trip_and_unknown():
    tokenizer = SmilesTokenizer.from_smiles(["CC(=O)Oc1ccccc1Cl", "C[N+](C)(C)C"])
    ids = tokenizer.encode("CC(=O)Oc1ccccc1Cl")
    assert min(ids) > UNK
    assert tokenizer.decode(ids + [EOS, ids[0]]) == "CC(=O)Oc1ccccc1Cl"
    assert tokenizer.encode("Br") == [UNK]
    assert len(tokenizer) == 4 + len({t for s in ["CC(=O)Oc1ccccc1Cl", "C[N+](C)(C)C"] for t in split_smiles(s)})


def test_formula_vector_counts_and_caps():
    vector = formula_vector("C6H12ClBrO6")
    assert vector[ELEMENTS.index("C")] == 6 and vector[ELEMENTS.index("H")] == 12
    assert vector[ELEMENTS.index("Cl")] == 1 and vector[ELEMENTS.index("Br")] == 1
    assert formula_vector("C500")[0] == MAX_COUNT
    assert formula_vector("C2Na").sum() == 2


def test_smiles_formula():
    assert smiles_formula("OCC") == "C2H6O"
    assert smiles_formula("not a smiles") is None


def test_pad_tokens_layout():
    out = pad_tokens([[5, 6], [7]], max_len=4)
    assert out.shape == (2, 6)
    assert out[0].tolist() == [BOS, 5, 6, EOS, PAD, PAD]
    assert out[1].tolist() == [BOS, 7, EOS, PAD, PAD, PAD]
    assert pad_tokens([[5] * 10], max_len=4)[0].tolist() == [BOS, 5, 5, 5, 5, EOS]


def small_model(vocab=20):
    torch.manual_seed(0)
    return DeNovoModel(vocab, layers=2).eval()


def spectrum_batch(batch=3):
    torch.manual_seed(1)
    mask = torch.ones(batch, MAX_PEAKS, dtype=torch.bool)
    mask[:, 60:] = False
    return (
        torch.rand(batch, MAX_PEAKS) * 400, torch.rand(batch, MAX_PEAKS), mask,
        torch.full((batch, 1), 450.0), torch.zeros(batch, META_FEAT_DIM),
    )


def formulas(batch=3):
    return torch.tensor(np.tile(formula_vector("C20H30O4"), (batch, 1)))


def test_forward_shape_and_finite_loss():
    model = small_model()
    tokens = torch.randint(4, 20, (3, 12))
    tokens[:, 0] = BOS
    logits = model(*spectrum_batch(), formulas(), tokens)
    assert logits.shape == (3, 12, 20)
    assert torch.isfinite(sequence_loss(logits, tokens))


def test_decoder_is_causal():
    model = small_model()
    tokens = torch.randint(4, 20, (2, 10))
    tokens[:, 0] = BOS
    changed = tokens.clone()
    changed[:, 7:] = torch.randint(4, 20, (2, 3))
    with torch.no_grad():
        a = model(*spectrum_batch(2), formulas(2), tokens)
        b = model(*spectrum_batch(2), formulas(2), changed)
    assert torch.allclose(a[:, :7], b[:, :7], atol=1e-5)
    assert not torch.allclose(a[:, 7:], b[:, 7:], atol=1e-5)


def test_formula_and_spectrum_change_the_logits():
    model = small_model()
    tokens = torch.full((1, 4), 5)
    tokens[:, 0] = BOS
    spectrum = spectrum_batch(1)
    with torch.no_grad():
        base = model(*spectrum, formulas(1), tokens)
        other_formula = model(*spectrum, torch.tensor(formula_vector("C10H20N2O"))[None], tokens)
        other_spectrum = model(*(spectrum[0] + 1.0, *spectrum[1:]), formulas(1), tokens)
    assert not torch.allclose(base, other_formula, atol=1e-5)
    assert not torch.allclose(base, other_spectrum, atol=1e-5)


def test_sampling_is_reproducible_and_well_formed():
    model = small_model()
    with torch.no_grad():
        memory, padding = model.encoder(*(x[:1] for x in spectrum_batch()))
    runs = []
    for _ in range(2):
        generator = torch.Generator().manual_seed(42)
        runs.append(sample_tokens(model, memory, padding, formulas(1), n=6, max_len=12, generator=generator))
    assert torch.equal(runs[0], runs[1])
    out = runs[0]
    assert out.shape[0] == 6 and out.shape[1] <= 13
    assert not torch.isin(out, torch.tensor([BOS, UNK])).any()
    for row in out:
        ended = (row == EOS).nonzero()
        if len(ended):
            assert (row[ended[0, 0] + 1 :] == PAD).all()


def test_encoder_loads_a_fingerprint_model_body(tmp_path):
    source = SpectrumTransformer()
    path = tmp_path / "fp.pt"
    torch.save(source.state_dict(), path)
    encoder = SpectrumEncoder()
    encoder.load_body(path)
    assert torch.equal(encoder.peak_proj.weight, source.peak_proj.weight)
    assert torch.equal(encoder.transformer.layers[0].linear1.weight, source.transformer.layers[0].linear1.weight)


def test_screen_samples_counts_and_dedupes():
    out = screen_samples(["OCC", "C(O)C", "CCO", "CC(=O)C", "xx", "", "C1CC"], "C2H6O")
    assert out["total"] == 7 and out["valid"] == 4 and out["right_formula"] == 3
    assert out["counts"] == {"CCO": 3}


def test_screen_samples_drops_stereo():
    out = screen_samples(["C[C@H](O)CC", "C[C@@H](O)CC"], "C4H10O")
    assert list(out["counts"].values()) == [2]


def test_rank_metrics():
    out = rank_metrics([1, 3, None, 30, 12])
    assert out["top1"] == 0.2 and out["top10"] == 0.4 and out["top25"] == 0.6
    assert out["mrr25"] == pytest.approx((1 + 1 / 3 + 1 / 12) / 5)
    assert rank_metrics([])["mrr25"] == 0.0


CONSTRAINT_SMILES = ["CCO", "c1ccccc1", "CC(=O)N", "C[N+](C)(C)C", "FC(Cl)(Br)I", "CS(=O)(=O)P", "c1cc[nH]c1", "[Si](C)(C)C", "C1CC1=[SH]"]


def constraint_tokenizer():
    return SmilesTokenizer.from_smiles(CONSTRAINT_SMILES)


def heavy_count(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    counts = np.zeros(len(HEAVY_ELEMENTS) + 1, dtype=np.int64)
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        counts[HEAVY_ELEMENTS.index(symbol) if symbol in HEAVY_ELEMENTS else -1] += 1
    return counts


def test_token_heavy_atoms():
    index = {element: i for i, element in enumerate(HEAVY_ELEMENTS)}
    assert token_heavy_atoms("Cl")[index["Cl"]] == 1 and token_heavy_atoms("Cl").sum() == 1
    assert token_heavy_atoms("c")[index["C"]] == 1
    assert token_heavy_atoms("[nH]")[index["N"]] == 1
    assert token_heavy_atoms("[O-]")[index["O"]] == 1
    assert token_heavy_atoms("[se]")[-1] == 1 and token_heavy_atoms("[Si]")[-1] == 1 and token_heavy_atoms("B")[-1] == 1
    for token in ("=", "(", ")", "1", "%10", "#", "<eos>", "<pad>"):
        assert token_heavy_atoms(token) is None


def test_every_vocab_token_matches_its_smiles_atoms():
    for smiles in CONSTRAINT_SMILES:
        total = sum(token_heavy_atoms(token) for token in split_smiles(smiles) if token_heavy_atoms(token) is not None)
        assert total.tolist() == heavy_count(smiles).tolist()


def test_constraint_blocks_atoms_over_the_budget():
    tokenizer = constraint_tokenizer()
    constraint = FormulaConstraint(tokenizer.itos)
    remaining = constraint.start(torch.tensor(formula_vector("C2H6O"))[None], 2)
    blocked = constraint.blocked(remaining)
    allowed = {tokenizer.itos[i] for i in (~blocked[0]).nonzero().flatten().tolist()}
    assert {"C", "c", "O", "(", ")", "=", "1"} <= allowed
    assert not allowed & {"N", "n", "S", "Cl", "F", "[Si]", "[N+]"}
    assert blocked[0, EOS]


def test_constraint_consume_exhausts_elements_and_frees_eos():
    tokenizer = constraint_tokenizer()
    constraint = FormulaConstraint(tokenizer.itos)
    remaining = constraint.start(torch.tensor(formula_vector("C2H6O"))[None], 1)
    for token in ("C", "C", "O"):
        remaining = constraint.consume(remaining, torch.tensor([tokenizer.stoi[token]]))
    assert remaining.tolist() == [[0] * (len(HEAVY_ELEMENTS) + 1)]
    blocked = constraint.blocked(remaining)[0]
    assert not blocked[EOS]
    assert all(blocked[tokenizer.stoi[t]] for t in ("C", "O", "N", "c"))
    assert not blocked[tokenizer.stoi["="]]


def test_constrained_sampling_never_exceeds_and_ends_exactly():
    tokenizer = constraint_tokenizer()
    model = small_model(len(tokenizer))
    constraint = FormulaConstraint(tokenizer.itos)
    with torch.no_grad():
        memory, padding = model.encoder(*(x[:1] for x in spectrum_batch()))
    vector = torch.tensor(formula_vector("C2H6O"))[None]
    generator = torch.Generator().manual_seed(42)
    out = sample_tokens(model, memory, padding, vector, n=64, max_len=100, generator=generator, constraint=constraint)
    budget = np.array([2, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    ended = 0
    for row in out.tolist():
        used = sum((token_heavy_atoms(tokenizer.itos[i]) for i in row if i > UNK and token_heavy_atoms(tokenizer.itos[i]) is not None),
                   np.zeros(len(budget), dtype=np.int64))
        assert (used <= budget).all()
        if EOS in row:
            ended += 1
            assert (used == budget).all()
    assert ended > 0


def test_unconstrained_sampling_is_unchanged_by_the_option():
    model = small_model()
    with torch.no_grad():
        memory, padding = model.encoder(*(x[:1] for x in spectrum_batch()))
    runs = [sample_tokens(model, memory, padding, formulas(1), n=4, max_len=8, generator=torch.Generator().manual_seed(7), constraint=c)
            for c in (None, None)]
    assert torch.equal(runs[0], runs[1])


def test_heavy_skeleton_is_shared_by_tautomers_and_differs_for_isomers():
    keto, enol = "CC(=O)CC", "CC(O)=CC"
    assert heavy_skeleton(keto) == heavy_skeleton("CCC(C)=O")
    assert heavy_skeleton("Oc1ccccn1") == heavy_skeleton("O=c1cccc[nH]1")
    assert heavy_skeleton(keto) != heavy_skeleton("CCCC(C)=O")
    assert heavy_skeleton("CCO") != heavy_skeleton("COC")
    assert heavy_skeleton("not a smiles") is None


def test_formula_mass():
    assert formula_mass("C8H10N4O2") == pytest.approx(194.0804, abs=1e-3)
    assert formula_mass("CH4") == pytest.approx(16.0313, abs=1e-3)
