from src.metric import mrr, parse_cell, reciprocal_rank, structure_key

CAFFEINE = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
CAFFEINE_OTHER_WRITING = "Cn1cnc2n(C)c(=O)n(C)c(=O)c12"


def test_same_molecule_written_differently_matches():
    assert structure_key(CAFFEINE) == structure_key(CAFFEINE_OTHER_WRITING)


def test_stereo_is_ignored():
    assert structure_key("C[C@H](N)C(=O)O") == structure_key("C[C@@H](N)C(=O)O")


def test_tautomers_match():
    # 2-hydroxypyridine and 2-pyridone
    assert structure_key("Oc1ccccn1") == structure_key("O=c1cccc[nH]1")


def test_isomers_do_not_match():
    # ethanol and dimethyl ether share C2H6O
    assert structure_key("CCO") != structure_key("COC")


def test_invalid_smiles_gives_none():
    assert structure_key("not a smiles") is None


def test_reciprocal_rank():
    assert reciprocal_rank(CAFFEINE, [CAFFEINE_OTHER_WRITING]) == 1.0
    assert reciprocal_rank(CAFFEINE, ["CCO", "COC", CAFFEINE]) == 1 / 3
    assert reciprocal_rank(CAFFEINE, ["CCO"] * 25 + [CAFFEINE]) == 0.0


def test_mrr_averages_over_molecules():
    truth = {"a": "CCO", "b": "COC"}
    preds = {"a": ["CCO"], "b": ["CCO", "COC"]}
    assert mrr(truth, preds) == (1.0 + 0.5) / 2


def test_parse_cell():
    assert parse_cell("CCO; COC;") == ["CCO", "COC"]


def test_evaluate_keys_matches_rank():
    from src.evaluation import evaluate_keys
    scores = evaluate_keys({"a": "K1", "b": "K2"}, {"a": ["K1"], "b": ["K9", "K2"]})
    assert scores["mrr"] == 0.75 and scores["top1"] == 0.5 and scores["hit_at_25"] == 1.0
