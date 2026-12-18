import numpy as np
import pandas as pd
import pytest

from src import analogs, chem, class3_products, network_boost as nb, spectra

PHENOL = "Oc1ccccc1"
CRESOL = "Cc1ccccc1O"
HEXANE = "CCCCCC"
HEPTANE = "CCCCCCC"
OXYGEN = 15.994915


def random_spectrum(rng, precursor, size):
    mz = np.sort(rng.uniform(50, precursor + 0.4, size))
    return mz, rng.uniform(1, 100, size)


def frame(rows):
    """rows: (molecule, mz, intensity, precursor, mode)."""
    return pd.DataFrame([dict(molecule_id=m, ms2_mzs=list(mz), ms2_normalized_intensities=list(it), precursor_mz=p,
                              adduct="[M+H]+" if mode == "positive" else "[M-H]-", ionization_mode=mode)
                         for m, mz, it, p, mode in rows])


def family_rows():
    """a and b: b is a with an added oxygen; c is unrelated; d has the same fragments as a but a precursor 7.3 Da away."""
    peaks, ints = [100.0, 150.0, 200.0, 250.0], [1.0, 0.8, 0.6, 0.4]
    shifted = [100.0, 150.0, 200.0 + OXYGEN, 250.0 + OXYGEN]
    return [("a", peaks, ints, 300.0, "positive"), ("b", shifted, ints, 300.0 + OXYGEN, "positive"),
            ("c", [61.0, 77.0, 133.0, 181.0], [1.0, 0.9, 0.5, 0.3], 300.0, "positive"),
            ("d", [100.0, 150.0, 200.0 + 7.3, 250.0 + 7.3], ints, 307.3, "positive")]


def test_deltas_are_the_t063_ones():
    expected = sorted({round(abs(delta), 6) for _, delta in class3_products.SEQUENCES if abs(delta) >= 0.5})
    assert list(nb.ALLOWED_DELTAS) == expected


def test_adducts_are_the_project_ones():
    assert nb.ADDUCTS == chem.ADDUCTS and nb.PROTON == chem.PROTON


def test_cleaning_is_the_project_cleaning():
    rng = np.random.default_rng(42)
    for size in (3, 40, 150):
        mz, intensity = random_spectrum(rng, 400.0, size)
        got_mz, got_int = nb.clean_spectrum(mz, intensity, 400.0)
        want_mz, want_int = spectra.clean_spectrum(mz, intensity, 400.0)
        assert np.array_equal(got_mz, want_mz.astype(np.float64)) and np.allclose(got_int, want_int, rtol=1e-6, atol=0)


def test_cleaning_an_empty_spectrum_gives_nothing():
    mz, intensity = nb.clean_spectrum([700.0], [5.0], 300.0)
    assert len(mz) == 0 and len(intensity) == 0


def test_modified_cosine_is_the_project_one():
    rng = np.random.default_rng(42)
    for _ in range(20):
        a = nb.clean_spectrum(*random_spectrum(rng, 400.0, 30), 400.0)
        b = nb.clean_spectrum(*random_spectrum(rng, 380.0, 30), 380.0)
        shift = float(rng.uniform(-30, 30))
        assert nb.modified_cosine(a[0], a[1], b[0], b[1], shift, 0.01) == analogs.modified_cosine(a[0], a[1], b[0], b[1], shift, 0.01)


def test_match_delta_takes_single_deltas_and_two_step_sums_within_5_mda():
    assert nb.match_delta(15.99) == pytest.approx(15.994915) and nb.match_delta(-15.9999) == pytest.approx(15.994915)
    assert nb.match_delta(162.052823 + 14.01565) == pytest.approx(176.068473)
    assert nb.match_delta(15.994915 + 0.0051) is None


def test_match_delta_leaves_isomers_and_small_differences_out():
    assert nb.match_delta(0.0) is None and nb.match_delta(0.4) is None and nb.match_delta(7.3) is None


def test_neutral_mass_falls_back_to_the_default_adduct_of_the_mode():
    assert nb.neutral_mass(301.007276, "[M+H]+", "positive") == pytest.approx(300.0)
    assert nb.neutral_mass(299.0, "unknown", "negative") == pytest.approx(299.0 + nb.PROTON)
    assert nb.neutral_mass(100.0, None, "positive") == pytest.approx(100.0 - nb.PROTON)


def test_network_finds_the_modified_copy_and_nothing_else():
    pairs = nb.network_pairs(nb.molecule_spectra(frame(family_rows())))
    assert [(a, b) for a, b, *_ in pairs] == [("a", "b")]
    _, _, cosine, difference, delta = pairs[0]
    assert cosine > 0.99 and difference == pytest.approx(OXYGEN) and delta == pytest.approx(OXYGEN)


def test_network_ignores_spectra_of_another_mode():
    rows = family_rows()
    rows[1] = ("b", rows[1][1], rows[1][2], rows[1][3], "negative")
    assert nb.network_pairs(nb.molecule_spectra(frame(rows))) == []


def test_network_takes_the_best_pair_of_spectra_of_two_molecules():
    rows = family_rows() + [("b", [61.0, 77.0, 133.0, 181.0], [1.0, 0.9, 0.5, 0.3], 300.0, "positive")]
    pairs = nb.network_pairs(nb.molecule_spectra(frame(rows)))
    assert [(a, b) for a, b, *_ in pairs] == [("a", "b")]


def test_network_stops_when_the_time_budget_is_used_up():
    with pytest.raises(TimeoutError):
        nb.network_pairs(nb.molecule_spectra(frame(family_rows())), deadline=0.0)


def test_targets_are_the_non_anchors_with_their_best_anchor_neighbour():
    pairs = [("a", "t", 0.8, 16.0, 16.0), ("b", "t", 0.9, 14.0, 14.0), ("t", "u", 0.95, 2.0, 2.0), ("a", "b", 0.99, 1.0, 1.0)]
    assert nb.pick_targets(pairs, anchors={"a", "b"}, others={"t", "u"}) == {"t": ("b", 0.9, 14.0)}


def test_first_listed_pair_wins_a_cosine_tie():
    pairs = [("a", "t", 0.8, 16.0, 16.0), ("b", "t", 0.8, 14.0, 14.0)]
    assert nb.pick_targets(pairs, {"a", "b"}, {"t"})["t"][0] == "a"


def test_rerank_adds_the_two_reciprocal_ranks():
    out = nb.rerank(list("abcd"), [0.0, 0.9, 0.5, 0.0])
    # r_tan = b 1, c 2, a 3, d 4; s = a 1/4+1/6, b 1/5+1/4, c 1/6+1/5, d 1/7+1/7
    assert out == ["b", "a", "c", "d"]


def test_rerank_gives_ties_to_the_list_order_even_when_the_sums_are_equal_rationals():
    ranks = [9, 1, 3, 2, 4, 5, 6, 7, 8, 10]
    tanimotos = [1 - rank / 20 for rank in ranks]
    # candidate 0 scores 1/4 + 1/12 and candidate 2 scores 1/6 + 1/6: the same number, so candidate 0 stays first
    assert nb.rerank(list(range(10)), tanimotos)[:4] == [1, 3, 0, 2]
    assert nb.rerank(list("ab"), [0.3, 0.3]) == ["a", "b"]


def test_rerank_can_freeze_the_first_candidate():
    tanimotos = [0.0, 0.9, 0.5, 0.0]
    assert nb.rerank(list("abcd"), tanimotos, freeze_first=True) == ["a", "b", "c", "d"]
    assert nb.rerank(list("abcd"), [0.0, 0.1, 0.9, 0.5], freeze_first=True)[0] == "a"


def lists():
    return {"anchor": [PHENOL, CRESOL], "target": [HEXANE, PHENOL, CRESOL, HEPTANE], "far": [HEXANE, HEPTANE],
            "other_anchor": [HEXANE, HEPTANE]}


LIB_MAX = {"anchor": 1.0, "target": 0.3, "far": 0.2, "other_anchor": 0.95}
PAIRS = [("anchor", "target", 0.9, OXYGEN, OXYGEN), ("anchor", "other_anchor", 0.95, 14.0, 14.01565)]


def test_boost_moves_the_candidate_like_the_anchor_structure_up():
    before = lists()
    new, stats, details = nb.boost_lists(before, LIB_MAX, PAIRS)
    assert new["target"] == [PHENOL, HEXANE, CRESOL, HEPTANE]
    assert before == lists()
    assert stats == dict(anchors=2, targets=1, lists_changed=1, rank1_changed=1, pairs=2, molecules_with_neighbour=3, skipped=0,
                         freeze_first=False)
    assert details == [dict(target="target", anchor="anchor", cosine=0.9, mass_difference=round(OXYGEN, 4), changed=True,
                            rank1_changed=True)]


def test_boost_leaves_anchors_and_molecules_without_neighbour_untouched():
    new, _, _ = nb.boost_lists(lists(), LIB_MAX, PAIRS)
    assert all(new[mid] == lists()[mid] for mid in ("anchor", "far", "other_anchor"))


def test_boost_with_the_first_rank_frozen_keeps_every_first_candidate():
    new, stats, _ = nb.boost_lists(lists(), LIB_MAX, PAIRS, freeze_first=True)
    assert new["target"][0] == HEXANE and sorted(new["target"]) == sorted(lists()["target"])
    assert new["target"][1] == PHENOL and stats["rank1_changed"] == 0 and stats["freeze_first"] is True


def test_boost_ignores_molecules_without_a_valid_library_score():
    lib_max = dict(LIB_MAX, target=float("nan"))
    new, stats, _ = nb.boost_lists(lists(), lib_max, PAIRS)
    assert new == lists() and stats["targets"] == 0
    new, stats, _ = nb.boost_lists(lists(), {k: v for k, v in LIB_MAX.items() if k != "anchor"}, PAIRS)
    assert new == lists() and stats["anchors"] == 1


def test_boost_skips_a_target_whose_anchor_structure_cannot_be_read():
    broken = dict(lists(), anchor=["not a smiles (", CRESOL])
    new, stats, details = nb.boost_lists(broken, LIB_MAX, PAIRS)
    assert new["target"] == lists()["target"] and stats["skipped"] == 1 and stats["lists_changed"] == 0
    assert details[0]["skipped"] == "anchor structure unreadable"


def test_boost_counts_a_target_whose_order_does_not_change():
    only = {"anchor": [PHENOL, CRESOL], "target": [PHENOL, CRESOL, HEXANE]}
    _, stats, details = nb.boost_lists(only, {"anchor": 1.0, "target": 0.1}, [("anchor", "target", 0.8, OXYGEN, OXYGEN)])
    assert stats["targets"] == 1 and stats["lists_changed"] == 0 and details[0]["changed"] is False


def test_unreadable_candidates_count_as_tanimoto_zero_and_stay_in_the_list():
    odd = {"anchor": [PHENOL, CRESOL], "target": ["not a smiles (", HEXANE, PHENOL]}
    new, _, _ = nb.boost_lists(odd, {"anchor": 1.0, "target": 0.1}, [("anchor", "target", 0.8, OXYGEN, OXYGEN)])
    assert new["target"] == ["not a smiles (", PHENOL, HEXANE]


def test_apply_network_boost_runs_from_spectra_to_lists():
    rows = family_rows()
    answer = {"a": [PHENOL, CRESOL], "b": [HEXANE, PHENOL, CRESOL, HEPTANE], "c": [HEXANE, HEPTANE], "d": [HEXANE, HEPTANE]}
    new, stats, details = nb.apply_network_boost(answer, {"a": 1.0, "b": 0.2, "c": 0.2, "d": 0.2}, frame(rows))
    assert new["b"][0] == PHENOL and all(new[m] == answer[m] for m in "acd")
    assert (stats["anchors"], stats["targets"], stats["lists_changed"], stats["rank1_changed"], stats["pairs"]) == (1, 1, 1, 1, 1)
    assert stats["seconds"] >= 0 and details[0]["target"] == "b"
