"""Molecular network boost on a finished answer file (D-087 to D-091).

Test molecules whose spectra look like a modified copy of a library-confident molecule (the anchor) get their 25 candidates
re-ranked towards the anchor structure. Self-contained (numpy, optional numba and RDKit) so that the same source runs inside
a Kaggle notebook cell. A molecule is a pair of spectra sets; its similarity to another molecule is the best shifted modified
cosine over their spectra of the same ionization mode.
"""

import time
from fractions import Fraction

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(function):
        return function

TOLERANCE = 0.01
MASS_WINDOW = 200.0
PRECURSOR_MARGIN = 0.5
MIN_RELATIVE_INTENSITY = 0.01
MAX_PEAKS = 100
MIN_COSINE = 0.7
MASS_TOLERANCE = 0.005
MIN_DELTA = 0.5
LIBRARY_TIER = 0.9
PROTON = 1.007276
ADDUCTS = {
    "[M+H]+": (1, PROTON), "[M-H]-": (1, -PROTON), "[M+Na]+": (1, 22.989218), "[M+NH4]+": (1, 18.033823),
    "[M+K]+": (1, 38.963158), "[M+Cl]-": (1, 34.969402), "[M+CH2O2-H]-": (1, 44.998203), "[M]+": (1, -0.000549),
    "[M-H2O+H]+": (1, -17.003289), "[M-2H2O+H]+": (1, -35.013854), "[M-H2O-H]-": (1, -19.017841),
    "[2M+H]+": (2, PROTON), "[2M+Na]+": (2, 22.989218), "[2M-H]-": (2, -PROTON),
}
DEFAULT_ADDUCT = {"positive": "[M+H]+", "negative": "[M-H]-"}
# Absolute mass deltas (>= 0.5 Da) of the 19 biotransformation operations of T-063 and of every two-step sum
ALLOWED_DELTAS = (
    1.979265, 2.01565, 3.994915, 4.0313, 12.0, 13.979265, 14.01565, 15.994915, 16.0313, 18.010565, 20.026215, 24.0, 27.994915,
    28.0313, 29.974179, 30.010565, 31.989829, 32.026215, 36.021129, 39.994915, 42.010565, 43.989829, 44.026215, 50.052036,
    52.085444, 54.04695, 56.026215, 58.005479, 61.94625, 63.979658, 65.941165, 66.04695, 66.101094, 68.0626, 70.07825,
    77.941165, 77.995309, 79.956815, 81.972465, 82.07825, 82.096009, 84.021129, 84.057515, 90.031694, 93.972465, 93.990223,
    95.951729, 96.075273, 104.047344, 107.969488, 110.073165, 114.031694, 116.047344, 118.026609, 120.042259, 121.96738,
    128.047344, 130.026609, 130.062994, 132.042259, 134.021523, 134.057909, 136.125201, 144.042259, 146.057909, 148.019415,
    148.037173, 148.073559, 150.052823, 158.021523, 159.91363, 160.037173, 160.073559, 162.016438, 162.052823, 164.068473,
    174.016438, 174.052823, 176.032088, 176.068473, 178.047738, 180.063388, 188.068473, 190.047738, 192.027003, 194.042653,
    200.104859, 204.063388, 211.999074, 214.120509, 218.042653, 226.014724, 230.115424, 242.009638, 244.094688, 255.988903,
    264.084517, 278.100168, 292.115818, 294.095082, 308.074347, 308.110732, 322.089997, 324.105647, 338.084911, 352.064176,
)


def clean_spectrum(mz, intensity, precursor_mz):
    """Peaks up to precursor + 0.5, at least 1 % of the base peak, the 100 most intense, square-rooted intensities scaled to
    unit L2 norm, sorted by m/z."""
    mz, intensity = np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
    keep = mz <= precursor_mz + PRECURSOR_MARGIN
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) == 0 or intensity.max() <= 0:
        return np.empty(0, np.float64), np.empty(0, np.float32)
    keep = intensity >= MIN_RELATIVE_INTENSITY * intensity.max()
    mz, intensity = mz[keep], intensity[keep]
    if len(mz) > MAX_PEAKS:
        top = np.argsort(-intensity, kind="mergesort")[:MAX_PEAKS]
        mz, intensity = mz[top], intensity[top]
    order = np.argsort(mz, kind="mergesort")
    mz, intensity = mz[order], np.sqrt(intensity[order])
    intensity = intensity / np.sqrt(np.sum(intensity * intensity))
    return mz.astype(np.float32).astype(np.float64), intensity.astype(np.float32)


@njit
def aligned_pairs(a_mz, b_mz, offset, tolerance):
    """Index pairs (i, j) with |a_mz[i] - (b_mz[j] + offset)| <= tolerance, both lists sorted."""
    count = 0
    start = 0
    for i in range(len(a_mz)):
        while start < len(b_mz) and b_mz[start] + offset < a_mz[i] - tolerance:
            start += 1
        j = start
        while j < len(b_mz) and b_mz[j] + offset <= a_mz[i] + tolerance:
            count += 1
            j += 1
    pair_a = np.empty(count, np.int64)
    pair_b = np.empty(count, np.int64)
    count = 0
    start = 0
    for i in range(len(a_mz)):
        while start < len(b_mz) and b_mz[start] + offset < a_mz[i] - tolerance:
            start += 1
        j = start
        while j < len(b_mz) and b_mz[j] + offset <= a_mz[i] + tolerance:
            pair_a[count], pair_b[count] = i, j
            count += 1
            j += 1
    return pair_a, pair_b


@njit
def modified_cosine(a_mz, a_int, b_mz, b_int, shift, tolerance):
    """Modified cosine of two cleaned spectra: a peak of a matches a peak of b directly or after moving b by shift (precursor
    m/z of a minus that of b). One-to-one, greedy by intensity product."""
    direct_a, direct_b = aligned_pairs(a_mz, b_mz, 0.0, tolerance)
    moved_a, moved_b = aligned_pairs(a_mz, b_mz, shift, tolerance)
    pair_a = np.concatenate((direct_a, moved_a))
    pair_b = np.concatenate((direct_b, moved_b))
    product = np.empty(len(pair_a), np.float64)
    for p in range(len(pair_a)):
        product[p] = a_int[pair_a[p]] * b_int[pair_b[p]]
    used_a = np.zeros(len(a_mz), np.bool_)
    used_b = np.zeros(len(b_mz), np.bool_)
    total = 0.0
    for p in np.argsort(-product, kind="mergesort"):
        if not used_a[pair_a[p]] and not used_b[pair_b[p]]:
            used_a[pair_a[p]] = True
            used_b[pair_b[p]] = True
            total += product[p]
    return min(total, 1.0)


def neutral_mass(precursor_mz, adduct, mode):
    count, shift = ADDUCTS.get(adduct) or ADDUCTS[DEFAULT_ADDUCT[mode]]
    return (precursor_mz - shift) / count


def match_delta(difference):
    """The operation delta that the absolute precursor mass difference matches within 5 mDa, or None (differences under 0.5
    Da are never a match)."""
    difference = abs(difference)
    if difference < MIN_DELTA:
        return None
    for delta in ALLOWED_DELTAS:
        if abs(difference - delta) <= MASS_TOLERANCE:
            return delta
    return None


def molecule_spectra(test):
    """{molecule: [(mode, precursor, neutral mass, cleaned m/z, cleaned intensity)]} from a frame with the columns of
    test.parquet; spectra left empty by the cleaning are dropped."""
    out = {}
    for row in test.itertuples(index=False):
        mz, intensity = clean_spectrum(row.ms2_mzs, row.ms2_normalized_intensities, row.precursor_mz)
        if len(mz):
            neutral = neutral_mass(float(row.precursor_mz), row.adduct, row.ionization_mode)
            out.setdefault(str(row.molecule_id), []).append((row.ionization_mode, float(row.precursor_mz), neutral, mz, intensity))
    return out


def best_cosine(spectra_a, spectra_b):
    """(cosine, absolute precursor difference) of the best pair of spectra of the same mode within the mass window; the first
    pair wins a tie."""
    best, difference = 0.0, 0.0
    for mode_a, precursor_a, neutral_a, mz_a, int_a in spectra_a:
        for mode_b, precursor_b, neutral_b, mz_b, int_b in spectra_b:
            if mode_a != mode_b or abs(neutral_a - neutral_b) > MASS_WINDOW:
                continue
            cosine = modified_cosine(mz_a, int_a, mz_b, int_b, precursor_a - precursor_b, TOLERANCE)
            if cosine > best:
                best, difference = cosine, abs(precursor_a - precursor_b)
    return best, difference


def network_pairs(spectra, deadline=None):
    """Molecule pairs (a, b, cosine, difference, delta) with cosine >= 0.7 whose precursor difference is an operation delta;
    molecules in sorted order, a before b."""
    mids = sorted(spectra)
    pairs = []
    for i, a in enumerate(mids):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError("network pairs: time budget used up")
        for b in mids[i + 1:]:
            cosine, difference = best_cosine(spectra[a], spectra[b])
            delta = match_delta(difference) if cosine >= MIN_COSINE else None
            if delta is not None:
                pairs.append((a, b, cosine, difference, delta))
    return pairs


def valid_library_scores(lib_max):
    """{molecule: float} of the finite library scores."""
    out = {}
    for mid, value in lib_max.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == number and abs(number) != float("inf"):
            out[str(mid)] = number
    return out


def pick_targets(pairs, anchors, others):
    """{target: (anchor, cosine, difference)}: for each non-anchor with a neighbour among the anchors, the neighbour with the
    highest cosine (the first listed wins a tie)."""
    targets = {}
    for a, b, cosine, difference, _ in pairs:
        for target, anchor in ((a, b), (b, a)):
            if target in others and anchor in anchors and (target not in targets or cosine > targets[target][1]):
                targets[target] = (anchor, cosine, difference)
    return targets


def morgan_fingerprint_of():
    """smiles -> Morgan 2048 radius 2 fingerprint (None when RDKit cannot read the SMILES), cached."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache = {}

    def fingerprint(smiles):
        if smiles not in cache:
            mol = Chem.MolFromSmiles(smiles)
            cache[smiles] = generator.GetFingerprint(mol) if mol is not None else None
        return cache[smiles]
    return fingerprint


def tanimoto_of(fingerprint):
    from rdkit import DataStructs

    def tanimoto(smiles, anchor_fp):
        fp = fingerprint(smiles)
        return DataStructs.TanimotoSimilarity(fp, anchor_fp) if fp is not None else 0.0
    return tanimoto


def rerank(candidates, tanimotos, freeze_first=False):
    """Candidates ordered by s = 1/(3 + r_list) + 1/(3 + r_tan), r_tan the rank by Tanimoto to the anchor structure; ties go to
    the list order. With freeze_first the list's rank 1 stays in place."""
    size = len(candidates)
    by_tanimoto = sorted(range(size), key=lambda k: (-tanimotos[k], k))
    r_tan = {k: rank for rank, k in enumerate(by_tanimoto, start=1)}
    score = [Fraction(1, 3 + k + 1) + Fraction(1, 3 + r_tan[k]) for k in range(size)]
    order = sorted(range(size), key=lambda k: (-score[k], k))
    if freeze_first:
        order = [0] + [k for k in order if k != 0]
    return [candidates[k] for k in order]


def boost_lists(lists, lib_max, pairs, freeze_first=False):
    """(new lists, stats, details). Anchors: molecules with lib_max >= 0.9 and a list; their structure is the list's rank 1.
    Targets: the other molecules with a library score and a list of two or more, with an anchor neighbour in the network. A
    list is changed only for a target; lists is never modified."""
    scores = valid_library_scores(lib_max)
    known = {mid for mid in scores if lists.get(mid)}
    anchors = {mid for mid in known if scores[mid] >= LIBRARY_TIER}
    others = {mid for mid in known - anchors if len(lists[mid]) > 1}
    targets = pick_targets(pairs, anchors, others)
    fingerprint = morgan_fingerprint_of()
    tanimoto = tanimoto_of(fingerprint)
    new_lists, details = {mid: list(values) for mid, values in lists.items()}, []
    for mid in sorted(targets):
        anchor, cosine, difference = targets[mid]
        anchor_fp = fingerprint(lists[anchor][0])
        if anchor_fp is None:
            details.append(dict(target=mid, anchor=anchor, cosine=round(cosine, 4), skipped="anchor structure unreadable"))
            continue
        before = lists[mid]
        after = rerank(before, [tanimoto(smiles, anchor_fp) for smiles in before], freeze_first)
        new_lists[mid] = after
        details.append(dict(target=mid, anchor=anchor, cosine=round(cosine, 4), mass_difference=round(difference, 4),
                            changed=after != before, rank1_changed=after[0] != before[0]))
    changed = [d for d in details if d.get("changed")]
    stats = dict(anchors=len(anchors), targets=len(targets), lists_changed=len(changed),
                 rank1_changed=sum(d["rank1_changed"] for d in changed), pairs=len(pairs),
                 molecules_with_neighbour=len({m for pair in pairs for m in pair[:2]}),
                 skipped=sum("skipped" in d for d in details), freeze_first=bool(freeze_first))
    return new_lists, stats, details


def apply_network_boost(lists, lib_max, test, freeze_first=False, deadline=None):
    """The whole boost from the test frame: spectra, network, targets, re-ranking. Returns (new lists, stats, details)."""
    started = time.time()
    pairs = network_pairs(molecule_spectra(test), deadline)
    new_lists, stats, details = boost_lists(lists, lib_max, pairs, freeze_first)
    stats["seconds"] = round(time.time() - started, 1)
    return new_lists, stats, details
