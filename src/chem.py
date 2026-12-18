"""Adduct arithmetic: from a precursor m/z back to the neutral monoisotopic mass."""

PROTON = 1.007276
ELECTRON = 0.000549
WATER = 18.010565

# adduct -> (number of M, mass added to n*M to form the ion)
ADDUCTS = {
    "[M+H]+": (1, PROTON),
    "[M-H]-": (1, -PROTON),
    "[M+Na]+": (1, 22.989218),
    "[M+NH4]+": (1, 18.033823),
    "[M+K]+": (1, 38.963158),
    "[M+Cl]-": (1, 34.969402),
    "[M+CH2O2-H]-": (1, 44.998203),
    "[M]+": (1, -ELECTRON),
    "[M-H2O+H]+": (1, PROTON - WATER),
    "[M-2H2O+H]+": (1, PROTON - 2 * WATER),
    "[M-H2O-H]-": (1, -PROTON - WATER),
    "[2M+H]+": (2, PROTON),
    "[2M+Na]+": (2, 22.989218),
    "[2M-H]-": (2, -PROTON),
}


def neutral_mass(precursor_mz: float, adduct: str) -> float | None:
    """Neutral monoisotopic mass of the molecule, or None for an unknown adduct."""
    if adduct not in ADDUCTS:
        return None
    n_molecules, shift = ADDUCTS[adduct]
    return (precursor_mz - shift) / n_molecules


def ppm_error(observed: float, expected: float) -> float:
    return (observed - expected) / expected * 1e6
