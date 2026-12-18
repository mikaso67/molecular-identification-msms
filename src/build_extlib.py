"""Build compact external reference library for MS/MS spectral matching."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Generator

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

DATA_DIR = Path("data")
EXTLIB_DIR = DATA_DIR / "external" / "extlib"
PROCESSED_DIR = DATA_DIR / "processed"
RAW_DIR = DATA_DIR / "raw"


def load_train_signatures() -> tuple[set[tuple[str, int, float, int]], set[str], set[str], dict[str, str]]:
    """Load exact signatures of train spectra, tautomer match keys, raw InChIKey14s, and key cache."""
    train_structs = pl.read_parquet(PROCESSED_DIR / "train_structures.parquet")
    cache = pl.read_parquet(PROCESSED_DIR / "match_key_cache.parquet")
    cached = train_structs.join(cache, on="inchikey14", how="inner")
    train_keys = set(cached["match_key"].to_list())
    train_raw_ik = set(train_structs["inchikey14"].to_list())
    cache_dict = dict(zip(cache["inchikey14"], cache["match_key"]))

    # Read train spectrum signatures
    train_path = RAW_DIR / "train.parquet"
    if train_path.exists():
        cols = ["inchikey14", "ionization_mode", "precursor_mz", "num_peaks"]
        df_sig = pl.read_parquet(train_path, columns=cols).with_columns([
            (pl.col("ionization_mode") == "positive").cast(pl.Int8).alias("im"),
            pl.col("precursor_mz").round(2).alias("prec_r"),
        ])
        train_exact_sigs = set(zip(
            df_sig["inchikey14"].to_list(),
            df_sig["im"].to_list(),
            df_sig["prec_r"].to_list(),
            df_sig["num_peaks"].to_list(),
        ))
    else:
        train_exact_sigs = set()

    return train_exact_sigs, train_keys, train_raw_ik, cache_dict


def create_molecule_resolver(train_raw_ik: set[str], cache_dict: dict[str, str]):
    """Fast memoized molecule resolver using raw InChIKey14 lookup and tautomer enumerator."""
    smi_cache: dict[str, tuple[str | None, str | None, str | None]] = {}
    tautomers = rdMolStandardize.TautomerEnumerator()
    tautomers.SetMaxTautomers(50)

    def resolve(smiles_str: str | None, inchi_str: str | None) -> tuple[str | None, str | None, str | None]:
        # Returns: (canonical_smiles, tautomer_match_key, raw_inchikey14)
        if smiles_str and smiles_str not in ("N/A", "null", ""):
            if smiles_str in smi_cache:
                return smi_cache[smiles_str]
            try:
                mol = Chem.MolFromSmiles(smiles_str)
                if mol is not None:
                    if mol.GetNumHeavyAtoms() > 80:
                        smi_cache[smiles_str] = (None, None, None)
                        return None, None, None
                    raw_ik = Chem.MolToInchiKey(mol)[:14]
                    if raw_ik in cache_dict:
                        k = cache_dict[raw_ik]
                    else:
                        try:
                            c_mol = tautomers.Canonicalize(mol)
                        except Exception:
                            c_mol = mol
                        ik = Chem.MolToInchiKey(c_mol)
                        k = ik[:14] if ik else raw_ik
                        cache_dict[raw_ik] = k
                    smi_canon = Chem.MolToSmiles(mol)
                    res = (smi_canon, k, raw_ik)
                    smi_cache[smiles_str] = res
                    return res
            except Exception:
                pass
            smi_cache[smiles_str] = (None, None, None)

        if inchi_str and inchi_str not in ("N/A", "null", ""):
            if inchi_str in smi_cache:
                return smi_cache[inchi_str]
            try:
                mol = Chem.MolFromInchi(inchi_str)
                if mol is not None:
                    if mol.GetNumHeavyAtoms() > 80:
                        smi_cache[inchi_str] = (None, None, None)
                        return None, None, None
                    raw_ik = Chem.MolToInchiKey(mol)[:14]
                    if raw_ik in cache_dict:
                        k = cache_dict[raw_ik]
                    else:
                        try:
                            c_mol = tautomers.Canonicalize(mol)
                        except Exception:
                            c_mol = mol
                        ik = Chem.MolToInchiKey(c_mol)
                        k = ik[:14] if ik else raw_ik
                        cache_dict[raw_ik] = k
                    smi_canon = Chem.MolToSmiles(mol)
                    res = (smi_canon, k, raw_ik)
                    smi_cache[inchi_str] = res
                    return res
            except Exception:
                pass
            smi_cache[inchi_str] = (None, None, None)

        return None, None, None

    return resolve


def parse_gnps_mgf(
    mgf_path: Path,
    train_exact_sigs: set[tuple[str, int, float, int]] | None = None,
    train_keys: set[str] | None = None,
    train_raw_ik: set[str] | None = None,
    cache_dict: dict[str, str] | None = None,
    max_peaks: int = 150,
    min_peaks: int = 3,
) -> Generator[dict, None, None]:
    """Stream records from GNPS ALL_GNPS_NO_PROPOGATED.mgf, filtering out train spectra."""
    mgf_path = Path(mgf_path)
    if not mgf_path.exists():
        print(f"Warning: {mgf_path} not found")
        return

    train_exact_sigs = train_exact_sigs or set()
    train_keys = train_keys or set()
    train_raw_ik = train_raw_ik or set()
    cache_dict = cache_dict if cache_dict is not None else {}
    resolve_mol = create_molecule_resolver(train_raw_ik, cache_dict)

    with open(mgf_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "BEGIN IONS":
                pepmass = None
                ionmode = None
                charge = None
                adduct = None
                instrument = None
                smiles = None
                inchi = None

                for hline in f:
                    hline = hline.strip()
                    if not hline:
                        continue
                    if hline == "END IONS":
                        break
                    if "=" in hline:
                        k, v = hline.split("=", 1)
                        k, v = k.upper().strip(), v.strip()
                        if k == "PEPMASS":
                            try:
                                pepmass = float(v.split()[0])
                            except ValueError:
                                pass
                        elif k == "IONMODE":
                            im = v.lower()
                            if "pos" in im or "+" in im:
                                ionmode = 1
                            elif "neg" in im or "-" in im:
                                ionmode = -1
                        elif k == "CHARGE":
                            m = re.search(r"(-?\d+)", v)
                            if m:
                                try:
                                    charge = int(m.group(1))
                                except ValueError:
                                    pass
                        elif k in ("ADDUCT", "PRECURSOR_TYPE"):
                            adduct = v
                        elif k in ("INSTRUMENT_TYPE", "SOURCE_INSTRUMENT", "INSTRUMENT"):
                            instrument = v
                        elif k == "SMILES":
                            smiles = v
                        elif k == "INCHI":
                            inchi = v
                    else:
                        # First peak line reached! Check headers.
                        if ionmode is None and charge is not None:
                            if charge > 0:
                                ionmode = 1
                            elif charge < 0:
                                ionmode = -1

                        if not pepmass or pepmass <= 0 or pepmass > 1500 or ionmode is None:
                            for pline in f:
                                if pline.strip() == "END IONS":
                                    break
                            break

                        smi_canon, key, raw_ik = resolve_mol(smiles, inchi)
                        if not key or not smi_canon:
                            for pline in f:
                                if pline.strip() == "END IONS":
                                    break
                            break

                        # Collect all peak lines to get raw peak count
                        peak_lines = [hline]
                        for pline in f:
                            pline = pline.strip()
                            if pline == "END IONS":
                                break
                            if pline:
                                peak_lines.append(pline)

                        n_raw_peaks = len(peak_lines)
                        im_flag = 1 if ionmode == 1 else 0

                        # Check if spectrum is already in train.parquet
                        if train_exact_sigs:
                            if (raw_ik, im_flag, round(pepmass, 2), n_raw_peaks) in train_exact_sigs or (
                                key, im_flag, round(pepmass, 2), n_raw_peaks
                            ) in train_exact_sigs:
                                break

                        # Also support direct train_keys filter if train_exact_sigs is empty (for test compatibility)
                        if not train_exact_sigs and train_keys and key in train_keys:
                            break

                        # Parse peaks
                        parsed_mzs = []
                        parsed_its = []
                        cutoff = pepmass + 0.5
                        for pl in peak_lines:
                            parts = pl.split()
                            if len(parts) >= 2:
                                try:
                                    m_val = float(parts[0])
                                    i_val = float(parts[1])
                                    if 0 < m_val <= cutoff and i_val > 0:
                                        parsed_mzs.append(m_val)
                                        parsed_its.append(i_val)
                                except ValueError:
                                    pass

                        if len(parsed_mzs) < min_peaks:
                            break

                        mzs = np.array(parsed_mzs, dtype=np.float64)
                        its = np.array(parsed_its, dtype=np.float64)
                        if len(mzs) > max_peaks:
                            top_idx = np.argsort(its)[-max_peaks:]
                            mzs = mzs[top_idx]
                            its = its[top_idx]

                        order = np.argsort(mzs)
                        mzs = mzs[order]
                        its = its[order]
                        max_it = np.max(its)
                        if max_it <= 0:
                            break
                        its = its / max_it

                        if not adduct:
                            adduct = "[M+H]+" if ionmode == 1 else "[M-H]-"
                        if not instrument:
                            instrument = "Orbitrap"

                        yield {
                            "prec": float(pepmass),
                            "adduct": adduct,
                            "ionmode": int(ionmode),
                            "instrument": instrument,
                            "mz": mzs.tolist(),
                            "it": its.tolist(),
                            "smiles": smi_canon,
                            "smiles_canonical": smi_canon,
                            "key": key,
                            "raw_ik": raw_ik,
                            "num_peaks": len(mzs),
                            "source": "gnps",
                        }
                        break


def parse_massbank_msp(
    msp_path: Path,
    train_exact_sigs: set[tuple[str, int, float, int]] | None = None,
    train_keys: set[str] | None = None,
    train_raw_ik: set[str] | None = None,
    cache_dict: dict[str, str] | None = None,
    max_peaks: int = 150,
    min_peaks: int = 3,
) -> Generator[dict, None, None]:
    """Stream records from MassBank NIST MSP format, filtering out train spectra."""
    msp_path = Path(msp_path)
    if not msp_path.exists():
        print(f"Warning: {msp_path} not found")
        return

    train_exact_sigs = train_exact_sigs or set()
    train_keys = train_keys or set()
    train_raw_ik = train_raw_ik or set()
    cache_dict = cache_dict if cache_dict is not None else {}
    resolve_mol = create_molecule_resolver(train_raw_ik, cache_dict)

    with open(msp_path, "r", encoding="utf-8", errors="replace") as f:
        in_record = False
        pepmass = None
        ionmode = None
        adduct = None
        instrument = None
        smiles = None
        inchi = None
        n_raw_peaks = 0

        for line in f:
            line = line.strip()
            if not line:
                in_record = False
                continue

            if not in_record:
                in_record = True
                pepmass = None
                ionmode = None
                adduct = None
                instrument = None
                smiles = None
                inchi = None
                n_raw_peaks = 0

            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip().upper()
                v = v.strip()
                if k in ("PRECURSORMZ", "PRECURSOR_MZ", "PRECURSOR MZ"):
                    try:
                        pepmass = float(v.split()[0])
                    except ValueError:
                        pass
                elif k in ("IONMODE", "ION_MODE", "ION MODE"):
                    im = v.lower()
                    if "pos" in im or "+" in im:
                        ionmode = 1
                    elif "neg" in im or "-" in im:
                        ionmode = -1
                elif k in ("PRECURSOR_TYPE", "PRECURSORTYPE"):
                    adduct = v
                    if ionmode is None:
                        if "+" in v:
                            ionmode = 1
                        elif "-" in v:
                            ionmode = -1
                elif k in ("INSTRUMENT_TYPE", "INSTRUMENTTYPE", "INSTRUMENT"):
                    instrument = v
                elif k in ("SMILES", "SMILES:"):
                    smiles = v
                elif k in ("INCHI", "INCHI:"):
                    inchi = v
                elif k in ("NUM PEAKS", "NUM_PEAKS", "NUMPEAKS"):
                    try:
                        n_raw_peaks = int(v)
                    except ValueError:
                        n_raw_peaks = 0

                    if not pepmass or pepmass <= 0 or pepmass > 1500 or ionmode is None:
                        for pline in f:
                            if not pline.strip():
                                break
                        in_record = False
                        continue

                    smi_canon, key, raw_ik = resolve_mol(smiles, inchi)
                    if not key or not smi_canon:
                        for pline in f:
                            if not pline.strip():
                                break
                        in_record = False
                        continue

                    im_flag = 1 if ionmode == 1 else 0

                    # Check if spectrum is already in train.parquet
                    if train_exact_sigs:
                        if (raw_ik, im_flag, round(pepmass, 2), n_raw_peaks) in train_exact_sigs or (
                            key, im_flag, round(pepmass, 2), n_raw_peaks
                        ) in train_exact_sigs:
                            for pline in f:
                                if not pline.strip():
                                    break
                            in_record = False
                            continue

                    if not train_exact_sigs and train_keys and key in train_keys:
                        for pline in f:
                            if not pline.strip():
                                break
                        in_record = False
                        continue

                    # Novel spectrum! Collect peaks
                    parsed_mzs = []
                    parsed_its = []
                    cutoff = pepmass + 0.5
                    for pline in f:
                        pline = pline.strip()
                        if not pline:
                            break
                        parts = pline.split()
                        if len(parts) >= 2:
                            try:
                                m_val = float(parts[0])
                                i_val = float(parts[1])
                                if 0 < m_val <= cutoff and i_val > 0:
                                    parsed_mzs.append(m_val)
                                    parsed_its.append(i_val)
                            except ValueError:
                                pass

                    in_record = False
                    if len(parsed_mzs) < min_peaks:
                        continue

                    mzs = np.array(parsed_mzs, dtype=np.float64)
                    its = np.array(parsed_its, dtype=np.float64)
                    if len(mzs) > max_peaks:
                        top_idx = np.argsort(its)[-max_peaks:]
                        mzs = mzs[top_idx]
                        its = its[top_idx]

                    order = np.argsort(mzs)
                    mzs = mzs[order]
                    its = its[order]
                    max_it = np.max(its)
                    if max_it <= 0:
                        continue
                    its = its / max_it

                    if not adduct:
                        adduct = "[M+H]+" if ionmode == 1 else "[M-H]-"
                    if not instrument:
                        instrument = "Orbitrap"

                    yield {
                        "prec": float(pepmass),
                        "adduct": adduct,
                        "ionmode": int(ionmode),
                        "instrument": instrument,
                        "mz": mzs.tolist(),
                        "it": its.tolist(),
                        "smiles": smi_canon,
                        "smiles_canonical": smi_canon,
                        "key": key,
                        "raw_ik": raw_ik,
                        "num_peaks": len(mzs),
                        "source": "massbank",
                    }


def parse_msnlib_mgf(
    mgf_path: Path,
    train_exact_sigs: set[tuple[str, int, float, int]] | None = None,
    train_keys: set[str] | None = None,
    train_raw_ik: set[str] | None = None,
    cache_dict: dict[str, str] | None = None,
    max_peaks: int = 150,
    min_peaks: int = 3,
) -> Generator[dict, None, None]:
    """Stream records from MSnLib MGF files, filtering out train spectra."""
    mgf_path = Path(mgf_path)
    if not mgf_path.exists():
        print(f"Warning: {mgf_path} not found")
        return

    train_exact_sigs = train_exact_sigs or set()
    train_keys = train_keys or set()
    train_raw_ik = train_raw_ik or set()
    cache_dict = cache_dict if cache_dict is not None else {}
    resolve_mol = create_molecule_resolver(train_raw_ik, cache_dict)

    with open(mgf_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip() == "BEGIN IONS":
                pepmass = None
                ionmode = None
                charge = None
                adduct = None
                instrument = "Orbitrap ID-X"
                smiles = None
                inchi = None

                for hline in f:
                    hline = hline.strip()
                    if not hline:
                        continue
                    if hline == "END IONS":
                        break
                    if "=" in hline:
                        k, v = hline.split("=", 1)
                        k, v = k.upper().strip(), v.strip()
                        if k == "PEPMASS":
                            try:
                                pepmass = float(v.split()[0])
                            except ValueError:
                                pass
                        elif k == "IONMODE":
                            im = v.lower()
                            if "pos" in im or "+" in im:
                                ionmode = 1
                            elif "neg" in im or "-" in im:
                                ionmode = -1
                        elif k == "CHARGE":
                            m = re.search(r"(-?\d+)", v)
                            if m:
                                try:
                                    charge = int(m.group(1))
                                except ValueError:
                                    pass
                        elif k in ("ADDUCT", "PRECURSOR_TYPE"):
                            adduct = v
                        elif k in ("SOURCE_INSTRUMENT", "INSTRUMENT_TYPE"):
                            instrument = v
                        elif k == "SMILES":
                            smiles = v
                        elif k in ("INCHI", "INCHIAUX"):
                            inchi = v
                    else:
                        # First peak line reached!
                        if ionmode is None and charge is not None:
                            if charge > 0:
                                ionmode = 1
                            elif charge < 0:
                                ionmode = -1

                        if not pepmass or pepmass <= 0 or pepmass > 1500 or ionmode is None:
                            for pline in f:
                                if pline.strip() == "END IONS":
                                    break
                            break

                        smi_canon, key, raw_ik = resolve_mol(smiles, inchi)
                        if not key or not smi_canon:
                            for pline in f:
                                if pline.strip() == "END IONS":
                                    break
                            break

                        peak_lines = [hline]
                        for pline in f:
                            pline = pline.strip()
                            if pline == "END IONS":
                                break
                            if pline:
                                peak_lines.append(pline)

                        n_raw_peaks = len(peak_lines)
                        im_flag = 1 if ionmode == 1 else 0

                        # Check if spectrum is already in train.parquet
                        if train_exact_sigs:
                            if (raw_ik, im_flag, round(pepmass, 2), n_raw_peaks) in train_exact_sigs or (
                                key, im_flag, round(pepmass, 2), n_raw_peaks
                            ) in train_exact_sigs:
                                break

                        if not train_exact_sigs and train_keys and key in train_keys:
                            break

                        parsed_mzs = []
                        parsed_its = []
                        cutoff = pepmass + 0.5
                        for pl in peak_lines:
                            parts = pl.split()
                            if len(parts) >= 2:
                                try:
                                    m_val = float(parts[0])
                                    i_val = float(parts[1])
                                    if 0 < m_val <= cutoff and i_val > 0:
                                        parsed_mzs.append(m_val)
                                        parsed_its.append(i_val)
                                except ValueError:
                                    pass

                        if len(parsed_mzs) < min_peaks:
                            break

                        mzs = np.array(parsed_mzs, dtype=np.float64)
                        its = np.array(parsed_its, dtype=np.float64)
                        if len(mzs) > max_peaks:
                            top_idx = np.argsort(its)[-max_peaks:]
                            mzs = mzs[top_idx]
                            its = its[top_idx]

                        order = np.argsort(mzs)
                        mzs = mzs[order]
                        its = its[order]
                        max_it = np.max(its)
                        if max_it <= 0:
                            break
                        its = its / max_it

                        if not adduct:
                            adduct = "[M+H]+" if ionmode == 1 else "[M-H]-"

                        yield {
                            "prec": float(pepmass),
                            "adduct": adduct,
                            "ionmode": int(ionmode),
                            "instrument": instrument,
                            "mz": mzs.tolist(),
                            "it": its.tolist(),
                            "smiles": smi_canon,
                            "smiles_canonical": smi_canon,
                            "key": key,
                            "raw_ik": raw_ik,
                            "num_peaks": len(mzs),
                            "source": "msnlib",
                        }
                        break


def build_compact_library(
    records: list[dict],
    max_per_key_mode: int | None = None,
) -> pl.DataFrame:
    """Build compact reference library, deduplicating identical scans and sorting by precursor m/z."""
    df = pl.DataFrame(records)
    if len(df) == 0:
        return df

    # Group by key, ionmode, round(prec, 2) to eliminate redundant identical scans
    if max_per_key_mode is not None:
        df = (
            df.sort(["key", "ionmode", "num_peaks"], descending=[False, False, True])
            .group_by(["key", "ionmode"])
            .head(max_per_key_mode)
        )

    # Sort final library by precursor m/z
    df = df.sort("prec")

    # Keep all required columns
    cols = ["prec", "adduct", "ionmode", "instrument", "mz", "it", "smiles", "key", "source"]
    if "smiles_canonical" in df.columns:
        cols.append("smiles_canonical")

    return df.select([c for c in cols if c in df.columns])


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cosine_similarity(qm, qi, rm, ri, tol: float = 0.01) -> tuple[float, int]:
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    j0 = np.searchsorted(rm, qm - tol, "left")
    j1 = np.searchsorted(rm, qm + tol, "right")
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    denom = np.linalg.norm(qa) * np.linalg.norm(ra) + 1e-12
    return float(s / denom), n


def generate_selftest(refs_df: pl.DataFrame, num_cases: int = 3) -> dict:
    """Generate reproducible self-test cases directly from the reference library."""
    np.random.seed(42)
    sample_indices = np.random.choice(len(refs_df), size=min(num_cases, len(refs_df)), replace=False)

    cases = []
    for idx in sample_indices:
        row = refs_df.row(idx, named=True)
        qm = np.array(row["mz"], dtype=np.float64)
        qi = np.array(row["it"], dtype=np.float64)
        cos, n = cosine_similarity(qm, qi, qm, qi)
        cases.append({
            "name": f"case_{row['key'][:8]}",
            "key": row["key"],
            "cosine": round(cos, 6),
            "spectra": [{
                "mode": int(row["ionmode"]),
                "prec": float(row["prec"]),
                "mz": [round(float(x), 4) for x in qm],
                "it": [round(float(x), 4) for x in qi],
            }],
        })

    return {"cases": cases}


def verify_library(pkg_dir: Path) -> bool:
    """Verify extlib package against its config and self-test."""
    pkg_dir = Path(pkg_dir)
    cfg_file = pkg_dir / "extlib_config.json"
    if not cfg_file.exists():
        print("Verification failed: extlib_config.json missing")
        return False

    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    refs_path = pkg_dir / cfg["refs"]
    if not refs_path.exists():
        print("Verification failed: refs file missing")
        return False

    actual_sha = compute_sha256(refs_path)
    if actual_sha != cfg["refs_sha256"]:
        print(f"Verification failed: SHA256 mismatch ({actual_sha} != {cfg['refs_sha256']})")
        return False

    st_path = pkg_dir / cfg["selftest"]
    if not st_path.exists():
        print("Verification failed: selftest file missing")
        return False

    with open(st_path, "r", encoding="utf-8") as f:
        st = json.load(f)

    df = pl.read_parquet(refs_path)
    print(f"Verified {len(df):,} reference spectra across {df['key'].n_unique():,} unique structures")
    print(f"refs.parquet size: {refs_path.stat().st_size / (1024*1024):.2f} MB")

    refs = []
    for r in df.iter_rows(named=True):
        o = np.argsort(r["mz"])
        refs.append((
            int(r["ionmode"]),
            float(r["prec"]),
            np.asarray(r["mz"])[o].astype(np.float64),
            np.asarray(r["it"])[o].astype(np.float64),
            r["key"],
            r.get("smiles_canonical", r.get("smiles")),
        ))
    order = np.argsort([r[1] for r in refs], kind="stable")
    P = np.array([refs[i][1] for i in order])

    def best_hit(spectra, K=int(cfg["k"])):
        best = (0.0, 0, None, None)
        for mode, prec, qm, qi in spectra:
            tol = prec * 10e-6 + 0.002
            a, b = np.searchsorted(P, prec - tol, "left"), np.searchsorted(P, prec + tol, "right")
            for t in order[a:b]:
                r = refs[t]
                if r[0] != mode:
                    continue
                c, n = cosine_similarity(qm, qi, r[2], r[3])
                if n >= K and c > best[0]:
                    best = (c, n, r[4], r[5])
        return best

    all_ok = True
    for case in st["cases"]:
        sp = [
            (int(x["mode"]), float(x["prec"]), np.asarray(x["mz"], np.float64), np.asarray(x["it"], np.float64))
            for x in case["spectra"]
        ]
        c, n, key, _ = best_hit(sp)
        ok = key == case["key"] and abs(c - case["cosine"]) < 1e-4
        print(f"  Self-test {case['name']}: key={key} cosine={c:.6f} expected={case['cosine']:.6f} -> {'OK' if ok else 'FAIL'}")
        if not ok:
            all_ok = False

    return all_ok
