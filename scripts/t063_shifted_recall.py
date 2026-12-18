"""T-063 rerun, steps 2 and 3 (D-073): products of the shifted analog seeds and recall of the truth.

Filtered: a seed only gets the 1- or 2-operation sequences whose mass delta equals (10 ppm) query mass minus seed mass.
Unfiltered: all 20 seeds, sequences picked by the top 3 inferred formulas as in the first T-063 run.
Both keep valid products with a formula among the top 3 inferred, not in PubChem, one per matching key.
Output: data/processed/t063/shifted_recall.json
"""

import json
import multiprocessing as mp
import sys
from collections import Counter
from itertools import product as cartesian
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

import t047_evaluate as base
import t049_evaluate as t049
import t063_enumerate as enum
from src.denovo import formula_mass
from src.match_keys import KeyCache

RDLogger.DisableLog("rdApp.*")
PROCESSED = ROOT / "data/processed"
OUT = PROCESSED / "t063"
PPM = 10.0
TABLE = Chem.GetPeriodicTable()


def counts_mass(counts) -> float:
    return sum(n * TABLE.GetMostCommonIsotopeMass(el) for el, n in counts.items())


def sequence_table() -> list[tuple[tuple[str, ...], float]]:
    table = [((name,), counts_mass(enum.DELTAS[name])) for name in enum.OPS]
    for first, second in cartesian(enum.OPS, enum.OPS):
        total = Counter(enum.DELTAS[first])
        total.update(enum.DELTAS[second])
        table.append(((first, second), counts_mass(total)))
    return table


def run_sequence(base_smiles: str, sequence) -> set[str]:
    layer = {base_smiles}
    for name in sequence:
        layer = {p for s in layer for p in enum.apply_op(Chem.MolFromSmiles(s), name)}
    return layer


def add_products(products, seed_smiles, sequences, index, target_set, nonzero):
    mol = Chem.MolFromSmiles(seed_smiles)
    mol = enum.clean(mol) if mol is not None else None
    if mol is None:
        return
    base_smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
    for sequence in sequences:
        for smiles in run_sequence(base_smiles, sequence):
            made = Chem.MolFromSmiles(smiles)
            if made is None or smiles == base_smiles:
                continue
            if frozenset(enum.clean_counter(enum.formula_counts(made)).items()) not in target_set:
                continue
            entry = products.get(smiles)
            if entry is None or len(sequence) < entry["steps"]:
                products[smiles] = {"steps": len(sequence), "ops": "+".join(sequence), "seed": index, "nonzero": nonzero}
            elif nonzero:
                entry["nonzero"] = True


def enumerate_molecule(job):
    mode, mid, mass, seeds, formulas = job
    targets = [enum.parse_formula(f) for f in formulas]
    target_set = {frozenset(enum.clean_counter(t).items()) for t in targets}
    table = sequence_table()
    tolerance = mass * PPM * 1e-6
    shifted, plain = {}, {}
    shifted_seeds, nonzero_seeds = 0, 0
    for index, (smiles, _) in enumerate(seeds):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        diff = mass - Descriptors.ExactMolWt(mol)
        matching = [seq for seq, d in table if abs(d - diff) <= tolerance]
        if matching:
            shifted_seeds += 1
            nonzero = abs(diff) > tolerance
            nonzero_seeds += nonzero
            add_products(shifted, smiles, matching, index, target_set, nonzero)
        clean = enum.clean(Chem.MolFromSmiles(smiles))
        if clean is not None:
            add_products(plain, smiles, enum.sequences(enum.formula_counts(clean), targets), index, target_set, True)
    return mode, mid, shifted, plain, shifted_seeds, nonzero_seeds


def recall_rows(per_molecule, truth_key, match_key, known):
    rows = {}
    for mid, products in per_molecule.items():
        survivors = {}
        for smiles, info in products.items():
            key = match_key.get(smiles)
            if key is None or smiles in known:
                continue
            if key not in survivors or info["steps"] < survivors[key]["steps"]:
                survivors[key] = info
        target = truth_key[mid]
        rows[mid] = {"n": len(survivors), "hit": target in survivors, "steps": survivors[target]["steps"] if target in survivors else None,
                     "nonzero_hit": target in survivors and survivors[target]["nonzero"]}
    return rows


def summarise(rows):
    n = len(rows)
    sizes = [r["n"] for r in rows.values()]
    return {"molecules": n, "recall_1_step": sum(r["hit"] and r["steps"] == 1 for r in rows.values()) / n,
            "hits_1_step": sum(r["hit"] and r["steps"] == 1 for r in rows.values()),
            "recall_up_to_2_steps": sum(r["hit"] for r in rows.values()) / n, "hits_up_to_2_steps": sum(r["hit"] for r in rows.values()),
            "hits_from_nonzero_mass_delta": sum(r["nonzero_hit"] for r in rows.values()),
            "median_products": float(np.median(sizes)), "mean_products": float(np.mean(sizes)), "max_products": max(sizes),
            "molecules_without_product": sum(s == 0 for s in sizes)}


def main():
    seeds = json.loads((OUT / "seeds_shifted.json").read_text())
    molecules = {m["id"]: m for m in json.loads((ROOT / "kaggle/datasets/t047/infer_inputs.json").read_text())}

    def top_formulas(mid):
        m = molecules[mid]
        ranked = sorted(m["formulas"], key=lambda fc: abs(formula_mass(fc[0]) - m["mass"]))
        return [f for f, _ in ranked[:enum.TOP_FORMULAS]]

    jobs = [(mode, mid, entry["mass"], entry["seeds"], top_formulas(mid)) for mode, part in seeds.items() for mid, entry in part.items()]
    with mp.Pool(max(1, mp.cpu_count() - 2)) as pool:
        results = pool.map(enumerate_molecule, jobs, chunksize=2)
    shifted = {mode: {} for mode in seeds}
    plain = {mode: {} for mode in seeds}
    seed_counts = {mode: {} for mode in seeds}
    for mode, mid, s, p, n_shifted, n_nonzero in results:
        shifted[mode][mid], plain[mode][mid], seed_counts[mode][mid] = s, p, (n_shifted, n_nonzero)

    truth = base.truth_table()
    ids = list(seeds["free"])
    unique = sorted({s for mode in seeds for part in (shifted[mode], plain[mode]) for prods in part.values() for s in prods}
                    | {truth[m]["smiles"] for m in ids})
    print("unique SMILES", len(unique), flush=True)
    raw_keys = {s: base.inchikey14(s) for s in unique}
    with KeyCache(PROCESSED / "match_key_cache.parquet") as cache:
        match_key = dict(zip(unique, cache.get_many([raw_keys[s] for s in unique], unique)))
        cache.flush()
    known = t049.known_in_pubchem(unique, match_key, raw_keys, workers=max(1, mp.cpu_count() - 2))
    truth_key = {m: match_key[truth[m]["smiles"]] for m in ids}

    report = {}
    for mode in seeds:
        rows_shifted = recall_rows(shifted[mode], truth_key, match_key, known)
        rows_plain = recall_rows(plain[mode], truth_key, match_key, known)
        counts = seed_counts[mode]
        report[mode] = {
            "molecules_with_a_shifted_seed": sum(c[0] > 0 for c in counts.values()),
            "molecules_with_a_nonzero_delta_seed": sum(c[1] > 0 for c in counts.values()),
            "shifted_seeds_total": sum(c[0] for c in counts.values()),
            "nonzero_delta_seeds_total": sum(c[1] for c in counts.values()),
            "filtered_by_seed_delta": summarise(rows_shifted),
            "plain_top20_no_delta_filter": summarise(rows_plain),
            "hit_ids_filtered": [m for m, r in rows_shifted.items() if r["hit"]],
            "hit_ids_plain": [m for m, r in rows_plain.items() if r["hit"]],
        }
    (OUT / "shifted_recall.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({m: {k: v for k, v in r.items() if not k.startswith("hit_ids")} for m, r in report.items()}, indent=2))


if __name__ == "__main__":
    main()
