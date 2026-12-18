"""T-063 step 2: one- and two-step biotransformation products of the seeds, filtered on the inferred formulas.

Every operation carries its formula delta, so a two-step sequence is only applied when its summed delta turns the seed
formula into one of the top 3 inferred formulas. Products are valid, stereo free, deduplicated by canonical SMILES.
Output: data/processed/t063/products.json {molecule_id: {smiles: {"steps": n, "ops": "a+b", "seed": i}}}.
"""

import json
import multiprocessing as mp
import sys
from collections import Counter
from itertools import product as cartesian
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")
OUT = ROOT / "data/processed/t063"
TOP_FORMULAS = 3
MAX_PRODUCTS_PER_STEP = 400

HEXOSE = "C1OC(CO)C(O)C(O)C1O"
PENTOSE = "C1OCC(O)C(O)C1O"
DEOXYHEXOSE = "C1OC(C)C(O)C(O)C1O"
GLUCURONIDE = "C1OC(C(=O)O)C(O)C(O)C1O"
RING_END = "[CX4;R]1[OX2;R]{tail}[CX4;R]([OH])[CX4;R]([OH])[CX4;R]1[OH]"


def sugar_loss(tail: str) -> str:
    ring = RING_END.format(tail=tail)
    return f"[#6:1][OX2:2]{ring}>>[#6:1][OH:2]"


def delta(text: str) -> Counter:
    return Counter({el: n for el, n in ((m.group(1), int(m.group(2) or 1)) for m in __import__("re").finditer(r"([A-Z][a-z]?)(\d*)", text))})


def negative(counts: Counter) -> Counter:
    return Counter({el: -n for el, n in counts.items()})


OPS = {
    "hydroxylation": ("O", ["[cH:1]>>[c:1]O", "[CX4;!H0;!$(C[OX2,NX3,SX2]):1]>>[C:1]O"]),
    "O-methylation": ("CH2", ["[#6:2][OX2H1:1]>>[#6:2][O:1]C"]),
    "N-methylation": ("CH2", ["[NX3;H1,H2;!$(N[CX3]=O):1]>>[N:1]C", "[nH:1]>>[n:1]C"]),
    "demethylation": ("-CH2", ["[CH3][OX2:1][#6:2]>>[OH:1][#6:2]", "[CH3][NX3;!$(N[CX3]=O):1]>>[NH:1]"]),
    "dehydration": ("-H2O", ["[CX4;!H0:1][CX4:2][OX2H1]>>[C:1]=[C:2]"]),
    "desaturation": ("-H2", ["[CX4;!H0:1][CX4;!H0:2]>>[C:1]=[C:2]"]),
    "alcohol-oxidation": ("-H2", ["[#6:3][CX4;H1:1]([#6:4])[OX2H1:2]>>[#6:3][C:1](=[O:2])[#6:4]"]),
    "reduction": ("H2", ["[CX3;!$(C=O):1]=[CX3;!$(C=O):2]>>[C:1][C:2]", "[#6:3][CX3:1](=[O:2])[#6:4]>>[#6:3][C:1]([OH:2])[#6:4]"]),
    "hexosylation": ("C6H10O5", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{HEXOSE}"]),
    "pentosylation": ("C5H8O4", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{PENTOSE}"]),
    "deoxyhexosylation": ("C6H10O4", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{DEOXYHEXOSE}"]),
    "glucuronidation": ("C6H8O6", [f"[#6:2][OX2H1:1]>>[#6:2][O:1]{GLUCURONIDE}"]),
    "hexose-loss": ("-C6H10O5", [sugar_loss("[CX4;R]([CH2][OH])")]),
    "pentose-loss": ("-C5H8O4", [sugar_loss("[CH2;R]")]),
    "deoxyhexose-loss": ("-C6H10O4", [sugar_loss("[CX4;R]([CH3])")]),
    "glucuronide-loss": ("-C6H8O6", [sugar_loss("[CX4;R]([CX3](=O)[OH])")]),
    "acetylation": ("C2H2O", ["[#6:2][OX2H1:1]>>[#6:2][O:1]C(C)=O", "[NX3;H1,H2;!$(N[CX3]=O):1]>>[N:1]C(C)=O"]),
    "sulfation": ("SO3", ["[#6:2][OX2H1:1]>>[#6:2][O:1]S(=O)(=O)[OH]"]),
    "prenylation": ("C5H8", ["[#6:2][OX2H1:1]>>[#6:2][O:1]CC=C(C)C", "[cH:1]>>[c:1]CC=C(C)C"]),
}


def op_delta(text: str) -> Counter:
    if text.startswith("-"):
        return negative(delta(text[1:]))
    return delta(text)


DELTAS = {name: op_delta(text) for name, (text, _) in OPS.items()}
REACTIONS = {name: [AllChem.ReactionFromSmarts(s) for s in smarts] for name, (_, smarts) in OPS.items()}
# hydrogen balance of the delta strings above is the formula change, hydrogens are checked on the real products


def clean(mol):
    try:
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        return Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
    except Exception:
        return None


def formula_counts(mol) -> Counter:
    counts = Counter()
    for atom in Chem.AddHs(mol).GetAtoms():
        counts[atom.GetSymbol()] += 1
    return counts


def parse_formula(text: str) -> Counter:
    return delta(text)


def apply_op(mol, name: str) -> set[str]:
    out = set()
    for reaction in REACTIONS[name]:
        for products in reaction.RunReactants((mol,), maxProducts=MAX_PRODUCTS_PER_STEP):
            made = clean(products[0])
            if made is not None:
                out.add(Chem.MolToSmiles(made, isomericSmiles=False))
    return out


def sequences(seed_counts: Counter, targets: list[Counter]) -> list[tuple[str, ...]]:
    found = []
    for target in targets:
        need = Counter(target)
        need.subtract(seed_counts)
        need = Counter({el: n for el, n in need.items() if n})
        for first in OPS:
            if clean_counter(DELTAS[first]) == need:
                found.append((first,))
        for first, second in cartesian(OPS, OPS):
            total = Counter(DELTAS[first])
            total.update(DELTAS[second])
            if clean_counter(total) == need:
                found.append((first, second))
    return sorted(set(found))


def clean_counter(counts: Counter) -> Counter:
    return Counter({el: n for el, n in counts.items() if n})


def enumerate_molecule(job):
    mid, seeds, formulas = job
    targets = [parse_formula(f) for f in formulas[:TOP_FORMULAS]]
    target_set = {frozenset(clean_counter(t).items()) for t in targets}
    products = {}
    for index, smiles in enumerate(seeds):
        mol = Chem.MolFromSmiles(smiles)
        mol = clean(mol) if mol is not None else None
        if mol is None:
            continue
        base = Chem.MolToSmiles(mol, isomericSmiles=False)
        for sequence in sequences(formula_counts(mol), targets):
            layer = {base}
            for name in sequence:
                layer = {p for s in layer for p in apply_op(Chem.MolFromSmiles(s), name)}
            for smi in layer:
                made = Chem.MolFromSmiles(smi)
                if made is None or smi == base or frozenset(clean_counter(formula_counts(made)).items()) not in target_set:
                    continue
                best = products.get(smi)
                if best is None or len(sequence) < best["steps"]:
                    products[smi] = {"steps": len(sequence), "ops": "+".join(sequence), "seed": index}
    return mid, products


def main():
    seeds = json.loads((OUT / "seeds.json").read_text())
    molecules = {m["id"]: m for m in json.loads((ROOT / "kaggle/datasets/t047/infer_inputs.json").read_text())}
    from src.denovo import formula_mass

    def top_formulas(mid):
        m = molecules[mid]
        ranked = sorted(m["formulas"], key=lambda fc: abs(formula_mass(fc[0]) - m["mass"]))
        return [f for f, _ in ranked[:TOP_FORMULAS]]

    jobs = [(mid, seeds[mid], top_formulas(mid)) for mid in seeds]
    with mp.Pool(max(1, mp.cpu_count() - 2)) as pool:
        results = dict(pool.imap_unordered(enumerate_molecule, jobs, chunksize=2))
    (OUT / "products.json").write_text(json.dumps(results))
    sizes = sorted(len(v) for v in results.values())
    print("molecules", len(results), "products", sum(sizes), "median", sizes[len(sizes) // 2], "max", sizes[-1], "zero", sum(s == 0 for s in sizes))


if __name__ == "__main__":
    main()
