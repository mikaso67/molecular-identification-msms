# Molecular structure identification from mass spectra (CASMI 2026)

Kaggle code competition [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra):
given the MS/MS spectra of a small molecule found in a plant extract, return 25 ranked SMILES.
The metric is MRR@25 on the tautomer canonical InChIKey14. 7,275 teams.

The hidden test holds about 400 molecules in three classes: already in a spectral library (class 1),
known in PubChem or COCONUT but never measured (class 2), absent from every database (class 3).
Scoring is split 31% public and 69% private, so the public leaderboard covers about 125 molecules.

## Result

| | Score | Rank |
|---|---|---|
| Public leaderboard (~125 molecules) | 0.509 | 3032 / 7275 |
| **Private leaderboard (~275 molecules, final)** | **0.365** | **2397 / 7275** |

The shake-up is the story of this competition. Around 3,000 teams finished at the same public score
because they all built on the same chain of public notebooks, and that whole cluster fell to roughly
0.365 to 0.372 in private. The winner scored 0.509 private, 0.023 above the second team. My selected
pair of submissions gained 635 places between the two boards.

## How the score was built

| Stage | Public score | What it was |
|---|---|---|
| My own pipeline | 0.283 | library search, fingerprint model, candidate ranking, written from scratch |
| First public base reproduced | 0.451 | community pipeline, rebuilt with every source frozen under my own account |
| Fusion and tuning | 0.480 | rank fusion, fragment check, window reranking |
| External spectral library | 0.487 | MassBank, GNPS and MSnLib matched at rank 1 under a confidence gate |
| Test-set spectral network | 0.492 | neighbour molecules in the test set vote through Tanimoto similarity |
| Natural-product filters | 0.505 | adduct prior, 1-to-1 assignment, natural versus synthetic classifier |
| Virtual natural products | 0.509 | 47.7M enumerated derivatives inserted below rank 1 |

Everything above 0.283 starts from a public notebook. I rebuilt each one in a private kernel, froze its
third-party datasets into private copies of my own, and compared the output byte for byte with the
original before building on it. That part earned its place: one source notebook was deleted mid
competition and silently cost 0.003 before I found it.

## What I tried myself, and what it scored

I tested eight ideas of my own on top of the best public base. None of them beat it.

| Idea | Offline signal | Public score against its base |
|---|---|---|
| Neural reranker, spectrum against simulated fragments (v1) | MRR 0.78 against 0.52 | -0.005 to -0.014 |
| Same reranker, leakage removed (v2, v4, v6) | MRR 0.68, weaker structure prior | -0.003 to 0.000 |
| External library widened with my own spectra | 3,948 extra reference spectra | 0.000 |
| Spectral network, anchored neighbours | no movement offline | 0.000 |
| Spectral network, training-set analogs | 0 up, 2 down offline | -0.006 |
| Spectral network, biotransformation bonus | no movement offline | not submitted |
| ICE rank-1 swap rule (k = 2, 3, 5) | +5 to +33 rank-1, no loss | 0.000 |
| CV-JOINT ranker rebuilt from public parts | +0.019, all from a natural-product prior | not submitted |

## What I take away

1. **An offline gain means nothing until the split matches the test.** My reranker scored 0.78 against
   0.52 for the models in production and still lost points on the leaderboard. Its validation lists
   shared negative candidates with the training lists, and the model had learned that the right answer
   is usually a library molecule. Neither shows up if you only read the metric.
2. **A benchmark built from training data rewards memorisation.** My 2,000 molecule bench predicted
   +0.0045 with a 95% interval strictly above zero. The leaderboard returned -0.005. Its ground truths
   were all library molecules, which is exactly the bias I was trying to measure.
3. **Ablations are the only honest check on a learned reranker.** Scoring candidates against another
   molecule's spectrum should drop the model to chance. Mine sat at 0.38 where chance is 0.096, so most
   of its skill was a structure prior, not spectral evidence.
4. **A public leaderboard of 125 molecules is a noise generator.** Moving one molecule from rank 2 to
   rank 1 is worth 0.004. The lambda curve of the network stage peaked at 0.492 and dropped to 0.484 at
   the next value, which is one molecule of difference presented as a tuning result.
5. **Pinned dependencies are a correctness problem, not hygiene.** A deleted notebook, a dataset
   replaced by a public demo with random weights, a scorer silently falling back to a weaker model:
   each one cost real points and none of them raised an error.
6. **Reproducing the public state of the art is a skill with a ceiling.** It takes care, not insight.
   Passing it needs a better core model, which is where the teams above me spent their compute.

## Data

Competition data (`train.parquet`, `test.parquet`) is not in this repository. The pipeline also uses
public reference data: PubChem and COCONUT structure indexes, MassBank harmonised, GNPS, LOTUS and
NPAtlas natural-product tables, and published spectrum to fingerprint models. Everything heavy is in
`.gitignore`.

## Limits

- The ranking stages above 0.283 reproduce public community work. The kernels that assemble them are
  not published here, since they derive from third-party notebooks. This repository holds my own code.
- The best public score is not the best private score, and this project is a clean example of it.
- Two models in the leading pipelines stayed private to their authors, so the very top of the
  leaderboard was never reproducible from public material.

## Structure

```
src/         library: spectra, candidates, fingerprints, library search, rankers,
             spectral network, reranker, evaluation, metric
notebooks/   01 exploration to 09 hard validation, 10 critical analysis
scripts/     research scripts: data build, training, offline benches, leaderboard watch
tests/       395 unit tests on the library and research scripts
```

Read `notebooks/10_critical_analysis.ipynb` first. It carries the error analysis, the failures and the
final results, with a short conclusion after every section.

## Run

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows, or source .venv/bin/activate on Linux
pip install -r requirements.txt
pytest -q                     # 395 passed, 10 skipped (they need private kernels)
jupyter lab
```

## Stack

Python 3.13, RDKit, NumPy, Polars, pandas, scikit-learn, LightGBM, PyTorch, Numba, Matplotlib, pytest.
