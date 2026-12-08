# Behaviour-Aware Cybercrime Detection on Social Media Using Explainable AI

Code, prepared data and results for an LJMU MSc (Artificial Intelligence and Machine Learning) thesis by
Dinesh Namdev. The thesis asks whether account-behaviour features add to text-derived features when
detecting hateful Twitter accounts, and how far SHAP and LIME explanations of these models can be trusted.

Two experiments:

| | Data | Question |
|---|---|---|
| **E1** | Ribeiro et al. (2018) hateful-users release: 4,952 labelled Twitter accounts with aggregated text and behaviour features | Does adding account behaviour (B) to text features (T) improve hateful-account detection, and what do SHAP and LIME say about it? |
| **E2** | Davidson et al. (2017): 24,783 labelled tweets (24,580 after de-duplication), text only; HateCheck (Röttger et al., 2021) for functional tests | How do token-level explanations of a fine-tuned DistilRoBERTa behave, and where does the model fail? |

## Main results

These are the descriptive headline figures; the thesis gives the full analysis and its limits.

- **E1, behaviour against text.** Five model families (logistic regression, SVM, random forest, LightGBM, MLP)
  were trained on five feature sets (T, B, B+, T+B, T+B+) in 5 × 5 repeated nested cross-validation
  (625 outer models), plus late fusion of the T and B models. **No gain from adding behaviour to text was detected**
  (H1a, H1c, H1e), nor from the engineered behaviour features over the released ones (H1d): no family showed a gain
  under corrected repeated cross-validation t-tests. A Bayesian check against a ±0.01 region of practical equivalence
  did not show equivalence in all five families either, so all four verdicts are inconclusive and a small gain cannot
  be ruled out. Text plus behaviour did beat behaviour alone in all five families (H1b).
  See `results/e1/main/h1_verdicts.csv` and `h1_tests.csv`.
- **E1, strongest family.** LightGBM had the highest mean macro-F1 on every feature set, by 0.002 to 0.014 over the
  next family. Families were not compared statistically, so this lead is descriptive. LightGBM on T+B+ scored macro-F1
  0.772 (LightGBM late fusion also 0.772), PR-AUC 0.639 (highest, level with LightGBM on T+B) and ROC-AUC 0.902
  (`results/e1/main/summary_by_arm.csv`).
- **E2.** On the 2,458 test tweets, DistilRoBERTa reached macro-F1 0.741 (SD 0.013 over three seeds), against
  0.721 for an untuned TF-IDF + logistic-regression baseline (`results/e2/metrics_summary.csv`). On HateCheck the
  seed-42 model labelled 23.6% of the 2,563 hateful cases as hate speech (`results/e2/xai/hatecheck_per_label.csv`).

## Repository layout

```
.
├── notebooks/           the experiments, run in order (see notebooks/RUNBOOK.md); saved with their outputs
├── src/thesis_xai/      shared code imported by every notebook
│   ├── config.py        every path, relative to the repository root
│   ├── e1.py            E1 data rules, features, model families, nested cross-validation
│   ├── stats.py         statistical tests
│   ├── xai.py, xai_cmp.py   E1 explanations (SHAP, LIME) and their comparison
│   ├── e2.py            E2 explanations, ERASER faithfulness, HateCheck
│   └── text.py          tweet cleaning
├── data/
│   ├── raw/             downloaded releases, never modified; source and SHA-256 in each PROVENANCE.md
│   └── processed/       prepared data written by E1_01 and E2_01
├── models/              model manifests and loading notes (weights are not in Git, see below)
├── results/             outputs of every notebook, including superseded runs kept for the record
├── reports/             placeholders for exported figures and tables
├── validation/          review records of the experiment plan
├── RESEARCH-PLAN.md     the experiment plan fixed before the main runs, and its amendments
├── LAB-JOURNAL.md       dated record of every run, check and finding
├── CONTEXT.md           topic, research questions and the decisions behind them
├── ARTEFACTS.md / .csv  every data, model and result file with size, SHA-256 and where it is published
├── repro_check.py       cross-machine reproducibility check
├── pyproject.toml       makes src/thesis_xai installable
├── LICENSE              MIT Licence for the code and notebooks
└── requirements.txt     direct dependencies (requirements-lock.txt pins the full environment)
```

Further detail: [notebooks/RUNBOOK.md](notebooks/RUNBOOK.md) (run order, inputs, outputs, run times),
[models/README.md](models/README.md) (model files and how to load them),
[data/DATASETS.md](data/DATASETS.md) and [data/processed/processed-data.md](data/processed/processed-data.md).

## Setup

Python 3.12. Developed on macOS (Apple silicon); E2_02 and E2_03 use the Apple GPU (MPS) when present and the CPU
otherwise (there is no CUDA path).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -e .
.venv/bin/python -m ipykernel install --user --name thesis-xai --display-name "Thesis XAI (.venv)"
```

`pip install -e .` makes `thesis_xai` importable, which the scaled E1 models (M1, M2, M5) need when loaded.

Two inputs are not in Git and must be fetched once, from the repository root:

```bash
# Ribeiro et al. (2018) release (4.2 GB, Kaggle login needed): unzip into data/raw/ribeiro/
#   see data/raw/ribeiro/README.md; E1_01 builds the prepared data from it and later E1 steps check its SHA-256
# DistilRoBERTa-base for E2_02:
.venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('distilbert/distilroberta-base', revision='fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b', allow_patterns=['config.json','dict.txt','merges.txt','model.safetensors','tokenizer.json','tokenizer_config.json','vocab.json'], local_dir='models/pretrained/distilroberta-base')"
```

## Running the experiments

```bash
E1_MODE=main .venv/bin/jupyter lab notebooks
```

Open each notebook with the **Thesis XAI (.venv)** kernel and use *Restart & Run All*, in this order:

1. `E1_01` to `E1_06`: Ribeiro accounts (data and features, models, H1 statistics, explanations, sensitivity analyses,
   explanation comparison)
2. `E2_01` to `E2_03`: Davidson tweets (data, transformer and baseline, explanations and HateCheck)
3. `R1_artefact_manifest`: rewrites `ARTEFACTS.csv` with the SHA-256 of every file and checks that no code points
   outside the repository

`E1_MODE=main` runs the full 25-fold grid; without it E1_02 runs a short pilot that does not produce the reported
results. `E1_JOBS` sets the number of parallel workers. The longest notebooks (E1_02, E1_05) take about two hours each;
long steps cache their work, so a re-run repeats only what is missing.

On a fresh clone, run the notebooks in full order: several need files that an earlier one writes and that are not
in Git. E1_01 rebuilds the model-ready matrices from the Ribeiro download (E1_02 checks its models against them);
E1_02 writes the saved outer fits in `results/e1/main/tasks/` that E1_04, E1_05, E1_06 and `repro_check.py` read;
E1_04 writes the explanation units in `results/e1/xai/units/` that E1_06 reuses; and E2_02 writes the fine-tuned
model that E2_03 explains. `python repro_check.py` (default LightGBM on T+B;
`--family`, `--fs`) re-runs five outer folds and compares the predictions with the saved run, as a check on another
machine; it writes `results/e1/repro_check_<host>.json`.

## Data, models and large files

All paths are relative to the repository root (`src/thesis_xai/config.py`), so the folder runs from anywhere.

| Source | In Git | Licence |
|---|---|---|
| Davidson et al. (2017), `data/raw/davidson/` | yes | MIT (`data/raw/davidson/LICENSE`) |
| HateCheck, Röttger et al. (2021), `data/raw/hatecheck/` | yes | CC BY 4.0 (`data/raw/hatecheck/LICENSE`) |
| Ribeiro et al. (2018) raw release, `data/raw/ribeiro/` | no (4.2 GB); download as in `data/raw/ribeiro/README.md`; the prepared tables in `data/processed/ribeiro/` are in Git, except the 51 MB CSV copy of the model table (the code reads the parquet) | CC0: Public Domain (Kaggle dataset page) |
| DistilRoBERTa-base (Hugging Face), `models/pretrained/` | no; download as in Setup above | Apache-2.0 |

Git holds the code, the notebooks with their outputs, the notes and manifests, and the data and result files up to
50 MB. Model weights (625 E1 models, 500 sensitivity models, the E2 models), caches of intermediate fits, the
model-ready matrices and the raw Ribeiro release are kept out of Git (see `.gitignore`). `ARTEFACTS.csv` marks them
as release assets, but no release has been published yet: for now they are regenerated by running the notebooks.
Every file's SHA-256 is in `ARTEFACTS.csv`, so restored files can be checked with `shasum -a 256 <path>`.
Regenerated files will not all match: training on the Apple GPU is not bit-reproducible, so retrained E2 weights
differ, and the reported E2 figures come from the saved seed-42 model of 25 November 2026.

The Davidson and HateCheck files contain offensive and hateful language.

Notes and notebooks refer to decisions as D-0xx and to supervisor or author feedback as F-0xx; these come from the
thesis decision and feedback logs, which are kept outside this repository. Superseded runs under `results/` are kept
for the record and are not meant to be re-run.

## Secrets

The experiments run locally and need no API keys. If a key is ever needed, copy `.env.example` to `.env`;
`.env` and `secrets/` are git-ignored, and code reads values only through `thesis_xai.config.get_secret()`, which never
prints them.

## Licence

The code, notebooks and documentation in this repository are released under the MIT Licence (see `LICENSE`).
Third-party data and models keep their own licences, listed under "Data, models and large files" above.

## References

Davidson, T., Warmsley, D., Macy, M. and Weber, I. (2017) 'Automated hate speech detection and the problem of
offensive language', *Proceedings of the International AAAI Conference on Web and Social Media*, 11(1).
https://doi.org/10.1609/icwsm.v11i1.14955

Ribeiro, M.H., Calais, P.H., Santos, Y.A., Almeida, V.A.F. and Meira Jr., W. (2018) 'Characterizing and detecting
hateful users on Twitter', *Proceedings of the International AAAI Conference on Web and Social Media*, 12(1).
https://doi.org/10.1609/icwsm.v12i1.15057

Röttger, P., Vidgen, B., Nguyen, D., Waseem, Z., Margetts, H. and Pierrehumbert, J. (2021) 'HateCheck: functional
tests for hate speech detection models', *Proceedings of ACL-IJCNLP 2021*.
https://doi.org/10.18653/v1/2021.acl-long.4

---

<sub>Obsidian vault links (not used on GitHub): [[HOME]] · [[RESEARCH-PLAN]] · [[RUNBOOK]] · [[LAB-JOURNAL]] · [[ARTEFACTS]] · [[THESIS-TRACKER]]</sub>
