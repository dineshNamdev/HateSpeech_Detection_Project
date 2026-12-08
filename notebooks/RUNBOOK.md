[[HOME]] · [[RESEARCH-PLAN]] · [[ARTEFACTS]] · [[LAB-JOURNAL]] · [[THESIS-TRACKER]] · [[processed-data]] · [[hatecheck/PROVENANCE|HateCheck provenance]]

# Notebook runbook — how the experiments run, in order

Two experiments, each a chain of notebooks that runs top to bottom. Every notebook starts with a header
(purpose, inputs, outputs, previous and next notebook), explains each step in a markdown cell before the
code, and comments the code itself. The shared rules (feature sets, model families, statistics,
explanations) live once in `src/thesis_xai/` and are imported, so a rule cannot differ
between notebooks.

| Experiment | Data | Question |
|---|---|---|
| **E1** | Ribeiro et al. (2018) hateful-users release: 4,952 labelled Twitter accounts, aggregated text and behaviour features | Does adding account behaviour (B) to text-derived features (T) improve hateful-account detection, and what do SHAP and LIME say about it? (H1–H5) |
| **E2** | Davidson et al. (2017) tweets: 24,783 labelled tweets, text only | Token-level explanations of a fine-tuned transformer, and HateCheck functional tests |

## Order and data flow

```mermaid
flowchart LR
  RAW1[data/raw/ribeiro] --> N11[E1_01 data, EDA, features, folds]
  N11 --> P1[data/processed/ribeiro]
  P1 --> N12[E1_02 models: 625 nested fits]
  N12 --> M[results/e1/main]
  M --> N13[E1_03 H1/H2 statistics]
  M --> N14[E1_04 explanations C1–C4]
  P1 --> N15[E1_05 sensitivity S1–S5]
  N14 --> N15
  N14 --> N16[E1_06 explanation comparison T v. T+B+]
  M --> N16
  RAW2[data/raw/davidson] --> N21[E2_01 data, EDA, split]
  N21 --> P2[data/processed/davidson]
  RAW2 --> N22[E2_02 transformer]
  N22 -. split.csv check .-> N21
  N22 --> N23[E2_03 explanations + HateCheck]
  P2 --> N23
  RAW3[data/raw/hatecheck] --> N23
  N12 --> ME1[models/e1]
  N15 --> MS1[models/e1_sensitivity]
  N22 --> ME2[models/e2]
  ME2 --> N23
```

| Step | Notebook | Does | Reads | Writes | Runtime |
|---|---|---|---|---|---|
| E1-1 | `E1_01_ribeiro_data_eda_features.ipynb` | integrity check, cleaning (rule D2), derived rates (D3), engineered features, feature dictionary, label-blind EDA, sampling audit, outer folds, **export of the prepared and model-ready data**, label-aware contrast after the freeze point | `data/raw/ribeiro/users_neighborhood_anon.csv` | `data/processed/ribeiro/` (all prepared data); `results/e1/eda_*`, figures | ~2 min |
| E1-2 | `E1_02_ribeiro_models.ipynb` | 5 model families × 5 feature sets × 25 nested outer fits, late fusion, saved predictions, same-machine reproducibility check, check that the exported model-ready data reproduce the saved predictions; saves the 625 outer pipelines, each checked to reproduce its saved predictions (Step 8.1); training–validation–test fit check for overfitting and underfitting (Step 9.1, D-018) | `data/processed/ribeiro/` | `results/e1/main/` (`tasks/`, `fits.csv`, `oof_test.parquet`, `inner_oof.parquet`, checks); `models/e1/` (625 pipelines + `manifest.csv`); `fit_check.csv`, `fit_check_summary.csv` | ~2 h (cached: minutes) |
| E1-3 | `E1_03_ribeiro_h1_statistics.ipynb` | H1a–H1e tests and verdicts, H2 bootstrap, calibration | `results/e1/main/` | `results/e1/main/h1_*`, `h2_bootstrap.csv`, figures | ~5 min |
| E1-4 | `E1_04_ribeiro_explanations.ipynb` | exact grouped SHAP, feature-level SHAP, LIME, C1–C4 (H3–H5) | `data/processed/ribeiro/`, `results/e1/main/tasks/` | `results/e1/xai/` | ~15 min (cached: 1 min) |
| E1-5 | `E1_05_ribeiro_sensitivity.ipynb` | sensitivity analyses S1–S5 (M1, M4); saves the 300 sensitivity models (Step 5.1); S6 feature-group ablation, each behaviour group removed from T+B in turn and retrained (Section 6, D-018), 200 more models | `data/processed/ribeiro/`, `results/e1/main/`, `results/e1/xai/` (S4) | `results/e1/sensitivity/`; `models/e1_sensitivity/` (500 pipelines + `manifest.csv`); `ablation_results.csv` | ~2 h with S6 (cached: 2 min) |
| E1-6 | `E1_06_ribeiro_explanation_comparison.ipynb` | content-only (T) v. behaviour-aware (T+B+) explanations with the same instruments: exact grouped SHAP over 3 text groups (+4 behaviour groups), LIME, removal against random, SHAP–LIME agreement, stability, noise floor (D-018, RQ2) | `data/processed/ribeiro/`, `results/e1/main/tasks/`, `results/e1/xai/` (T+B+ LIME reused) | `results/e1/xai_compare/` | ~45 min (cached: 1 min) |
| E2-1 | `E2_01_davidson_data_eda.ipynb` | cleaning, EDA, de-duplication and the 80/10/10 split, **export of the prepared tweets** | `data/raw/davidson/labeled_data.csv`; `results/e2/split.csv` if present (checks the export equals the training split) | `data/processed/davidson/davidson_clean_split.csv`; `results/eda/davidson/` | < 1 min |
| E2-2 | `E2_02_davidson_transformer.ipynb` | TF-IDF baseline and DistilRoBERTa (3 seeds, Apple GPU); a seed whose model is already saved is loaded, not retrained; all models saved | `data/raw/davidson/labeled_data.csv` (same split, verified identical to the export); `models/pretrained/distilroberta-base/`; `models/e2/` | `results/e2/`; `models/e2/` (`distilroberta-seed13/`, `-seed42/`, `-seed2026/`, `tfidf_lr.joblib`) | ~1.5 h when all seeds are trained; minutes when the saved models are loaded |
| E2-3 | `E2_03_davidson_explanations_hatecheck.ipynb` | token SHAP and LIME, ERASER faithfulness, HateCheck | `data/processed/davidson/`, `models/e2/distilroberta-seed42/`, `results/e2/preds_distilroberta_seed42.csv`, `data/raw/hatecheck/` | `results/e2/xai/` | ~1 h |
| R-1 | `R1_artefact_manifest.ipynb` | inventory of every data, model and result file (size, SHA-256, Git or release asset); path audit | `data/`, `models/`, `results/`, all code | `ARTEFACTS.csv`, `ARTEFACTS.md` | ~1 min |

The numbers are the run order. E1_05 (sensitivity) comes last because its S4 check compares SHAP backgrounds of
100 and 500 accounts and reuses the 100-account values that E1_04 saved.

## Why the models do not load one exported train file and one test file

E1 is evaluated with **25 outer train/test splits** (5 repetitions × 5 stratified folds) and, inside each
training part, **3 inner folds** for tuning and the decision threshold. Median imputation, the log transforms
and the RobustScaler must be learned from the training rows of each split only; learning them once on all
accounts would let test-set statistics leak into training (plan §4.2, §10). So the cleaned, labelled feature
table is prepared and exported once (E1_01), and the fold-specific preprocessing sits inside a scikit-learn
`Pipeline` that re-fits it on every training split (E1_02).

For inspection, E1_01 also exports the **exact model-ready matrices** of the five folds of repetition 1 (every
account appears once as a test account), in the two preprocessing variants (`scaled` for M1/M2/M5, `trees` for
M3/M4), and E1_02 confirms that models refitted on those files reproduce the saved predictions. E2 uses a single
80/10/10 split, so its prepared file already holds the train, validation and test rows.

## Folders

| Folder | Holds | Written by |
|---|---|---|
| `data/raw/` | downloaded releases, never modified; provenance and SHA-256 in each `PROVENANCE.md` | download only |
| `data/processed/` | cleaned, labelled, feature-engineered data ready for modelling (see [[processed-data]]) | E1_01, E2_01 |
| `results/` | model outputs, statistics, explanations, figures | E1_02 onwards, E2_02 onwards |
| `models/` | `pretrained/` DistilRoBERTa-base; `e1/` the 625 trained E1 models; `e1_sensitivity/` the 500 sensitivity models (300 for S1–S3 and S5, 200 for the S6 ablation); `e2/` the fine-tuned transformers and the TF-IDF baseline (manifests and loading in `models/README.md`) | download, E1_02, E1_05, E2_02 |
| `ARTEFACTS.csv`, `ARTEFACTS.md` | every data, model and result file with size, SHA-256 and publication route | R1 |
| `src/thesis_xai/` | shared code: `config.py` (every path, D-015), `e1.py` (data rules, features, models, nested CV), `stats.py` (tests), `xai.py` (E1 explanations), `xai_cmp.py` (E1_06 explanation comparison), `e2.py` (E2 explanations, HateCheck), `text.py` (tweet cleaning) | — |

Superseded runs are kept, not overwritten: `results/e1/main_v31_defect/` (before the D-010 scaling fix),
`results/e1/xai_v1_lime_global/` (before the D-012 LIME correction), `results/e1/superseded_prepared_data_before_D013/`
(prepared data before D-013), `results/e2/superseded_run_2026-11-25/` (the 25 Nov E2 outputs, reproduced by the 2 Dec run)
and `results/superseded_executed_notebooks/` (executed copies of earlier runs).

## How to run

All paths are relative to the repository root (the folder holding `src/thesis_xai`), defined
once in `src/thesis_xai/config.py`; nothing outside it is read or written (D-015). From the repository root:
`.venv/bin/jupyter lab notebooks`, kernel **Thesis XAI (.venv)**, then *Restart & Run All* in the order of the table,
finishing with `R1_artefact_manifest.ipynb`, which lists every file with its SHA-256 and checks that no code points
outside the repository. E1_02 runs in `E1_MODE=main` for the real grid (`pilot` permutes the labels and only times the
run); `E1_JOBS` sets the number of parallel workers. Long steps cache their results (`tasks/`, `units/`, `cache/`), so
a re-run reuses finished work and repeats only what is missing. The cross-machine check is `python repro_check.py`.

## Former notebook names

Entries in [[LAB-JOURNAL]] and the decisions log written before 2 Dec 2026 use the old names.

| Old | New |
|---|---|
| `01_davidson_eda` | `E2_01_davidson_data_eda` |
| `02_ribeiro_eda_features` | `E1_01_ribeiro_data_eda_features` |
| `03_ribeiro_models` | `E1_02_ribeiro_models` |
| `03b_ribeiro_h1_statistics` | `E1_03_ribeiro_h1_statistics` |
| `03c_ribeiro_sensitivity` | `E1_05_ribeiro_sensitivity` |
| `04_ribeiro_explanations` | `E1_04_ribeiro_explanations` |
| `05_davidson_transformer` | `E2_02_davidson_transformer` |
| `06_davidson_explanations_hatecheck` (planned) | `E2_03_davidson_explanations_hatecheck` |
