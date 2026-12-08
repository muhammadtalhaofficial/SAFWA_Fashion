# The 11-phase ML pipeline, one folder per dataset

Every dataset follows the same 55-step sequence:

| Phase | Steps |
|---|---|
| 1. Data Collection & Loading | 1–5 |
| 2. Exploratory Data Analysis | 6–12 |
| 3. Data Cleaning | 13–18 |
| 4. Data Preprocessing | 19–24 |
| 5. Data Splitting (70 / 15 / 15) | 25–27 |
| 6. Model Selection | 28–30 |
| 7. Model Training | 31–36 |
| 8. Model Evaluation | 37–40 |
| 9. Hyperparameter Tuning | 41–44 |
| 10. Final Model Testing | 45–49 |
| 11. Model Saving & Deployment | 50–55 |

Each phase is its own script. A script writes:

- a readable report in `reports/`, with one section per step;
- its charts in `charts/`;
- its output for the next phase in `work/`, which is git-ignored because it can be large.

Phase 11 writes the deployed model to `artifacts/`. The backend and the admin console read from there.

## The datasets

| Dataset | Folder | Task |
|---|---|---|
| **RentTheRunway** | `size_fit_renttherunway/` | Clothing fit: small / fit / large (3 classes) |
| **H&M** | `churn_hm/` | Churn: will a customer buy again in the next 30 days? Phase 8 also has a next-month spend regression |
| **Online Retail II** | `buy_again_online_retail/` | Will a customer buy again in the next 90 days? |

Every folder has the same 11 files, one per phase. Each file writes a report of the same name in `reports/`:

| Phase | File | Report |
|---|---|---|
| 1. Data Collection & Loading | `phase01_collection_loading.py` | `reports/phase01_collection_loading.md` |
| 2. Exploratory Data Analysis | `phase02_eda.py` | `reports/phase02_eda.md` |
| 3. Data Cleaning | `phase03_cleaning.py` | `reports/phase03_cleaning.md` |
| 4. Data Preprocessing | `phase04_preprocessing.py` | `reports/phase04_preprocessing.md` |
| 5. Data Splitting | `phase05_split.py` | `reports/phase05_split.md` |
| 6. Model Selection | `phase06_model_selection.py` | `reports/phase06_model_selection.md` |
| 7. Model Training | `phase07_training.py` | `reports/phase07_training.md` |
| 8. Model Evaluation | `phase08_evaluation.py` | `reports/phase08_evaluation.md` |
| 9. Hyperparameter Tuning | `phase09_tuning.py` | `reports/phase09_tuning.md` |
| 10. Final Model Testing | `phase10_final_testing.py` | `reports/phase10_final_testing.md` |
| 11. Model Saving & Deployment | `phase11_deployment.py` | `reports/phase11_deployment.md` |

Some folders also have one helper file of shared code used by several phases. These are not phases:

| Folder | Helper file |
|---|---|
| `size_fit_renttherunway/` | `models.py` |
| `churn_hm/` | `hm_lib.py` |
| `buy_again_online_retail/` | `retail_lib.py` |

All eight course algorithms are trained and compared on every dataset: Linear Regression, Logistic Regression, Gradient Descent, SVM, KNN, Decision Tree, Random Forest and Gradient Boosting. Each one is written from scratch in NumPy (`ml/common/np_ml.py` and `common/algorithms.py`).

## Running a pipeline

Run the scripts from the project root folder:

```
backend/.venv/Scripts/python.exe -I ml/pipelines/<dataset>/phase01_collection_loading.py
backend/.venv/Scripts/python.exe -I ml/pipelines/<dataset>/phase02_eda.py
...
```

Each phase reads only what the phase before it saved. A phase can be rerun on its own once its inputs exist.

## Rules that hold in every pipeline

- **The split comes before any statistic.** Phase 4 makes the 70/15/15 split with the same seed as Phase 5. Medians, scaling, vocabularies and feature-selection correlations are learned only from training rows.
- **Choices are made on validation.** That covers thresholds, model choice and hyperparameters. When validation is small (Online Retail), cross-validation decides instead.
- **The test set is scored once**, in Phase 10. H&M also adds a later month that no phase looked at (out-of-time test).
- **Every model must beat a simple baseline**, such as majority class, a business rule or RFM scoring, to count.
- **Phase 11 checks that the API and the pipeline agree.** It sends test rows through the backend service and compares the answers with the pipeline's own predictions.

## Shared code (`common/`)

| File | What it does |
|---|---|
| `report.py` | `PhaseReport`: writes the markdown report, with steps numbered and named as in the sequence |
| `eda.py` | summaries, missing values, IQR fences, Pearson correlation, Cramér's V |
| `charts.py` | SVG charts: histogram, bars, heatmap, lines, confusion matrix, ROC |
| `metrics.py` | accuracy, precision, recall, F1, confusion matrix, ROC-AUC, average precision, MAE, MSE, RMSE, R² |
| `algorithms.py` | the eight algorithms behind one `build(name, n_classes, **hp)` interface, and threshold tuning |
| `store.py` | saving and loading the files in `work/`, and the project paths |

## Where the results appear

The admin console's **Models** page reads `artifacts/*.json` through `backend/app/services/models_overview.py`:

- the fit comparison (RentTheRunway);
- the H&M churn card (the same model also feeds the **ML Analytics** churn panel: Phase 11 scores all
  1.36 M customers as of 2020-09-23, calibrated with Platt scaling, for the risk bands and contact list);
- the Online Retail card.

Rerunning a pipeline updates those numbers after the backend restarts.
