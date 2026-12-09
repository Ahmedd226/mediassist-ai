# Module M4: Tabular Agent (`train_tabular_model.py` + `tabular_agent.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M4 (Phase 4: Agent Building — Tabular ML Vertical)  
**Primary Artifacts:** `backend/scripts/train_tabular_model.py`, `backend/agents/tabular_agent.py`, `tests/test_tabular_agent.py`, `models/tabular_xgb/xgb_cdr_model.json`, `models/tabular_xgb/model_metadata.json`

---

## 1. Overview

Module M3 produced leakage-free, subject-level OASIS-2 splits (`train.csv`, `val.csv`, `test.csv`, `imputation_stats.json`). Module M4 trains, tunes, audits, and deploys the **XGBoost Clinical Dementia Rating (CDR) classifier** plus its LangGraph node `tabular_node(state)` running entirely on CPU (`0 MB` VRAM).

```text
M3 Splits (train.csv / val.csv / test.csv)
      │
      ▼  train_tabular_model.py (5-fold StratifiedGroupKFold, 108 configs, QWK)
models/tabular_xgb/xgb_cdr_model.json + model_metadata.json
      │
      ▼  tabular_agent.py :: tabular_node(MedicalAssistantState)
normalize_patient_features() ─▶ XGBoost multi:softprob + TreeSHAP (pred_contribs=True)
      │
      ▼
{"tabular_output": TabularOutput, "tabular_status": "success", "agent_warnings": [...]}
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Why Quadratic Weighted Kappa (QWK) Instead of Plain Accuracy?
Clinical Dementia Rating stages (`0.0, 0.5, 1.0, 2.0, 3.0`) are **ordinal**, not independent nominal categories:
- Predicting `CDR=0.5` when the true label is `CDR=1.0` is a mild adjacent boundary error.
- Predicting `CDR=0.0` when the true label is `CDR=2.0` is a severe clinical miss.

Plain accuracy penalizes both mistakes identically (`1` error). **Quadratic Weighted Kappa (QWK)** penalizes errors proportional to the *squared distance* `(i - j)² / (N - 1)²` between true ordinal index `i` and predicted index `j`:

> `κ = 1 - [ Σ w_ij · O_ij ] / [ Σ w_ij · E_ij ]`, where `w_ij = (i - j)² / (K - 1)²`

Here `O` is the observed confusion matrix, `E` is the chance-expected matrix under the marginal distributions, `κ = 1.0` is perfect agreement, and `κ = 0.0` is chance agreement. Because `w_ij` grows quadratically, QWK directly rewards models that keep errors close to the true stage and penalizes wide stage jumps.

### 2.2 Regularized Shallow XGBoost on Small Tabular Cohorts (104 Training Subjects)
With only `263` rows across `104` subjects in `train.csv`, deep gradient-boosted trees (`max_depth >= 6`) quickly memorize individual patients' demographic fingerprints (`Age + EDUC + eTIV`). Restricting the grid to **shallow trees (`max_depth ∈ {2, 3, 4}`)**, **row/column subsampling (`0.8`)**, **L1/L2 regularization (`reg_alpha=0.1, reg_lambda=2.0`)**, and **minimum leaf hessian weight (`min_child_weight ∈ {2, 5}`)** constrains model capacity so splits capture generalizable clinical trends (`MMSE`, `Age`, `nWBV`) rather than noise.

### 2.3 Unweighted vs. Inverse-Frequency Balanced Sample Weights
OASIS-2 has `150` `CDR=0.0`, `79` `CDR=0.5`, `31` `CDR=1.0`, and `3` `CDR=2.0` rows in `train.csv`. Under standard unweighted cross-entropy (`multi:softprob`), rare dementia stages contribute very little gradient compared to `CDR=0.0`. Assigning `compute_sample_weight("balanced", y_tr)` scales each sample inversely with its class frequency (`N / (K · n_c)`), forcing trees to pay attention to minority `CDR=1.0` and `2.0` cases — at the potential cost of over-predicting higher stages on borderline `CDR=0.5` patients. Comparing both empirically inside 5-fold subject-grouped CV lets the data decide via out-of-fold QWK.

### 2.4 Native C++ TreeSHAP (`pred_contribs=True`)
Clinicians need to know *why* a model predicted `CDR=1.0` for a specific patient, not just global dataset feature importances. XGBoost includes exact **TreeSHAP** (`booster.predict(dmatrix, pred_contribs=True)`), which decomposes each individual log-odds prediction `f(x)` into exact additive Shapley attributions:

> `f_k(x) = φ_0,k + Σ_j φ_j,k(x)`

where `φ_j,k(x)` is feature `j`'s signed contribution toward predicted class `k` relative to the training baseline `φ_0,k`. Unlike global gain importance, TreeSHAP explains **this specific patient** (`MMSE=30 (+0.92)` vs. `Age=66 (+0.53), MMSE=21 (+0.39)`) with zero external `shap` package dependencies.

---

## 3. Architecture & Data Flow

1. **Offline Model Selection (`train_tabular_model.py`):**
   - Loads `train.csv`, `val.csv`, `test.csv`.
   - Evaluates `108` combinations (`balanced ∈ {False, True} × max_depth × eta × min_child_weight × num_boost_round`) using 5-fold `StratifiedGroupKFold` grouped by `Subject ID` inside `train.csv`.
   - Computes balanced sample weights **strictly inside each CV training fold** to prevent fold leakage.
   - Picks the highest out-of-fold QWK config, fits final `xgb.Booster` on full `train.csv`, evaluates on `train`, `val`, and untouched `test`, audits overfitting gaps (`train - val`, `train - test`), and saves portable XGBoost JSON (`xgb_cdr_model.json`) + `model_metadata.json`.
2. **Runtime Agent (`tabular_agent.py`):**
   - `tabular_node(state)` validates `state["tabular_data"]`.
   - `normalize_patient_features()` maps case-insensitive aliases (`age`, `sex`/`M/F`, `education`, etc.) into M3's 9 exact features, imputing missing optional fields from `imputation_stats.json` while recording explicit `agent_warnings`.
   - `predict_cdr()` runs CPU `xgb.Booster`, pads the 4 observed OASIS-2 outputs into all 5 `TabularOutput.class_probabilities` keys (`"3.0": 0.0`), extracts top-5 TreeSHAP drivers for the predicted stage, and returns only owned state keys (`tabular_output`, `tabular_status`, `agent_warnings`).

---

## 4. Code Walkthrough

### 4.1 Subject-Grouped Cross-Validation Without Fold Leakage (`train_tabular_model.py`)
```python
for tr_idx, va_idx in sgkf.split(X, strat_y, groups):
    X_tr, y_tr = X.iloc[tr_idx], y[tr_idx]
    sample_w = compute_sample_weight("balanced", y_tr) if use_balanced_weights else None
```
- **Why group by `Subject ID`:** Keeps all visits of each training subject in the same fold so CV QWK never benefits from longitudinal patient memorization.
- **Why compute weights inside the loop:** Computing class weights once on all of `train_df` would subtly leak validation-fold class counts into training folds.

### 4.2 Flexible Normalization & Missing-Field Warnings (`tabular_agent.py`)
```python
if _is_missing(val):
    if canonical == "SES":
        ses_was_missing = True
    parsed_numeric[canonical] = float(medians[canonical])
    imputed_notes.append(f"{canonical}={medians[canonical]}")
```
- **Why:** FastAPI/Streamlit callers (M8/M9) may pass lowercase JSON keys (`"age"`, `"education"`) or omit `SES`. Rejecting sparse garbage dicts (`< 3` numeric fields or both `Age` and `MMSE` missing or invalid `sex`) while cleanly imputing optional fields keeps the pipeline both safe and user-friendly.

### 4.3 Multi-Class TreeSHAP Slicing & 5-Stage Probability Padding
```python
contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True))
row_contribs = contribs[0, predicted_class_idx, :n_features]
```
- **Why slice `contribs[0, predicted_class_idx, :n_features]`:** For `num_class=4` and `F=9` features, XGBoost returns shape `(1, 4, 10)` where index `9` is the expected baseline bias `φ_0`. Dropping index `9` and selecting `predicted_class_idx` gives exact per-feature contributions for the stage the model actually predicted.
- **Why pad `"3.0": 0.0`:** Downstream M7/M8/M9 contracts expect all 5 clinical stages `{"0.0", "0.5", "1.0", "2.0", "3.0"}` even though OASIS-2 has zero `CDR=3.0` samples.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Package & explainability | A) `xgboost` only + native TreeSHAP (`pred_contribs=True`), B) `xgboost` + `shap` | **A** | Pinned `xgboost==3.4.1`; exact per-patient SHAP drivers with zero extra packages. |
| 2 | Class imbalance handling | A) Compare unweighted vs. balanced `sample_weight` by CV QWK + pad 5 stages, B) Unweighted only, C) SMOTE | **A** | Balanced weights beat unweighted on grouped OOF QWK (`0.6510` vs. `0.6282`). |
| 3 | Hyperparameter tuning | A) 5-fold `StratifiedGroupKFold` inside `train` + `val`/`test` audit, B) Fixed params + `val` early stop | **A** | Selected shallow `max_depth=2, num_boost_round=60` without touching `test.csv`. |
| 4 | Training vs. inference split | A) Separate `train_tabular_model.py` + `tabular_agent.py` (JSON artifact), B) Combined | **A** | Fast, pickle-free runtime loading via `xgb_cdr_model.json`. |
| 5 | Input validation | A) Case-insensitive aliases + M3 median fallback with warnings, B) Strict schema | **A** | Tolerates UI/API key casing while auditing every imputation in `agent_warnings`. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 Offline Training & Evaluation (`train_tabular_model.py`)
Command:
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.train_tabular_model
```

**CV Grid Comparison (`108` configs, 5-fold `StratifiedGroupKFold`):**
- **Best Unweighted CV:** `oof_qwk = 0.6282` (`cv_qwk_mean = 0.6217 ± 0.1042`; `max_depth=2, eta=0.05, min_child_weight=5, num_boost_round=120`; `val_qwk = 0.4939`)
- **Best Balanced CV (Selected):** `oof_qwk = 0.6510` (`cv_qwk_mean = 0.6464 ± 0.1100`; `max_depth=2, eta=0.05, min_child_weight=2, num_boost_round=60`)

**Final Split Metrics (Selected Balanced Model):**

| Split | Rows (Subjects) | QWK | Accuracy | Macro-F1 | Confusion Matrix (`[0.0, 0.5, 1.0, 2.0]`) |
|---|---|---|---|---|---|
| **train** | 263 (104) | **0.7832** | 0.7909 | 0.7313 | `[[140, 10, 0, 0], [29, 41, 7, 2], [2, 4, 24, 1], [0, 0, 0, 3]]` |
| **val** | 57 (23) | **0.5331** | 0.5965 | 0.3750 | `[[22, 5, 0, 0], [6, 11, 4, 4], [0, 3, 1, 1], [0, 0, 0, 0]]` |
| **test (untouched)** | 53 (23) | **0.7670** | 0.7547 | 0.6786 | `[[26, 3, 0, 0], [3, 10, 6, 0], [0, 1, 4, 0], [0, 0, 0, 0]]` |

**Global Gain Feature Importances:**
`MMSE: 10.2497` > `Age: 6.3162` > `EDUC: 5.3486` > `nWBV: 4.3352` > `ASF: 4.0818` > `sex_male: 3.4113` > `SES_missing: 3.1493` > `SES: 2.6785` > `eTIV: 2.3364`.

### 6.2 Standalone Inference Spot Checks (`tabular_agent.py`)
- `test.csv` Row 0 (`True CDR=0.5`, `MMSE=23, Age=75, SES_missing=1`): Predicted `1.0` (`P(0.5)=0.3901, P(1.0)=0.4847`), Top SHAP: `['Age=75 (+0.37)', 'MMSE=23 (+0.29)', 'EDUC=12 (+0.24)', 'nWBV=0.736 (-0.23)', 'SES_missing=1 (+0.16)']`.
- `test.csv` Row 3 (`True CDR=0.0`, `MMSE=30, Age=93`): Predicted `0.0` (`P(0.0)=0.6148`), Top SHAP: `['MMSE=30 (+0.92)', 'Age=93 (+0.27)', 'nWBV=0.698 (-0.18)', 'SES_missing=0 (+0.05)', 'sex_male=0 (+0.04)']`.
- `test.csv` Row 9 (`True CDR=1.0`, `MMSE=21, Age=66`): Predicted `1.0` (`P(1.0)=0.5982`), Top SHAP: `['Age=66 (+0.53)', 'MMSE=21 (+0.39)', 'EDUC=18 (-0.16)', 'nWBV=0.717 (+0.06)', 'SES=2 (+0.04)']`.

### 6.3 Full Unit Test Suite (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **28 passed, 1 external plugin warning (`anyio`) in 8.84s** (9 M1 + 8 M2 + 5 M3 + 6 M4 tests in `tests/test_tabular_agent.py`).

---

## 7. Pitfalls & Lessons Learned

1. **Overfitting & Small-Sample `val` Variance:** Our automated overfitting audit flagged `train_qwk (0.7832) - val_qwk (0.5331) = 0.2501 > 0.15`. Inspecting `val`'s confusion matrix reveals why: `val` has only `23` subjects (`57` rows) and **zero** true `CDR=2.0` rows, yet inverse-frequency `sample_weight` pushed `4` `CDR=0.5` rows and `1` `CDR=1.0` row into `CDR=2.0`. Meanwhile `oof_qwk = 0.6510` and `test_qwk = 0.7670` (with **zero** errors > 1 stage on `test`!) show strong generalization — demonstrating why subject-grouped CV (`104` subjects) is far more reliable for model selection than a 23-subject validation slice.
2. **SES Missingness Signal Validated:** `SES_missing` ranked 7th in global gain (`3.1493`, above `SES` itself at `2.6785`) and surfaced in Row 0's top-5 TreeSHAP drivers (`+0.16`), confirming M3's missingness indicator carried real predictive signal.
3. **OASIS-2 Ceiling (`CDR=3.0` Absent):** Every `predict_cdr()` call emits an explicit warning noting `P(CDR=3.0) = 0.0` until upgraded with OASIS-3 data.

---

## 8. How to Run It

From `d:\AI projects\mediassist-ai` inside `.venv`:

```powershell
# 1. Train/tune XGBoost model and save JSON artifacts
.\.venv\Scripts\python.exe -m backend.scripts.train_tabular_model

# 2. Run single-patient inference from test.csv or custom JSON
.\.venv\Scripts\python.exe -m backend.agents.tabular_agent --test-row 3
.\.venv\Scripts\python.exe -m backend.agents.tabular_agent --patient-json "{\"age\": 74, \"sex\": \"F\", \"education\": 16, \"mmse\": 25, \"etiv\": 1420, \"nwbv\": 0.71, \"asf\": 1.22}"

# 3. Run full test suite (M1-M4)
.\.venv\Scripts\python.exe -m pytest -v

# 4. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\04_tabular_agent.md docs\explanations\04_tabular_agent.pdf
```

---

## 9. Understanding Check

1. Why does QWK penalize predicting `CDR=0.0` for a true `CDR=2.0` patient (`9×` worse in index-distance²) more heavily than predicting `CDR=1.0`?
2. Why did `train_tabular_model.py` compute `compute_sample_weight("balanced", y_tr)` inside each CV fold instead of once before the loop?
3. Why did the balanced-weighted model score lower on `val.csv` (`QWK=0.5331`) than on `test.csv` (`QWK=0.7670`) and `oof_qwk` (`0.6510`)?
4. What does `pred_contribs=True` return for a 4-class XGBoost model with 9 features, and why must we drop the final column before ranking `top_features`?
5. Why does `tabular_agent.py` pad `class_probabilities` with `"3.0": 0.0` instead of returning only 4 keys?

### Answer Key
1. QWK weights cell `(i, j)` by `(i - j)² / (K - 1)²`. Distance `|0 - 3| = 3` gives weight `9/16`, whereas adjacent error `|2 - 3| = 1` gives `1/16` (`9×` smaller penalty), aligning directly with clinical severity.
2. Computing inverse-frequency class weights outside CV uses validation-fold label counts when weighting training samples, leaking target distribution across folds.
3. Inverse-frequency weighting heavily amplifies the `3` `CDR=2.0` rows in `train`. On the small 23-subject `val` split (which has `0` `CDR=2.0` rows), 5 borderline impaired rows (`CDR=0.5`/`1.0`) spilled into `CDR=2.0`, hurting `val` Macro-F1 and QWK.
4. It returns shape `(1, 4, 10)`: `4` classes × (`9` feature SHAP values + `1` baseline expected-value bias). The bias term is a constant offset, not an input feature, so it must be excluded before ranking.
5. `MedicalAssistantState.TabularOutput` defines a 5-stage clinical CDR schema (`0, 0.5, 1, 2, 3`); padding `"3.0": 0.0` keeps downstream M7/M8/M9 consumers schema-consistent while disclosing OASIS-2's limitation in `agent_warnings`.

---

## 10. What Comes Next

**Module M5 — CV Data Pipeline (`MRI Slice Extraction, Preprocessing & Subject-Level Split`):**
Moving to the **Computer Vision (MRI)** vertical. M5 will acquire the OASIS-2 MRI neuroimaging volumes (or pre-extracted slices), align them strictly with M3's `Subject ID` splits (same `train/val/test` subjects so tabular and CV never leak across modalities!), extract informative 2D brain slices, and build the preprocessing + augmentation dataset pipeline for M6 CNN training.
