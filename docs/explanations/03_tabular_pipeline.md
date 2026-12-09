# Module M3: Tabular Data Pipeline (`backend/scripts/prepare_tabular_data.py`)

**Project:** MediAssist AI — Multimodal Alzheimer's / Dementia Staging Assistant  
**Module:** M3 (Phase 4: Agent Building — Tabular ML Vertical)  
**Primary Artifacts:** `backend/scripts/prepare_tabular_data.py`, `tests/test_prepare_tabular_data.py`, `data/processed/tabular/` (`train.csv`, `val.csv`, `test.csv`, `imputation_stats.json`, `split_metadata.json`)

---

## 1. Overview

Modules M1 and M2 completed the literature RAG vertical. Module M3 launches the **Tabular ML** vertical by converting the raw **OASIS-2 Longitudinal** clinical dataset (`373` MRI sessions across `150` unique subjects) into clean, reproducible, leakage-free `train`, `val`, and `test` splits ready for XGBoost training in M4.

```text
data/raw/oasis2/oasis_longitudinal.csv (373 rows, 150 subjects)
      │
      ▼  load_raw_oasis2() + audit_raw_dataset()
Validated DataFrame + EDA/Leakage/Imbalance Audit
      │
      ▼  split_by_subject(seed=42, 70/15/15)
Disjoint Subject Splits (104 / 23 / 23 subjects)
      │
      ▼  fit_imputation_stats(train) -> transform_split(train/val/test)
data/processed/tabular/{train,val,test}.csv + imputation_stats.json + split_metadata.json
```

---

## 2. Concepts First (The Why Behind the Design)

### 2.1 Longitudinal Data Leakage vs. Subject-Level Splitting
OASIS-2 is a **longitudinal** cohort: each subject returns for `2` to `5` MRI visits (`median = 2.0`), sharing nearly constant demographics (`M/F`, `EDUC`, `SES`, `eTIV`, baseline brain anatomy) and correlated cognitive trajectories (`Age` increases by ~1–2 years per visit).

If you call `train_test_split(df)` naively at the **row (MRI session) level**, Visit 1 of subject `X` can land in `train` while Visit 2 of the exact same subject `X` lands in `test`. The model then achieves artificially inflated validation/test QWK by memorizing patient-specific anatomy (`eTIV` + `EDUC` + `sex_male` fingerprint) rather than generalizing to unseen patients. Grouping strictly by `Subject ID` before splitting (`train ∩ val = ∅`, `train ∩ test = ∅`, `val ∩ test = ∅`) eliminates longitudinal leakage completely.

### 2.2 Target & Future-Visit Leakage (`Group` Column)
OASIS-2 includes `Group ∈ {Nondemented (190), Demented (146), Converted (37)}`. Including `Group` as an input feature is severe target leakage for two reasons:
1. `Nondemented` vs. `Demented` is derived directly from the clinical CDR assessment itself.
2. `Converted` labels *all* visits of a subject who **eventually** converts from `CDR=0` to `CDR > 0` in a later visit — leaking future clinical outcomes backward into Visit 1, and `Group` does not even exist for a brand-new unseen patient in FastAPI/Streamlit (M8/M9).

Similarly, `Hand` has zero variance (`'R'` for all 373 rows), and `Visit` / `MR Delay` are study-protocol metadata unavailable during single-visit inference. Dropping all four keeps M4 strictly honest and production-aligned.

### 2.3 Train-Only Median Imputation & Missingness Indicators (`SES_missing`)
OASIS-2 has `19` missing values in `SES` (Hollingshead socioeconomic status) and `2` missing values in `MMSE`.
- **Why fit medians on `train` only:** Computing medians across the full 373-row CSV before splitting leaks validation/test feature distributions into training preprocessing. Instead, `fit_imputation_stats()` computes medians strictly on `train_raw`, saves them to `imputation_stats.json`, and applies those exact constants to `val`, `test`, and future M4/M8 inference requests.
- **Why add `SES_missing`:** Missingness in clinical cohorts is often non-random (MNAR/MAR — e.g., severe impairment or proxy-reporting gaps). Adding `SES_missing ∈ {0, 1}` *before* filling `SES` lets tree splits distinguish a true median `SES = 2.0` from an imputed missing entry.

### 2.4 Rare-Class Stratification & Class Imbalance Reality
OASIS-2 has extreme imbalance across the 5 target CDR stages:
- `CDR = 0.0` (Normal): `206` rows (`70` subjects by max CDR)
- `CDR = 0.5` (Very mild / MCI): `123` rows (`54` subjects)
- `CDR = 1.0` (Mild dementia): `41` rows (`23` subjects)
- `CDR = 2.0` (Moderate dementia): `3` rows (`3` subjects)
- `CDR = 3.0` (Severe dementia): `0` rows (`0` subjects)

Because only `3` subjects ever reach `CDR = 2.0`, standard 3-way stratification on exact `max_cdr` fails (a `15%` split cannot guarantee >= 1 sample of a 3-subject class). Stratifying on `min(max_cdr, 1.0)` (`0.0`, `0.5`, `>=1.0`) balances `train`/`val`/`test` reliably while preserving true `CDR` and `cdr_class` labels and explicitly logging the imbalance for M4.

---

## 3. Architecture & Data Flow

1. **Schema & Domain Validation (`load_raw_oasis2`):** Verifies all `15` expected OASIS-2 columns exist, `CDR` has zero nulls and lies in `{0.0, 0.5, 1.0, 2.0, 3.0}`, and `M/F` normalizes cleanly to `{"M", "F"}`.
2. **Dataset Audit (`audit_raw_dataset`):** Summarizes row/subject counts, visit-per-subject distribution, missing counts, class counts, and emits explicit leakage/imbalance warnings.
3. **Subject-Level Stratified Split (`split_by_subject`):** Sorts unique `Subject ID`s deterministically, computes `strat_bucket = min(max_cdr, 1.0)`, splits `70% / 15% / 15%` (`seed=42`), and asserts zero subject overlap across all 3 pairs.
4. **Train-Only Imputation (`fit_imputation_stats`):** Computes exact medians of `Age`, `EDUC`, `SES`, `MMSE`, `eTIV`, `nWBV`, `ASF` on `train_raw` only.
5. **Feature Transform & Export (`transform_split` + `prepare_tabular_data`):** Encodes `sex_male`, `SES_missing`, and `cdr_class ∈ {0, 1, 2, 3, 4}`, keeps `Subject ID` and `MRI ID` as non-feature audit/MRI-join columns, asserts zero `NaN`s, writes CSVs + aggregate JSON metadata (zero patient IDs in JSON), and logs deterministic SHA-256 file hashes.

---

## 4. Code Walkthrough (`backend/scripts/prepare_tabular_data.py`)

### 4.1 Schema, Feature Contract & Ordinal Mapping
```python
FEATURE_COLUMNS = (
    "Age", "sex_male", "EDUC", "SES", "MMSE", "eTIV", "nWBV", "ASF", "SES_missing",
)
CDR_TO_CLASS: dict[float, int] = {0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3, 3.0: 4}
```
- **Why separate `CDR` (`0.0, 0.5, 1.0, 2.0, 3.0`) and `cdr_class` (`0..4`):** XGBoost multi-class objectives require contiguous 0-indexed integer labels `{0, 1, 2, ...}`, whereas `MedicalAssistantState.TabularOutput.predicted_cdr` and QWK evaluation use the clinical CDR scale (`0.0, 0.5, 1.0, 2.0, 3.0`). Keeping both columns explicit prevents mapping bugs in M4.

### 4.2 Deterministic Subject-Level Splitting
```python
subj_df = (
    df.groupby("Subject ID", as_index=False)[TARGET_COLUMN]
    .max()
    .sort_values("Subject ID", kind="mergesort")
    .reset_index(drop=True)
)
subj_df["strat_bucket"] = subj_df[TARGET_COLUMN].apply(
    lambda v: ">=1.0" if v >= 1.0 else str(float(v))
)
```
- **Why `.sort_values("Subject ID", kind="mergesort")`:** Guarantees identical input row order before `train_test_split(..., random_state=seed)` regardless of OS filesystem or upstream CSV shuffling, producing bit-for-bit identical SHA-256 outputs across runs.
- **Why explicit pairwise `assert not (train_ids & val_ids)`:** Converts a conceptual anti-leakage rule into a runtime invariant that crashes immediately if ever violated.

### 4.3 Train-Only Imputation & Encoding (`transform_split`)
```python
ses_missing = df["SES"].isna().astype(int)
for col in NUMERIC_FEATURE_COLUMNS:
    ...
    out[col] = df[col].fillna(medians[col]).astype(float)
out["sex_male"] = (df["M/F"].astype(str).str.strip().str.upper() == "M").astype(int)
out["SES_missing"] = ses_missing
```
- **Why capture `ses_missing` before `.fillna()`:** Filling `SES` first would erase the missingness signal and force `SES_missing` to all zeros.
- **What breaks if `M/F` isn't normalized:** Trailing whitespace or lowercase `'m'` would silently map to `0` (`Female`) instead of raising or matching `'M'`.

---

## 5. Decisions Made

| # | Decision | Options Considered | Ahmed's Choice | Consequence |
|---|---|---|---|---|
| 1 | Dataset acquisition & path | A) Manual Kaggle CSV at `data/raw/oasis2/oasis_longitudinal.csv`, B) `kagglehub` | **A** | Clean separation from `data/raw/literature/`, zero Kaggle credential overhead. |
| 2 | Library & format | A) `pandas` + CSV + JSON metadata, B) `pandas` + `pyarrow` Parquet, C) Pure stdlib | **A** | Installed `pandas==3.1.2` (pinned in `requirements.txt`); human-readable splits without `pyarrow`. |
| 3 | Split ratio & stratification | A) `70/15/15` subject-level stratified by `max_cdr` bucket (`seed=42`), B) `60/20/20`, C) `80/20` | **A** | `104 / 23 / 23` disjoint subjects (`263 / 57 / 53` rows) with zero overlap. |
| 4 | Missing values (`SES`, `MMSE`) | A) Raw `NaN`s, B) Train-only median imputation + `SES_missing` + `imputation_stats.json`, C) Drop rows | **B** | All `373` rows retained (`19` SES + `2` MMSE imputed), zero test-set distribution leakage. |
| 5 | Feature set & leakage guard | A) 8 core fields + `SES_missing` (drop `Group`, `Hand`, `Visit`, `MR Delay`), B) Include `Visit`/`MR Delay` | **A** | Zero target leakage; M4 training schema matches single-visit M8/M9 inference exactly. |

---

## 6. Verification (Observed Commands & Real Results)

### 6.1 Unit Tests (`pytest`)
Command:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Result: **22 passed, 1 external plugin warning (`anyio`) in 7.80s** (9 M1 + 8 M2 + 5 new M3 tests in `tests/test_prepare_tabular_data.py`).

### 6.2 Reproducibility & Split Audit (`prepare_tabular_data.py`)
Ran twice consecutively:
```powershell
.\.venv\Scripts\python.exe -m backend.scripts.prepare_tabular_data
.\.venv\Scripts\python.exe -m backend.scripts.prepare_tabular_data
```

**Real Observed Dataset & Split Metrics:**
- **Raw dataset:** `373` rows, `150` unique subjects, `2–5` visits/subject (`median = 2.0`), missing `{'SES': 19, 'MMSE': 2}`.
- **Train-fitted medians (`imputation_stats.json`):** `Age=77.0`, `EDUC=15.0`, `SES=2.0`, `MMSE=29.0`, `eTIV=1475.0`, `nWBV=0.733`, `ASF=1.19`.
- **Imputed cells:** `train: {'SES': 11, 'MMSE': 2}`, `val: {'SES': 5}`, `test: {'SES': 3}`.

| Split | Rows | Subjects | `CDR=0.0` | `CDR=0.5` | `CDR=1.0` | `CDR=2.0` | `CDR=3.0` | SHA-256 (Identical Across Run 1 & Run 2) |
|---|---|---|---|---|---|---|---|---|
| **train** | 263 | 104 | 150 | 79 | 31 | 3 | 0 | `16c399cfe410146ca320518204ceda6c3cf2b3e6d4055f110b17b0becc80ce96` |
| **val** | 57 | 23 | 27 | 25 | 5 | 0 | 0 | `0c27de1d5962dd25db084e84e7987526f244b028100b1f853694e4a9ff88bf9a` |
| **test** | 53 | 23 | 29 | 19 | 5 | 0 | 0 | `309e65f263a48485500d9855a35bba83487d40c0e1cd6e14e8f3e46172d74eeb` |
| **Total** | **373** | **150** | **206** | **123** | **41** | **3** | **0** | Subject overlap: `train_val=0, train_test=0, val_test=0` |

---

## 7. Pitfalls & Lessons Learned

1. **Class Distribution Caveat (`CDR=2.0` and `CDR=3.0`):** In our 70/15/15 split (`seed=42`), all `3` `CDR=2.0` subjects landed inside `train` (`val` and `test` contain `CDR ∈ {0.0, 0.5, 1.0}`), and `CDR=3.0` has `0` rows anywhere in OASIS-2. In M4, we must handle missing contiguous classes cleanly (e.g., mapping or 5-class probability vector padding to `{0, 0.5, 1, 2, 3}` for `TabularOutput` compatibility, and using `StratifiedGroupKFold` CV inside `train` alongside `val`/`test` QWK reporting).
2. **Privacy Hygiene in Metadata JSONs:** `split_metadata.json` and `imputation_stats.json` intentionally store **aggregate counts and medians only** (asserted via `"OAS2_" not in meta_text` in tests) so committed metadata never exposes patient IDs.
3. **Gitignore Check:** `.gitignore` excludes `*.csv` (`train.csv`, `val.csv`, `test.csv`), while `data/processed/tabular/*.json` remains visible to Git as reproducible schema/audit artifacts.

---

## 8. How to Run It

From `d:\AI projects\mediassist-ai` inside `.venv`:

```powershell
# 1. Run full unit test suite (M1 + M2 + M3)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Generate reproducible OASIS-2 splits and audit metadata
.\.venv\Scripts\python.exe -m backend.scripts.prepare_tabular_data

# 3. Regenerate this PDF from Markdown
.\.venv\Scripts\python.exe docs\render_pdf.py docs\explanations\03_tabular_pipeline.md docs\explanations\03_tabular_pipeline.pdf
```

---

## 9. Understanding Check

1. Why would a naive row-level `train_test_split(df)` inflate QWK on OASIS-2 even if `Subject ID` and `MRI ID` were dropped from the feature matrix?
2. Why is `Group` (`Nondemented`, `Demented`, `Converted`) considered both target leakage and future-information leakage?
3. Why did we stratify subjects by `min(max_cdr, 1.0)` instead of exact `max_cdr`?
4. Why does `prepare_tabular_data.py` compute `SES_missing` *before* calling `.fillna(medians["SES"])`, and why are those medians saved to `imputation_stats.json`?
5. What problem arises in M4 if `val` and `test` have `0` rows of `CDR=2.0` and `0` rows of `CDR=3.0`?

### Answer Key
1. Each subject has `2–5` longitudinal visits with nearly identical `M/F`, `EDUC`, `SES`, `eTIV`, and slowly drifting `Age`/`nWBV`. Those features uniquely fingerprint the subject across `train` and `test`, letting the model memorize patient outcomes rather than generalize.
2. `Nondemented`/`Demented` directly encodes `CDR`, and `Converted` tags Visit 1 based on future conversion observed at later visits — neither exists for a new unseen patient at inference time.
3. Only `3` subjects reach `CDR = 2.0`, so stratifying a 3-way `70/15/15` split directly on `CDR = 2.0` would violate minimum-stratum counts in `train_test_split`. Grouping `>= 1.0` keeps stratification valid while preserving raw `CDR` labels.
4. Capturing `SES_missing` prior to `.fillna()` preserves the missingness signal; saving `train`-only medians in `imputation_stats.json` guarantees M4 evaluation and M8/M9 live inference use identical, leak-free constants.
5. XGBoost's multi-class output only knows classes present in `train` (`0, 0.5, 1.0, 2.0`, never `3.0`), and `val`/`test` QWK only measures separation among `{0.0, 0.5, 1.0}`; M4 must still map probabilities cleanly onto the 5-stage `TabularOutput` schema and note the OASIS-2 ceiling.

---

## 10. What Comes Next

**Module M4 — Tabular Agent (`backend/agents/tabular_agent.py`):**
Using M3's `train.csv`, `val.csv`, `test.csv`, and `imputation_stats.json`, M4 will train and evaluate an **XGBoost** CDR staging model using **Quadratic Weighted Kappa (QWK)**, handle class imbalance (`CDR=2.0` rarity / absent `CDR=3.0`), export model + feature-importance artifacts, and implement `tabular_node(state: MedicalAssistantState)` with graceful degradation.
