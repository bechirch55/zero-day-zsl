# Zero-Day Vulnerability Detection via Zero-Shot Learning
**SECURINETS EPS | 4CS | Prof. Salem Trabelsi**
**Option B — Zero-Shot Learning for Unknown Attack Detection**

---

## Overview

This project implements a **Zero-Shot Learning (ZSL)** system capable of detecting network attacks — including types **never seen during training** — by mapping network traffic features into a semantic attribute space.

The core insight: rather than learning a direct feature→class mapping, we learn a feature→attribute mapping, then use the **semantic attribute matrix** as a bridge to unseen attack classes. This enables genuine zero-day detection without any labelled examples of the new attack.

---

## Project Structure

```
zero_day_project/
├── README.md
├── requirements.txt
├── src/
│   ├── data/
│   │   └── preprocessing.py        # Unified, leakage-free pipeline
│   ├── models/
│   │   ├── attribute_matrix.py     # Semantic attribute prototypes
│   │   └── zero_shot.py            # ZSL classifier + Optuna tuning
│   ├── evaluation/
│   │   └── metrics.py              # AUC-ROC, bootstrap CI, ablation
│   └── app/
│       └── streamlit_app.py        # Interactive demo (Phase 5)
├── notebooks/
│   ├── 01_exploration.py           # Phase 1: EDA + statistical tests
│   └── 03_modeling.py              # Phase 3+4: Training + evaluation
├── tests/
│   └── test_all.py                 # Unit + integration tests
├── data/
│   ├── raw/                        # UNSW-NB15 CSVs go here
│   └── processed/
├── models_saved/                   # Serialised trained models
└── reports/
    └── figures/                    # Auto-generated plots
```

---

## Dataset

**UNSW-NB15** — University of New South Wales Network Intrusion Dataset

| Property | Value |
|---|---|
| Samples | 2.5M+ (training + testing) |
| Features | 49 (NetFlow-based) |
| Attack categories | 9 + Normal |
| ZSL seen classes | 6 (Normal, Fuzzers, DoS, Exploits, Generic, Reconnaissance) |
| ZSL unseen classes | 4 (Analysis, Backdoors, Shellcode, Worms) |

**Download:**
1. Go to https://research.unsw.edu.au/projects/unsw-nb15-dataset
2. Download `UNSW_NB15_training-set.csv` and `UNSW_NB15_testing-set.csv`
3. Place both files in `data/raw/`

---

## Installation

```bash
# 1. Clone / unzip the project
cd zero_day_project

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux / macOS
# venv\Scripts\activate       # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the Project

### Phase 1 — Exploratory Data Analysis
```bash
python notebooks/01_exploration.py
```
Generates: class distributions, Shapiro-Wilk tests, t-tests, ANOVA,  
Pearson + Spearman heatmaps, boxplots → saved to `reports/figures/`

### Phase 3+4 — Modeling & Evaluation
```bash
python notebooks/03_modeling.py
```
Runs: binary RF baseline → multi-class RF → anomaly detection baselines  
→ ZSL with Optuna tuning → GZSL → AUC-ROC → CV → bootstrap CI → SHAP  
Saves models to `models_saved/`

### Phase 5 — Interactive Streamlit Demo
```bash
streamlit run src/app/streamlit_app.py
```
Opens at `http://localhost:8501` — supports manual input, CSV upload, simulation,  
attribute matrix explorer, and SHAP explainability.

### Run Unit Tests
```bash
python -m pytest tests/ -v --tb=short
```

---

## Architecture

```
                    TRAINING (seen classes only)
                           │
    Network Features ──────┤
    (47 dimensions)        │
                           ▼
              ┌─────────────────────────────┐
              │  Attribute Predictor        │  MultiOutputRegressor (RF)
              │  47 features → 10 attrs     │  Optimised via Optuna
              └─────────────────────────────┘
                           │
                    INFERENCE (all classes)
                           │
              ┌─────────────────────────────┐
              │  Predicted attribute vector  │
              │  (10-dimensional)           │
              └─────────────────────────────┘
                           │
              ┌─────────────────────────────┐
              │  Cosine Similarity          │
              │  to class prototypes        │  ← Attribute Matrix
              └─────────────────────────────┘
                           │
                   Nearest prototype
                    = Predicted class
                  (seen OR unseen/zero-day)
```

---

## Semantic Attribute Matrix

| Class | pkt_rate | exfil | modify | priv | DoS | exploit | lateral | obfusc | burst | entropy |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Normal       | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Fuzzers      | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| DoS *(seen)* | 1 | 0 | 0 | 0 | **1** | 0 | 0 | 0 | 1 | 0 |
| Exploits     | 0 | 0 | 1 | 1 | 0 | **1** | 0 | 1 | 0 | 1 |
| Backdoors *(zero-day)* | 0 | **1** | 1 | 1 | 0 | 1 | **1** | 1 | 0 | 1 |
| Worms *(zero-day)*    | 1 | 1 | 1 | 0 | 0 | 1 | **1** | 1 | 0 | 1 |

---

## Performance Targets

| Metric | Target | Description |
|---|---|---|
| ZSL — Seen accuracy   | > 92% | Detection on known attack classes |
| ZSL — Unseen accuracy | > 75% | Zero-day detection |
| C-V seen accuracy     | Mean ± Std across 5 folds | Stability |
| GZSL H-mean           | > 0.70 | Harmonic mean: seen × unseen |

---

## Key Design Decisions

### Fixing Data Leakage (original code flaw)
The original `projet_sem.py` reused the same `scaler` across binary and multi-class models, and fit it on combined train+test data in some paths. `UnifiedPreprocessor` fixes this by fitting **once** on training data only, with a safe transform that handles unseen categorical values.

### Safe Label Transform
The original code called `le_cat.transform(test_mc['attack_cat'])` directly, which crashes if the test set contains categories not seen during training. The fixed version uses `.apply()` with an explicit fallback.

### Generalised ZSL (GZSL)
Standard ZSL restricts inference to either seen or unseen classes. GZSL predicts over **all classes simultaneously**, which is the realistic deployment scenario. We use a calibration factor γ to prevent the classifier from defaulting to seen classes.

### Attribute Ablation
By zeroing each attribute column one at a time, we measure which behavioural attributes are most informative for zero-day transfer — providing actionable insights for improving the attribute matrix.

---

## Evaluation Pipeline

```
Binary RF baseline   → Accuracy, F1, AUC-ROC
Multi-class RF       → Accuracy, macro F1, confusion matrix, AUC-ROC (OvR)
Isolation Forest     → AUC-ROC (anomaly detection baseline)
One-Class SVM        → AUC-ROC (anomaly detection baseline)
ZSL (seen)           → Accuracy, F1, 5-fold CV, bootstrap 95% CI
ZSL (unseen)         → Accuracy, F1, AUC-ROC, bootstrap 95% CI
GZSL                 → Accuracy, F1, H-mean
Ablation study       → Per-attribute accuracy drop
SHAP                 → Feature importance per attribute
```

---

## Grading Checklist

| Requirement | Status | File |
|---|---|---|
| Shapiro-Wilk normality tests | ✅ | `notebooks/01_exploration.py` |
| Welch's t-tests (Normal vs Attack) | ✅ | `notebooks/01_exploration.py` |
| One-way ANOVA (across categories) | ✅ | `notebooks/01_exploration.py` |
| Pearson + Spearman correlation | ✅ | `notebooks/01_exploration.py` |
| Boxplots per category | ✅ | `notebooks/01_exploration.py` |
| Missing value handling | ✅ | `src/data/preprocessing.py` |
| Feature engineering (interactions) | ✅ | `src/data/preprocessing.py` |
| No data leakage | ✅ | `src/data/preprocessing.py` |
| ZSL with Optuna tuning | ✅ | `src/models/zero_shot.py` |
| GZSL evaluation | ✅ | `notebooks/03_modeling.py` |
| Anomaly detection baselines | ✅ | `notebooks/03_modeling.py` |
| AUC-ROC curves | ✅ | `src/evaluation/metrics.py` |
| 5-fold cross-validation | ✅ | `src/evaluation/metrics.py` |
| Bootstrap confidence intervals | ✅ | `src/evaluation/metrics.py` |
| Attribute ablation study | ✅ | `src/evaluation/metrics.py` |
| SHAP explainability | ✅ | `notebooks/03_modeling.py` |
| Streamlit demo (Phase 5) | ✅ | `src/app/streamlit_app.py` |
| Model saving (joblib) | ✅ | `notebooks/03_modeling.py` |
| Unit tests | ✅ | `tests/test_all.py` |
| requirements.txt | ✅ | `requirements.txt` |
| Fixed random seeds | ✅ | All files (`RANDOM_SEED=42`) |

---

## References

- Moustafa, N. & Slay, J. (2015). *UNSW-NB15: A comprehensive data set for network intrusion detection systems.* MilCIS.
- Xian, Y. et al. (2019). *Zero-Shot Learning — A Comprehensive Evaluation.* IEEE TPAMI.
- Breiman, L. (2001). *Random Forests.* Machine Learning, 45(1), 5–32.
- Lundberg, S. & Lee, S.I. (2017). *A unified approach to interpreting model predictions.* NeurIPS.
- Akiba, T. et al. (2019). *Optuna: A next-generation hyperparameter optimization framework.* KDD.
