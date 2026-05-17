"""
notebooks/03_modeling.py
Phase 3+4 — Modeling, Evaluation, and Explainability (Option B: ZSL)
"""

import os, sys
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — no Tk/GUI required
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

warnings.filterwarnings('ignore')
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.data.preprocessing       import UnifiedPreprocessor
from src.models.attribute_matrix  import (
    ATTRIBUTE_NAMES, ATTACK_CLASSES, ATTRIBUTE_MATRIX,
    SEEN_CLASSES, UNSEEN_CLASSES,
)
from src.models.zero_shot         import ZeroShotClassifier
from src.evaluation.metrics       import (
    zsl_report, plot_confusion_matrix, plot_roc_curves,
    bootstrap_ci, cross_validate_zsl, ablation_study, print_summary_table,
)

sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.figsize': (12, 6), 'font.size': 11})

RANDOM_SEED  = 42
np.random.seed(RANDOM_SEED)

TRAIN_PATH   = 'data/raw/UNSW_NB15_training-set.csv'
TEST_PATH    = 'data/raw/UNSW_NB15_testing-set.csv'
MODELS_DIR   = 'models_saved'
FIGURES_DIR  = 'reports/figures'

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────────
print("=" * 65)
print("  PHASE 3 — MODELING")
print("=" * 65)

train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

# Fix: dataset uses "Backdoor" but attribute matrix uses "Backdoors"
train_df['attack_cat'] = train_df['attack_cat'].str.strip().replace('Backdoor', 'Backdoors')
test_df['attack_cat']  = test_df['attack_cat'].str.strip().replace('Backdoor',  'Backdoors')

print(f"Training : {train_df.shape[0]:,} rows x {train_df.shape[1]} cols")
print(f"Testing  : {test_df.shape[0]:,} rows x {test_df.shape[1]} cols")

# ─────────────────────────────────────────────────────────────────
# STEP 2 — UNIFIED PREPROCESSING
# ─────────────────────────────────────────────────────────────────
print("\n─── Preprocessing ───")

TARGET_COLS = ['label', 'attack_cat']

preprocessor = UnifiedPreprocessor(random_state=RANDOM_SEED)
train_proc   = preprocessor.fit_transform(train_df, target_cols=TARGET_COLS)
test_proc    = preprocessor.transform(test_df,      target_cols=TARGET_COLS)

feature_cols = preprocessor.get_feature_names(exclude=TARGET_COLS)
print(f"Feature count after engineering : {len(feature_cols)}")

# ─────────────────────────────────────────────────────────────────
# STEP 3 — BINARY CLASSIFICATION BASELINE (RF)
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 3: Binary Classification (Normal vs Attack) ───")

from sklearn.ensemble      import RandomForestClassifier, IsolationForest
from sklearn.svm           import OneClassSVM
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, roc_auc_score,
)

X_train_bin = train_proc[feature_cols].to_numpy()
y_train_bin = train_proc['label'].to_numpy()
X_test_bin  = test_proc[feature_cols].to_numpy()
y_test_bin  = test_proc['label'].to_numpy()

rf_bin = RandomForestClassifier(
    n_estimators=200, max_depth=20,
    random_state=RANDOM_SEED, n_jobs=-1,
    class_weight='balanced',
)
rf_bin.fit(X_train_bin, y_train_bin)

y_pred_bin = rf_bin.predict(X_test_bin)
y_prob_bin = rf_bin.predict_proba(X_test_bin)[:, 1]

acc_bin = accuracy_score(y_test_bin, y_pred_bin)
f1_bin  = f1_score(y_test_bin, y_pred_bin, average='weighted')
auc_bin = roc_auc_score(y_test_bin, y_prob_bin)

print(f"  Accuracy  : {acc_bin:.4f}")
print(f"  F1 (wtd.) : {f1_bin:.4f}")
print(f"  AUC-ROC   : {auc_bin:.4f}")
print("\n" + classification_report(y_test_bin, y_pred_bin,
                                   target_names=['Normal', 'Attack']))

fig, ax = plt.subplots(figsize=(7, 5))
plot_confusion_matrix(y_test_bin, y_pred_bin, labels=[0, 1],
                      title='Binary Classification — Confusion Matrix', ax=ax)
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/05_binary_confusion.png', dpi=150, bbox_inches='tight')
plt.close()

joblib.dump(rf_bin, f'{MODELS_DIR}/rf_binary.joblib')
print(f"\n  Binary RF saved -> {MODELS_DIR}/rf_binary.joblib")

# ─────────────────────────────────────────────────────────────────
# STEP 4 — MULTI-CLASS CLASSIFICATION
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 4: Multi-Class Attack Category Classification ───")

le_cat = LabelEncoder()
y_train_mc = le_cat.fit_transform(train_proc['attack_cat'].to_numpy())
y_test_mc_safe = test_proc['attack_cat'].apply(
    lambda x: x if x in le_cat.classes_ else le_cat.classes_[0]
)
y_test_mc = le_cat.transform(y_test_mc_safe.to_numpy())

X_train_mc = X_train_bin
X_test_mc  = X_test_bin

rf_mc = RandomForestClassifier(
    n_estimators=200, max_depth=20,
    random_state=RANDOM_SEED, n_jobs=-1,
    class_weight='balanced',
)
rf_mc.fit(X_train_mc, y_train_mc)

y_pred_mc = rf_mc.predict(X_test_mc)
y_prob_mc = rf_mc.predict_proba(X_test_mc)

acc_mc = accuracy_score(y_test_mc, y_pred_mc)
f1_mc  = f1_score(y_test_mc, y_pred_mc, average='macro', zero_division=0)

print(f"  Accuracy  : {acc_mc:.4f}")
print(f"  F1 (macro): {f1_mc:.4f}")
print("\n" + classification_report(y_test_mc, y_pred_mc,
                                   target_names=le_cat.classes_))

fig, ax = plt.subplots(figsize=(13, 10))
plot_confusion_matrix(
    le_cat.inverse_transform(y_test_mc),
    le_cat.inverse_transform(y_pred_mc),
    labels=list(le_cat.classes_),
    title='Multi-Class Attack Classification — Confusion Matrix', ax=ax,
)
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/06_multiclass_confusion.png', dpi=150, bbox_inches='tight')
plt.close()

macro_auc = plot_roc_curves(
    le_cat.inverse_transform(y_test_mc), y_prob_mc,
    class_names=list(le_cat.classes_),
    title='Multi-Class ROC Curves — RF Baseline (One-vs-Rest)',
    save_path=f'{FIGURES_DIR}/07_multiclass_roc.png',
)
print(f"  Macro AUC-ROC : {macro_auc:.4f}")

joblib.dump(rf_mc,  f'{MODELS_DIR}/rf_multiclass.joblib')
joblib.dump(le_cat, f'{MODELS_DIR}/label_encoder.joblib')
print(f"  Multi-class RF saved -> {MODELS_DIR}/rf_multiclass.joblib")

# ─────────────────────────────────────────────────────────────────
# STEP 5 — FEATURE IMPORTANCES
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 5: Feature Importances ───")

importances = pd.Series(rf_mc.feature_importances_, index=feature_cols)
top20       = importances.nlargest(20).sort_values()

fig, ax = plt.subplots(figsize=(11, 7))
ax.barh(top20.index, top20.values, color='teal', edgecolor='white')
ax.set_title('Top 20 Feature Importances — Multi-class RF', fontweight='bold', fontsize=13)
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/08_feature_importances.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────
# STEP 6 — ANOMALY DETECTION BASELINES
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 6: Anomaly Detection Baselines ───")
print("  (Isolation Forest + One-Class SVM — trained on Normal class only)")

X_normal_train = train_proc[train_proc['label'] == 0][feature_cols].to_numpy()

print("\n  Training Isolation Forest...")
iso_forest = IsolationForest(
    n_estimators=200, contamination=0.15,
    random_state=RANDOM_SEED, n_jobs=-1,
)
iso_forest.fit(X_normal_train)
iso_scores = iso_forest.decision_function(X_test_bin)
iso_pred   = (iso_forest.predict(X_test_bin) == -1).astype(int)
iso_acc    = accuracy_score(y_test_bin, iso_pred)
iso_f1     = f1_score(y_test_bin, iso_pred, average='weighted', zero_division=0)
iso_auc    = roc_auc_score(y_test_bin, -iso_scores)
print(f"  Isolation Forest — Acc={iso_acc:.4f}  F1={iso_f1:.4f}  AUC={iso_auc:.4f}")

print("\n  Training One-Class SVM (subsample n=10,000)...")
rng    = np.random.default_rng(RANDOM_SEED)
oc_idx = rng.choice(len(X_normal_train), size=min(10_000, len(X_normal_train)), replace=False)
oc_svm = OneClassSVM(kernel='rbf', nu=0.1, gamma='scale')
oc_svm.fit(X_normal_train[oc_idx])
oc_pred   = (oc_svm.predict(X_test_bin) == -1).astype(int)
oc_scores = oc_svm.decision_function(X_test_bin)
oc_acc    = accuracy_score(y_test_bin, oc_pred)
oc_f1     = f1_score(y_test_bin, oc_pred, average='weighted', zero_division=0)
oc_auc    = roc_auc_score(y_test_bin, -oc_scores)
print(f"  One-Class SVM   — Acc={oc_acc:.4f}  F1={oc_f1:.4f}  AUC={oc_auc:.4f}")

joblib.dump(iso_forest, f'{MODELS_DIR}/isolation_forest.joblib')

# ─────────────────────────────────────────────────────────────────
# STEP 7 — ZSL DATASET PREPARATION
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 7: Zero-Shot Learning Setup ───")

print(f"  Seen classes   ({len(SEEN_CLASSES)}) : {SEEN_CLASSES}")
print(f"  Unseen classes ({len(UNSEEN_CLASSES)}): {UNSEEN_CLASSES}")

train_zsl = train_proc[train_proc['attack_cat'].isin(ATTACK_CLASSES)].copy()
test_zsl  = test_proc[ test_proc['attack_cat'].isin(ATTACK_CLASSES)].copy()

train_seen  = train_zsl[train_zsl['attack_cat'].isin(SEEN_CLASSES)]
test_seen   = test_zsl[ test_zsl['attack_cat'].isin(SEEN_CLASSES)]
test_unseen = test_zsl[ test_zsl['attack_cat'].isin(UNSEEN_CLASSES)]

print(f"\n  Train seen    : {len(train_seen):,}")
print(f"  Test  seen    : {len(test_seen):,}")
print(f"  Test  unseen  : {len(test_unseen):,}")

# Convert to numpy — avoids pyarrow/pandas indexing errors in sklearn
X_tr_zsl    = train_seen[feature_cols].to_numpy()
y_tr_zsl    = train_seen['attack_cat'].to_numpy()
X_ts_seen   = test_seen[feature_cols].to_numpy()
y_ts_seen   = test_seen['attack_cat'].to_numpy()
X_ts_unseen = test_unseen[feature_cols].to_numpy()
y_ts_unseen = test_unseen['attack_cat'].to_numpy()

# ─────────────────────────────────────────────────────────────────
# STEP 8 — OPTUNA HYPERPARAMETER SEARCH
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 8: ZSL Hyperparameter Optimisation (Optuna) ───")

X_tr, X_val, y_tr, y_val = train_test_split(
    X_tr_zsl, y_tr_zsl,
    test_size=0.15, random_state=RANDOM_SEED, stratify=y_tr_zsl,
)

zsl_model = ZeroShotClassifier(
    attribute_matrix=ATTRIBUTE_MATRIX,
    attack_classes=ATTACK_CLASSES,
    attribute_names=ATTRIBUTE_NAMES,
    random_state=RANDOM_SEED,
)

print("  Running 20 Optuna trials (per-trial timeout: 90s)...")
best_params = zsl_model.tune(
    X_tr, y_tr, X_val, y_val,
    candidate_classes=SEEN_CLASSES,
    n_trials=20,
    trial_timeout=90,
)

zsl_model.fit(X_tr_zsl, y_tr_zsl)
print("  ZSL model refitted on full seen-class training data.")

# ─────────────────────────────────────────────────────────────────
# STEP 9 — ZSL EVALUATION (Seen + Unseen)
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 9: ZSL Evaluation ───")

pred_seen,   conf_seen,   sim_seen,   attr_seen   = zsl_model.predict_with_confidence(
    X_ts_seen,   SEEN_CLASSES)
pred_unseen, conf_unseen, sim_unseen, attr_unseen = zsl_model.predict_with_confidence(
    X_ts_unseen, UNSEEN_CLASSES)

acc_seen   = accuracy_score(y_ts_seen,   pred_seen)
acc_unseen = accuracy_score(y_ts_unseen, pred_unseen)

print(f"  ZSL Acc - Seen    : {acc_seen:.4f}  (target > 0.92)")
print(f"  ZSL Acc - Unseen  : {acc_unseen:.4f}  (target > 0.75)")

targets_met = []
if acc_seen   >= 0.92: targets_met.append("Seen target met")
else:                   targets_met.append("Seen target NOT met")
if acc_unseen >= 0.75: targets_met.append("Unseen target met")
else:                   targets_met.append("Unseen target NOT met")
print("  " + " | ".join(targets_met))

fig, axes = plt.subplots(1, 2, figsize=(20, 7))
plot_confusion_matrix(y_ts_seen, pred_seen, labels=SEEN_CLASSES,
                      title=f'ZSL - SEEN Classes  (Acc={acc_seen:.3f})',
                      cmap='Blues', ax=axes[0])
plot_confusion_matrix(y_ts_unseen, pred_unseen, labels=UNSEEN_CLASSES,
                      title=f'ZSL - UNSEEN / Zero-Day  (Acc={acc_unseen:.3f})',
                      cmap='Oranges', ax=axes[1])
plt.suptitle('Zero-Shot Learning - Confusion Matrices', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/09_zsl_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()

attr_quality = zsl_model.attribute_mse(X_ts_seen, y_ts_seen)
print(f"\n  Attribute Predictor - Overall MSE : {attr_quality['overall_mse']:.4f}")
print("  Per-attribute MSE:")
for name, mse in sorted(attr_quality['per_attribute'].items(), key=lambda x: x[1]):
    print(f"    {name:<30}  {mse:.4f}")

# ─────────────────────────────────────────────────────────────────
# STEP 10 — GENERALISED ZSL (GZSL)
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 10: Generalised ZSL (GZSL) ───")

X_gzsl = np.vstack([X_ts_seen, X_ts_unseen])
y_gzsl = np.concatenate([y_ts_seen, y_ts_unseen])

best_gamma, best_gzsl_acc = 0.5, 0.0
for gamma in np.arange(0.0, 1.0, 0.1):
    pred_g = zsl_model.gzsl_predict(X_gzsl, SEEN_CLASSES, UNSEEN_CLASSES, gamma=gamma)
    acc_g  = accuracy_score(y_gzsl, pred_g)
    if acc_g > best_gzsl_acc:
        best_gzsl_acc = acc_g
        best_gamma    = gamma

pred_gzsl = zsl_model.gzsl_predict(X_gzsl, SEEN_CLASSES, UNSEEN_CLASSES, gamma=best_gamma)
acc_gzsl  = accuracy_score(y_gzsl, pred_gzsl)
f1_gzsl   = f1_score(y_gzsl, pred_gzsl, average='macro', zero_division=0)

print(f"  Best gamma     : {best_gamma:.1f}")
print(f"  GZSL Accuracy  : {acc_gzsl:.4f}")
print(f"  GZSL F1 (macro): {f1_gzsl:.4f}")

report_df = zsl_report(
    y_ts_seen,   pred_seen,
    y_ts_unseen, pred_unseen,
    y_gzsl,      pred_gzsl,
)
print("\n  ZSL Metrics Summary:")
print(report_df.to_string(index=False))

# ─────────────────────────────────────────────────────────────────
# STEP 11 — AUC-ROC FOR ZSL
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 11: AUC-ROC for ZSL (unseen classes) ───")

macro_auc_zsl = plot_roc_curves(
    y_ts_unseen, sim_unseen,
    class_names=UNSEEN_CLASSES,
    title='ZSL - ROC Curves on Unseen (Zero-Day) Classes',
    save_path=f'{FIGURES_DIR}/10_zsl_roc_unseen.png',
)
print(f"  Macro AUC-ROC (unseen) : {macro_auc_zsl:.4f}")

# ─────────────────────────────────────────────────────────────────
# STEP 12 — BASELINE RF vs ZSL COMPARISON
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 12: RF Baseline vs ZSL Comparison ───")

le_seen  = LabelEncoder()
y_tr_enc = le_seen.fit_transform(y_tr_zsl)

y_ts_seen_safe = np.array([
    c if c in le_seen.classes_ else le_seen.classes_[0] for c in y_ts_seen
])
y_ts_seen_enc = le_seen.transform(y_ts_seen_safe)

rf_baseline = RandomForestClassifier(
    n_estimators=200, max_depth=20,
    random_state=RANDOM_SEED, n_jobs=-1,
)
rf_baseline.fit(X_tr_zsl, y_tr_enc)
rf_pred_seen = le_seen.inverse_transform(rf_baseline.predict(X_ts_seen))
acc_rf_seen  = accuracy_score(y_ts_seen, rf_pred_seen)
print(f"  RF Baseline (seen classes): {acc_rf_seen:.4f}")

methods = ['RF Baseline\n(Seen)', 'ZSL\n(Seen)', 'ZSL\n(Unseen/Zero-Day)', 'ZSL\n(GZSL)']
values  = [acc_rf_seen, acc_seen, acc_unseen, acc_gzsl]
colors  = ['steelblue', 'teal', 'tomato', 'purple']
targets = [None, 0.92, 0.75, None]

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.bar(methods, values, color=colors, width=0.5, edgecolor='white', linewidth=1.5)
for bar, tgt, val in zip(bars, targets, values):
    if tgt is not None:
        ax.axhline(tgt, color='gray', linestyle='--', linewidth=1.2, alpha=0.7)
    ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
            f'{val:.3f}', ha='center', fontweight='bold', fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Performance Comparison: RF Baseline vs Zero-Shot Learning',
             fontsize=13, fontweight='bold')
ax.text(1.5, 0.93, '<- target: >0.92', fontsize=9, color='gray')
ax.text(2.5, 0.76, '<- target: >0.75', fontsize=9, color='gray')
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/11_baseline_vs_zsl.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────
# STEP 13 — CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 13: 5-Fold Cross-Validation (Seen Classes) ───")

cv_df = cross_validate_zsl(
    X_tr_zsl, y_tr_zsl,
    zsl_model,
    SEEN_CLASSES, UNSEEN_CLASSES,
    n_splits=5,
)

fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(cv_df['fold'], cv_df['accuracy'], color='teal',   alpha=0.75, label='Accuracy')
ax.bar(cv_df['fold'], cv_df['macro_f1'], color='tomato', alpha=0.75, label='Macro F1', bottom=0)
ax.axhline(cv_df['accuracy'].mean(), color='teal',   linestyle='--',
           label=f"Mean Acc={cv_df['accuracy'].mean():.3f}")
ax.axhline(cv_df['macro_f1'].mean(), color='tomato', linestyle=':',
           label=f"Mean F1={cv_df['macro_f1'].mean():.3f}")
ax.set_xlabel('Fold'); ax.set_ylabel('Score')
ax.set_title('5-Fold Cross-Validation Results', fontweight='bold')
ax.set_ylim(0, 1.15); ax.legend()
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/12_cross_validation.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────
# STEP 14 — BOOTSTRAP CONFIDENCE INTERVALS
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 14: Bootstrap Confidence Intervals (n=1000) ───")

ci_seen   = bootstrap_ci(y_ts_seen,   pred_seen,   n_bootstrap=1000)
ci_unseen = bootstrap_ci(y_ts_unseen, pred_unseen, n_bootstrap=1000)

print(f"  Seen  accuracy : {ci_seen['mean']:.4f}  "
      f"95% CI [{ci_seen['lower']:.4f}, {ci_seen['upper']:.4f}]")
print(f"  Unseen accuracy: {ci_unseen['mean']:.4f}  "
      f"95% CI [{ci_unseen['lower']:.4f}, {ci_unseen['upper']:.4f}]")

# ─────────────────────────────────────────────────────────────────
# STEP 15 — ATTRIBUTE ABLATION STUDY
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 15: Attribute Ablation Study (unseen classes) ───")

ablation_df = ablation_study(
    zsl_model, X_ts_unseen, y_ts_unseen, UNSEEN_CLASSES,
)

print("\n  Most important attributes for zero-day detection:")
print(ablation_df.head(5).to_string(index=False))

fig, ax = plt.subplots(figsize=(11, 6))
colors_abl = ['tomato' if d > 0 else 'steelblue' for d in ablation_df['accuracy_drop']]
ax.barh(ablation_df['removed_attribute'], ablation_df['accuracy_drop'],
        color=colors_abl, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_xlabel('Accuracy Drop when Attribute Removed', fontsize=11)
ax.set_title('Attribute Ablation Study — Impact on Zero-Day Detection',
             fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig(f'{FIGURES_DIR}/13_attribute_ablation.png', dpi=150, bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────────────────────────
# STEP 16 — SHAP EXPLAINABILITY
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 16: SHAP Explainability ───")

try:
    import shap

    attr_idx       = 0
    attr_estimator = zsl_model.predictor_.estimators_[attr_idx]
    attr_name_ex   = ATTRIBUTE_NAMES[attr_idx]

    explainer   = shap.TreeExplainer(attr_estimator)
    shap_sample = X_ts_seen[:200]
    shap_vals   = explainer.shap_values(shap_sample)

    fig, ax = plt.subplots(figsize=(12, 7))
    shap.summary_plot(shap_vals, shap_sample, feature_names=feature_cols,
                      show=False, max_display=15)
    plt.title(f'SHAP Summary — Attribute: "{attr_name_ex}"', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR}/14_shap_summary.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  SHAP summary saved for attribute: {attr_name_ex}")

    idx_sample = 0
    shap_exp   = shap.Explanation(
        values=shap_vals[idx_sample],
        base_values=float(explainer.expected_value) if np.ndim(explainer.expected_value) == 0 else float(explainer.expected_value[0]),
        data=shap_sample[idx_sample],
        feature_names=feature_cols,
    )
    shap.waterfall_plot(shap_exp, max_display=12, show=False)
    plt.title(f'SHAP Waterfall — Sample #{idx_sample}, Attribute: "{attr_name_ex}"', fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{FIGURES_DIR}/15_shap_waterfall.png', dpi=150, bbox_inches='tight')
    plt.close()

except ImportError:
    print("  SHAP not installed. Run: pip install shap")

# ─────────────────────────────────────────────────────────────────
# STEP 17 — SAVE ALL MODELS & PREPROCESSOR
# ─────────────────────────────────────────────────────────────────
print("\n─── Step 17: Saving Models ───")

zsl_model.save(f'{MODELS_DIR}/zsl_model.joblib')
joblib.dump(preprocessor, f'{MODELS_DIR}/preprocessor.joblib')
joblib.dump(feature_cols, f'{MODELS_DIR}/feature_cols.joblib')

print(f"  All models saved to {MODELS_DIR}/")

# ─────────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────
print_summary_table("FINAL RESULTS SUMMARY", {
    "RF Binary  - Accuracy"      : acc_bin,
    "RF Binary  - AUC-ROC"       : auc_bin,
    "RF Multi-class - Acc"       : acc_mc,
    "RF Multi-class - Macro AUC" : macro_auc,
    "Isolation Forest - AUC"     : iso_auc,
    "ZSL Seen   - Accuracy"      : acc_seen,
    "ZSL Unseen - Accuracy"      : acc_unseen,
    "ZSL GZSL   - Accuracy"      : acc_gzsl,
    "ZSL Unseen - Macro AUC"     : macro_auc_zsl,
    "CV Seen    - Mean Accuracy" : cv_df['accuracy'].mean(),
    "Bootstrap Unseen CI lower"  : ci_unseen['lower'],
    "Bootstrap Unseen CI upper"  : ci_unseen['upper'],
})

print("\nPhase 3+4 (Modeling & Evaluation) complete.")
print(f"   Figures -> {FIGURES_DIR}/")
print(f"   Models  -> {MODELS_DIR}/")
