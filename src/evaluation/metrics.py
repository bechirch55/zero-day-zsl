"""
src/evaluation/metrics.py
Comprehensive evaluation for ZSL and baseline models.

Includes:
  - Classification metrics (accuracy, F1, AUC-ROC)
  - ZSL-specific metrics (seen / unseen / GZSL accuracy, H-mean)
  - Bootstrap confidence intervals
  - Confusion matrix plotting
  - Ablation study on attribute subsets
  - Cross-validation helper
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import StratifiedKFold
import warnings
warnings.filterwarnings('ignore')

RANDOM_SEED = 42


# ─────────────────────────────────────────────────────────────────
# 1. HARMONIC MEAN (ZSL key metric)
# ─────────────────────────────────────────────────────────────────
def harmonic_mean(a: float, b: float) -> float:
    """H-mean between seen and unseen accuracy (GZSL standard metric)."""
    if a + b == 0:
        return 0.0
    return 2 * a * b / (a + b)


# ─────────────────────────────────────────────────────────────────
# 2. ZSL FULL REPORT
# ─────────────────────────────────────────────────────────────────
def zsl_report(
    true_seen,     pred_seen,
    true_unseen,   pred_unseen,
    true_gzsl=None, pred_gzsl=None,
) -> pd.DataFrame:
    """
    Summarise all ZSL metrics in a single DataFrame.

    Returns
    -------
    DataFrame with columns: metric, value
    """
    acc_seen   = accuracy_score(true_seen,   pred_seen)
    f1_seen    = f1_score(true_seen,   pred_seen,   average='macro', zero_division=0)
    acc_unseen = accuracy_score(true_unseen, pred_unseen)
    f1_unseen  = f1_score(true_unseen, pred_unseen, average='macro', zero_division=0)
    h_acc      = harmonic_mean(acc_seen, acc_unseen)

    rows = [
        ('Acc — Seen classes',        acc_seen),
        ('F1  — Seen classes',        f1_seen),
        ('Acc — Unseen (zero-day)',    acc_unseen),
        ('F1  — Unseen (zero-day)',    f1_unseen),
        ('H-mean Acc (GZSL proxy)',   h_acc),
    ]

    if true_gzsl is not None and pred_gzsl is not None:
        acc_gzsl = accuracy_score(true_gzsl, pred_gzsl)
        f1_gzsl  = f1_score(true_gzsl, pred_gzsl, average='macro', zero_division=0)
        rows += [
            ('Acc — GZSL (all classes)',   acc_gzsl),
            ('F1  — GZSL (all classes)',   f1_gzsl),
        ]

    df = pd.DataFrame(rows, columns=['Metric', 'Value'])
    df['Value'] = df['Value'].round(4)
    return df


# ─────────────────────────────────────────────────────────────────
# 3. CONFUSION MATRIX PLOT
# ─────────────────────────────────────────────────────────────────
def plot_confusion_matrix(
    y_true, y_pred,
    labels: list,
    title: str = 'Confusion Matrix',
    cmap: str = 'Blues',
    save_path: str = None,
    ax=None,
):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(max(8, len(labels)), max(6, len(labels) - 1)))

    sns.heatmap(
        cm_norm, annot=cm, fmt='d', cmap=cmap,
        xticklabels=labels, yticklabels=labels,
        linewidths=0.5, ax=ax, vmin=0, vmax=1,
    )
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted',  fontsize=11)
    ax.set_ylabel('Actual',     fontsize=11)
    ax.tick_params(axis='x', rotation=45)

    if standalone:
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


# ─────────────────────────────────────────────────────────────────
# 4. AUC-ROC (multi-class, one-vs-rest)
# ─────────────────────────────────────────────────────────────────
def plot_roc_curves(
    y_true, y_score: np.ndarray,
    class_names: list,
    title: str = 'ROC Curves (One-vs-Rest)',
    save_path: str = None,
):
    """
    Parameters
    ----------
    y_true      : 1-D array of true class labels (strings or ints)
    y_score     : 2-D array, shape (n_samples, n_classes)
                  Probability/score for each class (e.g. cosine similarities)
    class_names : Ordered list matching columns of y_score
    """
    y_bin = label_binarize(y_true, classes=class_names)
    n_cls = len(class_names)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors  = plt.cm.tab10(np.linspace(0, 1, n_cls))

    aucs = []
    for i, (cls, color) in enumerate(zip(class_names, colors)):
        if y_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
        auc_val      = roc_auc_score(y_bin[:, i], y_score[:, i])
        aucs.append(auc_val)
        ax.plot(fpr, tpr, color=color, lw=2,
                label=f'{cls}  (AUC={auc_val:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC=0.500)')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate',  fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    macro_auc = np.mean(aucs)
    ax.text(0.55, 0.05, f'Macro AUC = {macro_auc:.4f}',
            transform=ax.transAxes, fontsize=11,
            bbox=dict(facecolor='white', edgecolor='gray', alpha=0.8))

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    return macro_auc


# ─────────────────────────────────────────────────────────────────
# 5. BOOTSTRAP CONFIDENCE INTERVALS
# ─────────────────────────────────────────────────────────────────
def bootstrap_ci(
    y_true, y_pred,
    metric_fn=accuracy_score,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = RANDOM_SEED,
) -> dict:
    """
    Compute bootstrap confidence interval for any scalar metric.

    Parameters
    ----------
    metric_fn : callable(y_true, y_pred) → float

    Returns
    -------
    dict with keys: mean, std, lower, upper
    """
    rng    = np.random.default_rng(random_state)
    n      = len(y_true)
    scores = []
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))

    scores = np.array(scores)
    alpha  = (1 - ci) / 2
    return {
        'mean':  float(np.mean(scores)),
        'std':   float(np.std(scores)),
        'lower': float(np.quantile(scores, alpha)),
        'upper': float(np.quantile(scores, 1 - alpha)),
        'ci':    ci,
    }


# ─────────────────────────────────────────────────────────────────
# 6. CROSS-VALIDATION HELPER
# ─────────────────────────────────────────────────────────────────
def cross_validate_zsl(
    X, y_labels,
    zsl_class,            # ZeroShotClassifier instance (unfitted)
    seen_classes: list,
    unseen_classes: list,
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Stratified k-fold cross-validation for ZSL on seen classes only
    (unseen classes are held out globally, not per fold).

    Returns DataFrame with fold-level metrics.
    """
    skf     = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results = []

    # Keep only seen-class samples for CV
    mask_seen   = np.isin(y_labels, seen_classes)
    X_seen      = X[mask_seen]
    y_seen      = np.array(y_labels)[mask_seen]

    for fold, (tr_idx, val_idx) in enumerate(skf.split(X_seen, y_seen)):
        clf = zsl_class.__class__(
            attribute_matrix=zsl_class.attribute_matrix,
            attack_classes=zsl_class.attack_classes,
            attribute_names=zsl_class.attribute_names,
            n_estimators=zsl_class.n_estimators,
            max_depth=zsl_class.max_depth,
        )
        clf.fit(X_seen[tr_idx], y_seen[tr_idx])
        preds_val = clf.predict(X_seen[val_idx], seen_classes)
        acc       = accuracy_score(y_seen[val_idx], preds_val)
        f1        = f1_score(y_seen[val_idx], preds_val, average='macro', zero_division=0)
        results.append({'fold': fold + 1, 'accuracy': acc, 'macro_f1': f1})
        print(f"  Fold {fold+1}/{n_splits}  acc={acc:.4f}  macro_f1={f1:.4f}")

    df = pd.DataFrame(results)
    print(f"\n  CV Summary — acc: {df['accuracy'].mean():.4f} ± {df['accuracy'].std():.4f}")
    return df


# ─────────────────────────────────────────────────────────────────
# 7. ATTRIBUTE ABLATION STUDY
# ─────────────────────────────────────────────────────────────────
def ablation_study(
    zsl_model,
    X_test_unseen, y_test_unseen,
    unseen_classes: list,
) -> pd.DataFrame:
    """
    Measure ZSL accuracy when each attribute is removed one at a time.
    Reveals which attributes are most informative for zero-shot transfer.

    Returns
    -------
    DataFrame sorted by accuracy drop (most important first)
    """
    baseline = accuracy_score(
        y_test_unseen,
        zsl_model.predict(X_test_unseen, unseen_classes)
    )
    print(f"  Baseline (all attributes): {baseline:.4f}")

    results = []
    n_attrs = len(zsl_model.attribute_names)

    for drop_idx, attr_name in enumerate(zsl_model.attribute_names):
        # Zero out this attribute column in the attribute matrix
        ablated_matrix = zsl_model.attribute_matrix.copy()
        ablated_matrix[:, drop_idx] = 0.0

        # Temporary model with ablated matrix
        tmp = zsl_model.__class__(
            attribute_matrix=ablated_matrix,
            attack_classes=zsl_model.attack_classes,
            attribute_names=zsl_model.attribute_names,
            n_estimators=zsl_model.n_estimators,
            max_depth=zsl_model.max_depth,
        )
        tmp.predictor_ = zsl_model.predictor_  # reuse trained predictor

        preds = tmp.predict(X_test_unseen, unseen_classes)
        acc   = accuracy_score(y_test_unseen, preds)
        results.append({
            'removed_attribute': attr_name,
            'accuracy':          round(acc, 4),
            'accuracy_drop':     round(baseline - acc, 4),
        })
        print(f"  - {attr_name:<30}  acc={acc:.4f}  drop={baseline - acc:+.4f}")

    df = pd.DataFrame(results).sort_values('accuracy_drop', ascending=False)
    return df


# ─────────────────────────────────────────────────────────────────
# 8. SUMMARY PRINT HELPER
# ─────────────────────────────────────────────────────────────────
def print_summary_table(title: str, results: dict):
    print(f"\n{'═'*55}")
    print(f"  {title}")
    print(f"{'─'*55}")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:<40} {v:.4f}")
        else:
            print(f"  {k:<40} {v}")
    print(f"{'═'*55}")
