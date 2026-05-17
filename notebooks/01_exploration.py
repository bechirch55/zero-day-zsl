"""
notebooks/01_exploration.py
Phase 1 — Exploratory Data Analysis (UNSW-NB15)

Covers ALL required spec items:
  ✅ Class distributions (binary + multi-class)
  ✅ Statistical summary with skewness / kurtosis
  ✅ Shapiro-Wilk normality tests
  ✅ Welch's t-tests (Normal vs Attack per feature)
  ✅ One-way ANOVA (across attack categories)
  ✅ Pearson + Spearman correlation heatmaps
  ✅ Boxplots per feature per attack category
  ✅ Feature distribution histograms
  ✅ Summary of findings

Run in Jupyter (nbconvert) or as a plain Python script.
"""

import os
import sys
import matplotlib
matplotlib.use('Agg')   # non-interactive backend — no Tk/GUI required
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import shapiro, ttest_ind, f_oneway, spearmanr
import warnings

warnings.filterwarnings('ignore')
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

# ─── Global config ────────────────────────────────────────────────
sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.figsize': (12, 6), 'font.size': 11})

RANDOM_SEED  = 42
FIGURES_DIR  = os.path.join(os.path.dirname(__file__), '..', 'reports', 'figures')
os.makedirs(FIGURES_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# STEP 1 — LOAD DATA
# ─────────────────────────────────────────────────────────────────
# Update paths for your environment:
#   Google Colab : '/content/UNSW_NB15_training-set.csv'
#   Local        : 'data/raw/UNSW_NB15_training-set.csv'
TRAIN_PATH = 'data/raw/UNSW_NB15_training-set.csv'
TEST_PATH  = 'data/raw/UNSW_NB15_testing-set.csv'

print("=" * 60)
print("  PHASE 1 — EXPLORATORY DATA ANALYSIS")
print("=" * 60)

train_df = pd.read_csv(TRAIN_PATH)
test_df  = pd.read_csv(TEST_PATH)

print(f"\nTraining set : {train_df.shape[0]:,} rows × {train_df.shape[1]} cols")
print(f"Testing  set : {test_df.shape[0]:,} rows × {test_df.shape[1]} cols")

print("\n─── Column dtypes ───")
print(train_df.dtypes.value_counts().to_string())

print("\n─── Missing values (training) ───")
miss = train_df.isnull().sum()
miss = miss[miss > 0]
if len(miss):
    print(miss.to_string())
else:
    print("  No missing values detected.")

# ─────────────────────────────────────────────────────────────────
# STEP 2 — CLASS DISTRIBUTIONS
# ─────────────────────────────────────────────────────────────────
print("\n─── Class Distributions ───")
print(train_df['label'].value_counts().to_string())
print()
print(train_df['attack_cat'].value_counts().to_string())

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Binary
label_counts = train_df['label'].value_counts()
bars = axes[0].bar(
    ['Normal (0)', 'Attack (1)'], label_counts.values,
    color=['steelblue', 'tomato'], edgecolor='white', width=0.5,
)
axes[0].set_title('Binary Label Distribution — Training Set', fontweight='bold')
axes[0].set_ylabel('Sample Count')
for bar, v in zip(bars, label_counts.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2, v + 300,
        f'{v:,}\n({v / len(train_df) * 100:.1f}%)',
        ha='center', fontweight='bold',
    )

# Multi-class
palette     = sns.color_palette('tab10', train_df['attack_cat'].nunique())
cat_counts  = train_df['attack_cat'].value_counts()
axes[1].barh(cat_counts.index, cat_counts.values, color=palette)
axes[1].set_title('Attack Category Distribution — Training Set', fontweight='bold')
axes[1].set_xlabel('Sample Count')
for i, v in enumerate(cat_counts.values):
    axes[1].text(v + 100, i, f'{v:,}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '01_class_distribution.png'), dpi=150, bbox_inches='tight')
# plt.show()  # disabled: using Agg backend (saves to file instead)
print("  → Figure saved: 01_class_distribution.png")

# ─────────────────────────────────────────────────────────────────
# STEP 3 — STATISTICAL SUMMARY
# ─────────────────────────────────────────────────────────────────
numeric_cols = train_df.select_dtypes(include=np.number).columns.tolist()
numeric_cols = [c for c in numeric_cols if c not in ['id', 'label']]

print(f"\n─── Statistical Summary ({len(numeric_cols)} numeric features) ───")
summary = train_df[numeric_cols].describe().T.round(3)
summary['skewness'] = train_df[numeric_cols].skew().round(3)
summary['kurtosis'] = train_df[numeric_cols].kurtosis().round(3)
# Flag highly skewed features
summary['highly_skewed'] = summary['skewness'].abs() > 2
print(summary.to_string())
print(f"\n  Highly skewed features (|skew| > 2): {summary['highly_skewed'].sum()}")

# ─────────────────────────────────────────────────────────────────
# STEP 4 — SHAPIRO-WILK NORMALITY TESTS
# ─────────────────────────────────────────────────────────────────
print("\n─── Shapiro-Wilk Normality Tests (n=500 subsample) ───")
SHAPIRO_N = 500  # Shapiro-Wilk unreliable on very large N
shapiro_rows = []

for col in numeric_cols[:25]:           # test top 25 features
    sample = train_df[col].dropna().sample(
        min(SHAPIRO_N, len(train_df)), random_state=RANDOM_SEED
    )
    stat, p = shapiro(sample)
    shapiro_rows.append({
        'feature':    col,
        'W':          round(stat, 4),
        'p_value':    round(p, 6),
        'normal_5%':  p > 0.05,
    })

shapiro_df = pd.DataFrame(shapiro_rows).set_index('feature')
print(shapiro_df.to_string())
print(
    f"\n  Approx. normally distributed : "
    f"{shapiro_df['normal_5%'].sum()} / {len(shapiro_df)}"
)

# ─────────────────────────────────────────────────────────────────
# STEP 5 — WELCH'S T-TESTS: Normal vs Attack
# ─────────────────────────────────────────────────────────────────
print("\n─── Welch's T-Tests: Normal (label=0) vs Attack (label=1) ───")
normal_df = train_df[train_df['label'] == 0]
attack_df = train_df[train_df['label'] == 1]

ttest_rows = []
for col in numeric_cols:
    a = normal_df[col].dropna().values
    b = attack_df[col].dropna().values
    if len(a) < 2 or len(b) < 2:
        continue
    t, p = ttest_ind(a, b, equal_var=False)   # Welch's t-test (no equal-variance assumption)
    ttest_rows.append({
        'feature':     col,
        't_statistic': round(t, 4),
        'p_value':     round(p, 8),
        'significant': p < 0.05,
        'mean_normal': round(float(np.mean(a)), 4),
        'mean_attack': round(float(np.mean(b)), 4),
    })

ttest_df = pd.DataFrame(ttest_rows).set_index('feature').sort_values('p_value')
sig = ttest_df[ttest_df['significant']]
print(f"  Significant features (p < 0.05): {len(sig)} / {len(ttest_df)}")
print("\n  Top 15 most discriminative features:")
print(sig.head(15).to_string())

# ─────────────────────────────────────────────────────────────────
# STEP 6 — ONE-WAY ANOVA: Across attack categories
# ─────────────────────────────────────────────────────────────────
print("\n─── One-Way ANOVA: feature means across attack categories ───")
categories  = train_df['attack_cat'].unique()
anova_rows  = []

for col in numeric_cols[:30]:
    groups = [
        train_df[train_df['attack_cat'] == cat][col].dropna().values
        for cat in categories
    ]
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        continue
    F, p = f_oneway(*groups)
    anova_rows.append({
        'feature':     col,
        'F_statistic': round(F, 4),
        'p_value':     round(p, 8),
        'significant': p < 0.05,
    })

anova_df = pd.DataFrame(anova_rows).set_index('feature').sort_values('p_value')
sig_anova = anova_df[anova_df['significant']]
print(f"  Significant (p < 0.05): {len(sig_anova)} / {len(anova_df)}")
print(anova_df.head(15).to_string())

# ─────────────────────────────────────────────────────────────────
# STEP 7 — PEARSON + SPEARMAN CORRELATION HEATMAPS
# ─────────────────────────────────────────────────────────────────
top_features = ttest_df.head(14).index.tolist()  # 14 most significant + label

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

pearson_corr  = train_df[top_features + ['label']].corr(method='pearson')
spearman_corr = train_df[top_features + ['label']].corr(method='spearman')

for ax, corr, method in zip(
    axes, [pearson_corr, spearman_corr], ['Pearson', 'Spearman']
):
    sns.heatmap(
        corr, annot=True, fmt='.2f', cmap='coolwarm',
        linewidths=0.4, ax=ax, cbar_kws={'shrink': 0.8},
        vmin=-1, vmax=1,
    )
    ax.set_title(f'{method} Correlation — Top 14 Features + Label',
                 fontweight='bold', fontsize=13)
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)

plt.suptitle('Pearson vs Spearman Correlation Analysis', fontsize=15, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '02_correlation_analysis.png'), dpi=150, bbox_inches='tight')
# plt.show()  # disabled: using Agg backend (saves to file instead)
print("  → Figure saved: 02_correlation_analysis.png")

# ─────────────────────────────────────────────────────────────────
# STEP 8 — BOXPLOTS: Top features by attack category
# ─────────────────────────────────────────────────────────────────
top6 = ttest_df.head(6).index.tolist()

fig, axes = plt.subplots(2, 3, figsize=(20, 11))
axes = axes.flatten()

for i, col in enumerate(top6):
    plot_data  = train_df[[col, 'attack_cat']].copy()
    q99        = plot_data[col].quantile(0.99)   # clip extreme outliers for visibility
    plot_data[col] = plot_data[col].clip(upper=q99)

    sns.boxplot(
        data=plot_data, x='attack_cat', y=col,
        palette='tab10', ax=axes[i], linewidth=1.2,
    )
    axes[i].set_title(f'{col}  (99th pct clipped)', fontweight='bold')
    axes[i].set_xlabel('')
    axes[i].tick_params(axis='x', rotation=45)

plt.suptitle(
    'Feature Distributions by Attack Category',
    fontsize=15, fontweight='bold', y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '03_boxplots_by_category.png'), dpi=150, bbox_inches='tight')
# plt.show()  # disabled: using Agg backend (saves to file instead)
print("  → Figure saved: 03_boxplots_by_category.png")

# ─────────────────────────────────────────────────────────────────
# STEP 9 — FEATURE DISTRIBUTION HISTOGRAMS
# ─────────────────────────────────────────────────────────────────
top4 = ttest_df.head(4).index.tolist()

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
axes = axes.flatten()

for i, col in enumerate(top4):
    for label_val, label_name, color in [
        (0, 'Normal', 'steelblue'),
        (1, 'Attack', 'tomato'),
    ]:
        data = train_df[train_df['label'] == label_val][col].clip(
            lower=train_df[col].quantile(0.01),
            upper=train_df[col].quantile(0.99),
        )
        axes[i].hist(data, bins=50, alpha=0.5, color=color,
                     label=label_name, density=True)
    axes[i].set_title(f'Distribution of {col}', fontweight='bold')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Density')
    axes[i].legend()

plt.suptitle('Feature Distributions: Normal vs Attack', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, '04_feature_distributions.png'), dpi=150, bbox_inches='tight')
# plt.show()  # disabled: using Agg backend (saves to file instead)
print("  → Figure saved: 04_feature_distributions.png")

# ─────────────────────────────────────────────────────────────────
# STEP 10 — SUMMARY OF FINDINGS
# ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  EXPLORATORY ANALYSIS — KEY FINDINGS")
print("=" * 60)
print(f"\n  Dataset size          : {len(train_df):,} training / {len(test_df):,} testing samples")
print(f"  Features              : {len(numeric_cols)} numeric + 3 categorical")

pct_normal = label_counts.get(0, 0) / len(train_df) * 100
pct_attack = label_counts.get(1, 0) / len(train_df) * 100
print(f"  Class balance         : Normal={pct_normal:.1f}%  Attack={pct_attack:.1f}%  (imbalanced)")

print(f"  Highly skewed feat.   : {summary['highly_skewed'].sum()} / {len(numeric_cols)}")
print(f"  Normally distributed  : {shapiro_df['normal_5%'].sum()} / {len(shapiro_df)} sampled")
print(f"  Significant t-tests   : {len(sig)} / {len(ttest_df)} features distinguish Normal vs Attack")
print(f"  Significant ANOVA     : {len(sig_anova)} / {len(anova_df)} features differ across categories")

top3_features = ttest_df.head(3).index.tolist()
print(f"\n  Top 3 discriminative features:")
for f in top3_features:
    row = ttest_df.loc[f]
    print(f"    {f:<25} p={row['p_value']:.2e}  "
          f"mean(normal)={row['mean_normal']:.3f}  "
          f"mean(attack)={row['mean_attack']:.3f}")

print("\n  Recommendation: Use non-parametric scaling (RobustScaler) for")
print("  highly skewed features. Consider log1p transforms for byte features.")
print("\n✅ Phase 1 complete. Figures saved to reports/figures/")
