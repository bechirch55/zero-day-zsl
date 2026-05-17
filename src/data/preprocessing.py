"""
src/data/preprocessing.py
Unified, leakage-free preprocessing pipeline for UNSW-NB15.
Handles: missing values, feature engineering, encoding, scaling.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

CATEGORICAL_COLS = ['proto', 'service', 'state']
BASE_DROP_COLS   = ['id']
RANDOM_SEED      = 42


# ─────────────────────────────────────────────────────────────────
# 1. MISSING VALUE HANDLER
# ─────────────────────────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute numeric missing values with median.
    Add binary missingness indicator columns for features with > 1% missing.
    Fill categorical NaN with 'UNKNOWN'.
    """
    df = df.copy()
    for col in df.columns:
        n_miss = df[col].isna().sum()
        if n_miss == 0:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            if n_miss / len(df) > 0.01:
                df[f'{col}_was_missing'] = df[col].isna().astype(int)
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna('UNKNOWN')
    return df


# ─────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-relevant interaction and ratio features.
    All additions are safe (no division by zero).
    """
    df = df.copy()
    eps = 1e-9  # avoid division by zero

    # Byte ratio: what fraction of traffic is source-originated?
    if 'sbytes' in df.columns and 'dbytes' in df.columns:
        total_bytes = df['sbytes'] + df['dbytes']
        df['src_byte_ratio'] = df['sbytes'] / (total_bytes + eps)

    # Packet ratio
    if 'spkts' in df.columns and 'dpkts' in df.columns:
        total_pkts = df['spkts'] + df['dpkts']
        df['src_pkt_ratio'] = df['spkts'] / (total_pkts + eps)

    # Duration × rate interaction
    if 'dur' in df.columns and 'rate' in df.columns:
        df['dur_x_rate'] = df['dur'] * df['rate']

    # Average bytes per packet (source and destination)
    if 'sbytes' in df.columns and 'spkts' in df.columns:
        df['avg_bytes_per_spkt'] = df['sbytes'] / (df['spkts'] + eps)
    if 'dbytes' in df.columns and 'dpkts' in df.columns:
        df['avg_bytes_per_dpkt'] = df['dbytes'] / (df['dpkts'] + eps)

    # Jitter ratio
    if 'sjit' in df.columns and 'djit' in df.columns:
        df['jit_ratio'] = df['sjit'] / (df['djit'] + eps)

    # Connection load (bytes per second)
    if 'sbytes' in df.columns and 'dur' in df.columns:
        df['src_load_bps'] = df['sbytes'] / (df['dur'] + eps)

    return df


# ─────────────────────────────────────────────────────────────────
# 3. UNIFIED PREPROCESSOR CLASS
# ─────────────────────────────────────────────────────────────────
class UnifiedPreprocessor:
    """
    Fit once on training data → transform train and test consistently.
    Prevents data leakage: scaler and encoders are always fit on training data only.

    Usage:
        prep = UnifiedPreprocessor()
        X_train = prep.fit_transform(train_df, target_col='label')
        X_test  = prep.transform(test_df)
    """

    def __init__(self, categorical_cols: list = None, random_state: int = RANDOM_SEED):
        self.categorical_cols = categorical_cols or CATEGORICAL_COLS
        self.random_state     = random_state
        self.encoders_        = {}
        self.scaler_          = StandardScaler()
        self.feature_names_   = None
        self._fitted          = False

    # ------------------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame,
                      drop_cols: list = None,
                      target_cols: list = None) -> pd.DataFrame:
        """
        Apply full pipeline and FIT all transformers on this data.

        Parameters
        ----------
        df         : Raw input DataFrame
        drop_cols  : Extra columns to remove (e.g. ['id'])
        target_cols: Target/label columns to exclude from scaling
                     (e.g. ['label', 'attack_cat'])
        Returns
        -------
        Transformed DataFrame (targets retained as-is)
        """
        drop_cols   = drop_cols   or BASE_DROP_COLS
        target_cols = target_cols or []

        df = handle_missing(df.copy())
        df = feature_engineering(df)
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # Fit & encode categoricals
        for col in self.categorical_cols:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.encoders_[col] = le

        # Determine numeric columns to scale (exclude targets)
        num_cols = df.select_dtypes(include=np.number).columns.tolist()
        num_cols = [c for c in num_cols if c not in target_cols]

        df[num_cols] = self.scaler_.fit_transform(df[num_cols])
        self.feature_names_ = num_cols
        self._fitted = True
        return df

    # ------------------------------------------------------------------
    def transform(self, df: pd.DataFrame,
                  drop_cols: list = None,
                  target_cols: list = None) -> pd.DataFrame:
        """Apply the already-fitted pipeline to new data."""
        assert self._fitted, "Call fit_transform before transform."
        drop_cols   = drop_cols   or BASE_DROP_COLS
        target_cols = target_cols or []

        df = handle_missing(df.copy())
        df = feature_engineering(df)
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        for col in self.categorical_cols:
            if col in df.columns:
                le = self.encoders_[col]
                df[col] = df[col].astype(str).map(
                    lambda x, le=le: (
                        le.transform([x])[0] if x in le.classes_ else -1
                    )
                )

        # Only scale columns seen during fit (handles column mismatches gracefully)
        num_cols = [c for c in self.feature_names_ if c in df.columns and c not in target_cols]
        df[num_cols] = self.scaler_.transform(df[num_cols])
        return df

    # ------------------------------------------------------------------
    def get_feature_names(self, exclude: list = None) -> list:
        """Return feature names after preprocessing, excluding target columns."""
        exclude = exclude or []
        return [f for f in self.feature_names_ if f not in exclude]
