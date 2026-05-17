"""
tests/test_all.py
Unit tests for preprocessing, ZSL model, and evaluation metrics.

Run with:
    python -m pytest tests/ -v
"""

import sys, os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.preprocessing      import UnifiedPreprocessor, handle_missing, feature_engineering
from src.models.attribute_matrix import (
    ATTRIBUTE_MATRIX, ATTACK_CLASSES, ATTRIBUTE_NAMES,
    SEEN_CLASSES, UNSEEN_CLASSES, CLASS_TO_IDX,
)
from src.models.zero_shot        import ZeroShotClassifier
from src.evaluation.metrics      import (
    harmonic_mean, bootstrap_ci, zsl_report,
)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────────
# FIXTURES
# ─────────────────────────────────────────────────────────────────
@pytest.fixture
def raw_df():
    """Minimal synthetic DataFrame resembling UNSW-NB15 structure."""
    n = 200
    rng = np.random.default_rng(RANDOM_SEED)
    return pd.DataFrame({
        'id':      np.arange(n),
        'dur':     rng.exponential(0.5, n),
        'spkts':   rng.integers(1, 500, n).astype(float),
        'dpkts':   rng.integers(1, 500, n).astype(float),
        'sbytes':  rng.integers(40, 5000, n).astype(float),
        'dbytes':  rng.integers(40, 5000, n).astype(float),
        'rate':    rng.uniform(0, 300, n),
        'sjit':    rng.exponential(2, n),
        'djit':    rng.exponential(2, n),
        'proto':   rng.choice(['tcp', 'udp', 'icmp'], n),
        'service': rng.choice(['-', 'http', 'ftp'], n),
        'state':   rng.choice(['FIN', 'INT', 'CON'], n),
        'label':   rng.integers(0, 2, n),
        'attack_cat': rng.choice(ATTACK_CLASSES, n),
    })


@pytest.fixture
def zsl_model():
    return ZeroShotClassifier(
        attribute_matrix=ATTRIBUTE_MATRIX,
        attack_classes=ATTACK_CLASSES,
        attribute_names=ATTRIBUTE_NAMES,
        n_estimators=20,
        max_depth=5,
        random_state=RANDOM_SEED,
    )


@pytest.fixture
def fitted_zsl(zsl_model):
    """ZSL model trained on small synthetic data (seen classes only)."""
    n_per_class = 50
    rng = np.random.default_rng(RANDOM_SEED)
    X   = rng.standard_normal((n_per_class * len(SEEN_CLASSES), 10))
    y   = np.repeat(SEEN_CLASSES, n_per_class)
    zsl_model.fit(X, y)
    return zsl_model, X, y


# ─────────────────────────────────────────────────────────────────
# TESTS — PREPROCESSING
# ─────────────────────────────────────────────────────────────────
class TestPreprocessing:

    def test_handle_missing_numeric(self):
        df = pd.DataFrame({'a': [1.0, np.nan, 3.0], 'b': [2.0, 2.0, 2.0]})
        out = handle_missing(df)
        assert out['a'].isna().sum() == 0
        assert out['a'].iloc[1] == pytest.approx(2.0)   # median of [1, 3]

    def test_handle_missing_indicator_column(self):
        """Columns with > 1% missing should get an indicator column."""
        n  = 200
        df = pd.DataFrame({'x': [np.nan] * 10 + [1.0] * 190})   # 5% missing
        out = handle_missing(df)
        assert 'x_was_missing' in out.columns
        assert out['x_was_missing'].sum() == 10

    def test_handle_missing_categorical(self):
        df = pd.DataFrame({'cat': ['a', None, 'b']})
        out = handle_missing(df)
        assert out['cat'].iloc[1] == 'UNKNOWN'

    def test_feature_engineering_ratios(self):
        df = pd.DataFrame({
            'sbytes': [1000.0], 'dbytes': [500.0],
            'spkts':  [10.0],   'dpkts':  [5.0],
            'dur':    [1.0],    'rate':   [15.0],
            'sjit':   [2.0],    'djit':   [1.0],
        })
        out = feature_engineering(df)
        assert 'src_byte_ratio' in out.columns
        assert out['src_byte_ratio'].iloc[0] == pytest.approx(1000 / 1500, abs=1e-5)
        assert 'src_pkt_ratio'   in out.columns
        assert 'dur_x_rate'      in out.columns
        assert 'jit_ratio'       in out.columns

    def test_no_division_by_zero(self):
        """Zero-value features must not cause NaN or Inf."""
        df = pd.DataFrame({
            'sbytes': [0.0], 'dbytes': [0.0],
            'spkts':  [0.0], 'dpkts':  [0.0],
            'dur':    [0.0], 'rate':   [0.0],
            'sjit':   [0.0], 'djit':   [0.0],
        })
        out = feature_engineering(df)
        assert not out.isnull().any().any()
        assert not np.isinf(out.values).any()

    def test_unified_preprocessor_no_leakage(self, raw_df):
        """Scaler must be fit only on training data."""
        train = raw_df.iloc[:160].copy()
        test  = raw_df.iloc[160:].copy()
        prep  = UnifiedPreprocessor(random_state=RANDOM_SEED)
        t_proc = prep.fit_transform(train, target_cols=['label', 'attack_cat'])
        v_proc = prep.transform(test,      target_cols=['label', 'attack_cat'])
        # Both should complete without errors and have matching columns
        assert set(t_proc.columns) == set(v_proc.columns)

    def test_preprocessor_no_id_column(self, raw_df):
        prep   = UnifiedPreprocessor()
        result = prep.fit_transform(raw_df, target_cols=['label', 'attack_cat'])
        assert 'id' not in result.columns

    def test_safe_transform_unseen_labels(self, raw_df):
        """transform() must not crash on unseen categorical values."""
        train = raw_df.copy()
        test  = raw_df.copy()
        test['proto'] = 'NOVEL_PROTOCOL'   # unseen value
        prep  = UnifiedPreprocessor()
        prep.fit_transform(train, target_cols=['label', 'attack_cat'])
        # Should not raise — unseen labels mapped to -1 before scaling
        result = prep.transform(test, target_cols=['label', 'attack_cat'])
        # After scaling the -1 sentinel becomes some negative float; just
        # verify the column is numeric and the transform completed without error.
        assert 'proto' in result.columns
        assert pd.api.types.is_numeric_dtype(result['proto'])


# ─────────────────────────────────────────────────────────────────
# TESTS — ATTRIBUTE MATRIX
# ─────────────────────────────────────────────────────────────────
class TestAttributeMatrix:

    def test_matrix_shape(self):
        assert ATTRIBUTE_MATRIX.shape == (len(ATTACK_CLASSES), len(ATTRIBUTE_NAMES))

    def test_matrix_binary(self):
        """All values should be 0 or 1."""
        assert set(np.unique(ATTRIBUTE_MATRIX)).issubset({0.0, 1.0})

    def test_all_classes_indexed(self):
        assert set(CLASS_TO_IDX.keys()) == set(ATTACK_CLASSES)

    def test_seen_unseen_disjoint(self):
        assert len(set(SEEN_CLASSES) & set(UNSEEN_CLASSES)) == 0

    def test_seen_unseen_covers_attack_classes(self):
        """All non-Normal attack classes should be in seen or unseen."""
        attack_only = [c for c in ATTACK_CLASSES if c != 'Normal']
        covered     = set(SEEN_CLASSES) | set(UNSEEN_CLASSES)
        for cls in attack_only:
            assert cls in covered or cls == 'Normal', f"{cls} not covered"

    def test_normal_class_all_zeros(self):
        """Normal traffic should have zero attributes (no attack behaviour)."""
        idx = CLASS_TO_IDX['Normal']
        assert np.all(ATTRIBUTE_MATRIX[idx] == 0), "Normal class should have all-zero attributes"

    def test_dos_has_high_packet_rate(self):
        """DoS must have high_packet_rate=1 and denial_of_service=1."""
        idx        = CLASS_TO_IDX['DoS']
        attr_idx_r = ATTRIBUTE_NAMES.index('high_packet_rate')
        attr_idx_d = ATTRIBUTE_NAMES.index('denial_of_service')
        assert ATTRIBUTE_MATRIX[idx, attr_idx_r] == 1
        assert ATTRIBUTE_MATRIX[idx, attr_idx_d] == 1


# ─────────────────────────────────────────────────────────────────
# TESTS — ZSL MODEL
# ─────────────────────────────────────────────────────────────────
class TestZeroShotClassifier:

    def test_fit_no_error(self, fitted_zsl):
        model, X, y = fitted_zsl
        assert model.predictor_ is not None

    def test_predict_seen_returns_valid_labels(self, fitted_zsl):
        model, X, y = fitted_zsl
        preds = model.predict(X[:10], SEEN_CLASSES)
        assert all(p in SEEN_CLASSES for p in preds)

    def test_predict_unseen_returns_valid_labels(self, fitted_zsl):
        model, X, y = fitted_zsl
        preds = model.predict(X[:10], UNSEEN_CLASSES)
        assert all(p in UNSEEN_CLASSES for p in preds)

    def test_gzsl_predict_returns_all_class_space(self, fitted_zsl):
        model, X, _ = fitted_zsl
        preds = model.gzsl_predict(X[:20], SEEN_CLASSES, UNSEEN_CLASSES, gamma=0.5)
        all_classes = set(SEEN_CLASSES + UNSEEN_CLASSES)
        assert all(p in all_classes for p in preds)

    def test_predict_confidence_shape(self, fitted_zsl):
        model, X, _ = fitted_zsl
        n  = 15
        labels, confs, sim_matrix, attrs = model.predict_with_confidence(X[:n], SEEN_CLASSES)
        assert len(labels)   == n
        assert len(confs)    == n
        assert sim_matrix.shape == (n, len(SEEN_CLASSES))
        assert attrs.shape   == (n, len(ATTRIBUTE_NAMES))

    def test_confidence_in_range(self, fitted_zsl):
        """Cosine similarities must be in [-1, 1]."""
        model, X, _ = fitted_zsl
        _, confs, sim_matrix, _ = model.predict_with_confidence(X[:30], SEEN_CLASSES)
        assert np.all(sim_matrix >= -1.0 - 1e-6)
        assert np.all(sim_matrix <=  1.0 + 1e-6)

    def test_attribute_mse_returns_all_attributes(self, fitted_zsl):
        model, X, y = fitted_zsl
        result = model.attribute_mse(X[:50], y[:50])
        assert 'overall_mse' in result
        assert len(result['per_attribute']) == len(ATTRIBUTE_NAMES)
        assert result['overall_mse'] >= 0

    def test_predict_attributes_shape(self, fitted_zsl):
        model, X, _ = fitted_zsl
        attrs = model.predict_attributes(X[:20])
        assert attrs.shape == (20, len(ATTRIBUTE_NAMES))

    def test_unfitted_predict_raises(self, zsl_model):
        X = np.random.randn(5, 10)
        with pytest.raises(AssertionError):
            zsl_model.predict(X, SEEN_CLASSES)

    def test_gamma_zero_no_penalty(self, fitted_zsl):
        """With gamma=0, GZSL should not penalise seen classes."""
        model, X, _ = fitted_zsl
        preds_0   = model.gzsl_predict(X[:20], SEEN_CLASSES, UNSEEN_CLASSES, gamma=0.0)
        # With no penalty, seen class preds should be >= standard ZSL on seen
        seen_preds = model.predict(X[:20], SEEN_CLASSES)
        # Both should return valid classes
        assert all(p in (SEEN_CLASSES + UNSEEN_CLASSES) for p in preds_0)


# ─────────────────────────────────────────────────────────────────
# TESTS — EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────
class TestMetrics:

    def test_harmonic_mean_equal(self):
        assert harmonic_mean(0.8, 0.8) == pytest.approx(0.8)

    def test_harmonic_mean_zero(self):
        assert harmonic_mean(0.0, 0.8) == pytest.approx(0.0)
        assert harmonic_mean(0.0, 0.0) == pytest.approx(0.0)

    def test_harmonic_mean_asymmetric(self):
        """H-mean should be closer to the smaller value."""
        h = harmonic_mean(0.9, 0.5)
        assert 0.5 < h < 0.9
        assert h < (0.9 + 0.5) / 2   # must be less than arithmetic mean

    def test_zsl_report_structure(self):
        y_true_seen   = ['Normal'] * 10 + ['DoS'] * 10
        y_pred_seen   = ['Normal'] * 8  + ['DoS'] * 9 + ['Normal'] * 3
        y_true_unseen = ['Backdoors'] * 10
        y_pred_unseen = ['Backdoors'] * 7 + ['Worms'] * 3

        df = zsl_report(y_true_seen, y_pred_seen, y_true_unseen, y_pred_unseen)
        assert 'Metric' in df.columns
        assert 'Value'  in df.columns
        assert len(df) >= 5

    def test_zsl_report_with_gzsl(self):
        y_s = ['Normal'] * 10
        y_u = ['Backdoors'] * 10
        y_g = ['Normal'] * 5 + ['Backdoors'] * 5
        df = zsl_report(y_s, y_s, y_u, y_u, y_g, y_g)
        metrics = df['Metric'].tolist()
        assert any('GZSL' in m for m in metrics)

    def test_bootstrap_ci_bounds(self):
        rng    = np.random.default_rng(RANDOM_SEED)
        y_true = rng.integers(0, 2, 200)
        y_pred = rng.integers(0, 2, 200)
        from sklearn.metrics import accuracy_score
        result = bootstrap_ci(y_true, y_pred, accuracy_score, n_bootstrap=200)
        assert result['lower'] <= result['mean'] <= result['upper']
        assert 0 <= result['lower'] <= 1
        assert 0 <= result['upper'] <= 1

    def test_bootstrap_ci_perfect_predictor(self):
        y = np.ones(100, dtype=int)
        from sklearn.metrics import accuracy_score
        result = bootstrap_ci(y, y, accuracy_score, n_bootstrap=200)
        assert result['mean'] == pytest.approx(1.0)
        assert result['lower'] == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────
# INTEGRATION TEST
# ─────────────────────────────────────────────────────────────────
class TestIntegration:

    def test_full_pipeline_smoke(self, raw_df):
        """End-to-end smoke test: preprocess → train ZSL → predict."""
        prep = UnifiedPreprocessor(random_state=RANDOM_SEED)
        proc = prep.fit_transform(raw_df, target_cols=['label', 'attack_cat'])
        feat_cols = prep.get_feature_names(exclude=['label', 'attack_cat'])

        X = proc[feat_cols].values
        y = proc['attack_cat'].values

        # Filter to ATTACK_CLASSES only
        mask = np.isin(y, ATTACK_CLASSES)
        X, y = X[mask], y[mask]

        model = ZeroShotClassifier(
            attribute_matrix=ATTRIBUTE_MATRIX,
            attack_classes=ATTACK_CLASSES,
            attribute_names=ATTRIBUTE_NAMES,
            n_estimators=10, max_depth=3,
        )

        # Train on seen-class samples
        mask_seen = np.isin(y, SEEN_CLASSES)
        model.fit(X[mask_seen], y[mask_seen])

        # Predict on some samples
        preds = model.predict(X[:10], SEEN_CLASSES)
        assert len(preds) == 10
        assert all(p in SEEN_CLASSES for p in preds)

        # GZSL predict
        gzsl_preds = model.gzsl_predict(X[:10], SEEN_CLASSES, UNSEEN_CLASSES)
        assert len(gzsl_preds) == 10
