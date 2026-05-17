"""
src/models/zero_shot.py
Zero-Shot Learning classifier for network attack detection.

Architecture:
  1. Attribute Predictor  — maps network features → semantic attribute vector
  2. Nearest-Prototype    — classifies by cosine similarity to class attribute prototypes

Supports:
  - Standard ZSL  (predict only among candidate classes)
  - Generalized ZSL / GZSL  (predict among all classes simultaneously)
  - Optuna hyperparameter optimisation
  - Per-sample confidence scores
"""

import numpy as np
from sklearn.multioutput import MultiOutputRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
import optuna
import joblib
import warnings
warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)


class ZeroShotClassifier:
    def __init__(
        self,
        attribute_matrix: np.ndarray,
        attack_classes: list,
        attribute_names: list,
        n_estimators: int = 100,
        max_depth: int    = 15,
        random_state: int = 42,
    ):
        self.attribute_matrix = attribute_matrix
        self.attack_classes   = attack_classes
        self.attribute_names  = attribute_names
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.random_state     = random_state
        self.predictor_       = None
        self._class_to_idx    = {c: i for i, c in enumerate(attack_classes)}

    def _labels_to_attrs(self, class_labels) -> np.ndarray:
        return np.array([
            self.attribute_matrix[self._class_to_idx[c]] for c in class_labels
        ])

    def _build_predictor(self, n_estimators=None, max_depth=None) -> MultiOutputRegressor:
        return MultiOutputRegressor(
            RandomForestRegressor(
                n_estimators=n_estimators or self.n_estimators,
                max_depth=max_depth or self.max_depth,
                random_state=self.random_state,
                n_jobs=-1,
            )
        )

    def fit(self, X: np.ndarray, class_labels) -> 'ZeroShotClassifier':
        y_attrs = self._labels_to_attrs(class_labels)
        self.predictor_ = self._build_predictor()
        self.predictor_.fit(X, y_attrs)
        return self

    def predict_attributes(self, X: np.ndarray) -> np.ndarray:
        assert self.predictor_ is not None, "Call fit() first."
        return self.predictor_.predict(X)

    def predict(self, X: np.ndarray, candidate_classes: list) -> np.ndarray:
        pred_attrs = self.predict_attributes(X)
        cand_idxs  = [self._class_to_idx[c] for c in candidate_classes]
        cand_attrs = self.attribute_matrix[cand_idxs]
        sims       = cosine_similarity(pred_attrs, cand_attrs)
        best       = np.argmax(sims, axis=1)
        return np.array([candidate_classes[i] for i in best])

    def predict_with_confidence(self, X: np.ndarray, candidate_classes: list):
        pred_attrs = self.predict_attributes(X)
        cand_idxs  = [self._class_to_idx[c] for c in candidate_classes]
        cand_attrs = self.attribute_matrix[cand_idxs]
        sim_matrix = cosine_similarity(pred_attrs, cand_attrs)
        best       = np.argmax(sim_matrix, axis=1)
        labels     = np.array([candidate_classes[i] for i in best])
        confidences = sim_matrix[np.arange(len(sim_matrix)), best]
        return labels, confidences, sim_matrix, pred_attrs

    def gzsl_predict(self, X: np.ndarray,
                     seen_classes: list,
                     unseen_classes: list,
                     gamma: float = 0.5) -> np.ndarray:
        pred_attrs  = self.predict_attributes(X)
        all_classes = seen_classes + unseen_classes
        all_idxs    = [self._class_to_idx[c] for c in all_classes]
        all_attrs   = self.attribute_matrix[all_idxs]
        sims        = cosine_similarity(pred_attrs, all_attrs)
        n_seen = len(seen_classes)
        sims[:, :n_seen] *= (1.0 - gamma)
        best = np.argmax(sims, axis=1)
        return np.array([all_classes[i] for i in best])

    def attribute_mse(self, X: np.ndarray, class_labels) -> dict:
        y_true = self._labels_to_attrs(class_labels)
        y_pred = self.predict_attributes(X)
        overall  = mean_squared_error(y_true, y_pred)
        per_attr = mean_squared_error(y_true, y_pred, multioutput='raw_values')
        return {
            'overall_mse': float(overall),
            'per_attribute': dict(zip(self.attribute_names, per_attr.tolist())),
        }

    def tune(
        self,
        X_train, labels_train,
        X_val,   labels_val,
        candidate_classes: list,
        n_trials: int = 15,
        trial_timeout: int = 60,
    ) -> dict:
        """
        Bayesian HP search via Optuna.
        Trials run on a 10K SUBSAMPLE for speed (~10-20s/trial).
        Final model is refit on the full training set with best params.
        """
        import time

        # Subsample training data for Optuna trials only
        rng = np.random.default_rng(self.random_state)
        n_tune   = min(10_000, len(X_train))
        tune_idx = rng.choice(len(X_train), size=n_tune, replace=False)
        X_tune       = X_train[tune_idx]
        labels_tune  = np.array(labels_train)[tune_idx]
        y_tune_attrs = self._labels_to_attrs(labels_tune)

        y_val_attrs = self._labels_to_attrs(labels_val)
        cand_idxs   = [self._class_to_idx[c] for c in candidate_classes]
        cand_attrs  = self.attribute_matrix[cand_idxs]

        completed = [0]

        def objective(trial):
            n_est  = trial.suggest_int('n_estimators',    50, 150, step=50)
            depth  = trial.suggest_int('max_depth',        5,  15, step=5)
            min_sl = trial.suggest_int('min_samples_leaf', 4,  10)

            t0 = time.time()
            print(f"    Trial {completed[0]+1:>2} starting | "
                  f"n_est={n_est} depth={depth} min_sl={min_sl}", flush=True)

            clf = MultiOutputRegressor(
                RandomForestRegressor(
                    n_estimators=n_est,
                    max_depth=depth,
                    min_samples_leaf=min_sl,
                    random_state=self.random_state,
                    n_jobs=-1,
                ),
                n_jobs=-1,
            )
            clf.fit(X_tune, y_tune_attrs)  # subsample only

            elapsed = time.time() - t0
            if elapsed > trial_timeout:
                raise optuna.exceptions.TrialPruned()

            pred_attrs = clf.predict(X_val)
            sims  = cosine_similarity(pred_attrs, cand_attrs)
            preds = np.array([candidate_classes[i] for i in np.argmax(sims, axis=1)])
            acc   = accuracy_score(labels_val, preds)

            completed[0] += 1
            print(f"    Trial {completed[0]:>2} done  | acc={acc:.4f} | {elapsed:.1f}s",
                  flush=True)
            return acc

        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=n_trials, n_jobs=1,
                       show_progress_bar=False)

        best = study.best_params
        self.n_estimators = best['n_estimators']
        self.max_depth    = best['max_depth']

        print(f"\n  Optuna best params : {best}")
        print(f"  Best val accuracy  : {study.best_value:.4f}")
        print("  Refitting on full training data...", flush=True)
        self.fit(X_train, labels_train)
        print("  Refit complete.", flush=True)

        return {**best, 'best_accuracy': study.best_value}

    def save(self, path: str):
        joblib.dump(self, path)
        print(f"  Model saved → {path}")

    @staticmethod
    def load(path: str) -> 'ZeroShotClassifier':
        return joblib.load(path)
