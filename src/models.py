"""
CampusPe AI/ML Internship Technical Assessment
Model Architectures Module

Implements:
1. Baseline Heuristic Matcher
2. Regularized Logistic & Ridge Model
3. Random Forest Ensemble
4. Gradient Boosted Decision Trees
5. Multi-Layer Perceptron (MLP Neural Network)
"""

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from typing import Dict, Tuple, Any

CLASS_NAMES = ["Unsuitable", "Partially Suitable", "Suitable"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}


class BaselineHeuristicMatcher:
    """
    Rule-based and TF-IDF baseline model for candidate-job matching.
    Uses hardcoded heuristic weights without trained parameter optimization.
    """
    def __init__(self):
        self.name = "Baseline Heuristic (TF-IDF + Rules)"

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        # Heuristics require no learning
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # Feature indices in raw matrix:
        # 0: skill_overlap_ratio
        # 2: missing_mandatory_count
        # 5: exp_delta
        # 10: tfidf_cosine_similarity
        # 13: keyword_stuffing_ratio
        
        preds_score = []
        preds_class = []
        
        for row in X:
            skill_ov = row[0]
            missing_mand = row[2]
            exp_delta = row[5]
            tfidf_sim = row[10]
            stuffing = row[13]
            
            # Simple linear heuristic
            raw_score = (
                40.0 * skill_ov +
                35.0 * tfidf_sim +
                10.0 * min(2.0, max(-2.0, exp_delta / 2.0)) -
                15.0 * min(3.0, missing_mand) -
                25.0 * stuffing
            )
            score = float(np.clip(raw_score, 0.0, 100.0))
            
            if score >= 75:
                pred_c = 2  # Suitable
            elif score >= 50:
                pred_c = 1  # Partially Suitable
            else:
                pred_c = 0  # Unsuitable
                
            preds_score.append(score)
            preds_class.append(pred_c)
            
        return np.array(preds_class), np.array(preds_score)


class LogisticRegressionModel:
    """
    Model 1: L2-Regularized Logistic Regression with Calibrated Probabilities + Ridge Regressor.
    Interpretable linear benchmark.
    """
    def __init__(self, C: float = 1.0):
        self.name = "Logistic Regression (L2 Regularized)"
        self.clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
        self.reg = Ridge(alpha=1.0, random_state=42)

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds_class = self.clf.predict(X)
        preds_score = np.clip(self.reg.predict(X), 0.0, 100.0)
        return preds_class, preds_score

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)


class RandomForestModel:
    """
    Model 2: Random Forest Ensemble (100 trees).
    Captures non-linear thresholds and feature cross-products.
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = 8):
        self.name = "Random Forest Ensemble"
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42, class_weight="balanced"
        )
        self.reg = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds_class = self.clf.predict(X)
        preds_score = np.clip(self.reg.predict(X), 0.0, 100.0)
        return preds_class, preds_score

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)


class GradientBoostingModel:
    """
    Model 3: Gradient Boosted Decision Trees.
    Iteratively minimizes gradient loss for sharp decision boundaries.
    """
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.08, max_depth: int = 4):
        self.name = "Gradient Boosted Trees (Champion)"
        self.clf = GradientBoostingClassifier(
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=42
        )
        self.reg = GradientBoostingRegressor(
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=42
        )

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds_class = self.clf.predict(X)
        preds_score = np.clip(self.reg.predict(X), 0.0, 100.0)
        return preds_class, preds_score

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)


class MLPNeuralNetworkModel:
    """
    Model 4: Deep Multi-Layer Perceptron (Neural Network).
    Uses non-linear ReLU activations and L2 regularization (weight decay).
    """
    def __init__(self, hidden_layer_sizes=(64, 32), alpha: float = 0.01):
        self.name = "Multi-Layer Perceptron (Neural Net)"
        self.clf = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            alpha=alpha,
            max_iter=500,
            random_state=42,
            early_stopping=True
        )
        self.reg = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            alpha=alpha,
            max_iter=500,
            random_state=42,
            early_stopping=True
        )

    def fit(self, X: np.ndarray, y_class: np.ndarray, y_score: np.ndarray):
        self.clf.fit(X, y_class)
        self.reg.fit(X, y_score)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        preds_class = self.clf.predict(X)
        preds_score = np.clip(self.reg.predict(X), 0.0, 100.0)
        return preds_class, preds_score

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)
