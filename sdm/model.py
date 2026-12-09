"""Etapa II - Modelagem.

``MaxEntLike`` aproxima o MaxEnt: uma regressão logística com penalidade L1
sobre as mesmas classes de feature (linear, quadrática, hinge), contrastando
presenças com background. Essa equivalência é conhecida (Fithian & Hastie
2013, Renner & Warton 2013). O ``regularization_multiplier`` faz o papel do
"regularization multiplier" do MaxEnt: maior -> modelo mais simples, mais
sobreprevisão; menor -> mais complexo, risco de overfitting.

Para resultados publicáveis, trocar por um MaxEnt de verdade (pacote
``elapid`` em Python, ou maxent.jar/ENMeval). A interface fit/predict é a
mesma para facilitar a troca.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


class FeatureBuilder:
    def __init__(self, classes: str = "lqh", n_hinges: int = 10):
        self.classes = classes
        self.n_hinges = n_hinges

    def fit(self, X: np.ndarray) -> "FeatureBuilder":
        self.mean_ = X.mean(0)
        self.std_ = X.std(0) + 1e-12
        Z = (X - self.mean_) / self.std_
        self.knots_ = np.quantile(Z, np.linspace(0.05, 0.95, self.n_hinges), axis=0).T
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean_) / self.std_
        feats = []
        if "l" in self.classes:
            feats.append(Z)
        if "q" in self.classes:
            feats.append(Z**2)
        if "h" in self.classes:
            for j in range(Z.shape[1]):
                k = self.knots_[j][None, :]
                z = Z[:, j:j + 1]
                feats += [np.maximum(0, z - k), np.maximum(0, k - z)]
        return np.hstack(feats)


class MaxEntLike:
    def __init__(self, classes: str = "lqh", regularization_multiplier: float = 1.0,
                 n_hinges: int = 10, max_iter: int = 2000):
        self.classes = classes
        self.rm = regularization_multiplier
        self.n_hinges = n_hinges
        self.max_iter = max_iter

    def fit(self, X_pres: np.ndarray, X_bg: np.ndarray) -> "MaxEntLike":
        X = np.vstack([X_pres, X_bg])
        y = np.r_[np.ones(len(X_pres)), np.zeros(len(X_bg))]
        self.features_ = FeatureBuilder(self.classes, self.n_hinges).fit(X)
        F = self.features_.transform(X)
        self.clf_ = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=1.0 / self.rm,
                                       class_weight="balanced", max_iter=self.max_iter)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.clf_.fit(F, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Adequabilidade relativa 0-1 (análoga à saída logística do MaxEnt)."""
        return self.clf_.predict_proba(self.features_.transform(X))[:, 1]

    @property
    def n_parameters(self) -> int:
        """Coeficientes não nulos: medida de complexidade do modelo."""
        return int(np.count_nonzero(self.clf_.coef_))
