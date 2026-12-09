"""Partição treino/teste e replicações (guia, seção 7.II.a-b).

* bootstrap: treino sorteado com reposição; teste = registros não sorteados
* crossvalidate: k dobras; com poucos pontos, k = n (jackknife, deixa um de fora)
* subsample: divisão aleatória treino/teste repetida a cada réplica
"""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def suggest_method(n: int) -> tuple[str, int]:
    """Regra do guia: 8-13 pontos -> jackknife; >= 14 -> bootstrap/subsample."""
    if n < 8:
        raise ValueError(f"Apenas {n} registros após a limpeza: insuficiente para modelar.")
    if n <= 13:
        return "crossvalidate", n
    return "subsample", 10


def splits(n: int, method: str, n_reps: int = 10, test_fraction: float = 0.25,
           seed: int = 0) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    if method == "bootstrap":
        made = 0
        while made < n_reps:
            train = rng.integers(0, n, n)
            test = np.setdiff1d(idx, train)
            if test.size:
                made += 1
                yield train, test
    elif method == "crossvalidate":
        for fold in np.array_split(rng.permutation(n), min(n_reps, n)):
            yield np.setdiff1d(idx, fold), fold
    elif method == "subsample":
        n_test = max(1, round(n * test_fraction))
        for _ in range(n_reps):
            perm = rng.permutation(n)
            yield perm[n_test:], perm[:n_test]
    else:
        raise ValueError(f"Método desconhecido: {method}")
