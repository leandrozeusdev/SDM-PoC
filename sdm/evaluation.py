"""Etapa III - Pós-análise: AUC/ROC, limites de corte, matriz de confusão.

Convenção da matriz (guia, seção 7.III.c):
    a = verdadeiro positivo   b = falso positivo
    c = falso negativo        d = verdadeiro negativo
Sem ausências reais, os "ausentes" são pontos de background/pseudoausência.
"""
from __future__ import annotations

import numpy as np


def auc(pres: np.ndarray, absn: np.ndarray) -> float:
    """Probabilidade de um ponto de presença sorteado ter valor maior que um
    ponto de ausência sorteado (empates contam meio). Igual à área sob a ROC."""
    pres = np.asarray(pres)[:, None]
    absn = np.asarray(absn)[None, :]
    return float(np.mean((pres > absn) + 0.5 * (pres == absn)))


def roc_curve(pres: np.ndarray, absn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (1 - especificidade, sensibilidade, limites), um ponto por limite."""
    thr = np.unique(np.r_[pres, absn])[::-1]
    sens = np.array([np.mean(pres >= t) for t in thr])
    fpr = np.array([np.mean(absn >= t) for t in thr])
    return np.r_[0.0, fpr], np.r_[0.0, sens], np.r_[np.inf, thr]


def thresholds(train_pres: np.ndarray, test_pres: np.ndarray, absn: np.ndarray) -> dict:
    """Os três limites de corte mais citados no guia."""
    fpr, sens, thr = roc_curve(test_pres, absn)
    best = int(np.argmax(sens + (1 - fpr))[()])
    return {
        "mtp": float(np.min(train_pres)),             # minimum training presence
        "p10": float(np.percentile(train_pres, 10)),  # 10 percentile training presence
        "maxsss": float(thr[best]) if np.isfinite(thr[best]) else float(np.max(absn)),
    }


def confusion(pres: np.ndarray, absn: np.ndarray, threshold: float) -> dict:
    a = int(np.sum(pres >= threshold))
    c = int(np.sum(pres < threshold))
    b = int(np.sum(absn >= threshold))
    d = int(np.sum(absn < threshold))
    sens = a / (a + c) if a + c else np.nan
    spec = d / (b + d) if b + d else np.nan
    return {
        "a": a, "b": b, "c": c, "d": d,
        "sensibilidade": sens,
        "especificidade": spec,
        "acuracia": (a + d) / (a + b + c + d),
        "omissao": c / (a + c) if a + c else np.nan,        # erro tipo II
        "sobreprevisao": b / (b + d) if b + d else np.nan,  # erro tipo I (comissão)
        "tss": sens + spec - 1,
    }


def metz_class(value: float) -> str:
    """Classes de qualidade da AUC (Metz 1986), como no guia."""
    if value >= 0.9:
        return "Excelente"
    if value >= 0.8:
        return "Bom"
    if value >= 0.7:
        return "Médio" + (" (aceitável p/ publicação)" if value >= 0.75 else "")
    if value >= 0.6:
        return "Ruim"
    return "Muito ruim"
