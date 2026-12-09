"""Etapa I - Pré-análise (guia teórico, seção 7.I).

* incerteza dos dados bióticos -> remoção de duplicatas por pixel
* viés amostral / autocorrelação espacial -> filtros espaciais (grade ou distância)
* background -> amostrado só na área acessível (M), com bias grid opcional
* autocorrelação ambiental -> filtro por correlação e PCA
"""
from __future__ import annotations

import numpy as np

from .grid import Grid


def extract(stack: np.ndarray, grid: Grid, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Valores das camadas nos pontos. Retorna (X, ok); ok marca pontos dentro da
    grade e sem NaN."""
    rows, cols = grid.xy_to_rc(xy)
    inside = grid.inside(rows, cols)
    X = np.full((len(xy), stack.shape[0]), np.nan)
    X[inside] = stack[:, rows[inside], cols[inside]].T
    ok = inside & ~np.isnan(X).any(axis=1)
    return X, ok


def remove_duplicates_by_pixel(xy: np.ndarray, grid: Grid) -> np.ndarray:
    """Mantém um registro por pixel das camadas ambientais."""
    rows, cols = grid.xy_to_rc(xy)
    _, first = np.unique(rows * grid.ncols + cols, return_index=True)
    return xy[np.sort(first)]


def thin_by_grid(xy: np.ndarray, size: float, seed: int = 0) -> np.ndarray:
    """Filtro por malha: um ponto (sorteado) por quadrícula de lado ``size``."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xy))
    keys = np.floor(xy[order] / size).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return xy[np.sort(order[first])]


def thin_by_distance(xy: np.ndarray, min_dist: float, seed: int = 0) -> np.ndarray:
    """Filtro por buffer: nenhum par de pontos mais próximo que ``min_dist``.
    Ex.: usar a área de vida da espécie como raio."""
    rng = np.random.default_rng(seed)
    kept: list[int] = []
    for i in rng.permutation(len(xy)):
        if not kept or np.min(np.hypot(*(xy[kept] - xy[i]).T)) >= min_dist:
            kept.append(i)
    return xy[np.sort(kept)]


def accessible_area(grid: Grid, valid: np.ndarray, xy: np.ndarray, radius: float) -> np.ndarray:
    """Área acessível (M): pixels válidos a até ``radius`` de algum registro."""
    centers = grid.cell_centers()
    near = np.zeros(len(centers), dtype=bool)
    for start in range(0, len(centers), 20000):
        block = centers[start:start + 20000]
        d2 = ((block[:, None, :] - xy[None, :, :]) ** 2).sum(-1)
        near[start:start + 20000] = d2.min(axis=1) <= radius**2
    return near.reshape(grid.shape) & valid


def sample_background(grid: Grid, area: np.ndarray, n: int, bias: np.ndarray | None = None,
                      seed: int = 0) -> np.ndarray:
    """Pontos de background (pseudoausência) sem reposição dentro de ``area``.
    ``bias`` (bias grid) faz o background imitar o viés de coleta."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(area)
    p = None
    if bias is not None:
        w = np.nan_to_num(bias.ravel()[idx]).clip(min=0)
        p = w / w.sum()
    pick = rng.choice(idx, size=min(n, idx.size), replace=False, p=p)
    r, c = np.unravel_index(pick, grid.shape)
    return grid.rc_to_xy(r, c)


def select_uncorrelated(X: np.ndarray, names: list[str], threshold: float = 0.7,
                        priority: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """Seleção gulosa: percorre as variáveis na ordem de prioridade (de
    preferência baseada na fisiologia da espécie) e mantém as que têm
    |r| < threshold com todas as já mantidas."""
    corr = np.corrcoef(X, rowvar=False)
    order = [names.index(n) for n in (priority or names)]
    kept: list[int] = []
    for j in order:
        if all(abs(corr[j, k]) < threshold for k in kept):
            kept.append(j)
    return [names[j] for j in kept], corr


def pca_report(X: np.ndarray, names: list[str]) -> dict:
    """PCA nas variáveis padronizadas: variância explicada e cargas por eixo."""
    Z = (X - X.mean(0)) / X.std(0)
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    explained = s**2 / np.sum(s**2)
    top = [names[int(np.argmax(np.abs(v)))] for v in vt]
    return {"explained": explained, "loadings": vt, "top_variable_per_pc": top}
