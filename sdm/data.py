"""Dados sintéticos para a PoC: paisagem, espécie virtual e registros enviesados.

Uma espécie virtual tem adequabilidade "verdadeira" conhecida, o que permite
medir se o pipeline recupera o padrão real. Isso não é possível com dados de
campo. Os ingredientes reproduzem os problemas descritos no guia teórico:

* variáveis correlacionadas (temperatura x elevação), como no WorldClim;
* espécie fora do equilíbrio: há ambiente adequado no leste que ela não
  alcançou (limitação de dispersão, região G1 do diagrama BAM);
* viés amostral: coletas concentradas perto de uma "estrada";
* registros duplicados no mesmo pixel e alguns pontos com erro de
  georreferenciamento (outliers).

Quando chegarem os dados reais, este módulo será substituído por leitores de
ocorrências (CSV/GBIF) e rasters (GeoTIFF), mantendo a mesma interface:
``Landscape`` + matriz ``xy`` de ocorrências.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import Grid


@dataclass
class Landscape:
    grid: Grid
    names: list[str]
    stack: np.ndarray  # (n_vars, nrows, ncols), NaN fora da área válida
    valid: np.ndarray  # (nrows, ncols) bool
    extras: dict = field(default_factory=dict)


def _smooth(field_: np.ndarray, sigma: float) -> np.ndarray:
    ny, nx = field_.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    kernel = np.exp(-2.0 * np.pi**2 * sigma**2 * (ky**2 + kx**2))
    return np.real(np.fft.ifft2(np.fft.fft2(field_) * kernel))


def _norm01(a: np.ndarray) -> np.ndarray:
    return (a - a.min()) / (a.max() - a.min())


def make_landscape(nrows: int = 150, ncols: int = 200, cell: float = 1.0,
                   seed: int = 42) -> Landscape:
    rng = np.random.default_rng(seed)
    grid = Grid(nrows, ncols, x0=0.0, y0=nrows * cell, cell=cell)
    yy, xx = np.mgrid[0:nrows, 0:ncols]
    yy = yy / (nrows - 1)
    xx = xx / (ncols - 1)

    elev = 200 + 1400 * _norm01(_smooth(rng.normal(size=grid.shape), 15))
    temp = 28 - 8 * yy - 0.0065 * elev + 0.3 * rng.normal(size=grid.shape)
    precip = 1100 + 800 * xx + 500 * _norm01(_smooth(rng.normal(size=grid.shape), 20))
    season = 2 + 3 * yy + 0.002 * elev + 0.2 * rng.normal(size=grid.shape)

    valid = xx < 0.95  # faixa "oceano" sem dados à direita
    names = ["bio1_temp_media", "bio12_precip_anual", "elevacao", "bio4_sazonalidade_temp"]
    stack = np.stack([temp, precip, elev, season]).astype(float)
    stack[:, ~valid] = np.nan
    return Landscape(grid, names, stack, valid, extras={"xx": xx, "yy": yy})


def virtual_species(land: Landscape, t_opt: float = 22.0, t_sd: float = 2.5,
                    p_opt: float = 1700.0, p_sd: float = 350.0,
                    dispersal_limit_x: float = 0.65) -> dict:
    """Nicho gaussiano em temperatura e precipitação (variáveis "causais")."""
    temp = land.stack[land.names.index("bio1_temp_media")]
    prec = land.stack[land.names.index("bio12_precip_anual")]
    suit = np.exp(-0.5 * ((temp - t_opt) / t_sd) ** 2) * np.exp(-0.5 * ((prec - p_opt) / p_sd) ** 2)
    suit = np.where(land.valid, suit, np.nan)
    reachable = land.extras["xx"] < dispersal_limit_x  # M do diagrama BAM
    return {"suitability": suit, "reachable": reachable}


def sample_occurrences(land: Landscape, species: dict, n_records: int = 120,
                       n_outliers: int = 3, road_row_frac: float = 0.45,
                       road_scale_km: float = 12.0, seed: int = 1) -> np.ndarray:
    """Registros de presença com viés amostral, duplicatas e outliers."""
    rng = np.random.default_rng(seed)
    g = land.grid
    suit = np.nan_to_num(species["suitability"])
    occupied = (rng.random(g.shape) < suit) & species["reachable"] & land.valid

    rows, _ = np.indices(g.shape)
    dist_road = np.abs(rows - road_row_frac * g.nrows) * g.cell
    effort = 0.05 + np.exp(-dist_road / road_scale_km)

    idx = np.flatnonzero(occupied)
    w = effort.ravel()[idx]
    pick = rng.choice(idx, size=n_records, replace=True, p=w / w.sum())  # com reposição -> duplicatas
    r, c = np.unravel_index(pick, g.shape)
    xy = g.rc_to_xy(r, c) + rng.uniform(-0.45, 0.45, size=(n_records, 2)) * g.cell

    bad = np.flatnonzero(land.valid.ravel() & (suit.ravel() < 0.02))
    if n_outliers and bad.size:
        r, c = np.unravel_index(rng.choice(bad, size=n_outliers, replace=False), g.shape)
        xy = np.vstack([xy, g.rc_to_xy(r, c)])
    return xy
