"""Grade raster regular (espaço geográfico) usada por todas as camadas.

Unidades: na PoC as coordenadas são projetadas em km. Com dados reais em
lat/lon (ex.: WorldClim) será preciso reprojetar antes de usar distâncias
(filtros espaciais, buffers de área acessível).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    nrows: int
    ncols: int
    x0: float  # x do canto superior esquerdo
    y0: float  # y do canto superior esquerdo
    cell: float  # tamanho do pixel (resolução)

    @property
    def shape(self) -> tuple[int, int]:
        return self.nrows, self.ncols

    def xy_to_rc(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(xy, dtype=float)
        cols = np.floor((xy[:, 0] - self.x0) / self.cell).astype(int)
        rows = np.floor((self.y0 - xy[:, 1]) / self.cell).astype(int)
        return rows, cols

    def rc_to_xy(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        x = self.x0 + (np.asarray(cols) + 0.5) * self.cell
        y = self.y0 - (np.asarray(rows) + 0.5) * self.cell
        return np.column_stack([x, y])

    def inside(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        return (rows >= 0) & (rows < self.nrows) & (cols >= 0) & (cols < self.ncols)

    def cell_centers(self) -> np.ndarray:
        """Centros de todos os pixels, (nrows*ncols, 2), em ordem row-major."""
        rows, cols = np.indices(self.shape)
        return self.rc_to_xy(rows.ravel(), cols.ravel())
