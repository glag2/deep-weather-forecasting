"""Metriche appaiate per il confronto degli ingressi ERA5 e IFS allo stesso istante."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class AccumulatoreDifferenze:
    """Sufficient statistics per bias, MAE, RMSE, medie e deviazioni standard."""

    n: int = 0
    sum_era5: float = 0.0
    sum_ifs: float = 0.0
    sum_error: float = 0.0
    sum_abs_error: float = 0.0
    sum_squared_error: float = 0.0
    sum_era5_squared: float = 0.0
    sum_ifs_squared: float = 0.0

    def update(
        self, era5: np.ndarray, ifs: np.ndarray, mask: np.ndarray
    ) -> None:
        """Aggiorna le somme solo sui pixel finiti e appartenenti al gruppo."""
        left = np.asarray(era5, dtype=np.float64)
        right = np.asarray(ifs, dtype=np.float64)
        selection = np.asarray(mask, dtype=bool) & np.isfinite(left) & np.isfinite(right)
        if not selection.any():
            return
        left = left[selection]
        right = right[selection]
        error = right - left
        self.n += int(error.size)
        self.sum_era5 += float(left.sum(dtype=np.float64))
        self.sum_ifs += float(right.sum(dtype=np.float64))
        self.sum_error += float(error.sum(dtype=np.float64))
        self.sum_abs_error += float(np.abs(error).sum(dtype=np.float64))
        self.sum_squared_error += float(np.square(error).sum(dtype=np.float64))
        self.sum_era5_squared += float(np.square(left).sum(dtype=np.float64))
        self.sum_ifs_squared += float(np.square(right).sum(dtype=np.float64))

    def metrics(self) -> dict[str, float | int]:
        """Bias e dispersioni delle due fonti nelle unita' native della variabile."""
        if self.n == 0:
            return {
                "n": 0,
                "mean_era5": float("nan"),
                "mean_ifs": float("nan"),
                "bias_ifs_minus_era5": float("nan"),
                "mae": float("nan"),
                "rmse": float("nan"),
                "std_era5": float("nan"),
                "std_ifs": float("nan"),
            }
        inv_n = 1.0 / self.n
        mean_era5 = self.sum_era5 * inv_n
        mean_ifs = self.sum_ifs * inv_n
        return {
            "n": self.n,
            "mean_era5": mean_era5,
            "mean_ifs": mean_ifs,
            "bias_ifs_minus_era5": self.sum_error * inv_n,
            "mae": self.sum_abs_error * inv_n,
            "rmse": float(np.sqrt(self.sum_squared_error * inv_n)),
            "std_era5": float(
                np.sqrt(max(0.0, self.sum_era5_squared * inv_n - mean_era5**2))
            ),
            "std_ifs": float(
                np.sqrt(max(0.0, self.sum_ifs_squared * inv_n - mean_ifs**2))
            ),
        }


__all__ = ["AccumulatoreDifferenze"]
