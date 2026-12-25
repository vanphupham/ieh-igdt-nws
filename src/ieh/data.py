"""Input time series: schema, validation and IGDT perturbation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

#: column name -> (unit, description)
SCHEMA = {
    "load_kw": ("kW", "Electricity demand"),
    "price_usd_per_kwh": ("$/kWh", "Electricity price, used for both buying and selling"),
    "h2_demand_kg": ("kg", "Hydrogen demand in the interval"),
    "pv_kw": ("kW", "PV output"),
    "wt_kw": ("kW", "Wind turbine output"),
}


@dataclass(frozen=True)
class ForecastData:
    """Day-ahead forecasts. All arrays have one value per scheduling interval."""

    load: np.ndarray
    price: np.ndarray
    h2_demand: np.ndarray
    pv: np.ndarray
    wt: np.ndarray

    def __post_init__(self) -> None:
        for name in ("load", "price", "h2_demand", "pv", "wt"):
            values = np.asarray(getattr(self, name), dtype=float)
            object.__setattr__(self, name, values)
            if values.ndim != 1 or len(values) != len(np.atleast_1d(self.load)):
                raise ValueError(f"'{name}' must be a 1-D series as long as 'load'")
            if not np.isfinite(values).all():
                raise ValueError(f"'{name}' contains missing or non-finite values")
            if (values < 0).any():
                raise ValueError(f"'{name}' contains negative values")
        if self.horizon < 2:
            raise ValueError("at least two intervals are required")

    @property
    def horizon(self) -> int:
        return len(self.load)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame) -> "ForecastData":
        missing = [c for c in SCHEMA if c not in frame.columns]
        if missing:
            raise ValueError(f"missing columns: {missing}; expected {list(SCHEMA)}")
        return cls(*(pd.to_numeric(frame[c], errors="raise").to_numpy() for c in SCHEMA))

    @classmethod
    def from_csv(cls, path: str | Path) -> "ForecastData":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Input data are not distributed with this repository; "
                "see docs/data_requirements.md for the expected format."
            )
        return cls.from_frame(pd.read_csv(path))

    @staticmethod
    def describe_schema() -> pd.DataFrame:
        return pd.DataFrame(
            [(c, u, d) for c, (u, d) in SCHEMA.items()], columns=["column", "unit", "description"]
        ).set_index("column")


#: Uncertain parameters in the order used by Tables 11-14.
PARAMETERS = ("load", "price", "pv", "wt", "h2_demand")

#: Unfavourable direction of each parameter, Eqs. (53)-(57).
ADVERSE_SIGN: Mapping[str, int] = {"load": 1, "price": 1, "pv": -1, "wt": -1, "h2_demand": 1}
