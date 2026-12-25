"""Information Gap Decision Theory with NWS, Eqs. (39)-(70)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

import pandas as pd
from gurobipy import GRB

from .config import IEHConfig
from .data import PARAMETERS, ForecastData
from .model import IEHModel, InfeasibleError, Schedule
from .nws import NormalizedWeightedSum


@dataclass
class IGDTResult:
    strategy: str
    deviation: float  # beta or rho
    limits: dict[str, float]  # critical (RA) or target (RS) objective values
    alpha: dict[str, float]
    horizon: float  # optimal value of the aggregated horizon
    schedule: Schedule


class IGDTStrategy:
    """Common part of both strategies.

    ``aggregate="min"`` follows Eqs. (50)-(51) / (63)-(64): all selected parameters
    are guaranteed a common horizon. ``aggregate="sum"`` optimises
    alpha_total = sum(alpha_i) as in Tables 12 and 14; ``alpha_max`` then sets the
    upper bound of each deviation.
    """

    name: str
    direction: int  # +1 adverse, -1 favourable realisations
    sense: int

    def __init__(
        self,
        config: IEHConfig,
        data: ForecastData,
        weights: Mapping[str, float] | None = None,
        nws: NormalizedWeightedSum | None = None,
    ):
        self.config, self.data, self.weights = config, data, weights
        self.nws = nws or NormalizedWeightedSum(config, data)
        self._base: Schedule | None = None

    @property
    def base(self) -> Schedule:
        """Risk-neutral optimum (alpha = 0); its objectives are the f-bar values."""
        if self._base is None:
            self._base = self.nws.solve(self.weights)
        return self._base

    def objective_limit(self, name: str, deviation: float) -> float:
        """Eqs. (49) and (62). |f| keeps the direction right when f-bar is negative."""
        f = self.base.objectives[name]
        return f + self.direction * deviation * abs(f)

    def solve(
        self,
        deviation: float,
        parameters: Iterable[str] = PARAMETERS,
        aggregate: str = "min",
        alpha_max: Mapping[str, float] | None = None,
        limited: Iterable[str] = ("f1",),
    ) -> IGDTResult:
        parameters = tuple(parameters)
        if deviation < 0:
            raise ValueError("deviation must be non-negative")
        if aggregate not in ("min", "sum"):
            raise ValueError("aggregate must be 'min' or 'sum'")
        if not parameters:
            raise ValueError("select at least one uncertain parameter")
        limits = {o: self.objective_limit(o, deviation) for o in limited}

        # Stage 1: optimise the horizon.
        model = IEHModel(self.config, self.data, dict.fromkeys(parameters),
                         self.direction, alpha_max)
        for o, value in limits.items():
            model.limit(o, value)
        chosen = [model.alpha[p] for p in parameters]
        if aggregate == "sum":
            horizon = sum(chosen)
        else:
            horizon = model.m.addVar(name="alpha")
            for a in chosen:  # common horizon
                model.m.addConstr(a == horizon)
        model.optimize(horizon, self.sense)
        alpha = {p: model.alpha[p].X for p in parameters}
        value = model.m.ObjVal

        # Stage 2: with the horizon fixed, choose the best compromise schedule.
        final = IEHModel(self.config, self.data, alpha, self.direction)
        for o, bound in limits.items():
            final.limit(o, bound + 1e-5 * max(1.0, abs(bound)))
        final.optimize(self.nws.objective(final, self.weights))
        return IGDTResult(self.name, deviation, limits, alpha, value, final.schedule())

    def sensitivity(
        self, deviations: Iterable[float], parameters: Iterable[str] = PARAMETERS, **options
    ) -> pd.DataFrame:
        """Horizon of every parameter taken alone (Tables 11 and 13); NaN if unattainable."""
        rows = []
        for deviation in deviations:
            row = {"deviation": deviation, "cost_limit": self.objective_limit("f1", deviation)}
            for p in parameters:
                try:
                    row[p] = self.solve(deviation, [p], **options).horizon
                except InfeasibleError:
                    row[p] = float("nan")
            rows.append(row)
        return pd.DataFrame(rows).set_index("deviation")


class RiskAverse(IGDTStrategy):
    """Largest horizon for which the cost stays below (1 + beta) f-bar."""

    name, direction, sense = "risk-averse", 1, GRB.MAXIMIZE


class RiskSeeker(IGDTStrategy):
    """Smallest horizon that makes the target cost (1 - rho) f-bar attainable."""

    name, direction, sense = "risk-seeker", -1, GRB.MINIMIZE
