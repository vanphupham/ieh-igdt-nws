"""Normalized weighted-sum (NWS) method, Eqs. (34)-(38)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd
from gurobipy import GRB

from .config import IEHConfig
from .data import ForecastData
from .model import OBJECTIVES, IEHModel, Schedule


@dataclass(frozen=True)
class Normalization:
    utopia: dict[str, float]
    nadir: dict[str, float]

    def theta(self, name: str) -> float:
        """Eq. (36)."""
        span = self.nadir[name] - self.utopia[name]
        return 1.0 / span if abs(span) > 1e-9 else 0.0


class NormalizedWeightedSum:
    """``nadir="payoff"``: worst value in the pay-off table of the single-objective
    optima (ties broken lexicographically, so the result does not depend on the
    solver). ``nadir="maximize"``: each objective maximised on its own, as worded in
    Section 3.1 of the paper. ``theta`` overrides the factors of Eq. (36).
    """

    #: Weights of the reference case (Table 7, case 1).
    DEFAULT_WEIGHTS = {"f1": 3 / 6, "f2": 2 / 6, "f3": 1 / 6}

    #: Preset normalisation factors, used instead of Eq. (36) when passed as ``theta``.
    PUBLISHED_THETA = {"f1": 1.0, "f2": 0.3, "f3": 75.0}

    def __init__(self, config: IEHConfig, data: ForecastData, nadir: str = "payoff",
                 theta: Mapping[str, float] | None = None):
        if nadir not in ("payoff", "maximize"):
            raise ValueError("nadir must be 'payoff' or 'maximize'")
        self.config, self.data, self.nadir_method = config, data, nadir
        self._theta = dict(theta) if theta else None
        self._normalization: Normalization | None = None
        self._single: dict[str, Schedule] | None = None

    def single_objective(self) -> dict[str, Schedule]:
        """Minimise every objective separately (Table 6)."""
        if self._single is None:
            self._single = {name: self._lexicographic(name) for name in OBJECTIVES}
        return self._single

    def _lexicographic(self, first: str) -> Schedule:
        model = IEHModel(self.config, self.data)
        for name in (first, *(o for o in OBJECTIVES if o != first)):
            best = model.optimize(model.expression(name))
            model.limit(name, best + 1e-6 * max(1.0, abs(best)))
        return model.schedule()

    @property
    def normalization(self) -> Normalization:
        if self._normalization is None:
            single = self.single_objective()
            utopia = {o: single[o].objectives[o] for o in OBJECTIVES}
            if self.nadir_method == "payoff":
                nadir = {o: max(s.objectives[o] for s in single.values()) for o in OBJECTIVES}
            else:
                nadir = {}
                for o in OBJECTIVES:
                    model = IEHModel(self.config, self.data)
                    nadir[o] = model.optimize(model.expression(o), GRB.MAXIMIZE)
            self._normalization = Normalization(utopia, nadir)
        return self._normalization

    @property
    def theta(self) -> dict[str, float]:
        """Factors given by the user, otherwise Eq. (36)."""
        return self._theta or {o: self.normalization.theta(o) for o in OBJECTIVES}

    def objective(self, model: IEHModel, weights: Mapping[str, float] | None = None):
        """Eq. (38)."""
        weights = dict(weights or self.DEFAULT_WEIGHTS)
        if set(weights) != set(OBJECTIVES) or min(weights.values()) < 0:
            raise ValueError(f"non-negative weights are required for {OBJECTIVES}")
        if abs(sum(weights.values()) - 1) > 1e-6:
            raise ValueError("weights must sum to 1")
        return sum(
            weights[o] * self.theta[o] * model.expression(o) for o in OBJECTIVES
        )

    def solve(self, weights: Mapping[str, float] | None = None, **model_options) -> Schedule:
        model = IEHModel(self.config, self.data, **model_options)
        model.optimize(self.objective(model, weights))
        return model.schedule()

    def payoff_table(self) -> pd.DataFrame:
        rows = {f"min {o}": s.objectives for o, s in self.single_objective().items()}
        return pd.DataFrame(rows).T[list(OBJECTIVES)]
