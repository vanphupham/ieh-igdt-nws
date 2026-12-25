"""Mixed-integer model of the integrated energy hub, Eqs. (1)-(33)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import gurobipy as gp
import numpy as np
import pandas as pd
from gurobipy import GRB

from .config import IEHConfig
from .data import ADVERSE_SIGN, PARAMETERS, ForecastData
from .electrolyzer import PEMElectrolyzer

OBJECTIVES = ("f1", "f2", "f3")


class SolveError(RuntimeError):
    """The solver stopped without a proven optimum."""


class InfeasibleError(SolveError):
    """The problem has no feasible solution."""


@dataclass
class Schedule:
    """Optimal operation of the IEH."""

    objectives: dict[str, float]  # f1 [$], f2 [kg CO2], f3 [-]
    table: pd.DataFrame
    alpha: dict[str, float] = field(default_factory=dict)

    @property
    def energy_bought(self) -> float:
        return float(self.table["grid_buy_kw"].sum())

    @property
    def energy_sold(self) -> float:
        return float(self.table["grid_sell_kw"].sum())


class IEHModel:
    """One optimisation model of the hub.

    ``alpha`` maps uncertain parameters to deviations. Values may be numbers
    (fixed realisation) or ``None`` (the deviation is a decision variable, as
    needed by IGDT). ``direction`` is +1 for the adverse realisations of the
    risk-averse strategy and -1 for the favourable ones of the risk seeker.
    """

    def __init__(
        self,
        config: IEHConfig,
        data: ForecastData,
        alpha: Mapping[str, float | None] | None = None,
        direction: int = 1,
        alpha_max: Mapping[str, float] | None = None,
        joint_electrolyzer: bool = False,
    ):
        unknown = set(alpha or {}) - set(PARAMETERS)
        if unknown:
            raise ValueError(f"unknown uncertain parameters: {sorted(unknown)}")
        self.config, self.data = config, data
        self.electrolyzer = PEMElectrolyzer(config.electrolyzer)
        self.joint_electrolyzer = joint_electrolyzer

        self.m = gp.Model("IEH")
        solver = config.solver
        self.m.Params.OutputFlag = int(solver.verbose)
        self.m.Params.MIPGap = solver.mip_gap
        self.m.Params.TimeLimit = solver.time_limit
        self.m.Params.Threads = solver.threads

        # Relative realisation of every uncertain parameter, Eqs. (53)-(57), (66)-(70).
        self.alpha, self.factor = {}, {}
        for name in PARAMETERS:
            value = (alpha or {}).get(name, 0.0)
            if value is None:
                value = self.m.addVar(ub=(alpha_max or {}).get(name, 1.0), name=f"alpha_{name}")
            self.alpha[name] = value
            self.factor[name] = 1.0 + direction * ADVERSE_SIGN[name] * value

        self._add_operation()
        self._add_objectives()

    # ------------------------------------------------------------------ build
    def _add_operation(self) -> None:
        cfg, d, m, T = self.config, self.data, self.m, self.data.horizon
        ez = self.electrolyzer

        self.buy = m.addVars(T, ub=cfg.grid.p_buy_max, name="buy")
        self.sell = m.addVars(T, ub=cfg.grid.p_sell_max, name="sell")
        self.charge = m.addVars(T, ub=cfg.bess.p_charge_max, name="charge")
        self.discharge = m.addVars(T, ub=cfg.bess.p_discharge_max, name="discharge")
        self.soe_bess = m.addVars(T, lb=cfg.bess.soe_min, ub=cfg.bess.soe_max, name="soe_bess")
        self.p_elz = m.addVars(T, ub=ez.power_limit, name="p_elz")
        self.soe_hss = m.addVars(T, lb=cfg.hss.soe_min, ub=cfg.hss.soe_max, name="soe_hss")
        u_grid = m.addVars(T, vtype=GRB.BINARY, name="u_grid")
        u_bess = m.addVars(T, vtype=GRB.BINARY, name="u_bess")

        self.m_h2 = [ez.h2_per_kwh * cfg.dt * self.p_elz[t] for t in range(T)]  # Eq. (4), kg
        self.h2_out = [d.h2_demand[t] * self.factor["h2_demand"] for t in range(T)]  # Eq. (16)

        for t in range(T):
            # Grid, Eqs. (5)-(7)
            m.addConstr(self.buy[t] <= cfg.grid.p_buy_max * u_grid[t])
            m.addConstr(self.sell[t] <= cfg.grid.p_sell_max * (1 - u_grid[t]))
            # BESS, Eqs. (10)-(13)
            m.addConstr(self.charge[t] <= cfg.bess.p_charge_max * u_bess[t])
            m.addConstr(self.discharge[t] <= cfg.bess.p_discharge_max * (1 - u_bess[t]))
            eta = cfg.bess.efficiency
            previous = self.soe_bess[t - 1] if t else cfg.bess.soe_max
            m.addConstr(
                self.soe_bess[t]
                == previous
                + (eta * self.charge[t] - self.discharge[t] / eta) * cfg.dt / cfg.bess.capacity
            )
            # HSS, Eqs. (16)-(19)
            previous = self.soe_hss[t - 1] if t else cfg.hss.soe_max
            m.addConstr(
                self.soe_hss[t] == previous + (self.m_h2[t] - self.h2_out[t]) / cfg.hss.capacity
            )
            m.addConstr(self.m_h2[t] <= cfg.hss.rate_max * cfg.dt)
            m.addLConstr(gp.LinExpr(self.h2_out[t]) <= cfg.hss.rate_max * cfg.dt)
            # Energy balance, Eq. (21)
            m.addConstr(
                self.buy[t] + self.discharge[t]
                + d.pv[t] * self.factor["pv"] + d.wt[t] * self.factor["wt"]
                == d.load[t] * self.factor["load"] + self.sell[t] + self.p_elz[t] + self.charge[t]
            )
        # Storage full in the first and last interval, Eqs. (15) and (20)
        for t in (0, T - 1):
            m.addConstr(self.soe_bess[t] == cfg.bess.soe_max)
            m.addConstr(self.soe_hss[t] == cfg.hss.soe_max)

        if self.joint_electrolyzer:  # Eqs. (1)-(3) inside the optimisation (non-convex)
            self.current = m.addVars(T, ub=cfg.electrolyzer.current_max, name="current")
            n = cfg.electrolyzer.n_cells / 1000.0
            for t in range(T):
                i = self.current[t]
                m.addConstr(self.p_elz[t] == n * (ez.u_rev * i + ez.resistance * i * i))

    def _add_objectives(self) -> None:
        cfg, d, m, T, dt = self.config, self.data, self.m, self.data.horizon, self.config.dt
        c, hours = cfg.cost, range(T)
        pv = float(d.pv.sum()) * dt * self.factor["pv"]
        wt = float(d.wt.sum()) * dt * self.factor["wt"]
        bought = dt * gp.quicksum(self.buy[t] for t in hours)
        sold = dt * gp.quicksum(self.sell[t] for t in hours)
        h2_made = gp.quicksum(self.m_h2)
        h2_sold = float(d.h2_demand.sum()) * self.factor["h2_demand"]

        # Aggregated so that an uncertain price adds a single bilinear term.
        trade = m.addVar(lb=-GRB.INFINITY, name="trade")
        m.addConstr(
            trade == dt * gp.quicksum(float(d.price[t]) * (self.buy[t] - self.sell[t]) for t in hours)
        )
        equipment = (  # Eq. (25)
            c.pv * pv + c.wt * wt
            + c.bess * dt * gp.quicksum(self.charge[t] + self.discharge[t] for t in hours)
            + c.electrolyzer * dt * gp.quicksum(self.p_elz[t] for t in hours)
            + c.hss_in * h2_made + c.hss_out * h2_sold
        )
        taxes = cfg.tax.res * (pv + wt) + cfg.tax.grid(cfg.grid.co2_factor) * bought  # Eq. (26)
        self.f1 = (  # Eq. (24)
            equipment + taxes + c.biomass * h2_made - c.h2_price * h2_sold
            + trade * self.factor["price"]
        )
        if cfg.nonnegative_hourly_cost:
            for t in hours:
                m.addConstr(self._interval_cost(t) >= 0)
        self.f2 = cfg.grid.co2_factor * bought  # Eq. (32)
        self.sold, self.generated = sold, pv + wt  # Eq. (33): f3 = sold / generated

    def _interval_cost(self, t: int):
        """Operating cost of interval ``t``; the sum over t equals ``f1``."""
        cfg, d, dt, c = self.config, self.data, self.config.dt, self.config.cost
        pv, wt = d.pv[t] * dt * self.factor["pv"], d.wt[t] * dt * self.factor["wt"]
        made, sold = self.m_h2[t], self.h2_out[t]
        return (
            (c.pv + cfg.tax.res) * pv + (c.wt + cfg.tax.res) * wt
            + c.bess * dt * (self.charge[t] + self.discharge[t])
            + c.electrolyzer * dt * self.p_elz[t]
            + (c.hss_in + c.biomass) * made + (c.hss_out - c.h2_price) * sold
            + cfg.tax.grid(cfg.grid.co2_factor) * dt * self.buy[t]
            + dt * float(d.price[t]) * (self.buy[t] - self.sell[t]) * self.factor["price"]
        )

    # ------------------------------------------------------------------ solve
    def expression(self, name: str):
        if name == "f3":
            if not isinstance(self.generated, float):
                raise ValueError("f3 is only linear for fixed PV and WT deviations")
            return self.sold / self.generated
        return getattr(self, name)

    def limit(self, name: str, value: float) -> None:
        """Add f_name <= value."""
        if name == "f3":
            self.m.addConstr(self.sold <= value * self.generated)
        else:
            self.m.addConstr(getattr(self, name) <= value)

    def optimize(self, objective, sense: int = GRB.MINIMIZE) -> float:
        self.m.setObjective(objective, sense)
        self.m.optimize()
        if self.m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
            raise InfeasibleError("the problem is infeasible")
        if self.m.Status != GRB.OPTIMAL:
            raise SolveError(f"optimality not proven (Gurobi status {self.m.Status})")
        return self.m.ObjVal

    def schedule(self) -> Schedule:
        d, hours = self.data, range(self.data.horizon)

        def val(x) -> float:
            if isinstance(x, gp.Var):
                return x.X
            return x.getValue() if hasattr(x, "getValue") else float(x)

        p_elz = np.array([val(self.p_elz[t]) for t in hours])
        p_elz[p_elz < 1e-6] = 0.0
        current = self.electrolyzer.current_from_power(p_elz)
        table = pd.DataFrame(
            {
                "grid_buy_kw": [val(self.buy[t]) for t in hours],
                "grid_sell_kw": [val(self.sell[t]) for t in hours],
                "bess_charge_kw": [val(self.charge[t]) for t in hours],
                "bess_discharge_kw": [val(self.discharge[t]) for t in hours],
                "bess_soe": [val(self.soe_bess[t]) for t in hours],
                "pv_kw": d.pv * val(self.factor["pv"]),
                "wt_kw": d.wt * val(self.factor["wt"]),
                "load_kw": d.load * val(self.factor["load"]),
                "price": d.price * val(self.factor["price"]),
                "elz_power_kw": p_elz,
                "elz_current_a": current,
                "elz_cell_voltage_v": self.electrolyzer.cell_voltage(current),
                "h2_produced_kg": self.electrolyzer.h2_per_kwh * self.config.dt * p_elz,
                "h2_demand_kg": d.h2_demand * val(self.factor["h2_demand"]),
                "hss_soe": [val(self.soe_hss[t]) for t in hours],
            }
        ).rename_axis("interval")
        objectives = {
            "f1": val(self.f1),
            "f2": val(self.f2),
            "f3": val(self.sold) / val(self.generated),
        }
        return Schedule(objectives, table, {k: val(a) for k, a in self.alpha.items()})
