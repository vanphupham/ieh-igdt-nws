"""Electrochemical model of the biomass PEM electrolyzer, Eqs. (1)-(4).

Power is a strictly increasing function of cell current,

    P = N_c (U_rev I + R I^2),   U_rev = dG / (z F),   R = (a1 + a2 T) / A_c,

and neither current nor voltage appears in the objectives. Optimising P in the
MILP and then recovering I from the positive root is therefore *exactly*
equivalent to optimising P and I together. ``IEHModel(joint_electrolyzer=True)``
solves the joint non-convex problem so that this can be checked.
"""
from __future__ import annotations

import numpy as np

from .config import FARADAY, ElectrolyzerConfig


class PEMElectrolyzer:
    def __init__(self, config: ElectrolyzerConfig):
        self.config = config
        self.u_rev = config.gibbs_energy / (config.electrons * FARADAY)  # V
        self.resistance = (
            config.a1 + config.a2 * config.temperature
        ) / config.electrode_area  # ohm
        if self.u_rev <= 0 or self.resistance <= 0:
            raise ValueError("reversible voltage and ohmic resistance must be positive")

    def cell_voltage(self, current):
        """Eq. (1), V. Zero when the stack is off."""
        current = np.asarray(current, dtype=float)
        return np.where(current > 0, self.u_rev + self.resistance * current, 0.0)

    def stack_power(self, current):
        """Eqs. (2)-(3), kW."""
        current = np.asarray(current, dtype=float)
        return self.config.n_cells * self.cell_voltage(current) * current / 1000.0

    def current_from_power(self, power):
        """Positive root of Eq. (3), A."""
        p_cell = np.maximum(np.asarray(power, dtype=float), 0.0) * 1000.0 / self.config.n_cells
        # Rationalised form: no loss of accuracy when power is close to zero.
        return 2 * p_cell / (
            self.u_rev + np.sqrt(self.u_rev**2 + 4 * self.resistance * p_cell)
        )

    @property
    def h2_per_kwh(self) -> float:
        """Eq. (4), kg/kWh."""
        return self.config.efficiency / self.config.h2_heating_value

    @property
    def power_limit(self) -> float:
        """Tightest of the power rating and the power at maximum current, kW."""
        return min(self.config.power_max, float(self.stack_power(self.config.current_max)))
