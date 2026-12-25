"""Technical and economic parameters of the integrated energy hub (IEH).

``IEHConfig.paper_tables()``  -- parameters listed in Tables 2-5 of the paper.
``IEHConfig.published_run()`` -- alternative parameter set, default of the notebook.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

FARADAY = 96485.0  # C/mol


@dataclass(frozen=True)
class GridConfig:
    p_buy_max: float = 500.0  # kW
    p_sell_max: float = 500.0  # kW
    co2_factor: float = 0.07273  # kg CO2/kWh bought


@dataclass(frozen=True)
class BESSConfig:
    capacity: float = 220.0  # kWh
    p_charge_max: float = 60.0  # kW
    p_discharge_max: float = 60.0  # kW
    efficiency: float = 0.93  # one-way
    soe_max: float = 0.95  # p.u.
    depth_of_discharge: float = 0.70

    @property
    def soe_min(self) -> float:
        """Eq. (14): (1 - DOD) * soe_max."""
        return (1.0 - self.depth_of_discharge) * self.soe_max


@dataclass(frozen=True)
class HSSConfig:
    capacity: float = 20.0  # kg
    soe_max: float = 0.90  # p.u.
    soe_min: float = 0.20  # p.u.
    rate_max: float = 10.0  # kg/h, inlet and outlet


@dataclass(frozen=True)
class ElectrolyzerConfig:
    electrode_area: float = 0.286  # m2
    a1: float = 7.2e-3  # ohm m2
    a2: float = -1.5774e-5  # ohm m2/K
    temperature: float = 313.0  # K
    gibbs_energy: float = 2.894e4  # J/mol
    electrons: int = 2  # electrons per mole of H2
    n_cells: int = 4000
    current_max: float = 804.0  # A
    power_max: float = 500.0  # kW
    efficiency: float = 0.60
    h2_heating_value: float = 39.72  # kWh/kg


@dataclass(frozen=True)
class CostConfig:
    pv: float = 0.001  # $/kWh
    wt: float = 0.008  # $/kWh
    bess: float = 0.002  # $/kWh, charge + discharge
    electrolyzer: float = 0.001  # $/kWh
    hss_in: float = 0.0  # $/kg stored
    hss_out: float = 0.001  # $/kg delivered, Eq. (25)
    biomass: float = 0.3  # $/kg H2
    h2_price: float = 2.0  # $/kg


@dataclass(frozen=True)
class TaxConfig:
    """Table 4. Tariffs in $/MWh, carbon tax in $/kg."""

    transmission: float = 0.66
    system: float = 0.82
    consumption: float = 0.03
    induction: float = 0.04
    balance: float = 0.06
    commission_balance: float = 0.01
    carbon: float = 0.003

    def grid(self, co2_factor: float) -> float:
        """Eq. (30), $/kWh bought."""
        tariffs = self.transmission + self.system + self.consumption + self.commission_balance
        return tariffs / 1000.0 + self.carbon * co2_factor

    @property
    def res(self) -> float:
        """Eq. (31), $/kWh generated."""
        return (self.induction + self.balance + self.commission_balance) / 1000.0


@dataclass(frozen=True)
class SolverConfig:
    mip_gap: float = 1e-6
    time_limit: float = 120.0  # s per solve
    threads: int = 0  # 0 = solver default
    verbose: bool = False


@dataclass(frozen=True)
class IEHConfig:
    dt: float = 1.0  # h
    grid: GridConfig = field(default_factory=GridConfig)
    bess: BESSConfig = field(default_factory=BESSConfig)
    hss: HSSConfig = field(default_factory=HSSConfig)
    electrolyzer: ElectrolyzerConfig = field(default_factory=ElectrolyzerConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    tax: TaxConfig = field(default_factory=TaxConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)
    #: Additional constraint: the operating cost of every single interval is >= 0.
    nonnegative_hourly_cost: bool = False

    @classmethod
    def paper_tables(cls) -> "IEHConfig":
        return cls()

    @classmethod
    def published_run(cls) -> "IEHConfig":
        base = cls()
        return replace(
            base,
            nonnegative_hourly_cost=True,
            bess=replace(base.bess, efficiency=0.90, depth_of_discharge=0.75),
            hss=replace(base.hss, soe_min=0.27),
            cost=replace(base.cost, hss_in=0.002, hss_out=0.002),
            tax=replace(base.tax, induction=0.4, balance=0.6, commission_balance=0.1,
                        consumption=-0.06),
            electrolyzer=replace(base.electrolyzer, n_cells=10000, gibbs_energy=179460.0,
                                 a1=0.01294109449, a2=0.0),
        )
