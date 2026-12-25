from dataclasses import replace

import gurobipy as gp
import numpy as np
import pandas as pd
import pytest

from ieh import ForecastData, IEHConfig, IEHModel, NormalizedWeightedSum, PEMElectrolyzer

SIZE_LIMIT = 10010  # Gurobi error code: model too large for the free licence


@pytest.mark.parametrize("cfg", [IEHConfig.paper_tables(), IEHConfig.published_run()])
def test_electrolyzer_inverse(cfg):
    ez = PEMElectrolyzer(cfg.electrolyzer)
    power = np.array([0.0, 1e-9, 1.0, 50.0, 500.0])
    assert np.allclose(ez.stack_power(ez.current_from_power(power)), power, rtol=1e-10)
    assert ez.cell_voltage(0.0) == 0.0


def test_two_step_electrolyzer_equals_joint_problem(config, data):
    """Optimising P first and recovering I gives the same optimum as the joint problem."""
    two_step = IEHModel(config, data)
    cost = two_step.optimize(two_step.f1)
    joint = IEHModel(config, data, joint_electrolyzer=True)
    try:
        joint_cost = joint.optimize(joint.f1)
    except gp.GurobiError as error:
        if error.errno == SIZE_LIMIT:
            pytest.skip("needs a full Gurobi licence")
        raise
    assert joint_cost == pytest.approx(cost, abs=1e-3)
    current = [joint.current[t].X for t in range(data.horizon)]
    # Compare in power, which stays well conditioned when the stack is off.
    assert np.allclose(joint.electrolyzer.stack_power(current),
                       joint.schedule().table["elz_power_kw"], atol=1e-2)


def test_schedule_satisfies_physics(config, data):
    s = NormalizedWeightedSum(config, data).solve()
    t = s.table
    supply = t.grid_buy_kw + t.bess_discharge_kw + t.pv_kw + t.wt_kw
    use = t.load_kw + t.grid_sell_kw + t.elz_power_kw + t.bess_charge_kw
    assert np.allclose(supply, use, atol=1e-5)
    assert (np.minimum(t.grid_buy_kw, t.grid_sell_kw) < 1e-4).all()
    assert (np.minimum(t.bess_charge_kw, t.bess_discharge_kw) < 1e-4).all()
    soe = np.r_[config.bess.soe_max, t.bess_soe]
    flow = (config.bess.efficiency * t.bess_charge_kw
            - t.bess_discharge_kw / config.bess.efficiency) / config.bess.capacity
    assert np.allclose(np.diff(soe), flow, atol=1e-6)
    for column, top in (("bess_soe", config.bess.soe_max), ("hss_soe", config.hss.soe_max)):
        assert t[column].iloc[[0, -1]].to_numpy() == pytest.approx([top, top])


def test_cost_matches_independent_calculation(config, data):
    s = NormalizedWeightedSum(config, data).solve()
    t, c, tax = s.table, config.cost, config.tax
    cost = (
        c.pv * t.pv_kw + c.wt * t.wt_kw + c.bess * (t.bess_charge_kw + t.bess_discharge_kw)
        + c.electrolyzer * t.elz_power_kw + c.hss_out * t.h2_demand_kg
        + tax.res * (t.pv_kw + t.wt_kw) + tax.grid(config.grid.co2_factor) * t.grid_buy_kw
        + c.biomass * t.h2_produced_kg - c.h2_price * t.h2_demand_kg
        + t.price * (t.grid_buy_kw - t.grid_sell_kw)
    ).sum()
    assert s.objectives["f1"] == pytest.approx(cost, abs=1e-5)
    assert s.objectives["f3"] == pytest.approx(
        t.grid_sell_kw.sum() / (t.pv_kw + t.wt_kw).sum(), abs=1e-6)


def test_hourly_cost_floor_only_restricts(config, data):
    free, floored = (IEHModel(replace(config, nonnegative_hourly_cost=flag), data)
                     for flag in (False, True))
    assert floored.optimize(floored.f1) >= free.optimize(free.f1) - 1e-6


def test_tax_units(config):
    assert config.tax.res == pytest.approx(0.00011)
    published = IEHConfig.published_run().tax
    assert published.res == pytest.approx(0.0011)
    assert published.grid(0) == pytest.approx(config.tax.grid(0)) == pytest.approx(0.00152)


def test_input_validation():
    good = pd.DataFrame({"load_kw": [1, 2], "price_usd_per_kwh": [1, 2], "h2_demand_kg": [1, 1],
                         "pv_kw": [0, 1], "wt_kw": [1, 1]})
    assert ForecastData.from_frame(good).horizon == 2
    with pytest.raises(ValueError, match="missing columns"):
        ForecastData.from_frame(good.drop(columns="pv_kw"))
    with pytest.raises(ValueError, match="negative"):
        ForecastData.from_frame(good.assign(wt_kw=[-1, 1]))
    with pytest.raises(FileNotFoundError, match="data_requirements"):
        ForecastData.from_csv("does_not_exist.csv")
