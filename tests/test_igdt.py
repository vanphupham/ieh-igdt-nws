import pytest

from ieh import PARAMETERS, IEHModel, InfeasibleError, RiskAverse, RiskSeeker


def min_cost(config, data, alpha, direction):
    model = IEHModel(config, data, alpha, direction)
    return model.optimize(model.f1)


@pytest.mark.parametrize("name", PARAMETERS)
def test_risk_averse_horizon_is_maximal(config, data, name):
    r = RiskAverse(config, data).solve(0.1, [name])
    limit, a = r.limits["f1"], r.alpha[name]
    assert 0 < a <= 1
    assert r.schedule.objectives["f1"] <= limit + 1e-3
    assert min_cost(config, data, {name: a}, 1) <= limit + 1e-3
    if a < 1 - 1e-6:  # a slightly larger deviation breaks the cost limit
        assert min_cost(config, data, {name: min(1.0, a + 0.01)}, 1) > limit


def test_risk_seeker_horizon_is_minimal(config, data):
    r = RiskSeeker(config, data).solve(0.5, ["wt"])
    limit, a = r.limits["f1"], r.alpha["wt"]
    assert a > 0
    assert min_cost(config, data, {"wt": a}, -1) <= limit + 1e-3
    assert min_cost(config, data, {"wt": 0.98 * a}, -1) > limit


def test_common_horizon_and_total(config, data):
    ra = RiskAverse(config, data)
    common = ra.solve(0.1)
    assert set(round(a, 6) for a in common.alpha.values()) == {round(common.horizon, 6)}
    total = ra.solve(0.1, aggregate="sum", alpha_max=dict.fromkeys(PARAMETERS, 0.1))
    assert total.horizon >= 5 * min(common.horizon, 0.1) - 1e-5
    assert max(total.alpha.values()) <= 0.1 + 1e-6


def test_horizon_grows_with_budget(config, data):
    ra = RiskAverse(config, data)
    assert ra.solve(0.2, ["load"]).horizon > ra.solve(0.05, ["load"]).horizon


def test_limits_move_in_the_right_direction(config, data):
    ra, rs = RiskAverse(config, data), RiskSeeker(config, data)
    f = ra.base.objectives["f1"]
    assert rs.objective_limit("f1", 0.1) < f < ra.objective_limit("f1", 0.1)


def test_unattainable_target(config, data):
    with pytest.raises(InfeasibleError):
        RiskSeeker(config, data).solve(1000.0, ["pv"])
