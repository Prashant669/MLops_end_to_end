import pytest

from trading import costs


def test_round_trip_cost_breakdown():
    c = costs.round_trip_cost(100_000, 100_000, slippage_pct=0)
    assert c.stt == pytest.approx(200)
    assert c.stamp == pytest.approx(15)
    assert c.exchange == pytest.approx(5.94)
    assert c.gst == pytest.approx((5.94 + 0.2) * 0.18)
    assert 230 < c.total < 245


def test_net_return_short_and_long_tax():
    short = costs.net_return_pct(10, holding_days=60, slippage_pct=0)
    long = costs.net_return_pct(10, holding_days=400, slippage_pct=0)
    assert long > short
    assert short == pytest.approx((10 - costs.round_trip_cost(1e5, 1.1e5, 0).total / 1e3) * 0.8, rel=1e-6)


def test_losses_are_not_taxed_but_costs_add():
    assert costs.net_return_pct(-5, 30) < -5
