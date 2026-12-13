from pathlib import Path

import pytest
import yaml

from trading.settings import DEFAULT_PATH, load_settings, main


def write(tmp_path: Path, change) -> Path:
    data = yaml.safe_load(DEFAULT_PATH.read_text())
    change(data)
    p = tmp_path / "settings.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_default_file_is_valid():
    s = load_settings()
    assert s.mode.value == "paper"
    assert s.capital_for("long_term") == 60_000


@pytest.mark.parametrize(
    "days, horizon",
    [(0, "very_short"), (90, "very_short"), (91, "short_term"), (365, "short_term"), (366, "long_term"), (3000, "long_term")],
)
def test_every_holding_period_maps_to_one_horizon(days, horizon):
    assert load_settings().horizons.for_days(days) == horizon


def test_shares_must_sum_to_100(tmp_path):
    p = write(tmp_path, lambda d: d["horizons"]["long_term"].update(capital_share_pct=50))
    with pytest.raises(ValueError, match="add up to 100"):
        load_settings(p)


def test_gap_between_horizons_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["horizons"]["short_term"].update(min_days=120))
    with pytest.raises(ValueError, match="without gaps"):
        load_settings(p)


def test_unknown_key_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["risk_limits"].update(max_single_stok_pct=5))
    with pytest.raises(ValueError, match="max_single_stok_pct"):
        load_settings(p)


def test_probability_below_coin_flip_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["risk_limits"].update(min_probability=0.4))
    with pytest.raises(ValueError, match="min_probability"):
        load_settings(p)


def test_live_api_trading_blocked(tmp_path):
    def change(d):
        d["mode"] = "live"
        d["broker"]["order_placement"] = "api"
    with pytest.raises(ValueError, match="not allowed yet"):
        load_settings(write(tmp_path, change))


def test_cli_reports_ok_and_failure(tmp_path, capsys):
    assert main([str(DEFAULT_PATH)]) == 0
    assert "Settings OK" in capsys.readouterr().out
    bad = write(tmp_path, lambda d: d["investor"].update(total_capital=-1))
    assert main([str(bad)]) == 1
    assert "total_capital" in capsys.readouterr().err
