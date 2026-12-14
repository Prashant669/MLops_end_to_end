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
    assert s.horizons.get("3m").top_n == 5
    assert s.horizons.names() == ["1w", "2w", "3w", "1m", "3m", "6m", "1y"]
    assert s.horizons.get("1y").calendar_days > 365 >= s.horizons.get("6m").calendar_days
    assert s.default_sort.value == "probability"


def test_no_capital_or_order_settings():
    data = yaml.safe_load(DEFAULT_PATH.read_text())
    text = yaml.safe_dump(data)
    for word in ("capital", "order_placement", "mode"):
        assert word not in text


@pytest.mark.parametrize("days, horizon", [(1, "1w"), (5, "1w"), (12, "2w"), (21, "1m"), (60, "3m"), (130, "6m"), (300, "1y")])
def test_holding_period_maps_to_nearest_horizon(days, horizon):
    assert load_settings().horizons.for_days(days) == horizon


def test_duplicate_horizon_length_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["horizons"]["2w"].update(trading_days=5))
    with pytest.raises(ValueError, match="same trading_days"):
        load_settings(p)


def test_horizon_typo_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["horizons"]["1m"].update(top_m=3))
    with pytest.raises(ValueError, match="top_m"):
        load_settings(p)


def test_capital_key_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["investor"].update(total_capital=100000))
    with pytest.raises(ValueError, match="total_capital"):
        load_settings(p)


def test_typo_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["suggestion_filters"].update(min_probabilty=0.6))
    with pytest.raises(ValueError, match="min_probabilty"):
        load_settings(p)


def test_probability_below_coin_flip_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["suggestion_filters"].update(min_probability=0.4))
    with pytest.raises(ValueError, match="min_probability"):
        load_settings(p)


def test_top_n_must_be_positive(tmp_path):
    p = write(tmp_path, lambda d: d["horizons"]["1y"].update(top_n=0))
    with pytest.raises(ValueError, match="top_n"):
        load_settings(p)


def test_cli_reports_ok_and_failure(tmp_path, capsys):
    assert main([str(DEFAULT_PATH)]) == 0
    assert "Settings OK" in capsys.readouterr().out
    bad = write(tmp_path, lambda d: d["horizons"]["1w"].update(trading_days=0))
    assert main([str(bad)]) == 1
    assert "trading_days" in capsys.readouterr().err


def test_unknown_sort_rejected(tmp_path):
    p = write(tmp_path, lambda d: d.update(default_sort="random"))
    with pytest.raises(ValueError, match="default_sort"):
        load_settings(p)
