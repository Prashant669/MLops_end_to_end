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
    assert s.horizons.short_term.top_n == 5
    assert s.default_sort.value == "probability"


def test_no_capital_or_order_settings():
    data = yaml.safe_load(DEFAULT_PATH.read_text())
    text = yaml.safe_dump(data)
    for word in ("capital", "order_placement", "mode"):
        assert word not in text


@pytest.mark.parametrize(
    "days, horizon",
    [(0, "very_short"), (90, "very_short"), (91, "short_term"), (365, "short_term"), (366, "long_term"), (3000, "long_term")],
)
def test_every_holding_period_maps_to_one_horizon(days, horizon):
    assert load_settings().horizons.for_days(days) == horizon


def test_gap_between_horizons_rejected(tmp_path):
    p = write(tmp_path, lambda d: d["horizons"]["short_term"].update(min_days=120))
    with pytest.raises(ValueError, match="without gaps"):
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
    p = write(tmp_path, lambda d: d["horizons"]["long_term"].update(top_n=0))
    with pytest.raises(ValueError, match="top_n"):
        load_settings(p)


def test_cli_reports_ok_and_failure(tmp_path, capsys):
    assert main([str(DEFAULT_PATH)]) == 0
    assert "Settings OK" in capsys.readouterr().out
    bad = write(tmp_path, lambda d: d["horizons"]["very_short"].update(min_expected_return_pct=-5))
    assert main([str(bad)]) == 1
    assert "min_expected_return_pct" in capsys.readouterr().err


def test_unknown_sort_rejected(tmp_path):
    p = write(tmp_path, lambda d: d.update(default_sort="random"))
    with pytest.raises(ValueError, match="default_sort"):
        load_settings(p)
