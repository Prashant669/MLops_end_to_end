"""Load and check the personal settings file (config/settings.yaml).

The app is suggestion-only: no capital, no orders. These settings decide
which time windows to score, how many suggestions to show, and the minimum
quality a suggestion needs.

Input:  a YAML file you edit by hand.
Output: a validated Settings object that every later step reads,
        or a clear error listing each value that is wrong.
"""

from __future__ import annotations

import sys
from enum import Enum
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
HORIZON_ORDER = ("1w", "2w", "3w", "1m", "3m", "6m", "1y")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SortBy(str, Enum):
    probability = "probability"
    expected_return = "expected_return"


class Investor(Strict):
    country: str = Field(min_length=2, max_length=2)
    base_currency: str = Field(min_length=3, max_length=3)


class Horizon(Strict):
    label: str
    trading_days: int = Field(ge=1, le=400)
    min_expected_return_pct: float
    top_n: int = Field(ge=1, le=100)

    @property
    def calendar_days(self) -> int:
        """Holding period in calendar days, for tax (252 trading days = 366 calendar days, long-term)."""
        return -(-self.trading_days * 366 // 252)


class Horizons(Strict):
    model_config = ConfigDict(extra="allow", frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _build(cls, raw):
        if not isinstance(raw, dict) or not raw:
            raise ValueError("give at least one horizon")
        return {str(k): (v if isinstance(v, Horizon) else Horizon.model_validate(v)) for k, v in raw.items()}

    @model_validator(mode="after")
    def _distinct_lengths(self) -> "Horizons":
        days = [h.trading_days for h in self.all().values()]
        if len(days) != len(set(days)):
            raise ValueError("two horizons have the same trading_days")
        return self

    def all(self) -> dict[str, Horizon]:
        """Every horizon, shortest first."""
        items = {k: v for k, v in (self.__pydantic_extra__ or {}).items() if isinstance(v, Horizon)}
        return dict(sorted(items.items(), key=lambda kv: kv[1].trading_days))

    def names(self) -> list[str]:
        return list(self.all())

    def get(self, name: str) -> Horizon:
        return self.all()[name]

    def ordered(self) -> list[Horizon]:
        return list(self.all().values())

    def for_days(self, days: int) -> str:
        """Name of the horizon closest to a holding period of `days` trading days."""
        return min(self.all().items(), key=lambda kv: abs(kv[1].trading_days - days))[0]


class SuggestionFilters(Strict):
    min_probability: float = Field(ge=0.5, le=1)
    min_avg_daily_value_cr: float = Field(ge=0)
    stop_loss_atr_multiple: float = Field(gt=0)
    returns_after_costs_and_tax: bool


class Markets(Strict):
    india_stocks: bool
    mutual_funds: bool
    ipos: bool
    us_stocks: bool


class DataSource(Strict):
    broker: str


class DataBudget(Strict):
    monthly_limit_inr: float = Field(ge=0)


class Settings(Strict):
    investor: Investor
    horizons: Horizons
    default_sort: SortBy
    suggestion_filters: SuggestionFilters
    markets: Markets
    data_source: DataSource
    data_budget: DataBudget

    @model_validator(mode="after")
    def _at_least_one_market(self) -> "Settings":
        if not any(self.markets.model_dump().values()):
            raise ValueError("turn on at least one market")
        return self


def load_settings(path: str | Path = DEFAULT_PATH) -> Settings:
    """Read and check the settings file. Raises ValueError with every problem listed."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is empty or not a YAML mapping")
    try:
        return Settings.model_validate(raw)
    except ValidationError as e:
        problems = "\n".join(
            f"  - {'.'.join(str(p) for p in err['loc']) or 'settings'}: {err['msg']}"
            for err in e.errors()
        )
        raise ValueError(f"{path} has problems:\n{problems}") from None


def summary(s: Settings) -> str:
    f = s.suggestion_filters
    order = "highest probability" if s.default_sort is SortBy.probability else "highest expected return"
    lines = ["Suggestion-only mode: no capital, no orders.", f"Default order: {order} first", "Horizons:"]
    for h in s.horizons.ordered():
        lines.append(
            f"  {h.label:<10} {h.trading_days:>3} trading days, top {h.top_n}, "
            f"expected return >= {h.min_expected_return_pct:g}%"
        )
    lines.append(
        f"Shown only if: chance of profit >= {f.min_probability:.0%}, "
        f"daily traded value >= {f.min_avg_daily_value_cr:g} crore"
        + (", returns after costs and tax" if f.returns_after_costs_and_tax else "")
    )
    on = [k for k, v in s.markets.model_dump().items() if v]
    lines.append(f"Markets on: {', '.join(on)}")
    lines.append(f"Price data from: {s.data_source.broker}; budget {s.data_budget.monthly_limit_inr:,.0f} INR/month")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = argv[0] if argv else DEFAULT_PATH
    try:
        s = load_settings(path)
    except (ValueError, OSError) as e:
        print(f"Settings NOT OK\n{e}", file=sys.stderr)
        return 1
    print("Settings OK\n" + summary(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
