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
HORIZON_NAMES = ("very_short", "short_term", "long_term")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Review(str, Enum):
    daily = "daily"
    weekly = "weekly"
    monthly = "monthly"


class SortBy(str, Enum):
    probability = "probability"
    expected_return = "expected_return"


class Investor(Strict):
    country: str = Field(min_length=2, max_length=2)
    base_currency: str = Field(min_length=3, max_length=3)


class Horizon(Strict):
    label: str
    min_days: int = Field(ge=0)
    max_days: int | None = Field(default=None, gt=0)
    min_expected_return_pct: float = Field(ge=0)
    top_n: int = Field(ge=1, le=100)
    review: Review

    @model_validator(mode="after")
    def _days_in_order(self) -> "Horizon":
        if self.max_days is not None and self.max_days < self.min_days:
            raise ValueError("max_days must be at least min_days")
        return self


class Horizons(Strict):
    very_short: Horizon
    short_term: Horizon
    long_term: Horizon

    @model_validator(mode="after")
    def _ranges_follow_each_other(self) -> "Horizons":
        ordered = self.ordered()
        for earlier, later in zip(ordered, ordered[1:]):
            if earlier.max_days is None or later.min_days != earlier.max_days + 1:
                raise ValueError(
                    f"horizons must follow each other without gaps or overlaps: "
                    f"'{earlier.label}' ends at {earlier.max_days}, "
                    f"'{later.label}' starts at {later.min_days}"
                )
        if ordered[-1].max_days is not None:
            raise ValueError("long_term must have no upper limit (max_days: null)")
        return self

    def ordered(self) -> list[Horizon]:
        return [getattr(self, n) for n in HORIZON_NAMES]

    def for_days(self, days: int) -> str:
        """Name of the time window a holding period of `days` belongs to."""
        for name in HORIZON_NAMES:
            h: Horizon = getattr(self, name)
            if days >= h.min_days and (h.max_days is None or days <= h.max_days):
                return name
        raise ValueError(f"no horizon covers {days} days")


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
    lines = ["Suggestion-only mode: no capital, no orders.", f"Default order: {order} first", "Time windows:"]
    for h in s.horizons.ordered():
        lines.append(
            f"  {h.label:<30} top {h.top_n}, expected return >= {h.min_expected_return_pct:g}%, "
            f"refreshed {h.review.value}"
        )
    lines.append(
        f"Shown only if: probability >= {f.min_probability:.0%}, "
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
