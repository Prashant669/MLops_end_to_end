"""Load and check the personal settings file (config/settings.yaml).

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


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Review(str, Enum):
    daily = "daily"
    weekly = "weekly"
    monthly = "monthly"


class Mode(str, Enum):
    paper = "paper"
    live = "live"


class OrderPlacement(str, Enum):
    manual = "manual"
    api = "api"


class Investor(Strict):
    country: str = Field(min_length=2, max_length=2)
    base_currency: str = Field(min_length=3, max_length=3)
    total_capital: float = Field(gt=0)


class Horizon(Strict):
    label: str
    min_days: int = Field(ge=0)
    max_days: int | None = Field(default=None, gt=0)
    capital_share_pct: float = Field(ge=0, le=100)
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
    def _shares_and_ranges(self) -> "Horizons":
        total = sum(h.capital_share_pct for h in self.ordered())
        if abs(total - 100) > 1e-6:
            raise ValueError(f"capital_share_pct must add up to 100, got {total:g}")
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
        return [self.very_short, self.short_term, self.long_term]

    def for_days(self, days: int) -> str:
        """Name of the horizon a holding period of `days` belongs to."""
        for name in ("very_short", "short_term", "long_term"):
            h: Horizon = getattr(self, name)
            if days >= h.min_days and (h.max_days is None or days <= h.max_days):
                return name
        raise ValueError(f"no horizon covers {days} days")


class RiskLimits(Strict):
    max_single_stock_pct: float = Field(gt=0, le=100)
    max_sector_pct: float = Field(gt=0, le=100)
    max_smallcap_and_ipo_pct: float = Field(ge=0, le=100)
    drawdown_brake_pct: float = Field(gt=0, le=100)
    stop_loss_atr_multiple: float = Field(gt=0)
    min_avg_daily_value_cr: float = Field(ge=0)
    max_pct_of_daily_volume: float = Field(gt=0, le=100)
    min_probability: float = Field(ge=0.5, le=1)

    @model_validator(mode="after")
    def _stock_within_sector(self) -> "RiskLimits":
        if self.max_single_stock_pct > self.max_sector_pct:
            raise ValueError("max_single_stock_pct cannot exceed max_sector_pct")
        return self


class Markets(Strict):
    india_stocks: bool
    mutual_funds: bool
    ipos: bool
    us_stocks: bool


class Broker(Strict):
    name: str
    order_placement: OrderPlacement


class DataBudget(Strict):
    monthly_limit_inr: float = Field(ge=0)


class Settings(Strict):
    investor: Investor
    horizons: Horizons
    risk_limits: RiskLimits
    markets: Markets
    broker: Broker
    data_budget: DataBudget
    mode: Mode

    @model_validator(mode="after")
    def _safe_defaults(self) -> "Settings":
        if not any(self.markets.model_dump().values()):
            raise ValueError("turn on at least one market")
        if self.mode is Mode.live and self.broker.order_placement is OrderPlacement.api:
            raise ValueError(
                "live mode with api order placement is not allowed yet; "
                "place orders manually until automation is approved"
            )
        return self

    def capital_for(self, horizon: str) -> float:
        """Rupees available to one horizon sleeve."""
        h: Horizon = getattr(self.horizons, horizon)
        return self.investor.total_capital * h.capital_share_pct / 100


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
    lines = [
        f"Mode: {s.mode.value}   Broker: {s.broker.name} ({s.broker.order_placement.value} orders)",
        f"Capital: {s.investor.total_capital:,.0f} {s.investor.base_currency}",
        "Horizons:",
    ]
    for name in ("very_short", "short_term", "long_term"):
        h: Horizon = getattr(s.horizons, name)
        lines.append(
            f"  {h.label:<30} {h.capital_share_pct:>5g}%  "
            f"= {s.capital_for(name):>12,.0f} {s.investor.base_currency}, reviewed {h.review.value}"
        )
    on = [k for k, v in s.markets.model_dump().items() if v]
    lines.append(f"Markets on: {', '.join(on)}")
    lines.append(f"Data budget: {s.data_budget.monthly_limit_inr:,.0f} INR/month")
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
