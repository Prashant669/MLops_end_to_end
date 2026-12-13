"""Step 3: all-in cost and tax of an Indian equity delivery trade.

Charges follow a discount broker's published delivery schedule (Zerodha-style).
They change from time to time: compare one result with a real contract note
and edit the constants below if they differ.
"""

from __future__ import annotations

from dataclasses import dataclass

BROKERAGE_PCT = 0.0          # delivery brokerage
STT_PCT = 0.10               # securities transaction tax, buy and sell
EXCHANGE_TXN_PCT = 0.00297   # NSE transaction charge
SEBI_FEE_PCT = 0.0001        # Rs 10 per crore
STAMP_DUTY_BUY_PCT = 0.015   # on the buy side only
GST_PCT = 18.0               # on brokerage + exchange charge + SEBI fee
DP_CHARGE_PER_SELL = 15.34   # depository charge per stock sold, rupees
DEFAULT_SLIPPAGE_PCT = 0.10  # each side, for liquid stocks

STCG_TAX_PCT = 20.0          # equity held 12 months or less
LTCG_TAX_PCT = 12.5          # equity held more than 12 months
LONG_TERM_DAYS = 365


@dataclass(frozen=True)
class TradeCost:
    buy_value: float
    sell_value: float
    stt: float
    exchange: float
    sebi: float
    stamp: float
    gst: float
    dp: float
    slippage: float

    @property
    def total(self) -> float:
        return self.stt + self.exchange + self.sebi + self.stamp + self.gst + self.dp + self.slippage


def round_trip_cost(buy_value: float, sell_value: float, slippage_pct: float = DEFAULT_SLIPPAGE_PCT) -> TradeCost:
    """Rupee cost of buying for buy_value and later selling for sell_value."""
    turnover = buy_value + sell_value
    brokerage = turnover * BROKERAGE_PCT / 100
    stt = turnover * STT_PCT / 100
    exchange = turnover * EXCHANGE_TXN_PCT / 100
    sebi = turnover * SEBI_FEE_PCT / 100
    stamp = buy_value * STAMP_DUTY_BUY_PCT / 100
    gst = (brokerage + exchange + sebi) * GST_PCT / 100
    slippage = turnover * slippage_pct / 100
    return TradeCost(buy_value, sell_value, stt, exchange, sebi, stamp, gst, DP_CHARGE_PER_SELL, slippage)


def round_trip_cost_pct(notional: float = 100_000, slippage_pct: float = DEFAULT_SLIPPAGE_PCT) -> float:
    """Cost of a round trip as a % of the amount invested (flat price assumed)."""
    return round_trip_cost(notional, notional, slippage_pct).total / notional * 100


def tax_rate_pct(holding_days: int) -> float:
    return LTCG_TAX_PCT if holding_days > LONG_TERM_DAYS else STCG_TAX_PCT


def net_return_pct(gross_pct: float, holding_days: int, notional: float = 100_000,
                   slippage_pct: float = DEFAULT_SLIPPAGE_PCT, after_tax: bool = True) -> float:
    """Gross % return to % return after costs and (on gains) tax.

    Tax is applied per trade at the full rate; the yearly long-term exemption
    is ignored, so this is slightly pessimistic.
    """
    sell = notional * (1 + gross_pct / 100)
    cost = round_trip_cost(notional, sell, slippage_pct).total
    net = (sell - notional - cost) / notional * 100
    if after_tax and net > 0:
        net *= 1 - tax_rate_pct(holding_days) / 100
    return net
