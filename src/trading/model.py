"""One set of models per horizon (1 week ... 1 year), tested walk-forward on years they never saw.

For each stock, day and horizon two LightGBM models give:
  * how much the stock should beat or lag the Nifty 50 (a regressor; target = stock return - Nifty return, in %)
  * the chance the trade ends in profit after costs and tax (a classifier)

Expected total return = predicted beat/lag + the Nifty's typical move over that horizon (from the training
years only). The low / middle / high range comes from how far off the model was on later, unseen years.
The chance of profit is calibrated on later years than the model was trained on, and checked on years
after that, so "60%" is tested on data neither step had seen.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from . import costs, paths
from .features import BASE_FEATURES, FEATURE_SETS, add_labels
from .settings import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    name: str
    days: int            # trading days held
    calendar_days: int   # for tax
    label: str           # e.g. "in 1 month (21 trading days)"
    title: str           # e.g. "1 month"


def windows(s: Settings) -> dict[str, Window]:
    return {n: Window(n, h.trading_days, h.calendar_days, f"in {h.label} ({h.trading_days} trading days)", h.label)
            for n, h in s.horizons.all().items()}


class NotEnoughHistory(RuntimeError):
    pass


MIN_TURNOVER_CR = 1.0     # train only on stocks with at least Rs 1 crore traded a day
SAMPLE_EVERY = 5          # use every 5th day for training, to limit overlap and memory
MIN_TRAIN_YEARS = 3       # years of labelled history before the first test year
MIN_TEST_YEARS = 2        # one to calibrate on, at least one more to check the calibration
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def net_pct(gross: np.ndarray, w: Window) -> np.ndarray:
    """Gross fraction -> % after round-trip costs and tax on gains."""
    cost = costs.round_trip_cost_pct()
    net = np.asarray(gross, dtype=float) * 100 - cost
    tax = costs.tax_rate_pct(w.calendar_days) / 100
    return np.where(net > 0, net * (1 - tax), net)


def training_frame(feats: pd.DataFrame, w: Window) -> pd.DataFrame:
    df = add_labels(feats, w.days)
    df = df[(df["turnover_cr_20"] >= MIN_TURNOVER_CR) & df["fwd_ret"].notna() & df["excess"].notna()]
    df = df.dropna(subset=["ret_126", "vol_60"])
    dates = np.sort(df["date"].unique())
    df = df[df["date"].isin(set(dates[::SAMPLE_EVERY]))].copy()
    df["y_excess"] = df["excess"] * 100            # regressor target: beat (+) or lag (-) the Nifty, in %
    df["y_net"] = net_pct(df["fwd_ret"].to_numpy(), w)
    df["y_profit"] = (df["y_net"] > 0).astype(int)  # classifier target: profit after costs and tax
    df["y_gross"] = df["fwd_ret"] * 100
    return df


def history_check(df: pd.DataFrame, w: Window) -> None:
    years = df["date"].dt.year.nunique() if len(df) else 0
    need = MIN_TRAIN_YEARS + MIN_TEST_YEARS
    if years < need:
        raise NotEnoughHistory(f"{w.title}: needs {need} years of history with known outcomes, has {years}. "
                               f"Load more history with `trading backfill --start` an earlier date.")


def index_mean(df: pd.DataFrame) -> float:
    """The Nifty 50's average move over this horizon in the given rows, in % (one value per date)."""
    d = df.drop_duplicates("date")
    return float(d["fwd_idx_ret"].mean() * 100) if len(d) else 0.0


def _fit(train: pd.DataFrame, features: list[str] = BASE_FEATURES) -> dict:
    X = train[features]
    reg = lgb.LGBMRegressor(objective="regression_l1", **PARAMS).fit(X, train["y_excess"])
    clf = lgb.LGBMClassifier(**PARAMS).fit(X, train["y_profit"])
    return {"reg": reg, "clf": clf, "features": list(features), "idx_mean": index_mean(train)}


def features_of(m: dict) -> list[str]:
    return m.get("features", BASE_FEATURES)


def _predict(m: dict, X: pd.DataFrame) -> pd.DataFrame:
    f = features_of(m)
    out = pd.DataFrame(index=X.index)
    out["p_raw"] = m["clf"].predict_proba(X[f])[:, 1]
    out["pred_excess"] = m["reg"].predict(X[f])
    out["idx_mean"] = m["idx_mean"]
    return out


def walk_forward(df: pd.DataFrame, w: Window, features: list[str] = BASE_FEATURES) -> pd.DataFrame:
    """Train on outcomes known before 1 Jan of year Y, predict year Y, roll forward."""
    years = sorted(df["date"].dt.year.unique())
    preds = []
    keep = ["date", "symbol", "fwd_ret", "fwd_idx_ret", "excess", "y_excess", "y_net", "y_profit", "y_gross", "ret_126"]
    for y in years[MIN_TRAIN_YEARS:]:
        start = pd.Timestamp(year=y, month=1, day=1)
        train = df[df["fwd_date"] < start]
        test = df[df["date"].dt.year == y]
        if len(train) < 2000 or test.empty:
            continue
        m = _fit(train, features)
        preds.append(pd.concat([test[keep], _predict(m, test)], axis=1))
        log.info("%s: tested %s on %d rows", w.name, y, len(test))
    return pd.concat(preds) if preds else pd.DataFrame()


QUANTILES = (0.1, 0.5, 0.9)


def _calibration(rows: pd.DataFrame) -> dict:
    """Chance curve and range errors learned from `rows` (out-of-sample predictions with known outcomes)."""
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(rows["p_raw"], rows["y_profit"])
    resid = rows["y_gross"] - (rows["pred_excess"] + rows["idx_mean"])
    return {"iso": iso, "resid_q": [float(np.quantile(resid, q)) for q in QUANTILES]}


def apply(cal: dict, pred: pd.DataFrame, w: Window) -> pd.DataFrame:
    out = pred.copy()
    out["p"] = cal["iso"].predict(out["p_raw"])
    centre = out["pred_excess"] + out["idx_mean"]
    for name, q in zip(("p10", "p50", "p90"), cal["resid_q"]):
        out[name] = net_pct((centre + q).to_numpy() / 100, w)
    out["p50"] = np.clip(out["p50"], out["p10"], out["p90"])
    return out


def cross_calibrate(oos: pd.DataFrame, w: Window) -> pd.DataFrame:
    """Each test year is calibrated only on earlier test years, so its check is honest. The first test year is used up."""
    years = sorted(oos["date"].dt.year.unique())
    out = []
    for y in years[1:]:
        before = oos[oos["date"].dt.year < y]
        if before["y_profit"].nunique() < 2:
            continue
        out.append(apply(_calibration(before), oos[oos["date"].dt.year == y], w))
    return pd.concat(out) if out else pd.DataFrame()


def reliability(ev: pd.DataFrame) -> list[dict]:
    bins = pd.cut(ev["p"], [0, .4, .45, .5, .55, .6, .65, .7, 1], include_lowest=True)
    t = ev.groupby(bins, observed=True).agg(calls=("y_profit", "size"), predicted=("p", "mean"), actual=("y_profit", "mean")).reset_index()
    t["bucket"] = t["p"].astype(str)
    return t.drop(columns="p").to_dict("records")


def backtest(ev: pd.DataFrame, w: Window, top_n: int, min_prob: float, every: int = 4) -> dict:
    """On every `every`th sampled date pick the top N by chance of profit; compare with the Nifty and a momentum rule."""
    dates = np.sort(ev["date"].unique())[::every]
    rows = []
    for d in dates:
        day = ev[ev["date"] == d]
        picks = day[day["p"] >= min_prob].nlargest(top_n, "p")
        if picks.empty:
            continue
        mom = day.nlargest(top_n, "ret_126")
        wrong = picks[picks["y_profit"] == 0]["y_net"]
        rows.append({"date": d, "year": pd.Timestamp(d).year, "model": picks["y_net"].mean(), "predicted": picks["p50"].mean(),
                     "loss_when_wrong": wrong.mean() if len(wrong) else np.nan, "profit_hit": picks["y_profit"].mean(),
                     "beat_index": (picks["excess"] > 0).mean(), "momentum": mom["y_net"].mean(),
                     "index": float(net_pct(np.array([day["fwd_idx_ret"].iloc[0]]), w)[0]), "calls": len(picks)})
    r = pd.DataFrame(rows)
    if r.empty:
        return {"periods": 0, "calls": 0}
    by_year = r.groupby("year").agg(model=("model", "mean"), momentum=("momentum", "mean"), index=("index", "mean"),
                                    hit=("profit_hit", "mean")).round(2)
    return {
        "periods": int(len(r)), "calls": int(r["calls"].sum()),
        "hit_rate": float(r["profit_hit"].mean()), "beat_index_rate": float(r["beat_index"].mean()),
        "avg_return_pct": float(r["model"].mean()), "avg_predicted_pct": float(r["predicted"].mean()),
        "avg_loss_when_wrong_pct": float(r["loss_when_wrong"].mean()), "momentum_avg_pct": float(r["momentum"].mean()),
        "index_avg_pct": float(r["index"].mean()),
        "years_beating_index": int((by_year["model"] > by_year["index"]).sum()), "years": int(len(by_year)),
        "by_year": by_year.reset_index().to_dict("records"),
        "first": str(pd.Timestamp(r["date"].min()).date()), "last": str(pd.Timestamp(r["date"].max()).date()),
    }


def evaluate(df: pd.DataFrame, w: Window, features: list[str], top_n: int, min_prob: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Walk-forward predictions, honest calibration, and the backtest of the top picks."""
    oos = walk_forward(df, w, features)
    if oos.empty:
        raise NotEnoughHistory(f"{w.title}: the walk-forward test produced no predictions")
    ev = cross_calibrate(oos, w)
    if ev.empty:
        raise NotEnoughHistory(f"{w.title}: not enough test years to check the calibration")
    return oos, ev, backtest(ev, w, top_n, min_prob)


def chosen_features(window: str) -> tuple[str, list[str]]:
    """The feature set `trading compare-features` found best for this horizon; the base set until it has run."""
    p = paths.reports_dir() / "feature_test.json"
    if p.exists():
        name = json.loads(p.read_text()).get(window, {}).get("use", "base")
        if name in FEATURE_SETS:
            return name, FEATURE_SETS[name]
    return "base", BASE_FEATURES


def compare_features(feats: pd.DataFrame, w: Window, top_n: int, min_prob: float, candidate: str = "base+weekly") -> dict:
    """Same rows, same years, same rules: the current clues vs the current clues plus the candidate ones.

    The candidate is kept only if it ranks stocks better (AUC of the chance of profit) in most test years
    AND its top picks did at least as well after costs and tax.
    """
    df = training_frame(feats, w)
    history_check(df, w)
    out = {}
    for name in ("base", candidate):
        _, ev, bt = evaluate(df, w, FEATURE_SETS[name], top_n, min_prob)
        auc = ev.groupby(ev["date"].dt.year).apply(lambda g: roc_auc_score(g["y_profit"], g["p_raw"]) if g["y_profit"].nunique() > 1 else np.nan)
        out[name] = {"auc_by_year": {int(k): round(float(v), 4) for k, v in auc.items()},
                     "auc": round(float(roc_auc_score(ev["y_profit"], ev["p_raw"])), 4),
                     "hit_rate": bt.get("hit_rate"), "avg_return_pct": bt.get("avg_return_pct"), "calls": bt.get("calls")}
    years = [y for y in out["base"]["auc_by_year"] if y in out[candidate]["auc_by_year"]]
    wins = sum(out[candidate]["auc_by_year"][y] > out["base"]["auc_by_year"][y] for y in years)
    better_picks = (out[candidate]["avg_return_pct"] or -1e9) >= (out["base"]["avg_return_pct"] or -1e9)
    keep = wins > len(years) / 2 and better_picks
    return {**out, "years": years, "candidate_won_years": wins, "use": candidate if keep else "base",
            "verdict": (f"keep {candidate}: better ranking in {wins} of {len(years)} test years and picks did at least as well"
                        if keep else f"keep base: {candidate} ranked better in {wins} of {len(years)} test years"
                        + (", but its top picks earned less" if not better_picks else ", not a majority"))}


def report_path(window: str):
    return paths.reports_dir() / f"backtest_{window}.json"


def train_window(feats: pd.DataFrame, w: Window, top_n: int, min_prob: float) -> dict:
    """Test, calibrate, then train the final models on all history and save them with their report."""
    set_name, features = chosen_features(w.name)
    df = training_frame(feats, w)
    try:
        history_check(df, w)
        oos, ev, bt = evaluate(df, w, features, top_n, min_prob)
    except NotEnoughHistory as e:
        (paths.models_dir() / f"{w.name}.joblib").unlink(missing_ok=True)
        meta = {"window": w.name, "status": "not_enough_history", "message": str(e),
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        report_path(w.name).write_text(json.dumps(meta, indent=2))
        raise
    coverage = float(((ev["y_net"] >= ev["p10"]) & (ev["y_net"] <= ev["p90"])).mean())
    final = _fit(df, features)
    cal = _calibration(oos)
    version = f"{w.name}-{datetime.now(timezone.utc):%Y%m%d}"
    meta = {
        "window": w.name, "status": "ok", "version": version, "trading_days": w.days,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(df)), "train_from": str(df["date"].min().date()), "train_to": str(df["date"].max().date()),
        "checked_rows": int(len(ev)), "checked_from": str(ev["date"].min().date()), "checked_to": str(ev["date"].max().date()),
        "base_profit_rate": float(ev["y_profit"].mean()), "range_coverage": coverage, "range_target": 0.8,
        "nifty_typical_pct": final["idx_mean"], "feature_set": set_name, "features": features, "backtest": bt,
        "reliability": reliability(ev), "cost_round_trip_pct": costs.round_trip_cost_pct(),
    }
    joblib.dump({"model": final, "calibration": cal, "meta": meta}, paths.models_dir() / f"{w.name}.joblib")
    report_path(w.name).write_text(json.dumps(meta, indent=2, default=str))
    return meta


def load(window: str) -> dict | None:
    p = paths.models_dir() / f"{window}.joblib"
    if not p.exists():
        return None
    b = joblib.load(p)
    return b if "calibration" in b else None   # models from before the 7-horizon change need `trading train`


def score(bundle: dict, X: pd.DataFrame, w: Window) -> pd.DataFrame:
    p = apply(bundle["calibration"], _predict(bundle["model"], X), w)
    p["contrib"] = list(bundle["model"]["clf"].predict(X[features_of(bundle["model"])], pred_contrib=True)[:, :-1])
    return p
