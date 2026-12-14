"""Steps 14-18: one model per time window, walk-forward backtest with costs and tax, calibration.

For each stock and day the model gives:
  * the chance it beats the Nifty 50 over the window (calibrated on out-of-sample results)
  * the 10th, 50th and 90th percentile of its return after costs and tax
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

from . import costs, paths
from sklearn.metrics import roc_auc_score

from .features import BASE_FEATURES, FEATURE_SETS, add_labels

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Window:
    name: str
    days: int            # trading days held
    calendar_days: int   # for tax
    per_year: bool       # show returns per year
    label: str
    model_name: str


WINDOWS = {
    "very_short": Window("very_short", 40, 60, False, "in 40 trading days (about 2 months)", "swing"),
    "short_term": Window("short_term", 180, 260, False, "in 180 trading days (about 9 months)", "positional"),
    "long_term": Window("long_term", 252, 366, True, "a year (next 12 months)", "quality-momentum"),
}

MIN_TURNOVER_CR = 1.0     # train only on stocks with at least Rs 1 crore traded a day
SAMPLE_EVERY = 5          # use every 5th day for training, to limit overlap and memory
MIN_TRAIN_YEARS = 3
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def net_pct(gross: np.ndarray, w: Window) -> np.ndarray:
    """Gross fraction -> % after round-trip costs and tax on gains (vectorised version of costs.net_return_pct)."""
    cost = costs.round_trip_cost_pct()
    net = gross * 100 - cost
    tax = costs.tax_rate_pct(w.calendar_days) / 100
    return np.where(net > 0, net * (1 - tax), net)


def training_frame(feats: pd.DataFrame, w: Window) -> pd.DataFrame:
    df = add_labels(feats, w.days)
    df = df[(df["turnover_cr_20"] >= MIN_TURNOVER_CR) & df["fwd_ret"].notna() & df["excess"].notna()]
    df = df.dropna(subset=["ret_126", "vol_60"])
    dates = np.sort(df["date"].unique())
    keep = set(dates[::SAMPLE_EVERY])
    df = df[df["date"].isin(keep)].copy()
    df["y_beat"] = (df["excess"] > 0).astype(int)
    df["y_net"] = net_pct(df["fwd_ret"].to_numpy(), w)
    return df


def _fit(train: pd.DataFrame, features: list[str] = BASE_FEATURES, quantiles: bool = True) -> dict:
    X = train[features]
    clf = lgb.LGBMClassifier(**PARAMS).fit(X, train["y_beat"])
    q = {a: lgb.LGBMRegressor(objective="quantile", alpha=a, **PARAMS).fit(X, train["y_net"]) for a in (0.1, 0.5, 0.9)} if quantiles else {}
    return {"clf": clf, "q": q, "features": list(features)}


def features_of(m: dict) -> list[str]:
    return m.get("features", BASE_FEATURES)


def _predict(m: dict, X: pd.DataFrame) -> pd.DataFrame:
    f = features_of(m)
    out = pd.DataFrame(index=X.index)
    out["p_raw"] = m["clf"].predict_proba(X[f])[:, 1]
    if not m["q"]:
        return out
    qs = np.sort(np.column_stack([m["q"][a].predict(X[f]) for a in (0.1, 0.5, 0.9)]), axis=1)
    out["p10"], out["p50"], out["p90"] = qs[:, 0], qs[:, 1], qs[:, 2]
    return out


def walk_forward(df: pd.DataFrame, w: Window, features: list[str] = BASE_FEATURES, quantiles: bool = True) -> pd.DataFrame:
    """Train on all years before Y (with a gap so no label overlaps Y), test on Y, roll forward."""
    years = sorted(df["date"].dt.year.unique())
    preds = []
    for y in years[MIN_TRAIN_YEARS:]:
        start = pd.Timestamp(year=y, month=1, day=1)
        train = df[df["fwd_date"] < start]
        test = df[df["date"].dt.year == y]
        if len(train) < 5000 or test.empty:
            continue
        m = _fit(train, features, quantiles)
        p = _predict(m, test)
        preds.append(pd.concat([test[["date", "symbol", "fwd_ret", "fwd_idx_ret", "excess", "y_beat", "y_net", "ret_126"]], p], axis=1))
        log.info("%s: tested %s on %d rows", w.name, y, len(test))
    return pd.concat(preds) if preds else pd.DataFrame()


def calibrate(oos: pd.DataFrame) -> tuple[IsotonicRegression, pd.DataFrame]:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(oos["p_raw"], oos["y_beat"])
    oos = oos.assign(p=iso.predict(oos["p_raw"]))
    bins = pd.cut(oos["p"], [0, .4, .45, .5, .55, .6, .65, .7, 1], include_lowest=True)
    table = oos.groupby(bins, observed=True).agg(calls=("y_beat", "size"), predicted=("p", "mean"), actual=("y_beat", "mean")).reset_index()
    table["bucket"] = table["p"].astype(str)
    return iso, table.drop(columns="p")


def backtest(oos: pd.DataFrame, w: Window, top_n: int, min_prob: float, every: int = 4) -> dict:
    """Pick the top N by calibrated chance on every `every`th sampled date; compare with the index and a momentum rule."""
    dates = np.sort(oos["date"].unique())[::every]
    rows = []
    for d in dates:
        day = oos[oos["date"] == d]
        picks = day[day["p"] >= min_prob].nlargest(top_n, "p")
        mom = day.nlargest(top_n, "ret_126")
        if picks.empty:
            continue
        wrong = picks[picks["y_beat"] == 0]["y_net"]
        rows.append({"date": d, "year": pd.Timestamp(d).year, "model": picks["y_net"].mean(),
                     "loss_when_wrong": wrong.mean() if len(wrong) else np.nan,
                     "model_hit": picks["y_beat"].mean(), "momentum": mom["y_net"].mean(),
                     "index": float(net_pct(np.array([day["fwd_idx_ret"].iloc[0]]), w)[0]), "calls": len(picks)})
    r = pd.DataFrame(rows)
    if r.empty:
        return {"periods": 0}
    by_year = r.groupby("year").agg(model=("model", "mean"), momentum=("momentum", "mean"), index=("index", "mean"), hit=("model_hit", "mean")).round(2)
    return {
        "periods": int(len(r)), "calls": int(r["calls"].sum()),
        "hit_rate": float(r["model_hit"].mean()),
        "avg_return_pct": float(r["model"].mean()),
        "avg_loss_when_wrong_pct": float(r["loss_when_wrong"].mean()), "momentum_avg_pct": float(r["momentum"].mean()),
        "index_avg_pct": float(r["index"].mean()),
        "years_beating_index": int((by_year["model"] > by_year["index"]).sum()), "years": int(len(by_year)),
        "by_year": by_year.reset_index().to_dict("records"),
        "first": str(pd.Timestamp(r["date"].min()).date()), "last": str(pd.Timestamp(r["date"].max()).date()),
    }


def chosen_features(window: str) -> tuple[str, list[str]]:
    """The feature set `trading compare-features` found best for this window; the base set until it has run."""
    p = paths.reports_dir() / "feature_test.json"
    if p.exists():
        name = json.loads(p.read_text()).get(window, {}).get("use", "base")
        if name in FEATURE_SETS:
            return name, FEATURE_SETS[name]
    return "base", BASE_FEATURES


def compare_features(feats: pd.DataFrame, w: Window, top_n: int, min_prob: float, candidate: str = "base+weekly") -> dict:
    """Same rows, same years, same rules: the current clues vs the current clues plus the candidate ones.

    The candidate is kept only if it ranks stocks better (AUC) in most test years
    AND its top picks did at least as well after costs and tax.
    """
    df = training_frame(feats, w)
    out = {}
    for name in ("base", candidate):
        oos = walk_forward(df, w, FEATURE_SETS[name])
        iso, _ = calibrate(oos)
        oos["p"] = iso.predict(oos["p_raw"])
        auc = oos.groupby(oos["date"].dt.year).apply(lambda g: roc_auc_score(g["y_beat"], g["p_raw"]) if g["y_beat"].nunique() > 1 else np.nan)
        bt = backtest(oos, w, top_n, min_prob)
        out[name] = {"auc_by_year": {int(k): round(float(v), 4) for k, v in auc.items()}, "auc": round(float(roc_auc_score(oos["y_beat"], oos["p_raw"])), 4),
                     "hit_rate": bt.get("hit_rate"), "avg_return_pct": bt.get("avg_return_pct"), "calls": bt.get("calls")}
    years = [y for y in out["base"]["auc_by_year"] if y in out[candidate]["auc_by_year"]]
    wins = sum(out[candidate]["auc_by_year"][y] > out["base"]["auc_by_year"][y] for y in years)
    better_picks = (out[candidate]["avg_return_pct"] or -1e9) >= (out["base"]["avg_return_pct"] or -1e9)
    keep = wins > len(years) / 2 and better_picks
    return {**out, "years": years, "candidate_won_years": wins, "use": candidate if keep else "base",
            "verdict": (f"keep {candidate}: better ranking in {wins} of {len(years)} test years and picks did at least as well"
                        if keep else f"keep base: {candidate} ranked better in {wins} of {len(years)} test years"
                        + (", but its top picks earned less" if not better_picks else ", not a majority"))}


def train_window(feats: pd.DataFrame, w: Window, top_n: int, min_prob: float) -> dict:
    set_name, features = chosen_features(w.name)
    df = training_frame(feats, w)
    if df.empty or df["date"].dt.year.nunique() < MIN_TRAIN_YEARS + 1:
        raise RuntimeError(f"{w.name}: need at least {MIN_TRAIN_YEARS + 1} years of history with labels")
    oos = walk_forward(df, w, features)
    if oos.empty:
        raise RuntimeError(f"{w.name}: walk-forward produced no out-of-sample predictions")
    iso, reliability = calibrate(oos)
    oos["p"] = iso.predict(oos["p_raw"])
    coverage = float(((oos["y_net"] >= oos["p10"]) & (oos["y_net"] <= oos["p90"])).mean())
    bt = backtest(oos, w, top_n, min_prob)
    final = _fit(df, features)
    version = f"{w.model_name}-{datetime.now(timezone.utc):%Y%m%d}"
    meta = {
        "window": w.name, "version": version, "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(df)), "train_from": str(df["date"].min().date()), "train_to": str(df["date"].max().date()),
        "oos_rows": int(len(oos)), "oos_hit_rate_all": float(oos["y_beat"].mean()),
        "range_coverage": coverage, "feature_set": set_name, "features": features, "backtest": bt,
        "reliability": reliability.to_dict("records"), "cost_round_trip_pct": costs.round_trip_cost_pct(),
    }
    joblib.dump({"model": final, "calibrator": iso, "meta": meta}, paths.models_dir() / f"{w.name}.joblib")
    (paths.reports_dir() / f"backtest_{w.name}.json").write_text(json.dumps(meta, indent=2, default=str))
    return meta


def load(window: str) -> dict | None:
    p = paths.models_dir() / f"{window}.joblib"
    return joblib.load(p) if p.exists() else None


def score(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    p = _predict(bundle["model"], X)
    p["p"] = bundle["calibrator"].predict(p["p_raw"])
    contrib = bundle["model"]["clf"].predict(X[features_of(bundle["model"])], pred_contrib=True)
    p["contrib"] = list(contrib[:, :-1])
    return p
