"""Command line: `trading <command>`. Run `trading --help` for the list."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

from . import paths


def _d(s: str) -> date:
    return date.fromisoformat(s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="trading", description="Grounded stock and fund suggestions, run on your own computer.")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check-settings", help="check config/settings.yaml")
    b = sub.add_parser("backfill", help="download and load history (first run: 10+ years)")
    b.add_argument("--start", type=_d, default=date.today() - timedelta(days=365 * 12))
    b.add_argument("--end", type=_d, default=date.today())
    b.add_argument("--no-navs", action="store_true")
    sub.add_parser("train", help="retrain the models and rewrite the backtest reports (monthly)")
    dly = sub.add_parser("daily", help="evening job: fetch today's files and refresh suggestions")
    dly.add_argument("--date", type=_d, default=None)
    sg = sub.add_parser("suggest", help="refresh suggestions from data already loaded")
    sg.add_argument("--as-of", type=_d, default=None)
    sub.add_parser("health", help="data-health report for the last 30 trading days")
    dm = sub.add_parser("demo", help="build a demo with made-up data (no internet) in data/demo")
    dm.add_argument("--years", type=int, default=8)
    sf = sub.add_parser("show-features", help="print one stock's clues for its latest day, in plain words")
    sf.add_argument("--symbol", required=True)
    sub.add_parser("compare-features", help="test whether the weekly clues improve the models; train uses the winner")
    sub.add_parser("dashboard", help="open the dashboard in your browser")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    if a.cmd == "check-settings":
        from .settings import main as check
        return check([])
    if a.cmd == "demo":
        os.environ["TRADING_DATA_DIR"] = str(paths.ROOT / "data" / "demo")
        from . import demo
        print(json.dumps(demo.build(years=a.years), indent=2, default=str))
        print("\nDemo data is for tests only; the dashboard never shows it unless you set TRADING_DATA_DIR=data/demo")
        return 0
    if a.cmd == "dashboard":
        app = Path(__file__).with_name("app.py")
        d = paths.dashboard_dir()
        os.environ["TRADING_DATA_DIR"] = str(d)
        port = 8501
        print(f"Data: {d}{'  (DEMO DATA, because TRADING_DATA_DIR points at it)' if (d / 'DEMO').exists() else ''}")
        print(f"Opening http://localhost:{port}  (press Ctrl+C here to stop)")
        import threading, webbrowser
        threading.Timer(3, webbrowser.open, [f"http://localhost:{port}"]).start()
        # headless skips Streamlit's first-run email prompt; .streamlit/config.toml sets the same
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app),
                                "--server.headless", "true", "--server.port", str(port),
                                "--browser.gatherUsageStats", "false"], cwd=paths.ROOT)

    from . import pipeline
    from .store import DatabaseBusy
    try:
        if a.cmd == "backfill":
            print(json.dumps(pipeline.backfill(a.start, a.end, navs=not a.no_navs), indent=2, default=str))
        elif a.cmd == "show-features":
            print(pipeline.show_features(a.symbol.upper()))
        elif a.cmd == "compare-features":
            res = pipeline.compare_features()
            for name, r in res.items():
                print(f"{name}: {r['verdict']}")
                for k in ("base", "base+weekly"):
                    if k in r:
                        print(f"   {k:12s} ranking score (AUC) {r[k]['auc']:.3f}   top-pick hit rate {r[k]['hit_rate'] or 0:.0%}   avg return per pick {r[k]['avg_return_pct'] or 0:+.1f}%")
            print("\nNow run `trading train`; it uses the winning set for each window.")
        elif a.cmd == "train":
            print(json.dumps(pipeline.train(), indent=2, default=str))
        elif a.cmd == "daily":
            print(json.dumps(pipeline.daily(a.date), indent=2, default=str))
        elif a.cmd == "suggest":
            doc = pipeline.suggest(as_of=a.as_of)
            print(f"{sum(1 for x in doc['suggestions'] if x['passes_filters'])} suggestions for {doc['as_of']}")
        elif a.cmd == "health":
            print(pipeline.health().to_string(index=False))
    except DatabaseBusy as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
