# MLops_end_to_end

Personal, grounded suggestion app for Indian stocks (NSE) and mutual funds (AMFI).
For each stock it shows, per time window, the expected return after costs and tax
(with a low/typical/high range), the chance the call is right, and the evidence
behind it. It only suggests: no capital input, no orders.

Every number comes from data files saved on disk (with a sha256 fingerprint) and from
models checked by a walk-forward backtest. The optional AI explanation may only use
numbers from that evidence and must cite it as [E1], [E2]...; anything else is
rejected and a plain template is used instead.

## Horizons

Seven holding periods, each with its own two models: 1 week, 2 weeks, 3 weeks, 1 month,
3 months, 6 months and 1 year (5 to 252 trading days). For each stock and horizon:

- a **return model** predicts how much the stock will beat or lag the Nifty 50, in %;
  adding the Nifty's typical move over that horizon gives the **expected total return**;
- a **profit model** gives the **chance of making a profit** after costs and tax;
- the **low / middle / high range** comes from how far off the return model was on later years it never saw.

Chances are calibrated only on years before the year they are checked on. A horizon without
enough history (5 years of known outcomes) says so instead of showing weak numbers.

Settings live in `config/settings.yaml` (top N, default sort, minimum probability
and return per window, markets). Check them with `trading check-settings`.

## Setup on a Mac

The Mac's built-in Python (3.9) is too old; the app needs 3.11 or newer.

```
# 1. Tools (Homebrew from https://brew.sh if you don't have it)
brew install python@3.12 libomp      # libomp is needed by LightGBM

# 2. A virtual environment with the new Python
cd "/path/to/MLops_end_to_end"
python3.12 -m venv .venv
source .venv/bin/activate              # run this in every new Terminal window

# 3. Install (a new pip is needed for an editable install)
python -m pip install --upgrade pip
pip install -e ".[dev,llm]"
```

Check it worked: `trading check-settings` should print "Settings OK".

## Get real data and suggestions

```
trading backfill --start 2019-01-01   # downloads NSE + AMFI history (takes a while)
trading compare-features               # optional: tests whether the weekly clues help each horizon
trading train                          # trains 2 models for each of the 7 horizons, writes test reports
trading daily                          # after 7 PM IST: fetch today, suggest, explain
trading dashboard                      # opens http://localhost:8501; Ctrl+C to stop
```

The dashboard shows only real data. If nothing has been fetched yet it says so and
lists these commands. Streamlit's first-run email question is switched off
(`.streamlit/config.toml`).

- Run `trading daily` each weekday evening (cron on Mac/Linux:
  `30 19 * * 1-5 cd /path/to/repo && .venv/bin/trading daily`).
- Re-run `trading train` once a month.
- `trading compare-features` tests whether the weekly clues (each of the last 4 weeks' price change,
  1-week volatility, volume and delivery) improve each window on held-out years; `trading train`
  then uses the winner per window (see `data/reports/feature_test.json`).
- `trading show-features --symbol TCS` prints one stock's clues for its latest day in plain words.
- `trading health` lists missing days, quarantined rows and file fingerprints.
- Data goes to `data/` (ignored by git). Set `TRADING_DATA_DIR` to put it elsewhere.

## AI explanations (optional)

Without credentials the app uses a template. To use Claude: `ant auth login`
(or set `ANTHROPIC_API_KEY`). Set `TRADING_NO_LLM=1` to switch it off.

## Things to check

- Brokerage, STT and stamp duty constants in `src/trading/costs.py` follow
  Zerodha delivery charges; compare them with one of your contract notes.
- Tax rates (STCG 20%, LTCG 12.5%) are in the same file.
- Backtest results are in `data/reports/backtest_<window>.json`; the dashboard shows
  them next to the live scorecard of past suggestions.

## Not built yet

Ranking your own picks, the IPO model, and US stocks (design doc steps 24-26).

## Tests

```
pytest -m "not slow"   # fast tests
pytest                  # includes a 2 minute end-to-end run on synthetic test data
                        # (`trading demo`; for testing only, never shown by default)
```
