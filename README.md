# MLops_end_to_end

Personal, grounded stock suggestion app (Indian and US stocks, mutual funds, IPOs).
Built one small step at a time; see the design doc for the full plan.

## Step 1: settings

`config/settings.yaml` holds your choices: the three time windows
(very short 0-3 months, short term 3-12 months, long term over 1 year), how many
suggestions to show and the minimum expected return and probability for each,
markets, data source and data budget. The app only suggests: no capital, no orders.

Check the file after editing it:

```
pip install -e ".[dev]"
python -m trading.settings     # prints "Settings OK" and a summary, or lists every problem
pytest
```
