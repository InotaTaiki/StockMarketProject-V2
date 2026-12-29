# StockMarketProject

A beginner-friendly stock dashboard that uses a LightGBM model to generate simple buy/sell signals and a TradingView chart for visualization. This project is for educational purposes only.

## What it is

- A small web dashboard (FastAPI + frontend) that fetches live prices/news from Massive and uses yfinance quarterly fundamentals to generate a simple ML-based buy probability.
- A training pipeline using `train_model.py` to build a LightGBM model trained on historical price and financial data.

Note: Polygon (polygon.io) has rebranded to Massive (massive.com). The app uses Massive for live quotes, price bars, and news. Training prices and quarterly fundamentals use yfinance; the app uses yfinance for quarterly fundamentals too. Massive financial-statement endpoints require a plan entitlement, so this project does not call them. You do not need to upgrade Massive just to train with or display fundamentals in this configuration.

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

## Setup

1. Copy `.env.example` to `.env`:

```bash
cp .env.example .env
# On Windows PowerShell:
# copy .env.example .env
```

2. Add your Massive API key to `.env` for live quote, price-history, and news requests:

```text
POLYGON_API_KEY=your_polygon_api_key_here
ALPHA_VANTAGE_API_KEY=
```

`ALPHA_VANTAGE_API_KEY` is currently unused and can remain blank. yfinance fundamentals do not require a separate API key or subscription. Real-time exchange coverage and data display rights depend on your Massive account plan and applicable licensing.

3. Train the production model (creates or replaces `models/lightgbm_stock_signal.pkl`):

```bash
python train_model.py
```

Clicking VS Code's Run Python File button also trains and saves the production model. To run the non-saving SPY-relative experiment instead, pass `--relative-target`:

```bash
python train_model.py --relative-target
```

Other non-saving experiments:

```bash
python train_model.py --walk-forward
```

4. Run the web app locally:

```bash
python app.py
# then open http://127.0.0.1:8000 in your browser
```

## Retraining guidance

- Retrain monthly or quarterly after earnings seasons. By default `train_model.py` uses a local sentiment cache — set `max_live_weeks_per_ticker=1` temporarily to pull one recent week of sentiment per ticker when you want to grow the cache.

## Files to ignore / security

- Do NOT commit your `.env` file or `data/sentiment_cache.csv` to source control. See `.gitignore`.
- Model binaries (`models/*.pkl`) are large — train locally rather than committing.

## Disclaimer

This project is for educational use only and does not constitute investment advice. Always consult a licensed financial professional before making investment decisions.
