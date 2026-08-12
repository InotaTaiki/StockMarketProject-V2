# StockMarketProject

A beginner-friendly stock dashboard that uses a LightGBM model to generate simple buy/sell signals and a TradingView chart for visualization. This project is for educational purposes only.

## What it is

- A small web dashboard (FastAPI + frontend) that fetches price, financials, and news sentiment data and generates a simple ML-based buy probability.
- A training pipeline using `train_model.py` to build a LightGBM model trained on historical price and financial data.

Note: Polygon (polygon.io) has rebranded to Massive (massive.com). The code uses the Massive API base URL where applicable. If you see references to "Polygon" in older docs or variable names, they refer to the same service.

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

2. Add your Polygon API key to `.env`:

```text
POLYGON_API_KEY=your_polygon_api_key_here
ALPHA_VANTAGE_API_KEY=
```

3. Train the model (creates `models/lightgbm_stock_signal.pkl`):

```bash
python train_model.py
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
