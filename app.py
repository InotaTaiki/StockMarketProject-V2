from dotenv import load_dotenv
load_dotenv()

import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import joblib
import pandas as pd
import numpy as np
import requests
import uvicorn

from data_sources import (
    _polygon_request,
    fetch_polygon_price_history,
    fetch_yfinance_financials,
    resolve_tradingview_symbol,
    fetch_sector_liability_threshold,
    fetch_polygon_news_sentiment,
)

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ── API key loaded from environment — never hardcoded ─────────────────────────
POLYGON_API_KEY = os.getenv("POLYGON_API_KEY", "").strip()
if not POLYGON_API_KEY:
    print(
        "WARNING: POLYGON_API_KEY is not set; live Polygon data will be unavailable. "
        "The app will use local fallback data where possible."
    )

MODEL_PATH       = Path("models/lightgbm_stock_signal.pkl")
DATA_PATH        = Path("data/apple_historical_prices.csv")
SAMPLE_DATA_PATH = Path("data/sample_training_data.csv")


# ── Helpers ────────────────────────────────────────────────────────────────────

def safe_pct(current: float, previous: float) -> float:
    if previous and previous != 0:
        return (current - previous) / previous
    return 0.0


def decode_value(value):
    if isinstance(value, dict):
        return value.get("value") or value.get("amount") or 0.0
    if value is None:
        return 0.0
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


def load_model() -> Optional[object]:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def fetch_price_history(ticker: str, days: int = 100) -> List[Dict]:
    return fetch_polygon_price_history(ticker, days=days)


def build_yfinance_quarterly_data(financials: pd.DataFrame) -> List[Dict]:
    """Convert yfinance's tidy statement rows to the app's quarterly-data shape."""
    if financials.empty:
        return []

    def _value(row: pd.Series, column: str) -> float:
        value = row.get(column)
        return float(value) if pd.notna(value) else 0.0

    ordered = financials.sort_values("date", ascending=False).head(4)
    quarters = []
    for _, row in ordered.iterrows():
        quarters.append({
            "period": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "revenue": _value(row, "revenue"),
            "expenses": None,
            "assets": _value(row, "assets"),
            "liabilities": _value(row, "liabilities"),
            "cash_flow_value": _value(row, "cash_flow"),
            "revenue_growth_qoq": _value(row, "revenue_growth_qoq"),
            "asset_growth_qoq": _value(row, "asset_growth_qoq"),
            "net_income": _value(row, "net_income"),
        })

    if len(quarters) > 1:
        latest_income = quarters[0]["net_income"]
        prior_income = quarters[1]["net_income"]
        quarters[0]["earnings_surprise"] = (
            1.0 if latest_income > prior_income else
            -1.0 if latest_income < prior_income else
            0.0
        )
    elif quarters:
        quarters[0]["earnings_surprise"] = 0.0

    return quarters


def load_local_price_data(ticker: str) -> Optional[pd.DataFrame]:
    if ticker == "AAPL" and DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
        df = df.rename(columns={
            "Date": "date", "AAPL.Open": "open", "AAPL.High": "high",
            "AAPL.Low": "low", "AAPL.Close": "close",
            "AAPL.Volume": "volume", "AAPL.Adjusted": "adjusted",
        })
        return df.sort_values("date").reset_index(drop=True)
    if SAMPLE_DATA_PATH.exists():
        df = pd.read_csv(SAMPLE_DATA_PATH, parse_dates=["date"])
        return df.sort_values("date").reset_index(drop=True)
    return None


def build_fallback_result(ticker: str, df: pd.DataFrame) -> dict:
    """Used when Polygon API is unavailable and local CSV data exists."""
    if df.empty:
        return {
            'stock_name': ticker, 'current_price': 'N/A',
            'change': 0.0, 'change_percentage': 0.0, 'volume': 0,
            'buy_signal': False, 'buy_recommendation': 'Neutral',
            'confidence': 'Low', 'risk_level': 'Medium', 'growth_factor': 0,
            'quarterly_data': [], 'revenue_growth': None, 'asset_growth': None,
            'sell_signal': False, 'sell_recommendation': 'Normal',
            'sell_pressure': 0.0, 'sell_confidence': 'Low',
            'liability_ratio': None, 'liability_threshold': 0.60,
            'volume_anomaly_ratio': 1.0, 'earnings_surprise': 0.0,
            'indicator_mode': 'rule_based_indicators',
            'price_source_label': 'Local fallback (no data)',
        }

    last       = df.iloc[-1]
    last_close = float(last['close'])
    prev_close = float(df.iloc[-2]['close']) if len(df) >= 2 else last_close
    closes     = df['close'].tolist()
    volumes    = df['volume'].tolist() if 'volume' in df.columns else []

    ma20 = sum(closes[-20:]) / 20 if len(closes) >= 20 else last_close
    ma50 = sum(closes[-50:]) / 50 if len(closes) >= 50 else last_close

    ma_uptrend = ma20 > ma50 and last_close > ma50
    ma_downtrend = ma20 < ma50

    vol_avg   = sum(volumes[-10:]) / 10 if len(volumes) >= 10 else 1
    vol_ratio = float(np.clip(volumes[-1] / (vol_avg + 1), 0, 10)) if volumes else 1.0

    return {
        'stock_name':           ticker,
        'current_price':        round(last_close, 2),
        'change':               round(last_close - prev_close, 2) if len(df) >= 2 else 0.0,
        'change_percentage':    round(safe_pct(last_close, prev_close) * 100, 2) if len(df) >= 2 else 0.0,
        'volume':               int(last['volume']) if 'volume' in last and not pd.isna(last['volume']) else 0,
        'volume_anomaly_ratio': vol_ratio,
        'quarterly_data':       [],
        'revenue_growth':       None,
        'asset_growth':         None,
        'growth_factor':        0,
        'buy_signal':           ma_uptrend,
        'buy_recommendation':   'Uptrend' if ma_uptrend else 'Neutral',
        'confidence':           'Moderate' if ma_uptrend else 'Low',
        'risk_level':           'Medium',
        'sell_signal':          ma_downtrend,
        'sell_recommendation':  'Downtrend' if ma_downtrend else 'Normal',
        'sell_pressure':        7.0 if ma_downtrend else 2.0,
        'sell_confidence':      'Moderate' if ma_downtrend else 'Low',
        'liability_ratio':      None,
        'liability_threshold':  0.60,
        'earnings_surprise':    0.0,
        'indicator_mode':       'rule_based_indicators',
        'price_source_label':   'Local CSV fallback (non-live)',
    }


# ── Feature helper (retained for optional offline reference) ───────────────────

def build_model_features(
    agg_data: Dict,
    quarterly_data: List[Dict],
    price_history: List[Dict],
    sentiment: Dict = None,
) -> List[float]:
    """Build the 19 inference features in the same order as model training."""
    latest = quarterly_data[0] if quarterly_data else {}
    sentiment = sentiment or {}

    revenue_growth = float(latest.get("revenue_growth_qoq") or 0.0)
    asset_growth = float(latest.get("asset_growth_qoq") or 0.0)
    assets = float(latest.get("assets") or 0.0)
    liabilities = float(latest.get("liabilities") or 0.0)
    cash_flow_value = float(latest.get("cash_flow_value") or 0.0)
    earnings_surprise = float(latest.get("earnings_surprise", 0.0))
    liability_ratio = liabilities / assets if assets else 0.0
    cash_flow_to_assets = cash_flow_value / assets if assets else 0.0

    ph_df = pd.DataFrame(price_history)
    if ph_df.empty or "c" not in ph_df.columns:
        return [0.0] * 19

    closes = ph_df["c"].astype(float).tolist()
    volumes = ph_df["v"].astype(float).tolist()
    last_close = closes[-1] if closes else float(agg_data.get("c", 0.0))
    prev_close_1d = closes[-2] if len(closes) >= 2 else last_close
    close_5d = closes[-6] if len(closes) >= 6 else prev_close_1d
    close_10d = closes[-11] if len(closes) >= 11 else prev_close_1d

    return_1d = safe_pct(last_close, prev_close_1d)
    return_5d = safe_pct(last_close, close_5d)
    return_10d = safe_pct(last_close, close_10d)

    log_returns = np.log(ph_df["c"].astype(float).clip(lower=1e-9)).diff()
    log_return_slope_5d = float(log_returns.tail(5).mean()) if len(log_returns.dropna()) >= 5 else 0.0
    log_return_changes = log_returns.diff()
    log_return_acceleration_5d = (
        float(log_return_changes.tail(5).mean())
        if len(log_return_changes.dropna()) >= 5 else 0.0
    )

    pct_changes = [safe_pct(closes[i], closes[i - 1]) for i in range(1, len(closes))]
    volatility_10d = float(pd.Series(pct_changes).tail(10).std()) if len(pct_changes) >= 10 else 0.0
    volume_avg_10d = float(pd.Series(volumes).tail(10).mean()) if len(volumes) >= 10 else 0.0
    current_volume = float(volumes[-1]) if volumes else 0.0
    volume_anomaly_ratio = float(np.clip(current_volume / (volume_avg_10d + 1), 0, 10))
    price_change_pct = safe_pct(float(agg_data.get("c", 0.0)), float(agg_data.get("o", 0.0)))

    delta = ph_df["c"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-9)
    rsi_series = 100 - (100 / (1 + rs))
    rsi_14 = float(rsi_series.iloc[-1]) if not pd.isna(rsi_series.iloc[-1]) else 50.0

    ema12 = ph_df["c"].ewm(span=12, adjust=False).mean()
    ema26 = ph_df["c"].ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = float((macd_line - macd_signal).iloc[-1]) if len(macd_line) > 0 else 0.0

    return [
        price_change_pct,
        return_1d,
        return_5d,
        return_10d,
        log_return_slope_5d,
        log_return_acceleration_5d,
        volatility_10d,
        volume_avg_10d,
        volume_anomaly_ratio,
        float(np.clip(revenue_growth, -2.0, 2.0)),
        float(np.clip(asset_growth, -2.0, 2.0)),
        float(np.clip(liability_ratio, 0.0, 5.0)),
        float(np.clip(cash_flow_to_assets, -5.0, 5.0)),
        rsi_14,
        macd_hist,
        earnings_surprise,
        float(sentiment.get("news_sentiment_score", 0.0)),
        float(sentiment.get("news_volume_7d", 0.0)),
        float(sentiment.get("news_sentiment_momentum", 0.0)),
    ]


# Keep model artifact present on disk without using unverified ML probabilities for live calls
_ = load_model()


# ── Core data fetch ────────────────────────────────────────────────────────────

def fetch_stock_data(ticker: str) -> dict:
    # Polygon has rebranded to Massive; use Massive base URL
    base_url = "https://api.massive.com/v2"
    result   = {}

    if not isinstance(ticker, str):
        return {"error": "Invalid ticker"}

    normalized_ticker = ticker.strip().upper()
    if len(normalized_ticker) > 10 or not re.fullmatch(r"[A-Z.\-]+", normalized_ticker):
        return {"error": "Invalid ticker"}

    ticker = normalized_ticker

    try:
        # Previous day aggregate
        agg_url  = f"{base_url}/aggs/ticker/{ticker}/prev?adjusted=true&apiKey={POLYGON_API_KEY}"
        agg_data = {}
        try:
            agg_resp = requests.get(agg_url, timeout=10)
            agg_json = agg_resp.json()
            agg_data = agg_json.get("results", [{}])[0]
        except Exception:
            agg_data = {}

        if not agg_data or not isinstance(agg_data, dict):
            local = load_local_price_data(ticker)
            if local is not None:
                return build_fallback_result(ticker, local)
            raise ValueError("No price data available for ticker")

        # Price history (100 days to guarantee MA50 always has enough bars)
        price_history = fetch_price_history(ticker, days=100)

        # Compute volume anomaly and prior-close delta from price history when available
        ph_df_vol = pd.DataFrame(price_history)
        if not ph_df_vol.empty and "v" in ph_df_vol.columns:
            vols          = ph_df_vol["v"].astype(float).tolist()
            vol_avg       = float(pd.Series(vols).tail(10).mean()) if len(vols) >= 10 else 0.0
            vol_current   = float(vols[-1]) if vols else 0.0
            vol_anomaly   = float(np.clip(vol_current / (vol_avg + 1), 0, 10))
        else:
            vol_anomaly = 1.0

        current_close = float(agg_data.get("c") or 0.0)
        session_open = float(agg_data.get("o") or 0.0)
        prior_close: Optional[float] = None
        if not ph_df_vol.empty and "c" in ph_df_vol.columns:
            closes_series = pd.to_numeric(ph_df_vol["c"], errors="coerce").dropna()
            if len(closes_series) >= 2:
                if abs(float(closes_series.iloc[-1]) - current_close) < 1e-6:
                    prior_close = float(closes_series.iloc[-2])
                else:
                    prior_close = float(closes_series.iloc[-1])

        if prior_close and prior_close != 0.0:
            delta_val = round(current_close - prior_close, 2)
            delta_pct = round(safe_pct(current_close, prior_close) * 100, 2)
        else:
            delta_val = round(current_close - session_open, 2)
            delta_pct = round(safe_pct(current_close, session_open) * 100, 2)

        # Fetch current sentiment for reference — uses UTC date as as_of_date
        sentiment = fetch_polygon_news_sentiment(ticker, datetime.now(timezone.utc).date(), lookback_days=7)

        result["stock_name"]           = ticker
        result["chart_symbol"]         = resolve_tradingview_symbol(ticker)
        result["current_price"]        = current_close
        result["change"]               = delta_val
        result["change_percentage"]    = delta_pct
        result["volume"]               = agg_data.get("v", 0)
        result["volume_anomaly_ratio"] = vol_anomaly
        result["price_source_label"]   = "Previous session close (Polygon /prev)"

        # Use yfinance fundamentals; Massive statements require a paid data entitlement.
        quarterly_data = build_yfinance_quarterly_data(fetch_yfinance_financials(ticker))
        latest_quarter = quarterly_data[0] if quarterly_data else {}
        revenue_growth_fraction = latest_quarter.get("revenue_growth_qoq", 0.0)
        asset_growth_fraction = latest_quarter.get("asset_growth_qoq", 0.0)
        if latest_quarter:
            result["income_data"] = {
                "revenues": {"value": latest_quarter["revenue"]},
                "net_income_loss": {"value": latest_quarter["net_income"]},
            }
            result["balance_sheet"] = {
                "assets": {"value": latest_quarter["assets"]},
                "liabilities": {"value": latest_quarter["liabilities"]},
            }
            result["cash_flow_value"] = latest_quarter["cash_flow_value"]
            result["cash_flow"] = {
                "net_cash_flow": {"value": latest_quarter["cash_flow_value"]},
            }

        result["quarterly_data"]  = quarterly_data
        result["revenue_growth"]  = round(revenue_growth_fraction * 100, 2)
        result["asset_growth"]    = round(asset_growth_fraction   * 100, 2)
        result["buy_probability"] = None
        result["model_used"]      = False
        result["indicator_mode"]  = "rule_based_indicators"
        result["news_sentiment"]  = sentiment

        # ── Objective Trend & Fundamental Check (MA crossover + QoQ growth) ─
        closes = [bar.get("c", 0.0) for bar in price_history if bar.get("c")]
        ma20 = sum(closes[-20:]) / 20 if len(closes) >= 20 else None
        ma50 = sum(closes[-50:]) / 50 if len(closes) >= 50 else None

        ma_crossover   = ma20 is not None and ma50 is not None and ma20 > ma50
        fundamental_ok = revenue_growth_fraction > 0 and asset_growth_fraction > 0
        trend_aligned  = ma_crossover and fundamental_ok
        growth_factor  = round(
            max(0.0, min(10.0,
                (revenue_growth_fraction * 5) + (asset_growth_fraction * 5)
            )), 1
        )

        result["buy_signal"]         = trend_aligned
        result["buy_recommendation"] = "Uptrend" if trend_aligned else "Mixed / Neutral"
        result["confidence"]         = (
            "Strong"   if trend_aligned and growth_factor >= 7 else
            "Moderate" if trend_aligned else "Low"
        )
        result["risk_level"]   = (
            "Lower"    if trend_aligned and growth_factor >= 7 else
            "Moderate" if trend_aligned else "Elevated"
        )
        result["growth_factor"] = growth_factor

        # ── Downward Pressure Check (MA cross + QoQ contraction + leverage) ─
        death_cross   = ma20 is not None and ma50 is not None and ma20 < ma50
        sell_pressure = 0.0

        if revenue_growth_fraction < 0:          sell_pressure += 4.0
        if asset_growth_fraction   < 0:          sell_pressure += 2.0
        if result["change_percentage"] < -2:     sell_pressure += 2.0
        if death_cross:                          sell_pressure += 3.0

        latest_q        = quarterly_data[0] if quarterly_data else {}
        lat_assets      = latest_q.get("assets")
        lat_liab        = latest_q.get("liabilities")
        liability_ratio = None
        liab_threshold  = fetch_sector_liability_threshold(ticker)
        if lat_assets and lat_liab and lat_assets > 0:
            liability_ratio = lat_liab / lat_assets
            if liability_ratio > liab_threshold:
                sell_pressure += 2.0

        sell_pressure     = round(min(10.0, sell_pressure), 1)
        pressure_elevated = sell_pressure >= 5.0
        result["sell_signal"]         = pressure_elevated
        result["sell_recommendation"] = "Elevated Pressure" if pressure_elevated else "Normal"
        result["sell_pressure"]       = sell_pressure
        result["sell_confidence"]     = (
            "High"     if sell_pressure >= 7.0 else
            "Moderate" if sell_pressure >= 5.0 else "Low"
        )
        result["liability_ratio"]     = round(liability_ratio, 2) if liability_ratio is not None else None
        result["liability_threshold"] = liab_threshold
        result["earnings_surprise"]   = quarterly_data[0].get("earnings_surprise", 0.0) if quarterly_data else 0.0

    except Exception:
        local = load_local_price_data(ticker)
        if local is not None:
            return build_fallback_result(ticker, local)
        result = {
            "error": f"No data found for ticker {ticker}. It may be delisted or misspelled."
        }

    return result


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context={"request": request})


@app.get("/api/data")
async def get_data(ticker: str = Query(default="AAPL")):
    normalized_ticker = (ticker or "").strip().upper()
    if len(normalized_ticker) > 10 or not re.fullmatch(r"[A-Z.\-]+", normalized_ticker):
        return {"error": "Invalid ticker"}
    return fetch_stock_data(normalized_ticker)


@app.get("/api/news")
async def get_news(ticker: str = Query(default="AAPL")):
    normalized = (ticker or "").strip().upper()
    if len(normalized) > 10 or not re.fullmatch(r"[A-Z.\-]+", normalized):
        return {"error": "Invalid ticker", "articles": []}
    try:
        data = _polygon_request(
            "/v2/reference/news",
            {"ticker": normalized, "limit": 5, "order": "desc", "sort": "published_utc"},
        )
        raw = data.get("results", []) if isinstance(data, dict) else []
        articles = []
        for item in raw:
            articles.append({
                "title":     item.get("title", ""),
                "url":       item.get("article_url", ""),
                "publisher": item.get("publisher", {}).get("name", ""),
                "published": item.get("published_utc", ""),
                "image":     item.get("image_url", ""),
            })
        return {"ticker": normalized, "articles": articles}
    except Exception as e:
        return {"error": str(e), "articles": []}


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)