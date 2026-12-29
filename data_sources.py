from dotenv import load_dotenv
load_dotenv()

import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import requests
import numpy as np
import pandas as pd
import yfinance as yf

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Shared analyzer instance — instantiating once is more efficient
_VADER = SentimentIntensityAnalyzer()

# ── API Keys ──────────────────────────────────────────────────────────────────
POLYGON_API_KEY       = os.getenv("POLYGON_API_KEY", "").strip()
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "").strip()
_MASSIVE_FINANCIALS_UNAVAILABLE = False

if not POLYGON_API_KEY:
    print(
        "POLYGON_API_KEY is not set; live Polygon financials will be unavailable. "
        "The training pipeline will fall back to yfinance data."
    )


def _polygon_request(path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    # Polygon has rebranded to Massive; keep function name for compatibility
    url     = f"https://api.massive.com{path}"
    payload = {"apiKey": POLYGON_API_KEY}
    if params:
        payload.update(params)
    try:
        response = requests.get(url, params=payload, timeout=15)
        response.raise_for_status()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status is not None:
            raise RuntimeError(f"Massive API request failed with HTTP {status}") from None
        raise RuntimeError(f"Massive API request failed ({type(exc).__name__})") from None
    return response.json()


# ── yfinance — used for ALL training data (price + financials) ────────────────

def fetch_yfinance_price_history(ticker: str, days: int = 2500) -> List[Dict[str, Any]]:
    """
    Fetches historical daily OHLCV bars via yfinance (free, no rate limit).
    Returns data in Polygon-compatible format for drop-in compatibility.
    Used for model training and as the live app's fundamentals source.
    """
    try:
        end   = datetime.utcnow().date()
        start = end - timedelta(days=days)

        df = yf.download(ticker, start=start, end=end, progress=False)

        if df.empty:
            print(f"No price data from yfinance for {ticker}")
            return []

        # yfinance 1.5+ returns MultiIndex columns — flatten to single level
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]

        results = []
        for date, row in df.iterrows():
            results.append({
                "t": int(pd.Timestamp(date).timestamp() * 1000),
                "o": float(row["Open"]),
                "h": float(row["High"]),
                "l": float(row["Low"]),
                "c": float(row["Close"]),
                "v": int(row["Volume"]),
            })
        return results

    except Exception as e:
        print(f"Error fetching yfinance history for {ticker}: {e}")
        return []


def fetch_yfinance_financials(ticker: str) -> pd.DataFrame:
    """
    Fetches quarterly financial statements via yfinance (free, no rate limit).
    Returns a tidy DataFrame — one row per quarter — with computed growth metrics.
    Key names match yfinance 1.5.1 actual index labels confirmed by diagnostics.
    Used for model TRAINING only.
    """
    try:
        t        = yf.Ticker(ticker)
        income   = t.quarterly_income_stmt
        balance  = t.quarterly_balance_sheet
        cashflow = t.quarterly_cashflow

        if income is None or income.empty:
            return pd.DataFrame()

        def _get(df, col, *keys):
            """Safely extract a float scalar from df at (row_key, col)."""
            if df is None or df.empty:
                return np.nan
            for k in keys:
                if k in df.index:
                    try:
                        val = df.at[k, col]
                        if pd.notna(val):
                            return float(val)
                    except Exception:
                        pass
            return np.nan

        rows = []
        for col in income.columns:
            # Key names confirmed from yfinance 1.5.1 diagnostic output
            revenue     = _get(income, col,
                               "Total Revenue",
                               "Operating Revenue")
            net_income  = _get(income, col,
                               "Net Income",
                               "Net Income From Continuing Operation Net Minority Interest",
                               "Net Income From Continuing And Discontinued Operation")
            assets      = _get(balance, col,
                               "Total Assets")
            liabilities = _get(balance, col,
                               "Total Liabilities Net Minority Interest",
                               "Total Liabilities",
                               "Total Non Current Liabilities Net Minority Interest")
            cash_flow   = _get(cashflow, col,
                               "Operating Cash Flow",
                               "Cash Flow From Continuing Operating Activities",
                               "Net Cash Provided By Operating Activities")

            rows.append({
                "date":        pd.Timestamp(col).normalize(),
                "revenue":     revenue,
                "assets":      assets,
                "liabilities": liabilities,
                "cash_flow":   cash_flow,
                "net_income":  net_income,
            })

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
        df["date"] = df["date"].astype("datetime64[us]")

        # Quarter-over-quarter growth — sorted oldest→newest so pct_change is correct
        df["revenue_growth_qoq"] = df["revenue"].pct_change().fillna(0).clip(-2, 2)
        df["asset_growth_qoq"]   = df["assets"].pct_change().fillna(0).clip(-2, 2)
        df["liability_ratio"]    = (df["liabilities"] / df["assets"]).clip(0, 5).fillna(0)
        df["cash_flow_to_assets"]= (df["cash_flow"]   / df["assets"]).clip(-5, 5).fillna(0)

        return df

    except Exception as e:
        print(f"Error fetching yfinance financials for {ticker}: {e}")
        return pd.DataFrame()


# ── Polygon — used for LIVE app only (real-time quotes + live financials) ─────

def fetch_polygon_price_history(ticker: str, days: int = 1250) -> List[Dict[str, Any]]:
    """Fetches historical daily bars from Polygon. Used by the live app."""
    end     = datetime.utcnow().date()
    start   = end - timedelta(days=days * 1.45)
    payload = {"adjusted": "true", "sort": "asc", "limit": 5000}
    try:
        data = _polygon_request(
            f"/v2/aggs/ticker/{ticker}/range/1/day/{start:%Y-%m-%d}/{end:%Y-%m-%d}",
            payload,
        )
        return data.get("results", []) if isinstance(data, dict) else []
    except Exception as e:
        print(f"Error fetching Polygon history for {ticker}: {e}")
        return []


def fetch_polygon_financials(ticker: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Fetches quarterly statements from Massive and normalizes them for callers."""
    global _MASSIVE_FINANCIALS_UNAVAILABLE

    if not POLYGON_API_KEY or _MASSIVE_FINANCIALS_UNAVAILABLE:
        return []

    try:
        statement_paths = {
            "income_statement": "/stocks/financials/v1/income-statements",
            "balance_sheet": "/stocks/financials/v1/balance-sheets",
            "cash_flow_statement": "/stocks/financials/v1/cash-flow-statements",
        }
        records: Dict[tuple, Dict[str, Any]] = {}
        for statement_name, path in statement_paths.items():
            data = _polygon_request(path, {
                "tickers": ticker,
                "timeframe": "quarterly",
                "limit": limit,
                "sort": "period_end.desc",
            })
            results = data.get("results", []) if isinstance(data, dict) else []
            for item in results:
                key = (item.get("period_end"), item.get("filing_date"))
                record = records.setdefault(key, {
                    "filing_date": item.get("filing_date"),
                    "report_period": item.get("period_end"),
                    "fiscal_year": item.get("fiscal_year"),
                    "fiscal_period": item.get("fiscal_quarter"),
                    "financials": {},
                })
                record["financials"][statement_name] = item

        normalized = []
        for record in records.values():
            statements = record["financials"]
            income = statements.get("income_statement", {})
            balance = statements.get("balance_sheet", {})
            cash_flow = statements.get("cash_flow_statement", {})
            record["financials"] = {
                "income_statement": {
                    "revenues": {"value": income.get("revenue")},
                    "operating_expenses": {"value": income.get("total_operating_expenses")},
                    "net_income_loss": {
                        "value": income.get("net_income")
                        or income.get("consolidated_net_income_loss")
                        or income.get("net_income_loss_attributable_common_shareholders")
                    },
                },
                "balance_sheet": {
                    "assets": {"value": balance.get("total_assets")},
                    "liabilities": {"value": balance.get("total_liabilities")},
                },
                "cash_flow_statement": {
                    "net_cash_flow": {"value": cash_flow.get("net_cash_from_operating_activities")},
                },
            }
            normalized.append(record)

        return sorted(
            normalized,
            key=lambda item: (item.get("report_period") or "", item.get("filing_date") or ""),
            reverse=True,
        )
    except RuntimeError as exc:
        if "HTTP 403" in str(exc):
            _MASSIVE_FINANCIALS_UNAVAILABLE = True
        print(f"Error fetching Massive financials for {ticker}: {exc}")
        return []
    except Exception as exc:
        print(f"Error fetching Massive financials for {ticker}: {exc}")
        return []


# ── Liability thresholds — defined before the function that references them ───

SECTOR_LIABILITY_THRESHOLD = {
    "JPM": 0.95, "BAC": 0.95, "GS": 0.95, "C": 0.95, "V": 0.75, "MA": 0.75,
    "T":   0.85,
    "XOM": 0.75, "CVX": 0.72,
    "KO":  0.78, "PG":  0.72, "WMT": 0.72, "PEP": 0.75,
    "BA":  0.85,
}
DEFAULT_LIABILITY_THRESHOLD = 0.65

SECTOR_THRESHOLD_MAP = {
    "financial services": 0.95,
    "financials":         0.95,
    "banking":            0.95,
    "utilities":          0.85,
    "energy":             0.75,
    "consumer staples":   0.75,
    "industrials":        0.80,
    "real estate":        0.88,
}


def fetch_sector_liability_threshold(ticker: str) -> float:
    normalized = (ticker or "").strip().upper()
    if normalized in SECTOR_LIABILITY_THRESHOLD:
        return SECTOR_LIABILITY_THRESHOLD[normalized]
    try:
        data   = _polygon_request(f"/v3/reference/tickers/{normalized}")
        sector = data.get("results", {}).get("sic_description", "").lower()
        for key, threshold in SECTOR_THRESHOLD_MAP.items():
            if key in sector:
                return threshold
    except Exception:
        pass
    return DEFAULT_LIABILITY_THRESHOLD


def resolve_tradingview_symbol(ticker: str) -> str:
    normalized = (ticker or "").strip().upper()
    if not normalized:
        return "NASDAQ:AAPL"
    if ":" in normalized:
        return normalized

    exchange_map = {
        "AAPL": "NASDAQ:AAPL", "MSFT": "NASDAQ:MSFT", "AMZN": "NASDAQ:AMZN",
        "TSLA": "NASDAQ:TSLA", "NVDA": "NASDAQ:NVDA", "META": "NASDAQ:META",
        "GOOGL": "NASDAQ:GOOGL", "GOOG": "NASDAQ:GOOG", "AMD": "NASDAQ:AMD",
        "INTC": "NASDAQ:INTC", "NFLX": "NASDAQ:NFLX", "ORCL": "NASDAQ:ORCL",
        "PEP": "NASDAQ:PEP", "ADBE": "NASDAQ:ADBE", "CRM": "NASDAQ:CRM",
        "QCOM": "NASDAQ:QCOM", "AVGO": "NASDAQ:AVGO", "PYPL": "NASDAQ:PYPL",
        "IBM": "NYSE:IBM",   "BA":  "NYSE:BA",   "DIS": "NYSE:DIS",
        "JPM": "NYSE:JPM",   "V":   "NYSE:V",    "MA":  "NYSE:MA",
        "PG":  "NYSE:PG",    "KO":  "NYSE:KO",   "WMT": "NYSE:WMT",
        "T":   "NYSE:T",     "XOM": "NYSE:XOM",  "CVX": "NYSE:CVX",
        "LLY": "NYSE:LLY",  "MRK": "NYSE:MRK",  "ABBV":"NYSE:ABBV",
        "JNJ": "NYSE:JNJ",  "PFE": "NYSE:PFE",  "BAC": "NYSE:BAC",
        "GS":  "NYSE:GS",   "C":   "NYSE:C",    "SPY": "AMEX:SPY",
        "QQQ": "NASDAQ:QQQ","BRK.B":"NYSE:BRK.B",
    }

    if normalized in exchange_map:
        return exchange_map[normalized]

    try:
        data = _polygon_request(f"/v3/reference/tickers/{normalized}")
        exchange = data.get("results", {}).get("primary_exchange") or data.get("results", {}).get("market")
        if isinstance(exchange, str):
            exchange = exchange.strip().upper()
            if exchange in {"XNAS", "NASDAQ"}:
                return f"NASDAQ:{normalized}"
            if exchange in {"XNYS", "NYSE"}:
                return f"NYSE:{normalized}"
            if exchange in {"XASE", "AMEX"}:
                return f"AMEX:{normalized}"
    except Exception:
        pass

    return normalized


def fetch_polygon_news_sentiment(ticker: str, as_of_date, lookback_days: int = 7) -> dict:
    """
    Fetches recent news headlines from Polygon and computes three sentiment
    features using VADER. Only uses articles published BEFORE as_of_date
    to prevent look-ahead bias during training.

    Returns a dict with:
        news_sentiment_score     — mean compound score (-1.0 to +1.0)
        news_volume_7d           — number of articles (clipped 0–20)
        news_sentiment_momentum  — recent sentiment minus older sentiment
    """
    try:
        end_str   = pd.Timestamp(as_of_date).strftime("%Y-%m-%dT%H:%M:%SZ")
        start_str = (pd.Timestamp(as_of_date) - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M:%SZ")

        data = _polygon_request(
            "/v2/reference/news",
            {
                "ticker":           ticker,
                "published_utc.gte": start_str,
                "published_utc.lte": end_str,
                "limit":            50,
                "order":            "desc",
                "sort":             "published_utc",
            },
        )
        articles = data.get("results", []) if isinstance(data, dict) else []

        if not articles:
            return {"news_sentiment_score": 0.0, "news_volume_7d": 0.0, "news_sentiment_momentum": 0.0}

        scores = [_VADER.polarity_scores(a.get("title", ""))["compound"] for a in articles]

        # Momentum: first half of window vs second half
        mid = max(1, len(scores) // 2)
        recent_avg = float(np.mean(scores[:mid]))
        older_avg  = float(np.mean(scores[mid:]))

        return {
            "news_sentiment_score":    float(np.mean(scores)),
            "news_volume_7d":          float(np.clip(len(articles), 0, 20)) / 20.0,
            "news_sentiment_momentum": float(np.clip(recent_avg - older_avg, -1.0, 1.0)),
        }

    except Exception:
        return {"news_sentiment_score": 0.0, "news_volume_7d": 0.0, "news_sentiment_momentum": 0.0}