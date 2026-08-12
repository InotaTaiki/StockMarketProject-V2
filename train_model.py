from dotenv import load_dotenv
load_dotenv()

import time
import shutil
import warnings
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from sklearn.metrics import accuracy_score, roc_auc_score
from lightgbm import LGBMClassifier

from data_sources import (
    fetch_yfinance_price_history,
    fetch_polygon_financials,
    fetch_yfinance_financials,
    fetch_polygon_news_sentiment,
)

# Suppress runtime warnings from empty slice calculations
warnings.filterwarnings("ignore", category=RuntimeWarning)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "lightgbm_stock_signal.pkl"

CACHE_PATH = Path("data/sentiment_cache.csv")
CACHE_PATH.parent.mkdir(exist_ok=True)

TICKERS_POOL = [
    "AAPL", "MSFT", "AMZN", "TSLA", "NVDA", "META", "GOOGL", "AMD", "INTC", "NFLX",
    "ORCL", "PEP", "ADBE", "CRM", "QCOM", "AVGO", "IBM", "BA", "DIS", "JPM",
    "V", "MA", "PG", "KO", "WMT", "T", "XOM", "CVX", "LLY", "MRK"
]


def load_sentiment_cache() -> pd.DataFrame:
    """Loads the disk cache for weekly news sentiment data."""
    if CACHE_PATH.exists():
        df = pd.read_csv(CACHE_PATH, parse_dates=["date"])
        df["date"] = df["date"].dt.tz_localize(None).dt.normalize()
        for num_col in ["news_sentiment_score", "news_volume_7d", "news_sentiment_momentum"]:
            if num_col in df.columns:
                df[num_col] = pd.to_numeric(df[num_col], errors="coerce").fillna(0.0)
        return df
    return pd.DataFrame(columns=[
        "ticker", "date", "news_sentiment_score", "news_volume_7d", "news_sentiment_momentum"
    ])


def save_sentiment_cache(cache_df: pd.DataFrame):
    """Saves updated news sentiment rows to disk cache."""
    cache_df.to_csv(CACHE_PATH, index=False)


def _parse_financials(raw_quarters: list) -> pd.DataFrame:
    rows = []
    for q in raw_quarters:
        fin    = q.get("financials", {})
        income = fin.get("income_statement", {})
        bal    = fin.get("balance_sheet", {})
        cf     = fin.get("cash_flow_statement", {})

        def _val(d, *keys):
            for k in keys:
                v = d.get(k)
                if isinstance(v, dict):
                    v = v.get("value")
                if v is not None:
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        pass
            return np.nan

        period = (
            q.get("filing_date")
            or q.get("report_period")
            or q.get("period_of_report_date")
            or ""
        )
        period_dt   = pd.to_datetime(period, errors="coerce")
        revenue     = _val(income, "revenues", "total_revenues")
        assets      = _val(bal,    "assets", "total_assets")
        liabilities = _val(bal,    "liabilities", "total_liabilities")
        cash_flow   = _val(cf,     "net_cash_flow", "net_cash_from_operating_activities", "cash_flow")
        net_income  = _val(income, "net_income_loss", "net_income", "profit_loss")

        rows.append({
            "period":      period,
            "period_dt":   period_dt,
            "revenue":     revenue,
            "assets":      assets,
            "liabilities": liabilities,
            "cash_flow":   cash_flow,
            "net_income":  net_income,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.dropna(subset=["period_dt"]).copy()
    df["period_dt"] = pd.to_datetime(df["period_dt"], errors="coerce")
    df = df.sort_values("period_dt").reset_index(drop=True)
    df["date"] = df["period_dt"].dt.normalize().astype("datetime64[us]")

    df["revenue_growth_qoq"] = df["revenue"].pct_change()
    df["asset_growth_qoq"]   = df["assets"].pct_change()
    df["liability_ratio"]    = (df["liabilities"] / df["assets"]).clip(0, 5)
    df["cash_flow_to_assets"]= (df["cash_flow"]   / df["assets"]).clip(-5, 5)

    df[["revenue_growth_qoq", "asset_growth_qoq",
        "liability_ratio", "cash_flow_to_assets"]] = (
        df[["revenue_growth_qoq", "asset_growth_qoq",
            "liability_ratio", "cash_flow_to_assets"]]
        .fillna(0)
    )
    return df


def collect_bulk_api_data(max_live_weeks_per_ticker: int = 1) -> pd.DataFrame:
    """
    Collects bulk price, financial, and sentiment data.
    
    :param max_live_weeks_per_ticker: Maximum un-cached weeks to fetch live via API per ticker.
                                       - Set to 1 for an initial fast run.
                                       - Set to 0 to exclusively use cached data (~15 sec total).
                                       - Set to None to fetch all missing weeks without limit.
    """
    all_frames = []
    sentiment_cache = load_sentiment_cache()

    print(f"Starting bulk data collection for {len(TICKERS_POOL)} tickers...")
    print(f"Loaded {len(sentiment_cache)} cached sentiment records from {CACHE_PATH}\n")

    for ticker in TICKERS_POOL:
        print(f"  Fetching: {ticker}")
        results = fetch_yfinance_price_history(ticker, days=1095)
        if not results:
            print(f"    No price data for {ticker}, skipping.")
            continue

        price_df = pd.DataFrame(results).rename(columns={
            "t": "date", "o": "open", "h": "high",
            "l": "low",  "c": "close", "v": "volume",
        })
        price_df["date"]   = pd.to_datetime(price_df["date"], unit="ms").dt.normalize().astype("datetime64[us]")
        price_df["ticker"] = ticker

        # Fetch Fundamentals (Polygon primary, fallback to yfinance)
        try:
            raw_fin = fetch_polygon_financials(ticker, limit=20)
            if not raw_fin:
                raise ValueError("Polygon returned no financial results")
            fin_df = _parse_financials(raw_fin)
        except Exception as exc:
            fin_df = fetch_yfinance_financials(ticker)

        if fin_df.empty:
            for col in ["revenue_growth_qoq", "asset_growth_qoq",
                        "liability_ratio", "cash_flow_to_assets", "net_income"]:
                price_df[col] = 0.0
        else:
            fin_df   = fin_df.dropna(subset=["date"]).sort_values("date")
            fin_df["date"] = fin_df["date"].astype("datetime64[us]")
            price_df = price_df.sort_values("date")
            fin_cols = ["date", "revenue_growth_qoq", "asset_growth_qoq",
                        "liability_ratio", "cash_flow_to_assets", "net_income"]
            price_df = pd.merge_asof(
                price_df, fin_df[fin_cols], on="date", direction="backward",
            )
            price_df[["revenue_growth_qoq", "asset_growth_qoq",
                       "liability_ratio", "cash_flow_to_assets",
                       "net_income"]] = (
                price_df[["revenue_growth_qoq", "asset_growth_qoq",
                           "liability_ratio", "cash_flow_to_assets",
                           "net_income"]].fillna(0)
            )

        # ── Sentiment Collection with Disk Cache ────────────────────────
        unique_weeks = price_df["date"].dt.to_period("W").unique()
        sorted_weeks = sorted([w.end_time.date() for w in unique_weeks], reverse=True)

        fetched_count = 0
        new_cache_rows = []

        for week_end in sorted_weeks:
            week_ts = pd.Timestamp(week_end).normalize()

            if not sentiment_cache.empty:
                cached_mask = (
                    (sentiment_cache["ticker"] == ticker) & 
                    (sentiment_cache["date"] == week_ts)
                )
                if cached_mask.any():
                    continue  # Already cached!

            if max_live_weeks_per_ticker is not None and fetched_count >= max_live_weeks_per_ticker:
                continue

            print(f"    [API] Fetching live news sentiment for {ticker} (Week ending {week_end})...")
            sentiment = fetch_polygon_news_sentiment(ticker, week_end, lookback_days=7)
            
            row = {
                "ticker": ticker,
                "date": week_ts,
                "news_sentiment_score": float(sentiment.get("news_sentiment_score", 0.0)),
                "news_volume_7d": float(sentiment.get("news_volume_7d", 0.0)),
                "news_sentiment_momentum": float(sentiment.get("news_sentiment_momentum", 0.0)),
            }
            new_cache_rows.append(row)
            fetched_count += 1
            time.sleep(13)

        if new_cache_rows:
            new_df = pd.DataFrame(new_cache_rows)
            sentiment_cache = pd.concat([sentiment_cache, new_df], ignore_index=True)
            sentiment_cache = sentiment_cache.drop_duplicates(subset=["ticker", "date"])
            save_sentiment_cache(sentiment_cache)

        # Merge cached sentiment into price_df
        ticker_cache = sentiment_cache[sentiment_cache["ticker"] == ticker].copy()
        if not ticker_cache.empty:
            ticker_cache["date"] = ticker_cache["date"].astype("datetime64[us]")
            ticker_cache = ticker_cache.sort_values("date")
            price_df = price_df.sort_values("date")
            price_df = pd.merge_asof(
                price_df, 
                ticker_cache.drop(columns=["ticker"]), 
                on="date", 
                direction="backward"
            )
        else:
            price_df["news_sentiment_score"]    = 0.0
            price_df["news_volume_7d"]          = 0.0
            price_df["news_sentiment_momentum"] = 0.0

        price_df[["news_sentiment_score", "news_volume_7d", "news_sentiment_momentum"]] = (
            price_df[["news_sentiment_score", "news_volume_7d", "news_sentiment_momentum"]].fillna(0.0)
        )

        all_frames.append(price_df)
        time.sleep(0.5)

    if not all_frames:
        raise RuntimeError("No data collected from API.")

    combined = pd.concat(all_frames, ignore_index=True)
    combined = combined.sort_values(["ticker", "date"]).reset_index(drop=True)
    print(f"\nTotal dataset rows collected: {len(combined)}")
    return combined


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()

    # ── Price-based features ───────────────────────────────────────────────
    df["price_change_pct"] = (df["close"] - df["open"]) / df["open"]
    df["return_1d"]  = df.groupby("ticker")["close"].pct_change(1)
    df["return_5d"]  = df.groupby("ticker")["close"].pct_change(5)
    df["return_10d"] = df.groupby("ticker")["close"].pct_change(10)
    df["volatility_10d"] = (
        df.groupby("ticker")["close"].pct_change()
        .rolling(10).std().reset_index(0, drop=True)
    )

    # ── Volume features ────────────────────────────────────────────────────
    df["volume_avg_10d"] = (
        df.groupby("ticker")["volume"].rolling(10).mean().reset_index(0, drop=True)
    )
    df["volume_anomaly_ratio"] = (
        df["volume"] / (df["volume_avg_10d"] + 1)
    ).clip(0, 10)

    # ── RSI — Wilder's EWM ────────────────────────────────────────────────
    def _wilder_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
        delta    = closes.diff()
        gain     = delta.clip(lower=0)
        loss     = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
        rs       = avg_gain / (avg_loss + 1e-9)
        return 100 - (100 / (1 + rs))

    df["rsi_14"] = df.groupby("ticker")["close"].transform(_wilder_rsi)

    # ── MACD ──────────────────────────────────────────────────────────────
    ema12 = df.groupby("ticker")["close"].transform(
        lambda x: x.ewm(span=12, adjust=False).mean()
    )
    ema26 = df.groupby("ticker")["close"].transform(
        lambda x: x.ewm(span=26, adjust=False).mean()
    )
    df["macd_line"]   = ema12 - ema26
    df["macd_signal"] = df.groupby("ticker")["macd_line"].transform(
        lambda x: x.ewm(span=9, adjust=False).mean()
    )
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]

    # ── Earnings surprise ──────────────────────────────────────────────────
    df["earnings_surprise"] = df.groupby("ticker")["net_income"].transform(
        lambda x: x.diff().apply(
            lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0)
        )
    ).fillna(0.0)

    # ── Clip fundamentals ──────────────────────────────────────────────────
    df["revenue_growth_qoq"] = df["revenue_growth_qoq"].clip(-2.0, 2.0)
    df["asset_growth_qoq"]   = df["asset_growth_qoq"].clip(-2.0, 2.0)
    df["liability_ratio"]    = df["liability_ratio"].clip(0.0, 5.0)
    df["cash_flow_to_assets"]= df["cash_flow_to_assets"].clip(-5.0, 5.0)

    # 17 features — including news sentiment metrics
    feature_cols = [
        "price_change_pct", "return_1d", "return_5d", "return_10d",
        "volatility_10d", "volume_avg_10d", "volume_anomaly_ratio",
        "revenue_growth_qoq", "asset_growth_qoq", "liability_ratio",
        "cash_flow_to_assets", "rsi_14", "macd_hist", "earnings_surprise",
        "news_sentiment_score", "news_volume_7d", "news_sentiment_momentum",
    ]

    X = df[feature_cols].copy()

    # Enforce strict float dtype for all features to satisfy LightGBM
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X


def build_labels(frame: pd.DataFrame, horizon: int = 63) -> pd.Series:
    future_close   = frame.groupby("ticker")["close"].shift(-horizon)
    target_returns = (future_close - frame["close"]) / frame["close"]
    labels = (target_returns > 0.05).astype("Int64")
    labels[target_returns.isna()] = pd.NA
    return labels


def train():
    # Set max_live_weeks_per_ticker=0 to run instantly off local disk cache (~15 seconds)
    frame = collect_bulk_api_data(max_live_weeks_per_ticker=0)
    print(f"Loaded {len(frame)} rows across {frame['ticker'].nunique()} tickers")

    y = build_labels(frame)
    X = build_features(frame)

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid].astype(int)

    train_idx, test_idx = [], []
    for ticker, grp in frame.loc[valid].groupby("ticker"):
        n      = len(grp)
        cutoff = int(n * 0.8)
        train_idx.extend(grp.index[:cutoff].tolist())
        test_idx.extend(grp.index[cutoff:].tolist())

    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    print(f"Training on {len(X_train)} rows, testing on {len(X_test)} rows")

    pos   = int(y_train.sum())
    neg   = len(y_train) - pos
    scale = neg / pos if pos > 0 else 1.0

    model = LGBMClassifier(
        n_estimators=500,
        random_state=42,
        learning_rate=0.03,
        scale_pos_weight=scale,
        num_leaves=31,
        min_child_samples=30,
    )
    model.fit(X_train, y_train)

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    print("\n--- ML Performance Report ---")
    print("Test Accuracy Score:", round(accuracy_score(y_test, y_pred), 4))
    print("Test ROC AUC Score:", round(roc_auc_score(y_test, y_proba), 4))
    print("Feature count:", X_train.shape[1])

    if MODEL_PATH.exists():
        ts     = datetime.now().strftime("%Y%m%d_%H%M")
        backup = MODEL_PATH.with_name(f"lightgbm_stock_signal_{ts}.pkl")
        shutil.copy2(MODEL_PATH, backup)
        print(f"Backed up previous model to: {backup}")

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()