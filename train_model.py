from dotenv import load_dotenv
load_dotenv()

import time
import shutil
import argparse
import csv
import warnings
import json
import joblib
import requests
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from lightgbm import LGBMClassifier

from data_sources import (
    fetch_yfinance_price_history,
    fetch_yfinance_financials,
    fetch_polygon_news_sentiment,
)

# Suppress runtime warnings from empty slice calculations
warnings.filterwarnings("ignore", category=RuntimeWarning)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "lightgbm_stock_signal.pkl"
LABEL_HORIZON_DAYS = 63
TRAIN_FRACTION = 0.8
DEFAULT_HISTORY_DAYS = 1825
DEFAULT_INITIAL_TRAIN_SESSIONS = 252
DEFAULT_TEST_SESSIONS = 63
DEFAULT_HOLDOUT_SESSIONS = 63
DEFAULT_FUNDAMENTAL_LAG_DAYS = 45
FIXED_PROBABILITY_THRESHOLD = 0.5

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


def print_sentiment_coverage(frame: pd.DataFrame) -> None:
    """Reports how many rows in the dataset have non-zero news sentiment values."""
    cols = ["news_sentiment_score", "news_volume_7d", "news_sentiment_momentum"]
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        print(f"Sentiment coverage check skipped; missing columns: {missing}")
        return
    active_mask = frame[cols].ne(0.0).any(axis=1)
    active_rows = int(active_mask.sum())
    total_rows = len(frame)
    pct = (active_rows / total_rows * 100.0) if total_rows else 0.0
    tickers_with_news = int(frame.loc[active_mask, "ticker"].nunique()) if active_rows else 0
    print(
        f"Sentiment coverage: {active_rows}/{total_rows} rows ({pct:.2f}%) "
        f"across {tickers_with_news}/{frame['ticker'].nunique()} tickers have non-zero values."
    )


def fetch_gdelt_news_sentiment(ticker: str, as_of_date, lookback_days: int = 7) -> dict:
    """
    Free GDELT DOC 2.0 fallback using only articles on or before as_of_date
    to avoid look-ahead bias during historical runs.
    """
    end_dt = pd.Timestamp(as_of_date).tz_localize(None)
    start_dt = end_dt - pd.Timedelta(days=lookback_days)
    params = {
        "query": f'"{ticker}" sourcelang:english',
        "mode": "ArtList",
        "format": "json",
        "maxrecords": 50,
        "startdatetime": start_dt.strftime("%Y%m%d000000"),
        "enddatetime": end_dt.strftime("%Y%m%d235959"),
    }
    try:
        resp = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json() if resp.text else {}
        articles = payload.get("articles", []) if isinstance(payload, dict) else []
        if not articles:
            return {"news_sentiment_score": 0.0, "news_volume_7d": 0.0, "news_sentiment_momentum": 0.0}

        from data_sources import _VADER
        scores = [
            _VADER.polarity_scores(a.get("title", ""))["compound"]
            for a in articles
            if a.get("title")
        ]
        if not scores:
            return {"news_sentiment_score": 0.0, "news_volume_7d": 0.0, "news_sentiment_momentum": 0.0}

        mid = max(1, len(scores) // 2)
        recent_avg = float(np.mean(scores[:mid]))
        older_avg = float(np.mean(scores[mid:]))
        return {
            "news_sentiment_score": float(np.mean(scores)),
            "news_volume_7d": float(np.clip(len(scores), 0, 20)) / 20.0,
            "news_sentiment_momentum": float(np.clip(recent_avg - older_avg, -1.0, 1.0)),
        }
    except Exception:
        return {"news_sentiment_score": 0.0, "news_volume_7d": 0.0, "news_sentiment_momentum": 0.0}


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


def collect_bulk_api_data(
    max_live_weeks_per_ticker: int = 1,
    history_days: int = DEFAULT_HISTORY_DAYS,
    fundamental_lag_days: int = DEFAULT_FUNDAMENTAL_LAG_DAYS,
    news_source: str = "polygon",
) -> pd.DataFrame:
    """
    Collects bulk price, financial, and sentiment data.

    :param max_live_weeks_per_ticker: Maximum un-cached weeks to fetch live per ticker.
                                       - Set to 0 to exclusively use cached data.
                                       - Set to None to fetch all missing weeks without limit.
    :param history_days: Calendar lookback window passed to fetch_yfinance_price_history.
    :param fundamental_lag_days: Calendar days to shift quarterly fundamentals forward
                                 to approximate SEC filing availability.
    :param news_source: "polygon" (Massive/Polygon endpoint) or "gdelt" (free GDELT fallback).
    """
    all_frames = []
    sentiment_cache = load_sentiment_cache()

    print(
        f"Starting bulk data collection for {len(TICKERS_POOL)} tickers "
        f"(history_days={history_days}, fundamental_lag_days={fundamental_lag_days}, "
        f"news_source={news_source})..."
    )
    print(f"Loaded {len(sentiment_cache)} cached sentiment records from {CACHE_PATH}\n")

    for ticker in TICKERS_POOL:
        print(f"  Fetching: {ticker}")
        results = fetch_yfinance_price_history(ticker, days=history_days)
        if not results:
            print(f"    No price data for {ticker}, skipping.")
            continue

        price_df = pd.DataFrame(results).rename(columns={
            "t": "date", "o": "open", "h": "high",
            "l": "low",  "c": "close", "v": "volume",
        })
        price_df["date"]   = pd.to_datetime(price_df["date"], unit="ms").dt.normalize().astype("datetime64[us]")
        price_df["ticker"] = ticker

        # Use yfinance fundamentals so training does not require Massive's paid statements plan.
        fin_df = fetch_yfinance_financials(ticker)

        if fin_df.empty:
            for col in ["revenue_growth_qoq", "asset_growth_qoq",
                        "liability_ratio", "cash_flow_to_assets", "net_income"]:
                price_df[col] = 0.0
        else:
            fin_df = fin_df.dropna(subset=["date"]).sort_values("date").copy()
            fin_df["date"] = fin_df["date"].astype("datetime64[us]")
            if fundamental_lag_days > 0:
                fin_df["date"] = fin_df["date"] + pd.Timedelta(days=fundamental_lag_days)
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

            print(f"    [API:{news_source}] Fetching news sentiment for {ticker} (Week ending {week_end})...")
            if news_source == "gdelt":
                sentiment = fetch_gdelt_news_sentiment(ticker, week_end, lookback_days=7)
                sleep_seconds = 5
            else:
                sentiment = fetch_polygon_news_sentiment(ticker, week_end, lookback_days=7)
                sleep_seconds = 13

            row = {
                "ticker": ticker,
                "date": week_ts,
                "news_sentiment_score": float(sentiment.get("news_sentiment_score", 0.0)),
                "news_volume_7d": float(sentiment.get("news_volume_7d", 0.0)),
                "news_sentiment_momentum": float(sentiment.get("news_sentiment_momentum", 0.0)),
            }
            new_cache_rows.append(row)
            fetched_count += 1
            time.sleep(sleep_seconds)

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


def build_features(frame: pd.DataFrame, include_calculus: bool = True) -> pd.DataFrame:
    df = frame.sort_values(["ticker", "date"]).reset_index(drop=True).copy()

    # ── Price-based features ───────────────────────────────────────────────
    df["price_change_pct"] = (df["close"] - df["open"]) / df["open"]
    df["return_1d"]  = df.groupby("ticker")["close"].pct_change(1)
    df["return_5d"]  = df.groupby("ticker")["close"].pct_change(5)
    df["return_10d"] = df.groupby("ticker")["close"].pct_change(10)
    log_close = np.log(df["close"].clip(lower=1e-9))
    log_returns = log_close.groupby(df["ticker"]).diff()
    df["log_return_slope_5d"] = log_returns.groupby(df["ticker"]).transform(
        lambda values: values.rolling(5, min_periods=5).mean()
    )
    log_return_changes = log_returns.groupby(df["ticker"]).diff()
    df["log_return_acceleration_5d"] = log_return_changes.groupby(df["ticker"]).transform(
        lambda values: values.rolling(5, min_periods=5).mean()
    )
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

    # Keep the exact 19-feature order when include_calculus=True so app.py inference matches.
    feature_cols = [
        "price_change_pct", "return_1d", "return_5d", "return_10d",
    ]
    if include_calculus:
        feature_cols.extend(["log_return_slope_5d", "log_return_acceleration_5d"])
    feature_cols.extend([
        "volatility_10d", "volume_avg_10d", "volume_anomaly_ratio",
        "revenue_growth_qoq", "asset_growth_qoq", "liability_ratio",
        "cash_flow_to_assets", "rsi_14", "macd_hist", "earnings_surprise",
        "news_sentiment_score", "news_volume_7d", "news_sentiment_momentum",
    ])

    X = df[feature_cols].copy()
    X.index = frame.index

    # Enforce strict float dtype for all features to satisfy LightGBM
    for col in feature_cols:
        X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0.0)

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X


def build_labels(frame: pd.DataFrame, horizon: int = LABEL_HORIZON_DAYS) -> pd.Series:
    future_close   = frame.groupby("ticker")["close"].shift(-horizon)
    target_returns = (future_close - frame["close"]) / frame["close"]
    labels = (target_returns > 0.05).astype("Int64")
    labels[target_returns.isna()] = pd.NA
    return labels


def build_market_relative_labels(
    frame: pd.DataFrame,
    benchmark_frame: pd.DataFrame,
    horizon: int,
    excess_return_threshold: float = 0.02,
    top_quartile: bool = False,
    extreme_quantiles: bool = False,
) -> pd.Series:
    benchmark = benchmark_frame.sort_values("date").drop_duplicates("date").set_index("date")
    benchmark_forward_return = benchmark["close"].shift(-horizon).div(benchmark["close"]).sub(1)
    benchmark_return_by_date = frame["date"].map(benchmark_forward_return)

    future_stock_close = frame.groupby("ticker")["close"].shift(-horizon)
    stock_forward_return = future_stock_close.div(frame["close"]).sub(1)
    excess_return = stock_forward_return - benchmark_return_by_date
    if extreme_quantiles:
        excess_by_date = excess_return.groupby(frame["date"])
        labels = excess_by_date.transform(
            lambda values: np.select(
                [values.ge(values.quantile(0.80)), values.le(values.quantile(0.20))],
                [1, 0],
                default=-1,
            )
        ).astype("Int64")
        labels[labels == -1] = pd.NA
    elif top_quartile:
        excess_by_date = excess_return.groupby(frame["date"])
        labels = excess_by_date.transform(
            lambda values: values.ge(values.quantile(0.75)).astype("Int64")
        )
    else:
        labels = (excess_return > excess_return_threshold).astype("Int64")
    labels[future_stock_close.isna() | benchmark_return_by_date.isna()] = pd.NA
    return labels


def build_temporal_split(
    frame: pd.DataFrame,
    valid: pd.Series,
    horizon: int = LABEL_HORIZON_DAYS,
    train_fraction: float = TRAIN_FRACTION,
) -> tuple[list[int], list[int], int]:
    train_idx, test_idx = [], []
    purged_rows = 0
    for _, group in frame.loc[valid].groupby("ticker", sort=False):
        cutoff = int(len(group) * train_fraction)
        train_end = max(0, cutoff - horizon)
        train_idx.extend(group.index[:train_end].tolist())
        test_idx.extend(group.index[cutoff:].tolist())
        purged_rows += cutoff - train_end
    return train_idx, test_idx, purged_rows


def split_holdout_dates(
    frame: pd.DataFrame,
    valid: pd.Series,
    holdout_sessions: int = DEFAULT_HOLDOUT_SESSIONS,
) -> tuple[pd.Series, pd.Series]:
    """Separates the most recent `holdout_sessions` valid trading dates from walk-forward folds."""
    eligible = frame.loc[valid]
    if eligible.empty:
        return valid, pd.Series(False, index=frame.index)

    trading_dates = pd.DatetimeIndex(sorted(eligible["date"].dropna().unique()))
    if holdout_sessions <= 0 or len(trading_dates) <= holdout_sessions:
        return valid, pd.Series(False, index=frame.index)

    cutoff_date = trading_dates[-holdout_sessions]
    walk_forward_valid = valid & (frame["date"] < cutoff_date)
    holdout_mask = valid & (frame["date"] >= cutoff_date)
    return walk_forward_valid, holdout_mask


def build_walk_forward_splits(
    frame: pd.DataFrame,
    valid: pd.Series,
    horizon: int = LABEL_HORIZON_DAYS,
    initial_train_sessions: int = DEFAULT_INITIAL_TRAIN_SESSIONS,
    test_sessions: int = DEFAULT_TEST_SESSIONS,
) -> list[tuple[pd.Timestamp, pd.Timestamp, list[int], list[int], int]]:
    """Build chronological, session-purged folds across the trading-date timeline."""
    eligible = frame.loc[valid]
    if eligible.empty:
        return []

    trading_dates = pd.DatetimeIndex(sorted(eligible["date"].dropna().unique()))
    if len(trading_dates) < initial_train_sessions + test_sessions:
        return []

    folds = []
    fold_start = initial_train_sessions
    while fold_start + test_sessions <= len(trading_dates):
        test_start = trading_dates[fold_start]
        test_end = trading_dates[min(fold_start + test_sessions, len(trading_dates)) - 1]
        purge_pos = max(0, fold_start - horizon)
        purge_start = trading_dates[purge_pos]

        train_mask = eligible["date"] < purge_start
        test_mask = (eligible["date"] >= test_start) & (eligible["date"] <= test_end)
        train_idx = eligible.index[train_mask].tolist()
        test_idx = eligible.index[test_mask].tolist()
        purged_rows = int(((eligible["date"] >= purge_start) & (eligible["date"] < test_start)).sum())

        if train_idx and test_idx:
            folds.append((test_start, test_end, train_idx, test_idx, purged_rows))
        fold_start += test_sessions

    return folds


def _report_model_metrics(name, y_test, y_pred, y_proba, feature_count):
    test_positive_rate = float(y_test.mean())
    majority_baseline = max(test_positive_rate, 1.0 - test_positive_rate)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
    }

    print(f"\n--- {name} ---")
    print("Test Accuracy Score:", round(metrics["accuracy"], 4))
    print("Test ROC AUC Score:", round(metrics["roc_auc"], 4))
    print("Test positive rate:", round(test_positive_rate, 4))
    print("Predicted positive rate:", round(float(y_pred.mean()), 4))
    print("Majority-class baseline accuracy:", round(majority_baseline, 4))
    print("Balanced accuracy:", round(metrics["balanced_accuracy"], 4))
    print(f"Confusion matrix [ [TN={tn}, FP={fp}], [FN={fn}, TP={tp}] ]")
    print("Feature count:", feature_count)
    return metrics


def _make_lgbm_options(y_train: pd.Series) -> dict:
    pos = int(y_train.sum())
    scale = (len(y_train) - pos) / pos if pos > 0 else 1.0
    return {
        "n_estimators": 300,
        "random_state": 42,
        "learning_rate": 0.02,
        "scale_pos_weight": scale,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "force_col_wise": True,
        "verbose": -1,
    }


def run_walk_forward(
    frame: pd.DataFrame,
    initial_train_sessions: int = DEFAULT_INITIAL_TRAIN_SESSIONS,
    test_sessions: int = DEFAULT_TEST_SESSIONS,
    holdout_sessions: int = DEFAULT_HOLDOUT_SESSIONS,
) -> dict:
    y = build_labels(frame, horizon=LABEL_HORIZON_DAYS)
    X_baseline = build_features(frame, include_calculus=False)
    X_calculus = build_features(frame, include_calculus=True)
    valid = y.notna()

    wf_valid, holdout_mask = split_holdout_dates(frame, valid, holdout_sessions=holdout_sessions)
    folds = build_walk_forward_splits(
        frame, wf_valid, horizon=LABEL_HORIZON_DAYS,
        initial_train_sessions=initial_train_sessions, test_sessions=test_sessions,
    )
    if not folds:
        print("Not enough history for a walk-forward comparison.")
        return {}

    fold_metrics = {"baseline": [], "calculus": []}

    print(
        f"\n--- Walk-forward comparison: {len(folds)} fold(s) "
        f"(initial_train={initial_train_sessions}, test_sessions={test_sessions}, "
        f"holdout_sessions={holdout_sessions}) ---"
    )
    for fold_number, (test_start, test_end, train_idx, test_idx, purged_rows) in enumerate(folds, 1):
        y_train = y.loc[train_idx].astype(int)
        y_test = y.loc[test_idx].astype(int)
        if y_train.nunique() < 2 or y_test.nunique() < 2:
            continue

        model_options = _make_lgbm_options(y_train)

        baseline_model = LGBMClassifier(**model_options)
        baseline_model.fit(X_baseline.loc[train_idx], y_train)
        baseline_pred = baseline_model.predict(X_baseline.loc[test_idx])
        baseline_prob = baseline_model.predict_proba(X_baseline.loc[test_idx])[:, 1]
        baseline_metrics = _report_model_metrics(
            f"Fold {fold_number} 17-feature baseline ({test_start.date()} to {test_end.date()})",
            y_test, baseline_pred, baseline_prob, X_baseline.shape[1],
        )

        calculus_model = LGBMClassifier(**model_options)
        calculus_model.fit(X_calculus.loc[train_idx], y_train)
        calculus_pred = calculus_model.predict(X_calculus.loc[test_idx])
        calculus_prob = calculus_model.predict_proba(X_calculus.loc[test_idx])[:, 1]
        calculus_metrics = _report_model_metrics(
            f"Fold {fold_number} 19-feature calculus ({test_start.date()} to {test_end.date()})",
            y_test, calculus_pred, calculus_prob, X_calculus.shape[1],
        )

        fold_metrics["baseline"].append(baseline_metrics)
        fold_metrics["calculus"].append(calculus_metrics)
        print(f"Fold {fold_number} purged rows: {purged_rows}")

    if not fold_metrics["baseline"]:
        print("No valid folds had both target classes in train and test sets.")
        return {}

    print("\n--- Walk-forward averages ---")
    averages = {}
    for variant in ("baseline", "calculus"):
        averages[variant] = {
            metric: float(np.mean([item[metric] for item in fold_metrics[variant]]))
            for metric in ("accuracy", "roc_auc", "balanced_accuracy")
        }
        print(variant + ":", {name: round(value, 4) for name, value in averages[variant].items()})

    print("calculus minus baseline:", {
        metric: round(averages["calculus"][metric] - averages["baseline"][metric], 4)
        for metric in ("accuracy", "roc_auc", "balanced_accuracy")
    })

    # Final untouched holdout evaluation (trained on all non-holdout data up to purge boundary)
    holdout_idx = frame.index[holdout_mask].tolist()
    if holdout_idx:
        holdout_start = frame.loc[holdout_idx, "date"].min()
        purge_cutoff = holdout_start - pd.tseries.offsets.BusinessDay(LABEL_HORIZON_DAYS)
        final_train_idx = frame.index[wf_valid & (frame["date"] < purge_cutoff)].tolist()
        y_h_train = y.loc[final_train_idx].astype(int)
        y_h_test = y.loc[holdout_idx].astype(int)
        if final_train_idx and y_h_train.nunique() >= 2 and y_h_test.nunique() >= 2:
            final_model = LGBMClassifier(**_make_lgbm_options(y_h_train))
            final_model.fit(X_calculus.loc[final_train_idx], y_h_train)
            h_prob = final_model.predict_proba(X_calculus.loc[holdout_idx])[:, 1]
            h_pred = (h_prob >= FIXED_PROBABILITY_THRESHOLD).astype(int)
            averages["holdout_19f"] = _report_model_metrics(
                f"Final untouched holdout ({holdout_start.date()} to {frame.loc[holdout_idx, 'date'].max().date()})",
                y_h_test, h_pred, h_prob, X_calculus.shape[1],
            )

    print("Production model was not changed by this walk-forward experiment.")
    return averages


def build_relative_experiment_features(
    frame: pd.DataFrame,
    benchmark_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Add market-context features only for the SPY-relative experiment."""
    ordered = frame.sort_values(["ticker", "date"]).reset_index(drop=True)
    features = build_features(ordered, include_calculus=False)
    benchmark = benchmark_frame.sort_values("date").drop_duplicates("date").set_index("date")

    for horizon in (21, 42, 63, 84, 126):
        stock_trailing = ordered.groupby("ticker")["close"].pct_change(horizon)
        features[f"stock_return_{horizon}d"] = stock_trailing
        features[f"stock_return_rank_{horizon}d"] = stock_trailing.groupby(ordered["date"]).rank(pct=True)

        benchmark_trailing = benchmark["close"].pct_change(horizon)
        benchmark_return_by_date = ordered["date"].map(benchmark_trailing)
        features[f"spy_return_{horizon}d"] = benchmark_return_by_date
        features[f"excess_return_{horizon}d"] = (
            stock_trailing - benchmark_return_by_date
        )

    stock_daily_returns = ordered.groupby("ticker")["close"].pct_change()
    benchmark_daily_returns = benchmark["close"].pct_change()
    market_return_by_date = ordered["date"].map(benchmark_daily_returns)

    for ticker, indexes in ordered.groupby("ticker").groups.items():
        ticker_indexes = list(indexes)
        ticker_returns = stock_daily_returns.loc[ticker_indexes].fillna(0.0)
        market_returns = market_return_by_date.loc[ticker_indexes].fillna(0.0)
        covariance = ticker_returns.rolling(63).cov(market_returns)
        market_variance = market_returns.rolling(63).var()
        features.loc[ticker_indexes, "beta_63d"] = (covariance / market_variance.replace(0, np.nan)).fillna(0.0)
        features.loc[ticker_indexes, "correlation_63d"] = ticker_returns.rolling(63).corr(market_returns).fillna(0.0)

    features["earnings_surprise_abs"] = features["earnings_surprise"].abs()
    features["fundamental_momentum"] = (
        features["revenue_growth_qoq"] + features["asset_growth_qoq"]
    )

    spy_63d = features["spy_return_63d"]
    features["spy_regime_positive"] = (spy_63d > 0).astype(float)
    features["spy_regime_drawdown"] = (spy_63d < -0.10).astype(float)

    features.index = frame.index
    return features.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def run_relative_target_experiment(
    frame: pd.DataFrame,
    benchmark_frame: pd.DataFrame,
    horizons: tuple[int, ...] = (21, 42, 63, 84),
    excess_return_threshold: float = 0.02,
    initial_train_sessions: int = DEFAULT_INITIAL_TRAIN_SESSIONS,
    test_sessions: int = DEFAULT_TEST_SESSIONS,
    holdout_sessions: int = DEFAULT_HOLDOUT_SESSIONS,
    shuffle_check: bool = False,
) -> dict:
    features = build_relative_experiment_features(frame, benchmark_frame)
    results = {}

    for horizon in horizons:
        labels = build_market_relative_labels(
            frame, benchmark_frame, horizon, excess_return_threshold,
            extreme_quantiles=True,
        )
        valid = labels.notna()
        wf_valid, holdout_mask = split_holdout_dates(frame, valid, holdout_sessions=holdout_sessions)
        wf_labels = labels.loc[wf_valid].astype(int)

        folds = build_walk_forward_splits(
            frame, wf_valid, horizon=horizon,
            initial_train_sessions=initial_train_sessions, test_sessions=test_sessions,
        )
        if not folds:
            print(f"Horizon {horizon}: not enough history for walk-forward folds")
            continue

        mode_tag = " [SHUFFLE CHECK]" if shuffle_check else ""
        print(
            f"\n--- SPY-relative target{mode_tag}: {horizon} sessions, "
            f"extreme quantiles (top/bottom 20%); "
            f"{len(folds)} fold(s), test_sessions={test_sessions}, "
            f"holdout_sessions={holdout_sessions} ---"
        )
        horizon_metrics = []
        fold_records = []
        for fold_number, (test_start, test_end, train_idx, test_idx, purged_rows) in enumerate(folds, 1):
            y_train = wf_labels.loc[train_idx]
            y_test = wf_labels.loc[test_idx]
            if y_train.nunique() < 2 or y_test.nunique() < 2:
                print(f"Horizon {horizon}, fold {fold_number}: skipped; only one class present")
                continue

            if shuffle_check:
                rng = np.random.default_rng(42 + fold_number)
                y_train = pd.Series(
                    rng.permutation(y_train.to_numpy()),
                    index=y_train.index,
                )

            model = LGBMClassifier(**_make_lgbm_options(y_train))
            model.fit(features.loc[train_idx], y_train)
            probabilities = model.predict_proba(features.loc[test_idx])[:, 1]
            predictions = (probabilities >= FIXED_PROBABILITY_THRESHOLD).astype(int)
            metrics = _report_model_metrics(
                f"SPY-relative {horizon}-session fold {fold_number}{mode_tag} "
                f"({test_start.date()} to {test_end.date()})",
                y_test, predictions, probabilities, features.shape[1],
            )

            momentum_baselines = {}
            for momentum_horizon in (21, 63, 126):
                column = f"excess_return_{momentum_horizon}d"
                if column not in features:
                    continue
                momentum_score = features.loc[test_idx, column]
                momentum_predictions = (momentum_score > excess_return_threshold).astype(int)
                momentum_baselines[f"momentum_{momentum_horizon}"] = {
                    "accuracy": accuracy_score(y_test, momentum_predictions),
                    "balanced_accuracy": balanced_accuracy_score(y_test, momentum_predictions),
                    "roc_auc": roc_auc_score(y_test, momentum_score),
                }

            momentum_score = features.loc[test_idx, f"excess_return_{horizon}d"]
            momentum_predictions = (momentum_score > excess_return_threshold).astype(int)
            momentum_metrics = {
                "accuracy": accuracy_score(y_test, momentum_predictions),
                "balanced_accuracy": balanced_accuracy_score(y_test, momentum_predictions),
                "roc_auc": roc_auc_score(y_test, momentum_score),
            }
            print(
                f"Momentum baseline {horizon}-session: "
                + ", ".join(f"{name}={value:.4f}" for name, value in momentum_metrics.items())
            )
            print("Momentum variants:")
            for name, variant_metrics in momentum_baselines.items():
                print("  " + name + " " + ", ".join(
                    f"{metric_name}={value:.4f}" for metric_name, value in variant_metrics.items()
                ))
            print(f"Purged rows: {purged_rows}")
            horizon_metrics.append(metrics)
            fold_records.append({
                "horizon": horizon,
                "fold": fold_number,
                "test_start": test_start.strftime("%Y-%m-%d"),
                "test_end": test_end.strftime("%Y-%m-%d"),
                "purged_rows": purged_rows,
                "lightgbm_accuracy": metrics["accuracy"],
                "lightgbm_roc_auc": metrics["roc_auc"],
                "lightgbm_balanced_accuracy": metrics["balanced_accuracy"],
                "momentum_accuracy": momentum_metrics["accuracy"],
                "momentum_roc_auc": momentum_metrics["roc_auc"],
                "momentum_balanced_accuracy": momentum_metrics["balanced_accuracy"],
                "roc_auc_delta": metrics["roc_auc"] - momentum_metrics["roc_auc"],
                "balanced_accuracy_delta": metrics["balanced_accuracy"] - momentum_metrics["balanced_accuracy"],
                "accuracy_delta": metrics["accuracy"] - momentum_metrics["accuracy"],
            })

        holdout_summary = None
        holdout_idx = frame.index[holdout_mask].tolist()
        if holdout_idx and not wf_labels.empty:
            y_h_test = labels.loc[holdout_idx].astype(int)
            if wf_labels.nunique() >= 2 and y_h_test.nunique() >= 2:
                y_h_train = wf_labels
                if shuffle_check:
                    rng = np.random.default_rng(1000 + horizon)
                    y_h_train = pd.Series(
                        rng.permutation(y_h_train.to_numpy()),
                        index=y_h_train.index,
                    )
                holdout_model = LGBMClassifier(**_make_lgbm_options(y_h_train))
                holdout_model.fit(features.loc[wf_labels.index], y_h_train)
                h_prob = holdout_model.predict_proba(features.loc[holdout_idx])[:, 1]
                h_pred = (h_prob >= FIXED_PROBABILITY_THRESHOLD).astype(int)
                holdout_summary = _report_model_metrics(
                    f"SPY-relative {horizon}-session untouched holdout{mode_tag}",
                    y_h_test, h_pred, h_prob, features.shape[1],
                )
                importances = pd.Series(
                    holdout_model.feature_importances_,
                    index=features.columns,
                ).sort_values(ascending=False)
                print(f"\nTop 15 features (horizon={horizon}):")
                print(importances.head(15).to_string())

        if horizon_metrics:
            results[horizon] = {
                metric: float(np.mean([item[metric] for item in horizon_metrics]))
                for metric in ("accuracy", "roc_auc", "balanced_accuracy")
            }
            if holdout_summary is not None:
                results[horizon]["holdout_roc_auc"] = holdout_summary["roc_auc"]
                results[horizon]["holdout_balanced_accuracy"] = holdout_summary["balanced_accuracy"]
                results[horizon]["holdout_accuracy"] = holdout_summary["accuracy"]

            print(
                f"Horizon {horizon} fold averages{mode_tag}:",
                {name: round(value, 4) for name, value in results[horizon].items()},
            )

            auc_values = [record["roc_auc_delta"] for record in fold_records]
            balanced_values = [record["balanced_accuracy_delta"] for record in fold_records]
            print(
                f"Fold confidence: LightGBM wins ROC AUC in {sum(value > 0 for value in auc_values)} "
                f"of {len(auc_values)} folds; balanced-accuracy mean "
                f"{np.mean(balanced_values):.4f}, range [{np.min(balanced_values):.4f}, {np.max(balanced_values):.4f}]"
            )

            output_dir = Path("logs") / "relative_target_experiment"
            output_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = "_shuffle" if shuffle_check else ""
            csv_path = output_dir / f"horizon_{horizon}{suffix}_{timestamp}.csv"
            json_path = output_dir / f"horizon_{horizon}{suffix}_{timestamp}.json"
            if fold_records:
                with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
                    writer = csv.DictWriter(csv_file, fieldnames=list(fold_records[0].keys()))
                    writer.writeheader()
                    writer.writerows(fold_records)
                json_path.write_text(json.dumps({
                    "horizon": horizon,
                    "shuffle_check": shuffle_check,
                    "fold_records": fold_records,
                    "averages": results[horizon],
                    "holdout": holdout_summary,
                    "lightgbm_wins_roc_auc": sum(value > 0 for value in auc_values),
                    "roc_auc_delta_fold_count": len(auc_values),
                }, indent=2), encoding="utf-8")
                print(f"Saved fold results to: {csv_path}")
                print(f"Saved fold summary to: {json_path}")

    print("Production model was not changed by this relative-target experiment.")
    return results


def train(
    history_days: int = DEFAULT_HISTORY_DAYS,
    fundamental_lag_days: int = DEFAULT_FUNDAMENTAL_LAG_DAYS,
    news_source: str = "polygon",
):
    # Set max_live_weeks_per_ticker=0 to run instantly off local disk cache
    frame = collect_bulk_api_data(
        max_live_weeks_per_ticker=0,
        history_days=history_days,
        fundamental_lag_days=fundamental_lag_days,
        news_source=news_source,
    )
    print(f"Loaded {len(frame)} rows across {frame['ticker'].nunique()} tickers")
    print_sentiment_coverage(frame)

    y = build_labels(frame, horizon=LABEL_HORIZON_DAYS)
    X_baseline = build_features(frame, include_calculus=False)
    X_calculus = build_features(frame, include_calculus=True)

    valid = y.notna()
    X_baseline = X_baseline.loc[valid]
    X_calculus = X_calculus.loc[valid]
    y = y.loc[valid].astype(int)

    train_idx, test_idx, purged_rows = build_temporal_split(
        frame, valid, horizon=LABEL_HORIZON_DAYS, train_fraction=TRAIN_FRACTION,
    )

    X_baseline_train = X_baseline.loc[train_idx]
    X_baseline_test = X_baseline.loc[test_idx]
    X_calculus_train = X_calculus.loc[train_idx]
    X_calculus_test = X_calculus.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    print(
        f"Training on {len(X_baseline_train)} rows, testing on {len(X_baseline_test)} rows; "
        f"purged {purged_rows} rows before test windows"
    )

    model_options = _make_lgbm_options(y_train)
    baseline_model = LGBMClassifier(**model_options)
    baseline_model.fit(X_baseline_train, y_train)
    baseline_predictions = baseline_model.predict(X_baseline_test)
    baseline_probabilities = baseline_model.predict_proba(X_baseline_test)[:, 1]
    baseline_metrics = _report_model_metrics(
        "17-feature baseline", y_test, baseline_predictions,
        baseline_probabilities, X_baseline_train.shape[1],
    )

    model = LGBMClassifier(**model_options)
    model.fit(X_calculus_train, y_train)
    calculus_predictions = model.predict(X_calculus_test)
    calculus_probabilities = model.predict_proba(X_calculus_test)[:, 1]
    calculus_metrics = _report_model_metrics(
        "19-feature model with calculus features", y_test, calculus_predictions,
        calculus_probabilities, X_calculus_train.shape[1],
    )

    print("\n--- A/B deltas (19-feature model minus baseline) ---")
    for metric in ("roc_auc", "balanced_accuracy", "accuracy"):
        delta = calculus_metrics[metric] - baseline_metrics[metric]
        print(f"{metric} delta:", round(delta, 4))

    if MODEL_PATH.exists():
        ts     = datetime.now().strftime("%Y%m%d_%H%M")
        backup = MODEL_PATH.with_name(f"lightgbm_stock_signal_{ts}.pkl")
        shutil.copy2(MODEL_PATH, backup)
        print(f"Backed up previous model to: {backup}")

    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")


def _load_spy_benchmark(history_days: int) -> pd.DataFrame:
    spy_results = fetch_yfinance_price_history("SPY", days=history_days)
    if not spy_results:
        raise RuntimeError("Could not retrieve SPY history for relative-target experiment")
    benchmark_frame = pd.DataFrame(spy_results).rename(columns={"t": "date", "c": "close"})
    benchmark_frame["date"] = (
        pd.to_datetime(benchmark_frame["date"], unit="ms")
        .dt.normalize()
        .astype("datetime64[us]")
    )
    return benchmark_frame


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train or walk-forward validate the stock signal model.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--train",
        action="store_true",
        help="Train and save the production model.",
    )
    modes.add_argument(
        "--walk-forward",
        action="store_true",
        help="Run chronological validation without saving or replacing the production model.",
    )
    modes.add_argument(
        "--relative-target",
        action="store_true",
        help="Evaluate stock outperformance versus SPY without saving a model.",
    )
    modes.add_argument(
        "--relative-63",
        action="store_true",
        help="Run only the 63-session top/bottom-quantile experiment without saving a model.",
    )

    parser.add_argument("--history-days", type=int, default=DEFAULT_HISTORY_DAYS)
    parser.add_argument("--initial-train-sessions", type=int, default=DEFAULT_INITIAL_TRAIN_SESSIONS)
    parser.add_argument("--test-sessions", type=int, default=DEFAULT_TEST_SESSIONS)
    parser.add_argument("--holdout-sessions", type=int, default=DEFAULT_HOLDOUT_SESSIONS)
    parser.add_argument(
        "--fundamental-lag-days",
        type=int,
        default=DEFAULT_FUNDAMENTAL_LAG_DAYS,
        help="Calendar days to lag quarterly fundamentals to approximate filing availability.",
    )
    parser.add_argument(
        "--news-source",
        choices=["polygon", "gdelt"],
        default="polygon",
        help="News provider for sentiment collection ('polygon' for Massive/Polygon, 'gdelt' for GDELT DOC 2.0).",
    )
    parser.add_argument(
        "--shuffle-check",
        action="store_true",
        help="Shuffle training labels inside each fold as a leakage sanity check (AUC should hover near 0.50).",
    )
    args = parser.parse_args(argv)

    if args.train:
        train(
            history_days=args.history_days,
            fundamental_lag_days=args.fundamental_lag_days,
            news_source=args.news_source,
        )
    elif args.walk_forward:
        frame = collect_bulk_api_data(
            max_live_weeks_per_ticker=0,
            history_days=args.history_days,
            fundamental_lag_days=args.fundamental_lag_days,
            news_source=args.news_source,
        )
        print(f"Loaded {len(frame)} rows across {frame['ticker'].nunique()} tickers")
        print_sentiment_coverage(frame)
        run_walk_forward(
            frame,
            initial_train_sessions=args.initial_train_sessions,
            test_sessions=args.test_sessions,
            holdout_sessions=args.holdout_sessions,
        )
    elif args.relative_63:
        frame = collect_bulk_api_data(
            max_live_weeks_per_ticker=0,
            history_days=args.history_days,
            fundamental_lag_days=args.fundamental_lag_days,
            news_source=args.news_source,
        )
        print_sentiment_coverage(frame)
        benchmark_frame = _load_spy_benchmark(args.history_days)
        run_relative_target_experiment(
            frame,
            benchmark_frame,
            horizons=(63,),
            initial_train_sessions=args.initial_train_sessions,
            test_sessions=args.test_sessions,
            holdout_sessions=args.holdout_sessions,
            shuffle_check=args.shuffle_check,
        )
    elif args.relative_target:
        frame = collect_bulk_api_data(
            max_live_weeks_per_ticker=0,
            history_days=args.history_days,
            fundamental_lag_days=args.fundamental_lag_days,
            news_source=args.news_source,
        )
        print(f"Loaded {len(frame)} ticker rows and {len(frame)} feature rows")
        print_sentiment_coverage(frame)
        benchmark_frame = _load_spy_benchmark(args.history_days)
        print(f"Loaded {len(benchmark_frame)} SPY rows")
        run_relative_target_experiment(
            frame,
            benchmark_frame,
            initial_train_sessions=args.initial_train_sessions,
            test_sessions=args.test_sessions,
            holdout_sessions=args.holdout_sessions,
            shuffle_check=args.shuffle_check,
        )


if __name__ == "__main__":
    main()