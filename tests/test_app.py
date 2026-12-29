import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app
import data_sources
import train_model
from data_sources import resolve_tradingview_symbol
from train_model import (
    build_features,
    build_market_relative_labels,
    build_relative_experiment_features,
    build_temporal_split,
    build_walk_forward_splits,
)


class AppTickerValidationTests(unittest.TestCase):
    def test_invalid_ticker_returns_error(self):
        result = asyncio.run(app.get_data("BAD TICKER"))
        self.assertEqual(result, {"error": "Invalid ticker"})

    def test_resolve_tradingview_symbol_uses_polygon_exchange_for_unknown_tickers(self):
        with patch("data_sources._polygon_request", return_value={"results": {"primary_exchange": "XNAS"}}):
            self.assertEqual(resolve_tradingview_symbol("ABC"), "NASDAQ:ABC")

    def test_missing_api_key_skips_polygon_financials_request(self):
        with patch.object(data_sources, "POLYGON_API_KEY", ""), patch.object(data_sources, "_polygon_request") as request:
            self.assertEqual(data_sources.fetch_polygon_financials("AAPL"), [])
            request.assert_not_called()

    def test_massive_financials_stops_retrying_after_forbidden(self):
        with patch.object(data_sources, "POLYGON_API_KEY", "dummy-key"), patch.object(
            data_sources, "_MASSIVE_FINANCIALS_UNAVAILABLE", False,
        ), patch.object(
            data_sources, "_polygon_request",
            side_effect=RuntimeError("Massive API request failed with HTTP 403"),
        ) as request:
            self.assertEqual(data_sources.fetch_polygon_financials("AAPL"), [])
            self.assertEqual(data_sources.fetch_polygon_financials("MSFT"), [])
            self.assertEqual(request.call_count, 1)

    def test_massive_financials_use_current_statement_endpoints(self):
        responses = {
            "/stocks/financials/v1/income-statements": {"results": [{
                "period_end": "2025-09-30", "filing_date": "2025-10-30",
                "fiscal_year": 2025, "fiscal_quarter": 3, "revenue": 1000,
                "total_operating_expenses": 700, "consolidated_net_income_loss": 200,
            }]},
            "/stocks/financials/v1/balance-sheets": {"results": [{
                "period_end": "2025-09-30", "filing_date": "2025-10-30",
                "fiscal_year": 2025, "fiscal_quarter": 3,
                "total_assets": 5000, "total_liabilities": 3000,
            }]},
            "/stocks/financials/v1/cash-flow-statements": {"results": [{
                "period_end": "2025-09-30", "filing_date": "2025-10-30",
                "fiscal_year": 2025, "fiscal_quarter": 3,
                "net_cash_from_operating_activities": 250,
            }]},
        }
        with patch.object(data_sources, "POLYGON_API_KEY", "dummy-key"), patch.object(
            data_sources, "_polygon_request",
            side_effect=lambda path, params: responses[path],
        ) as request:
            result = data_sources.fetch_polygon_financials("ORCL", limit=4)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["financials"]["income_statement"]["revenues"]["value"], 1000)
        self.assertEqual(result[0]["financials"]["balance_sheet"]["liabilities"]["value"], 3000)
        self.assertEqual(result[0]["financials"]["cash_flow_statement"]["net_cash_flow"]["value"], 250)
        self.assertEqual(request.call_count, 3)
        self.assertTrue(all(call.args[1]["tickers"] == "ORCL" for call in request.call_args_list))

    def test_massive_http_error_does_not_expose_api_key(self):
        response = data_sources.requests.Response()
        response.status_code = 404
        response.url = "https://api.massive.com/path?apiKey=DO_NOT_LEAK"
        error = data_sources.requests.HTTPError("404 for " + response.url, response=response)

        with patch.object(data_sources.requests, "get", side_effect=error):
            with self.assertRaises(RuntimeError) as raised:
                data_sources._polygon_request("/test")

        self.assertNotIn("DO_NOT_LEAK", str(raised.exception))

    def test_training_and_inference_features_match_with_price_derivatives(self):
        closes = np.exp(np.cumsum(np.linspace(-0.01, 0.02, 20))) * 100
        volumes = np.arange(len(closes), dtype=float) + 100
        frame = pd.DataFrame({
            "ticker": ["TEST"] * len(closes),
            "open": closes * 0.999,
            "close": closes,
            "volume": volumes,
            "net_income": np.arange(len(closes)) + 1000,
            "revenue_growth_qoq": 0.1,
            "asset_growth_qoq": 0.05,
            "liability_ratio": 0.5,
            "cash_flow_to_assets": 0.2,
            "news_sentiment_score": 0.1,
            "news_volume_7d": 2.0,
            "news_sentiment_momentum": 0.03,
        })
        sentiment = {
            "news_sentiment_score": 0.1,
            "news_volume_7d": 2.0,
            "news_sentiment_momentum": 0.03,
        }
        quarterly = [{
            "revenue_growth_qoq": 0.1,
            "asset_growth_qoq": 0.05,
            "assets": 100.0,
            "liabilities": 50.0,
            "cash_flow_value": 20.0,
            "earnings_surprise": 1.0,
        }]
        price_history = [
            {"c": float(close), "v": float(volume)}
            for close, volume in zip(closes, volumes)
        ]

        baseline_features = build_features(frame, include_calculus=False)
        enhanced_features = build_features(frame, include_calculus=True)
        training_vector = enhanced_features.iloc[-1].to_numpy()
        inference_vector = np.asarray(app.build_model_features(
            {"c": float(closes[-1]), "o": float(frame["open"].iloc[-1])},
            quarterly,
            price_history,
            sentiment,
        ))

        self.assertEqual(baseline_features.shape[1], 17)
        self.assertEqual(
            list(baseline_features.columns),
            [column for column in enhanced_features.columns if column not in {
                "log_return_slope_5d", "log_return_acceleration_5d",
            }],
        )
        self.assertEqual(len(training_vector), 19)
        np.testing.assert_allclose(training_vector, inference_vector, rtol=1e-8, atol=1e-10)
        self.assertGreater(training_vector[4], 0.0)
        self.assertGreater(training_vector[5], 0.0)

    def test_temporal_split_purges_label_horizon_for_each_ticker(self):
        frame = pd.DataFrame({"ticker": ["A"] * 20 + ["B"] * 20})
        valid = pd.Series(True, index=frame.index)

        train_idx, test_idx, purged_rows = build_temporal_split(
            frame, valid, horizon=5, train_fraction=0.6,
        )

        self.assertEqual(len(train_idx), 14)
        self.assertEqual(len(test_idx), 16)
        self.assertEqual(purged_rows, 10)
        for ticker in ("A", "B"):
            ticker_train = [index for index in train_idx if frame.loc[index, "ticker"] == ticker]
            ticker_test = [index for index in test_idx if frame.loc[index, "ticker"] == ticker]
            self.assertLess(max(ticker_train) + 5, min(ticker_test))

    def test_relative_experiment_features_add_market_context(self):
        dates = pd.date_range("2025-01-01", periods=25, freq="B")
        frame = pd.DataFrame([
            {"ticker": ticker, "date": date, "close": 100.0 + index,
             "open": 99.0 + index, "volume": 1000.0,
             "net_income": 100.0, "revenue_growth_qoq": 0.0,
             "asset_growth_qoq": 0.0, "liability_ratio": 0.5,
             "cash_flow_to_assets": 0.1, "news_sentiment_score": 0.0,
             "news_volume_7d": 0.0, "news_sentiment_momentum": 0.0}
            for ticker in ("A", "B")
            for index, date in enumerate(dates)
        ])
        benchmark = pd.DataFrame({"date": dates, "close": np.linspace(100, 125, len(dates))})

        features = build_relative_experiment_features(frame, benchmark)

        for column in (
            "stock_return_21d", "stock_return_rank_21d", "spy_return_21d",
            "excess_return_21d", "excess_return_42d", "excess_return_84d",
            "stock_return_63d", "stock_return_rank_63d",
            "spy_return_63d", "excess_return_63d", "beta_63d",
            "correlation_63d", "earnings_surprise_abs", "fundamental_momentum",
            "spy_regime_positive", "spy_regime_drawdown",
        ):
            self.assertIn(column, features.columns)

    def test_market_relative_labels_compare_stock_to_spy(self):
        dates = pd.date_range("2026-01-05", periods=4, freq="B")
        frame = pd.DataFrame([
            {"ticker": ticker, "date": date, "close": close}
            for ticker, closes in {
                "OUT": [100, 107, 115, 116],
                "UNDER": [100, 102, 105, 106],
            }.items()
            for date, close in zip(dates, closes)
        ])
        benchmark = pd.DataFrame({"date": dates, "close": [100, 105, 110, 111]})

        labels = build_market_relative_labels(
            frame, benchmark, horizon=2, excess_return_threshold=0.02,
        )

        self.assertEqual(labels.iloc[0], 1)
        self.assertEqual(labels.iloc[4], 0)
        self.assertEqual(int(labels.isna().sum()), 4)

        extreme_labels = build_market_relative_labels(
            frame, benchmark, horizon=2, extreme_quantiles=True,
        )
        self.assertTrue(set(extreme_labels.dropna().astype(int).unique()).issubset({0, 1}))

        top_quartile_labels = build_market_relative_labels(
            frame, benchmark, horizon=2, top_quartile=True,
        )
        self.assertEqual(set(top_quartile_labels.dropna().astype(int).unique()), {0, 1})

    def test_yfinance_financials_convert_to_latest_quarters_for_app(self):
        financials = pd.DataFrame([
            {
                "date": pd.Timestamp("2025-03-31"), "revenue": 100.0,
                "assets": 500.0, "liabilities": 300.0, "cash_flow": 40.0,
                "net_income": 10.0, "revenue_growth_qoq": 0.1,
                "asset_growth_qoq": 0.05,
            },
            {
                "date": pd.Timestamp("2025-06-30"), "revenue": 120.0,
                "assets": 550.0, "liabilities": 320.0, "cash_flow": 50.0,
                "net_income": 15.0, "revenue_growth_qoq": 0.2,
                "asset_growth_qoq": 0.1,
            },
        ])

        quarters = app.build_yfinance_quarterly_data(financials)

        self.assertEqual(quarters[0]["period"], "2025-06-30")
        self.assertEqual(quarters[0]["revenue"], 120.0)
        self.assertEqual(quarters[0]["assets"], 550.0)
        self.assertEqual(quarters[0]["cash_flow_value"], 50.0)
        self.assertEqual(quarters[0]["earnings_surprise"], 1.0)

    def test_training_collection_uses_yfinance_not_massive_financials(self):
        timestamp = int(pd.Timestamp("2025-01-02").timestamp() * 1000)
        price_rows = [{
            "t": timestamp, "o": 100.0, "h": 101.0, "l": 99.0,
            "c": 100.5, "v": 1000,
        }]
        empty_sentiment = pd.DataFrame(columns=[
            "ticker", "date", "news_sentiment_score", "news_volume_7d",
            "news_sentiment_momentum",
        ])

        with patch.object(train_model, "TICKERS_POOL", ["TEST"]), patch.object(
            train_model, "fetch_yfinance_price_history", return_value=price_rows,
        ), patch.object(
            train_model, "fetch_yfinance_financials", return_value=pd.DataFrame(),
        ) as yfinance_financials, patch.object(
            train_model, "load_sentiment_cache", return_value=empty_sentiment,
        ), patch.object(train_model.time, "sleep"), patch.object(
            data_sources, "fetch_polygon_financials",
        ) as massive_financials:
            collected = train_model.collect_bulk_api_data(max_live_weeks_per_ticker=0)

        self.assertEqual(len(collected), 1)
        yfinance_financials.assert_called_once_with("TEST")
        massive_financials.assert_not_called()

    def test_run_button_default_runs_production_training(self):
        with patch("train_model.run_relative_target_experiment") as experiment, patch(
            "train_model.train",
        ) as production_train:
            train_model.main([])

        production_train.assert_called_once()
        experiment.assert_not_called()

    def test_explicit_train_option_runs_production_training(self):
        with patch("train_model.train") as production_train:
            train_model.main(["--train"])

        production_train.assert_called_once()

    def test_explicit_relative_target_runs_non_saving_experiment(self):
        frame = pd.DataFrame({"ticker": ["A", "B"]})
        spy = [{"t": 1_767_571_200_000, "c": 100.0}]
        with patch("train_model.collect_bulk_api_data", return_value=frame), patch(
            "train_model.fetch_yfinance_price_history", return_value=spy,
        ), patch("train_model.run_relative_target_experiment") as experiment, patch(
            "train_model.train",
        ) as production_train:
            train_model.main(["--relative-target"])

        experiment.assert_called_once()
        production_train.assert_not_called()

    def test_walk_forward_splits_are_chronological_and_purged(self):
        dates = pd.date_range("2023-01-01", periods=600, freq="B")
        frame = pd.DataFrame([
            {"ticker": ticker, "date": date}
            for ticker in ("A", "B")
            for date in dates
        ])
        valid = pd.Series(True, index=frame.index)

        folds = build_walk_forward_splits(
            frame, valid, horizon=63,
            initial_train_sessions=252, test_sessions=126,
        )

        self.assertGreaterEqual(len(folds), 1)
        for test_start, test_end, train_idx, test_idx, purged_rows in folds:
            train_dates = frame.loc[train_idx, "date"]
            test_dates = frame.loc[test_idx, "date"]
            purge_start = test_start - pd.offsets.BDay(63)
            self.assertLess(train_dates.max(), purge_start)
            self.assertGreaterEqual(test_dates.min(), test_start)
            self.assertLessEqual(test_dates.max(), test_end)
            self.assertGreaterEqual(purged_rows, 0)

    def test_valid_ticker_is_normalized_before_fetch(self):
        original_fetch = app.fetch_stock_data
        calls = {}

        def fake_fetch_stock_data(ticker):
            calls["ticker"] = ticker
            return {"ok": True}

        app.fetch_stock_data = fake_fetch_stock_data
        try:
            result = asyncio.run(app.get_data("aapl"))
        finally:
            app.fetch_stock_data = original_fetch

        self.assertEqual(calls["ticker"], "AAPL")
        self.assertEqual(result, {"ok": True})


if __name__ == "__main__":
    unittest.main()
