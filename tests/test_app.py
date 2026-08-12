import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app
from data_sources import resolve_tradingview_symbol


class AppTickerValidationTests(unittest.TestCase):
    def test_invalid_ticker_returns_error(self):
        result = asyncio.run(app.get_data("BAD TICKER"))
        self.assertEqual(result, {"error": "Invalid ticker"})

    def test_resolve_tradingview_symbol_uses_polygon_exchange_for_unknown_tickers(self):
        with patch("data_sources._polygon_request", return_value={"results": {"primary_exchange": "XNAS"}}):
            self.assertEqual(resolve_tradingview_symbol("ABC"), "NASDAQ:ABC")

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
