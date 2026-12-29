import sys
from app import fetch_stock_data

ticker = (sys.argv[1] if len(sys.argv) > 1 else "AAPL").strip().upper()
data = fetch_stock_data(ticker)

if "error" in data:
    print(f"Error: {data['error']}")
    sys.exit(1)

trend_badge = "UPTREND" if data.get("buy_signal") is True else "NEUTRAL"
pressure_badge = "PRESSURE" if data.get("sell_signal") else "NORMAL"
rev = data.get("revenue_growth")
ast = data.get("asset_growth")
gf = data.get("growth_factor")
price = data.get("current_price")
chg = data.get("change")
chg_pct = data.get("change_percentage")
vol = data.get("volume")
liab_ratio = data.get("liability_ratio")
pressure = data.get("sell_pressure", 0)
quote_source = data.get("price_source_label", "N/A")

vol_str = f"{int(float(vol)):,}" if vol is not None else "N/A"
pressure_str = f"{float(pressure):.1f}"
liab_str = f"{float(liab_ratio):.2f}" if liab_ratio is not None else "—"

print(f"=== {data.get('stock_name', ticker)} ===")
print(f"Quote Source: {quote_source}")
print(f"Hero Price: ${price if price is not None else 'N/A'} | Change: {chg if chg is not None else 'N/A'} ({chg_pct if chg_pct is not None else 'N/A'}%)")
print(f"Hero Status: Indicator status: {data.get('buy_recommendation', 'No data available.')}")
print(f"Stats Row: Volume={vol_str} | Rev QoQ={f'{float(rev):.2f}%' if rev is not None else '—'} | Asset QoQ={f'{float(ast):.2f}%' if ast is not None else '—'} | Growth Factor={f'{gf} / 10' if gf is not None else '—'}")
print(f"Summary Card: Badge={trend_badge} | Alignment={data.get('confidence', '—')} | Volatility/Risk tag={data.get('risk_level', '—')}")
print(f"Trend Card: Badge={trend_badge} | Status={data.get('buy_recommendation', '—')} | Alignment={data.get('confidence', '—')} | Growth={gf if gf is not None else '—'}/10 | Risk tag={data.get('risk_level', '—')}")
print(f"Pressure Card: Badge={pressure_badge} | Status={data.get('sell_recommendation', '—')} | Level={data.get('sell_confidence', '—')} | Pressure={pressure_str}/10 | Liability ratio={liab_str}")
print(f"Financial Snapshot: Rev QoQ={f'{float(rev):.2f}%' if rev is not None else '—%'} | Asset QoQ={f'{float(ast):.2f}%' if ast is not None else '—%'} | Growth factor={f'{gf} / 10' if gf is not None else '— / 10'}")
print(f"Quarterly Rows: {len(data.get('quarterly_data') or [])} row(s)")
for q in data.get("quarterly_data") or []:
    print(f"  - {q.get('period', 'N/A')}: rev={q.get('revenue')}, assets={q.get('assets')}, liab={q.get('liabilities')}")
