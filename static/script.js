// Bookmark functionality
let bookmarks = JSON.parse(localStorage.getItem('stockBookmarks')) || [];

function toggleBookmarksList() {
    const bookmarksList = document.getElementById('bookmarks-list');
    bookmarksList.classList.toggle('show');
    if (bookmarksList.classList.contains('show')) {
        renderBookmarks();
    }
}

function renderBookmarks() {
    const bookmarksList = document.getElementById('bookmarks-list');
    bookmarksList.innerHTML = '';
    if (bookmarks.length === 0) {
        bookmarksList.innerHTML = '<div class="no-bookmarks">No bookmarks yet</div>';
        return;
    }
    bookmarks.forEach((bookmark, index) => {
        const bookmarkItem = document.createElement('div');
        bookmarkItem.className = 'bookmark-item';
        bookmarkItem.innerHTML = `
            <span onclick="loadBookmarkedStock('${bookmark.ticker}')">${bookmark.name} (${bookmark.ticker})</span>
            <button class="delete-bookmark" onclick="deleteBookmark(${index}, event)">
                <i class="fas fa-trash-alt"></i>
            </button>
        `;
        bookmarksList.appendChild(bookmarkItem);
    });
}

function loadBookmarkedStock(ticker) {
    document.getElementById('ticker-input').value = ticker;
    loadStockData();
    document.getElementById('bookmarks-list').classList.remove('show');
}

function deleteBookmark(index, event) {
    event.stopPropagation();
    bookmarks.splice(index, 1);
    localStorage.setItem('stockBookmarks', JSON.stringify(bookmarks));
    renderBookmarks();
}

function toggleBookmark() {
    const ticker = document.getElementById('ticker-input').value.trim();
    if (!ticker) return;
    const stockName = document.getElementById('stock-name').textContent;
    if (stockName === 'Stock Dashboard') {
        alert('Please search for a stock first');
        return;
    }
    const existingIndex = bookmarks.findIndex(b => b.ticker === ticker.toUpperCase());
    if (existingIndex >= 0) {
        bookmarks.splice(existingIndex, 1);
        document.getElementById('bookmark-btn').innerHTML = '<i class="far fa-bookmark"></i> Bookmark';
    } else {
        bookmarks.push({ ticker: ticker.toUpperCase(), name: stockName });
        document.getElementById('bookmark-btn').innerHTML = '<i class="fas fa-bookmark"></i> Bookmarked';
    }
    localStorage.setItem('stockBookmarks', JSON.stringify(bookmarks));
    renderBookmarks();
}

function normalizeTrendIndicator(value, recommendation) {
    if (value === true || value === 'true' || value === 'True' || value === 1 || value === '1') return true;
    if (value === false || value === 'false' || value === 'False' || value === 0 || value === '0') return false;
    if (typeof recommendation === 'string') {
        const lower = recommendation.toLowerCase();
        return lower.includes('uptrend') || lower.includes('buy');
    }
    return null;
}

function getTrendBadgeText(data) {
    if (data == null) return 'N/A';
    const aligned = normalizeTrendIndicator(data.buy_signal, data.buy_recommendation);
    if (aligned === true) return 'UPTREND';
    if (aligned === false) return 'NEUTRAL';
    return 'N/A';
}

function resolveTradingViewSymbol(ticker) {
    const normalized = (ticker || '').trim().toUpperCase();
    if (!normalized) return 'NASDAQ:AAPL';
    if (normalized.includes(':')) return normalized;

    const exchangeMap = {
        AAPL: 'NASDAQ:AAPL',
        MSFT: 'NASDAQ:MSFT',
        AMZN: 'NASDAQ:AMZN',
        TSLA: 'NASDAQ:TSLA',
        NVDA: 'NASDAQ:NVDA',
        META: 'NASDAQ:META',
        GOOGL: 'NASDAQ:GOOGL',
        GOOG: 'NASDAQ:GOOG',
        AMD: 'NASDAQ:AMD',
        INTC: 'NASDAQ:INTC',
        NFLX: 'NASDAQ:NFLX',
        ORCL: 'NASDAQ:ORCL',
        PEP: 'NASDAQ:PEP',
        ADBE: 'NASDAQ:ADBE',
        CRM: 'NASDAQ:CRM',
        QCOM: 'NASDAQ:QCOM',
        AVGO: 'NASDAQ:AVGO',
        PYPL: 'NASDAQ:PYPL',
        IBM: 'NYSE:IBM',
        BA: 'NYSE:BA',
        DIS: 'NYSE:DIS',
        JPM: 'NYSE:JPM',
        V: 'NYSE:V',
        MA: 'NYSE:MA',
        PG: 'NYSE:PG',
        KO: 'NYSE:KO',
        WMT: 'NYSE:WMT',
        T: 'NYSE:T',
        XOM: 'NYSE:XOM',
        CVX: 'NYSE:CVX',
        LLY: 'NYSE:LLY',
        MRK: 'NYSE:MRK',
        ABBV: 'NYSE:ABBV',
        JNJ: 'NYSE:JNJ',
        PFE: 'NYSE:PFE',
        BAC: 'NYSE:BAC',
        GS: 'NYSE:GS',
        C: 'NYSE:C',
        SPY: 'AMEX:SPY',
        QQQ: 'NASDAQ:QQQ',
        'BRK.B': 'NYSE:BRK.B'
    };

    return exchangeMap[normalized] || normalized;
}

// ── Trend & Growth Indicator Renderer ────────────────────────────────────────
function renderBuySignal(data) {
    const isUptrend = normalizeTrendIndicator(data.buy_signal, data.buy_recommendation) === true;
    const growthFactor = data.growth_factor ?? 0;
    const card = document.getElementById('buy-signal-card');

    const badge = document.getElementById('buy-signal-badge');
    badge.textContent = isUptrend ? 'UPTREND' : 'NEUTRAL';
    badge.className = 'signal-badge ' + (isUptrend ? 'badge-buy' : 'badge-hold');

    card.classList.remove('card-buy', 'card-hold');
    card.classList.add(isUptrend ? 'card-buy' : 'card-hold');

    document.getElementById('buy-recommendation-detail').textContent = data.buy_recommendation ?? '—';
    document.getElementById('buy-confidence-detail').textContent     = data.confidence         ?? '—';
    document.getElementById('buy-growth-factor-detail').textContent  = growthFactor;
    document.getElementById('buy-risk-level-detail').textContent     = data.risk_level         ?? '—';

    const bar = document.getElementById('buy-pressure-bar');
    const pct = Math.min(100, growthFactor * 10);
    bar.style.width = pct + '%';
    bar.style.backgroundColor = growthFactor >= 7 ? '#1e88e5'
                               : growthFactor >= 5 ? '#42a5f5'
                               : '#90caf9';

    const factors = document.getElementById('buy-factors');
    const lines = [];
    if (data.revenue_growth != null && data.revenue_growth > 0)
        lines.push(`✓ Revenue grew ${data.revenue_growth.toFixed(2)}% QoQ`);
    if (data.asset_growth != null && data.asset_growth > 0)
        lines.push(`✓ Assets grew ${data.asset_growth.toFixed(2)}% QoQ`);
    if (data.earnings_surprise === 1.0)
        lines.push(`✓ Net income increased vs. prior quarter`);
    if (data.volume_anomaly_ratio != null && data.volume_anomaly_ratio > 1.5)
        lines.push(`✓ Volume ${data.volume_anomaly_ratio.toFixed(1)}× recent 10-bar average`);
    if (data.change_percentage > 1)
        lines.push(`✓ Delta +${data.change_percentage.toFixed(2)}% vs. prior close`);
    if (data.revenue_growth != null && data.revenue_growth <= 0)
        lines.push(`✗ Revenue flat or lower (${data.revenue_growth.toFixed(2)}% QoQ)`);
    if (data.asset_growth != null && data.asset_growth <= 0)
        lines.push(`✗ Assets flat or lower (${data.asset_growth.toFixed(2)}% QoQ)`);
    if (data.earnings_surprise === -1.0)
        lines.push(`✗ Net income lower vs. prior quarter`);
    if (lines.length === 0)
        lines.push('— Insufficient data to evaluate trend and growth checks');

    factors.innerHTML = lines.map(l => {
        const cls = l.startsWith('✓') ? 'factor-positive'
                  : l.startsWith('✗') ? 'factor-negative'
                  : '';
        return `<div class="signal-factor-item ${cls}">${l}</div>`;
    }).join('');
}

// ── Downward Pressure Indicator Renderer ─────────────────────────────────────
function renderSellSignal(data) {
    const isElevated = Boolean(data.sell_signal);
    const pressure = Number(data.sell_pressure ?? 0).toFixed(1);
    const liabFormatted = data.liability_ratio != null ? Number(data.liability_ratio).toFixed(2) : '—';
    const liabThreshold = data.liability_threshold != null ? Number(data.liability_threshold) : 0.6;
    const card = document.getElementById('sell-signal-card');

    const badge = document.getElementById('sell-signal-badge');
    badge.textContent = isElevated ? 'PRESSURE' : 'NORMAL';
    badge.className = 'signal-badge ' + (isElevated ? 'badge-sell' : 'badge-hold');

    card.classList.remove('card-sell', 'card-hold');
    card.classList.add(isElevated ? 'card-sell' : 'card-hold');

    document.getElementById('sell-recommendation').textContent = data.sell_recommendation ?? '—';
    document.getElementById('sell-confidence').textContent     = data.sell_confidence     ?? '—';
    document.getElementById('sell-pressure').textContent       = pressure;
    document.getElementById('liability-ratio').textContent     = liabFormatted;

    const bar = document.getElementById('sell-pressure-bar');
    const numericPressure = Number(data.sell_pressure ?? 0);
    const pct = Math.min(100, numericPressure * 10);
    bar.style.width = pct + '%';
    bar.style.backgroundColor = numericPressure >= 7 ? '#e53935'
                               : numericPressure >= 5 ? '#fb8c00'
                               : '#43a047';

    const factors = document.getElementById('sell-factors');
    const lines = [];
    if (data.revenue_growth != null && data.revenue_growth < 0)
        lines.push(`⚠ Revenue lower by ${Math.abs(data.revenue_growth).toFixed(2)}% QoQ`);
    if (data.asset_growth != null && data.asset_growth < 0)
        lines.push(`⚠ Assets lower by ${Math.abs(data.asset_growth).toFixed(2)}% QoQ`);
    if (data.earnings_surprise === -1.0)
        lines.push(`⚠ Net income lower vs. prior quarter`);
    if (data.change_percentage < -2)
        lines.push(`⚠ Drop of ${Math.abs(data.change_percentage).toFixed(2)}% vs. prior close`);
    if (data.liability_ratio != null && data.liability_ratio > liabThreshold)
        lines.push(`⚠ Liability ratio at ${Number(data.liability_ratio).toFixed(2)}`);
    if (data.volume_anomaly_ratio != null && data.volume_anomaly_ratio > 2.0 && data.sell_signal)
        lines.push(`⚠ Volume spike (${data.volume_anomaly_ratio.toFixed(1)}×) with downward pressure`);
    if (lines.length === 0)
        lines.push('✓ No elevated downward pressure flags triggered');

    factors.innerHTML = lines.map(l => {
        const cls = l.startsWith('✓') ? 'factor-positive' : 'factor-warning';
        return `<div class="signal-factor-item ${cls}">${l}</div>`;
    }).join('');
}

// ── Main data loader ─────────────────────────────────────────────────────────
function showInlineError(message) {
    const errorEl = document.getElementById('error-message');
    if (!errorEl) return;
    errorEl.textContent = message;
    errorEl.style.display = 'block';
}

function clearInlineError() {
    const errorEl = document.getElementById('error-message');
    if (errorEl) {
        errorEl.textContent = '';
        errorEl.style.display = 'none';
    }
}

function setFallbackValues() {
    document.getElementById('buy-signal').textContent = 'N/A';
    document.getElementById('confidence').textContent = '—';
    document.getElementById('risk-level').textContent = '—';
    document.getElementById('hero-action').textContent = 'Could not load stock data';
    document.getElementById('hero-advice').textContent = 'Check the ticker and try again. For educational use only.';
    const noteEl = document.getElementById('price-source-note');
    if (noteEl) noteEl.textContent = '';
}

function formatCurrency(value) {
    if (value === null || value === undefined || value === '') return 'N/A';
    const numberValue = Number(value);
    if (!Number.isFinite(numberValue)) return 'N/A';
    return '$' + numberValue.toLocaleString(undefined, { maximumFractionDigits: 0 });
}

function loadStockData() {
    const tickerInput = document.getElementById('ticker-input').value.trim();
    const ticker = tickerInput || 'AAPL';
    clearInlineError();

    if (!tickerInput) {
        showInlineError('No ticker was entered. Defaulting to AAPL. Type a ticker and press Search to view it.');
    }

    fetch(`/api/data?ticker=${encodeURIComponent(ticker)}`)
        .then(res => {
            if (!res.ok) throw new Error(`Server error: ${res.status}`);
            return res.json();
        })
        .then(data => {
            if (data.error) {
                showInlineError(`API error: ${data.error}`);
                setFallbackValues();
                return;
            }

            const trendBadgeText = getTrendBadgeText(data);
            const isUptrendOverview = trendBadgeText === 'UPTREND';

            document.getElementById('buy-signal').textContent = trendBadgeText;

            document.getElementById('revenue-growth').textContent  = data.revenue_growth != null ? `${data.revenue_growth.toFixed(2)}%` : '—';
            document.getElementById('asset-growth').textContent    = data.asset_growth   != null ? `${data.asset_growth.toFixed(2)}%`   : '—';
            document.getElementById('growth-factor').textContent   = data.growth_factor  != null ? `${data.growth_factor} / 10`           : '—';

            const revDetail = document.getElementById('rev-growth-detail');
            const astDetail = document.getElementById('asset-growth-detail');
            const gfDetail  = document.getElementById('growth-factor-detail');
            if (revDetail) revDetail.textContent = data.revenue_growth != null ? `${data.revenue_growth.toFixed(2)}%` : '—%';
            if (astDetail) astDetail.textContent = data.asset_growth   != null ? `${data.asset_growth.toFixed(2)}%`   : '—%';
            if (gfDetail)  gfDetail.textContent  = data.growth_factor  != null ? `${data.growth_factor} / 10`           : '— / 10';

            const isBookmarked = bookmarks.some(b => b.ticker === ticker.toUpperCase());
            document.getElementById('bookmark-btn').innerHTML = isBookmarked
                ? '<i class="fas fa-bookmark"></i> Bookmarked'
                : '<i class="far fa-bookmark"></i> Bookmark';

            const tableBody = document.querySelector('#quarterly-table tbody');
            tableBody.innerHTML = '';
            if (data.quarterly_data && data.quarterly_data.length > 0) {
                data.quarterly_data.forEach(quarter => {
                    const row = document.createElement('tr');
                    row.innerHTML = `
                        <td>${quarter.period || 'N/A'}</td>
                        <td>${formatCurrency(quarter.revenue)}</td>
                        <td>${formatCurrency(quarter.expenses)}</td>
                        <td>${formatCurrency(quarter.assets)}</td>
                        <td>${formatCurrency(quarter.liabilities)}</td>
                    `;
                    tableBody.appendChild(row);
                });
            } else {
                const row = document.createElement('tr');
                row.innerHTML = '<td colspan="5">No quarterly data available</td>';
                tableBody.appendChild(row);
            }

            const formattedVolume = data.volume != null && Number.isFinite(Number(data.volume))
                ? Number(data.volume).toLocaleString()
                : 'N/A';

            document.getElementById('stock-name').textContent     = data.stock_name || ticker.toUpperCase();
            document.getElementById('current-price').textContent  = data.current_price != null ? data.current_price : 'N/A';
            document.getElementById('change').textContent         = data.change != null ? data.change : 'N/A';
            document.getElementById('change-percent').textContent = data.change_percentage != null ? data.change_percentage : 'N/A';
            document.getElementById('volume').textContent         = formattedVolume;
            document.getElementById('confidence').textContent     = data.confidence != null ? data.confidence : '—';
            document.getElementById('risk-level').textContent     = data.risk_level != null ? data.risk_level : '—';
            document.getElementById('recommendation').textContent = data.buy_recommendation
                ? `Indicator status: ${data.buy_recommendation} (descriptive rule view)`
                : 'Indicator status: No data available.';
            const noteEl = document.getElementById('price-source-note');
            if (noteEl) {
                noteEl.textContent = data.price_source_label
                    ? `Quote source: ${data.price_source_label}`
                    : '';
            }
            document.getElementById('hero-action').textContent = isUptrendOverview
                ? 'MA20 above MA50 with positive QoQ revenue & asset growth'
                : 'Mixed or non-aligned MA20/MA50 and QoQ growth checks';
            document.getElementById('hero-advice').textContent =
                'Rule-based indicator view only — walk-forward testing showed no reliable return forecast. For educational use.';
            document.getElementById('simple-tip').textContent =
                'Check price charts, filings, and your own research; indicators do not predict future prices.';

            renderBuySignal(data);
            renderSellSignal(data);

            const chartSymbol = data.chart_symbol || resolveTradingViewSymbol(ticker);
            const chartContainer = document.getElementById('tradingview_chart');
            if (chartContainer) {
                chartContainer.innerHTML = '';
            }
            if (window.TradingView) {
                new TradingView.widget({
                    "autosize": false,
                    "width": "100%",
                    "height": 560,
                    "symbol": chartSymbol,
                    "interval": "D",
                    "timezone": "America/New_York",
                    "theme": "dark",
                    "style": "1",
                    "locale": "en",
                    "toolbar_bg": "#0b0f0c",
                    "enable_publishing": false,
                    "hide_top_toolbar": false,
                    "allow_symbol_change": true,
                    "container_id": "tradingview_chart",
                    "with_themename": true,
                    "studies": [
                        "MASimple@tv-basicstudies",
                        "RSI@tv-basicstudies",
                        "Volume@tv-basicstudies"
                    ],
                    "disabled_features": [
                        "header_screenshot",
                        "use_localstorage_for_settings"
                    ],
                    "enabled_features": [
                        "study_templates",
                        "side_toolbar_in_popup"
                    ]
                });
            }
        })
        .catch(err => {
            showInlineError(`Failed to load stock data: ${err.message}`);
            setFallbackValues();
        });

    loadNews(ticker);
}

function loadNews(ticker) {
    const newsList = document.getElementById('news-list');
    const newsLabel = document.getElementById('news-ticker-label');
    if (!newsList) return;

    newsList.innerHTML = '<p class="news-placeholder">Loading news…</p>';
    if (newsLabel) newsLabel.textContent = ticker;

    fetch(`/api/news?ticker=${encodeURIComponent(ticker)}`)
        .then(res => res.json())
        .then(data => {
            if (data.error) {
                newsList.innerHTML = `<p class="news-placeholder">Could not load news: ${data.error}</p>`;
                return;
            }
            if (!data.articles || data.articles.length === 0) {
                newsList.innerHTML = '<p class="news-placeholder">No recent news found for this ticker.</p>';
                return;
            }
            newsList.innerHTML = data.articles.map(a => {
                const date = a.published
                    ? new Date(a.published).toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' })
                    : '';
                return `
                <a class="news-item" href="${a.url}" target="_blank" rel="noopener noreferrer">
                    <div class="news-item-body">
                        <p class="news-title">${a.title}</p>
                        <p class="news-meta">${a.publisher}${date ? ' · ' + date : ''}</p>
                    </div>
                    <i class="fas fa-external-link-alt news-link-icon"></i>
                </a>`;
            }).join('');
        })
        .catch(() => {
            newsList.innerHTML = '<p class="news-placeholder">Could not load news right now.</p>';
        });
}

document.addEventListener('click', function(event) {
    const bookmarksList = document.getElementById('bookmarks-list');
    if (!event.target.closest('.bookmarks-dropdown') && bookmarksList.classList.contains('show')) {
        bookmarksList.classList.remove('show');
    }
});

document.addEventListener('DOMContentLoaded', function() {
    loadStockData();
    renderBookmarks();
});