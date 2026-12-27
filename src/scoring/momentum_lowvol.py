"""
Momentum and low-volatility raw factors (DESIGN.md §3 Stage 2).

Both computed from `price_history` alone, working on the bulk price
panel from data_fetch.fetch_price_panel() — grouped by ticker in memory,
never re-queried per ticker.

Momentum: 12-1 month convention — total return from ~12 months ago to
~1 month ago, deliberately EXCLUDING the most recent month (skips
short-term reversal noise, standard practice). Expressed in TRADING DAYS
(not calendar months) since that's what price_history actually gives us:
~252 trading days ≈ 12 months, ~21 trading days ≈ 1 month.

Low-volatility: inverse of trailing 60-trading-day realized volatility
(std dev of daily returns). Stored as the NEGATIVE of realized vol so a
HIGHER raw value always means "better" for this factor, consistent with
momentum/quality/value's sign convention before z-scoring — z-scoring a
mix of "higher raw = better" and "lower raw = better" columns without
normalizing signs first would silently invert the factor's meaning.

Stale prices: both factors are measured backward from a ticker's LAST
stored price, so a ticker whose prices stopped arriving would be scored
on an old window as if it were current. Row counts can't catch that.
find_stale_tickers() does, and run_factor_scoring.py drops those tickers
from the panel so both factors are NULL (missing data -> NULL).
"""

import os
from typing import Dict, Set, Tuple

import pandas as pd

MOMENTUM_LOOKBACK_TRADING_DAYS = 252
MOMENTUM_SKIP_TRADING_DAYS = 21
MOMENTUM_MIN_ROWS = MOMENTUM_LOOKBACK_TRADING_DAYS + 1  # need a price AT the lookback start too

LOWVOL_WINDOW_TRADING_DAYS = 60
LOWVOL_MIN_ROWS = LOWVOL_WINDOW_TRADING_DAYS + 1  # need N+1 prices for N returns

# How many sessions a ticker may trail the newest one in the panel before
# its prices count as stale. The daily ingestion budget can leave healthy
# tickers a session or two behind, so 0 would drop good data. A ticker that
# fails 3 times waits PRICE_FAILED_RETRY_COOLDOWN_DAYS (14 days, about 10
# sessions) for its next try, so 10 would miss the case this exists for.
MAX_STALE_SESSIONS = int(os.environ.get("PRICE_MAX_STALE_SESSIONS", "5"))


def find_stale_tickers(price_panel: pd.DataFrame, max_stale_sessions: int = MAX_STALE_SESSIONS) -> Dict[str, int]:
    """Returns {ticker: sessions behind} for tickers whose last price
    trails the panel's newest session by more than max_stale_sessions.

    The panel's own dates serve as the trading calendar, so weekends and
    holidays never count. The tradeoff: if prices stop for EVERY ticker at
    once, nothing trails anything and this returns {}."""
    if price_panel.empty:
        return {}

    priced = price_panel.dropna(subset=["price"])
    session_index = {day: i for i, day in enumerate(sorted(set(priced["date"])))}
    newest = len(session_index) - 1

    behind = {ticker: newest - session_index[last] for ticker, last in priced.groupby("ticker")["date"].max().items()}
    return {ticker: missed for ticker, missed in behind.items() if missed > max_stale_sessions}


def compute_momentum_and_lowvol(price_panel: pd.DataFrame) -> Tuple[Dict[str, float], Dict[str, float], Set[str], Set[str]]:
    """Returns (momentum_raw, lowvol_raw, momentum_skipped, lowvol_skipped).
    The two skip-sets are tracked separately since a ticker can have
    enough history for one but not the other (low-vol needs far less)."""
    momentum_raw: Dict[str, float] = {}
    lowvol_raw: Dict[str, float] = {}
    momentum_skipped: Set[str] = set()
    lowvol_skipped: Set[str] = set()

    if price_panel.empty:
        return momentum_raw, lowvol_raw, momentum_skipped, lowvol_skipped

    for ticker, group in price_panel.groupby("ticker"):
        prices = group.sort_values("date")["price"].dropna().to_numpy()

        if len(prices) >= MOMENTUM_MIN_ROWS:
            price_1mo_ago = prices[-MOMENTUM_SKIP_TRADING_DAYS - 1]
            price_12mo_ago = prices[-MOMENTUM_LOOKBACK_TRADING_DAYS - 1]
            if price_12mo_ago > 0:
                momentum_raw[ticker] = (price_1mo_ago / price_12mo_ago) - 1
            else:
                momentum_skipped.add(ticker)
        else:
            momentum_skipped.add(ticker)

        if len(prices) >= LOWVOL_MIN_ROWS:
            recent = prices[-LOWVOL_MIN_ROWS:]
            returns = (recent[1:] / recent[:-1]) - 1
            std = returns.std(ddof=1)
            lowvol_raw[ticker] = -float(std)
        else:
            lowvol_skipped.add(ticker)

    return momentum_raw, lowvol_raw, momentum_skipped, lowvol_skipped
