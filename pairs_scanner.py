#!/usr/bin/env python3
"""
Cointegration Pairs Scanner — Binance USDⓈ-M Futures.

Scans a fixed universe of L1/L2 perps for cointegrated pairs (Engle-Granger),
computes the OLS hedge ratio, and reports the current 20-period rolling
z-score of the spread. Read-only: no orders, no execution.

Usage:
    python pairs_scanner.py
"""

from __future__ import annotations

import os
import sys
from itertools import combinations

import ccxt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from dotenv import load_dotenv
from statsmodels.tsa.stattools import coint

# ── CONFIG ────────────────────────────────────────────────────────────────────

UNIVERSE = [
    # BTC/USDT removed 2026-04-16: at $100 base notional, BTC's minimum
    # contract size (0.001 BTC ≈ $85) creates insurmountable quantization
    # friction — 30 legging-risk events in 10 days, zero completed round-trips.
    "ETH/USDT",
    "SOL/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "NEAR/USDT",
    "DOT/USDT",
    "LINK/USDT",
    "POL/USDT",  # MATIC was rebranded to POL on Binance Futures
    # Added 2026-04-17: diagnostic scan showed the existing 8-symbol universe
    # had zero pairs passing p≤0.05 (median p=0.50, full decoupling). ATOM and
    # SUI were picked out of a pool of 8 mid-cap L1 candidates (ATOM/TRX/ALGO/
    # SUI/APT/INJ/TIA/SEI) because they were the ONLY two producing strict-
    # pass cointegration (p≤0.01) with existing members:
    #   AVAX-SUI   p=0.0007  hl=16.3h
    #   AVAX-ATOM  p=0.0025  hl=18.3h
    #   LINK-ATOM  p=0.0090  hl=25.5h
    # Rejected the rest: TRX/ALGO/APT had no cointegration at any threshold;
    # INJ/SEI/TIA produced only loose passes (0.02<p<0.05) not worth the FWER
    # inflation from 9 extra pairs per candidate. This expansion takes the
    # universe 8→10, pairs 28→45, FWER at α=0.01 from 24.5%→36.4%.
    "ATOM/USDT",
    "SUI/USDT",
]

TIMEFRAME = "1h"
LOOKBACK_BARS = 1000
PVALUE_THRESHOLD = 0.01
MAX_HALF_LIFE_HOURS = 168  # 7 days — anything slower is too sluggish to trade
MIN_ZSCORE_WINDOW = 10     # floor on the dynamic z-window for numerical stability

# Z-score smoothing (Patch C: phantom-wick defense)
# EMA applied to the rolling z-score series itself, calibrated to bar count.
# α=0.5 ⇒ smoothed value ≈ average of last 1.5 bars worth of raw z.
# Catches sustained moves within 1–2 bars; rejects single-bar wicks.
# The bot uses the smoothed value as the canonical decision input.
EMA_ALPHA = 0.5


# ── DATA ──────────────────────────────────────────────────────────────────────

def make_exchange() -> ccxt.binance:
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
    return ccxt.binance({
        "apiKey": os.getenv("BINANCE_API_KEY"),
        "secret": os.getenv("BINANCE_SECRET"),
        "enableRateLimit": True,
        "options": {"defaultType": "future"},
    })


def fetch_closes(exchange: ccxt.binance, symbol: str, limit: int) -> pd.Series:
    """Return a timestamp-indexed close-price series for one symbol."""
    raw = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=limit)
    if not raw:
        raise RuntimeError(f"empty OHLCV for {symbol}")
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")["close"].astype(float).rename(symbol)


def build_price_panel(exchange: ccxt.binance, symbols: list[str]) -> pd.DataFrame:
    """Fetch all symbols and align on a common timestamp index."""
    series = []
    for sym in symbols:
        try:
            s = fetch_closes(exchange, sym, LOOKBACK_BARS)
            print(f"  fetched {sym:>12}  ({len(s)} bars)")
            series.append(s)
        except Exception as e:
            print(f"  SKIP    {sym:>12}  ({e})")
    if not series:
        raise RuntimeError("no symbols fetched")
    panel = pd.concat(series, axis=1).dropna(how="any")
    print(f"\nAligned panel: {panel.shape[0]} bars × {panel.shape[1]} symbols "
          f"({panel.index[0]} → {panel.index[-1]})\n")
    return panel


# ── MATH ──────────────────────────────────────────────────────────────────────

def hedge_ratio(log_a: pd.Series, log_b: pd.Series) -> float:
    """OLS slope of log(A) regressed on log(B) with intercept.

    Operating in log space turns the slope into a unitless elasticity, which
    keeps it economically meaningful even when the two legs differ in
    nominal price by orders of magnitude (BTC vs NEAR). The intercept lets
    the residual be mean-centred, which is what the rolling z-score assumes.
    """
    x = sm.add_constant(log_b.values)
    model = sm.OLS(log_a.values, x).fit()
    return float(model.params[1])


def rolling_zscore(spread: pd.Series, window: int) -> pd.Series:
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std()
    return (spread - mean) / std


def smooth_zscore_series(z_series: pd.Series, alpha: float = EMA_ALPHA) -> pd.Series:
    """EMA-smooth a z-score series at the bar level.

    Uses adjust=False so the recursive form runs identically forward, which
    means the value computed live (during a bot cycle) matches what a
    backtest would compute at the same bar. With α=0.5 a single-bar wick
    contributes ~50% to the smoothed value the first bar and decays from
    there; a sustained move converges within 2–3 bars.
    """
    return z_series.ewm(alpha=alpha, adjust=False).mean()


def dynamic_z_window(half_life_hours: float) -> int:
    """Window for the rolling z-score = 2× half-life, with a sanity floor.
    Picking the window from the half-life means the rolling mean/std actually
    represent the equilibrium the spread reverts to instead of chasing it."""
    return max(int(round(half_life_hours * 2)), MIN_ZSCORE_WINDOW)


def compute_pair_stats(log_a: pd.Series, log_b: pd.Series) -> dict | None:
    """Run the full per-pair pipeline on log-prices.

    Returns a dict with keys:
        pvalue, beta, half_life, z_window, spread, current_z
    or None if the pair is rejected by any filter (p-value, half-life,
    non-finite z-score). Used by both the scanner CLI and the live bot so
    they share one source of truth for the math.
    """
    try:
        _, pvalue, _ = coint(log_a, log_b)
    except Exception:
        return None
    if pvalue > PVALUE_THRESHOLD:
        return None

    beta = hedge_ratio(log_a, log_b)
    spread = log_a - beta * log_b
    hl = half_life_ou(spread)
    if not np.isfinite(hl) or hl > MAX_HALF_LIFE_HOURS:
        return None

    window = dynamic_z_window(hl)
    if len(spread) < window + 1:
        return None
    z_raw_series = rolling_zscore(spread, window)
    z_smooth_series = smooth_zscore_series(z_raw_series)
    current_z_raw = z_raw_series.iloc[-1]
    current_z_smooth = z_smooth_series.iloc[-1]
    # The smoothed value is the canonical decision input. We require it to
    # be finite; if it isn't, the raw value almost certainly isn't either.
    if not np.isfinite(current_z_smooth):
        return None

    return {
        "pvalue": float(pvalue),
        "beta": float(beta),
        "half_life": float(hl),
        "z_window": int(window),
        "spread": spread,
        "current_z": float(current_z_smooth),       # canonical (smoothed)
        "current_z_raw": float(current_z_raw),      # for visibility/logging
    }


def half_life_ou(spread: pd.Series) -> float:
    """Ornstein–Uhlenbeck half-life of mean reversion, in bars.

    Fit Δs_t = α + β·s_{t-1} + ε.  For a mean-reverting series β < 0 and the
    half-life is -ln(2)/β.  Returns +inf when β ≥ 0 (no mean reversion) or
    when the fit is otherwise degenerate, so the caller can filter on it.
    """
    s = spread.dropna()
    if len(s) < 10:
        return float("inf")
    s_lag = s.shift(1).dropna()
    delta = (s - s.shift(1)).dropna()
    # align
    s_lag, delta = s_lag.align(delta, join="inner")
    if len(s_lag) < 10:
        return float("inf")
    x = sm.add_constant(s_lag.values)
    try:
        beta = sm.OLS(delta.values, x).fit().params[1]
    except Exception:
        return float("inf")
    if not np.isfinite(beta) or beta >= 0:
        return float("inf")
    return float(-np.log(2) / beta)


# ── SCANNER ───────────────────────────────────────────────────────────────────

def scan(panel: pd.DataFrame) -> pd.DataFrame:
    log_panel = np.log(panel)
    rows = []
    pairs = list(combinations(panel.columns, 2))
    print(f"Testing {len(pairs)} unique pairs for cointegration "
          f"(log-prices, p ≤ {PVALUE_THRESHOLD}, half-life ≤ {MAX_HALF_LIFE_HOURS}h)...\n")

    for a, b in pairs:
        stats = compute_pair_stats(log_panel[a], log_panel[b])
        if stats is None:
            continue
        rows.append({
            "Token A": a,
            "Token B": b,
            "P-Value": stats["pvalue"],
            "Log-Hedge Ratio": stats["beta"],
            "Half-Life (h)": stats["half_life"],
            "Z-Window": stats["z_window"],
            "Z-Raw": stats["current_z_raw"],
            "Z-Score": stats["current_z"],  # smoothed (canonical)
        })

    cols = ["Token A", "Token B", "P-Value", "Log-Hedge Ratio", "Half-Life (h)", "Z-Window", "Z-Raw", "Z-Score"]
    if not rows:
        return pd.DataFrame(columns=cols)

    df = pd.DataFrame(rows, columns=cols)
    df["__abs_z"] = df["Z-Score"].abs()
    df = df.sort_values("__abs_z", ascending=False).drop(columns="__abs_z").reset_index(drop=True)
    return df


def render_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "(no cointegrated pairs found)"
    header = (
        f"{'Token A':<12} {'Token B':<12} {'P-Value':>10} "
        f"{'Log-Hedge':>12} {'Half-Life(h)':>14} {'Z-Win':>8} {'Z-Raw':>9} {'Z-Smooth':>10}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for _, r in df.iterrows():
        lines.append(
            f"{r['Token A']:<12} {r['Token B']:<12} "
            f"{r['P-Value']:>10.4f} {r['Log-Hedge Ratio']:>12.4f} "
            f"{r['Half-Life (h)']:>14.2f} {int(r['Z-Window']):>8d} "
            f"{r['Z-Raw']:>9.3f} {r['Z-Score']:>10.3f}"
        )
    return "\n".join(lines)


# ── MAIN ──────────────────────────────────────────────────────────────────────

def main() -> int:
    print("Cointegration Pairs Scanner — Binance USDⓈ-M Futures")
    print(f"Universe: {len(UNIVERSE)} symbols  |  {TIMEFRAME} × {LOOKBACK_BARS} bars  "
          f"|  z-window: dynamic (2× half-life, floor {MIN_ZSCORE_WINDOW})\n")

    exchange = make_exchange()
    panel = build_price_panel(exchange, UNIVERSE)
    results = scan(panel)

    print(render_table(results))
    print(f"\n{len(results)} cointegrated pair(s) at p ≤ {PVALUE_THRESHOLD}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
