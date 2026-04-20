#!/usr/bin/env python3
"""
Cointegration Pairs Bot — Binance USDⓈ-M Futures.

Single-pass execution engine on top of `pairs_scanner`. One run does:

  1. Load current open positions from active_pairs.json.
  2. Fetch the price panel for the universe.
  3. For each held pair: recompute the live z-score with the FROZEN entry
     beta and z-window, then check take-profit / structural-break stop /
     time stop. Close legs if any trigger fires.
  4. For non-held pairs that pass the scanner filters: if |z| ≥ 2.0,
     enter the spread. Long A + short B for z ≤ -2, short A + long B
     for z ≥ +2. Both legs sized off a $100 base allocation on Token A,
     hedged by the log-elasticity β on Token B.
  5. Persist updated state.

Execution model:
  - Limit-Maker (postOnly / GTX) at the current best bid/ask.
  - 1× isolated margin per symbol.
  - Reduce-only on closing legs.
  - Sizes obey Binance amount/price precision.

Schedule it from systemd or cron — there's no internal `while True` loop.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any

import ccxt
import numpy as np
import pandas as pd
import requests

from pairs_scanner import (
    EMA_ALPHA,
    LOOKBACK_BARS,
    MAX_HALF_LIFE_HOURS,
    PVALUE_THRESHOLD,
    UNIVERSE,
    build_price_panel,
    compute_pair_stats,
    dynamic_z_window,
    half_life_ou,
    hedge_ratio,
    make_exchange,
    rolling_zscore,
    smooth_zscore_series,
)

# ── CONFIG ────────────────────────────────────────────────────────────────────

_HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.environ.get("PAIRS_BOT_STATE_FILE", os.path.join(_HERE, "active_pairs.json"))
CLOSED_PAIRS_FILE = os.environ.get("PAIRS_BOT_CLOSED_FILE", os.path.join(_HERE, "closed_pairs.jsonl"))
LOG_FILE = os.environ.get("PAIRS_BOT_LOG_FILE", os.path.join(_HERE, "pairs_bot.log"))

BASE_NOTIONAL_USDT = 100.0    # Production size — restored 2026-04-14 after validation passed. At $100, BTC-as-leg computes to ~0.00137 BTC and clears the 0.001 exchange floor organically, so BTC pairs are tradable again.
LEVERAGE = 1
MARGIN_MODE = "isolated"

ENTRY_Z = 2.0                 # |z| trigger for new entries
EXIT_Z_TP = 0.0               # take profit when z reverts past zero
STRUCTURAL_BREAK_Z = 3.5      # absolute z above which we bail (regime change)
TIME_STOP_HALFLIFE_MULT = 3.0 # held > 3× half-life → bail

# Legging-risk defense (Patch A)
ENTRY_FILL_TIMEOUT = 30       # seconds to wait for both maker legs to fill
ENTRY_FILL_POLL_INTERVAL = 2  # seconds between fetch_order checks during entry
PARTIAL_FILL_EPSILON = 1e-9   # treat anything ≤ this as zero for fill comparisons

# Exit fill confirmation (Patch B prerequisite)
EXIT_FILL_TIMEOUT_MAKER = 30  # take-profit gets 30s to fill at the touch
EXIT_FILL_POLL_INTERVAL = 2

# Funding tracking + screen (Patch B)
FUNDING_DRAG_THRESHOLD = 0.5  # reject entry if forecast funding > 0.5 × expected gross
PROFIT_CAPTURE_FACTOR = 0.5   # empirically we capture ~half the |z| × σ on a successful round trip
EXPECTED_HOLD_FACTOR = 1.5    # expected hold ≈ 1.5 × half-life (between TP and time-stop)
FUNDING_UPDATE_INTERVAL_SECS = 3600  # refresh accumulated funding once per hour
FUNDING_SETTLEMENT_HOURS = 8  # Binance USDⓈ-M settles funding every 8h

# Telemetry — in-process WhatsApp pager via CallMeBot.
# Disabled 2026-04-16: all notifications consolidated into scheduled
# performance reports (09:00/21:00 UTC). See reporting/whatsapp_report.py.
WHATSAPP_PHONE = ""
WHATSAPP_APIKEY = ""
CALLMEBOT_URL = "https://api.callmebot.com/whatsapp.php"
NOTIFY_TIMEOUT_SECS = 5

# Portfolio risk
MAX_OPEN_PAIRS = 3            # Bumped from 2 after $454 deposit (bankroll $1097). 3 pairs ≈ $600 margin. 2026-04-16.

# Reconciliation
RECONCILE_GRACE_SECONDS = 60  # Newly-placed entries get a window before we
                              # accuse the exchange of dropping them — limit
                              # makers may sit on the book briefly before the
                              # matching engine fills them.

# ── LOGGING ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
log = logging.getLogger("pairs_bot")


# ── TELEMETRY (in-process WhatsApp pager) ────────────────────────────────────

def notify_critical(message: str) -> None:
    """Best-effort WhatsApp alert via CallMeBot. Designed to never raise
    and never block the bot for more than NOTIFY_TIMEOUT_SECS.

    Silently no-ops if WHATSAPP_PHONE / WHATSAPP_APIKEY are not configured,
    so the bot remains runnable in environments without alerting set up
    (CI, dev boxes, dry-run testing).
    """
    if not WHATSAPP_PHONE or not WHATSAPP_APIKEY:
        return
    try:
        # Truncate aggressively — CallMeBot has a length limit and we want
        # alerts to be glanceable on a phone notification.
        text = f"[pairs_bot] {message}"[:1000]
        requests.get(
            CALLMEBOT_URL,
            params={
                "phone": WHATSAPP_PHONE,
                "text": text,
                "apikey": WHATSAPP_APIKEY,
            },
            timeout=NOTIFY_TIMEOUT_SECS,
        )
    except Exception as e:
        # If the pager fails, we log the failure but never let it crash
        # the trading loop — the alert is auxiliary, the bot is primary.
        log.warning(f"notify_critical failed: {e}")


# ── STATE ─────────────────────────────────────────────────────────────────────

def pair_key(token_a: str, token_b: str) -> str:
    return f"{token_a}|{token_b}"


def load_state() -> dict[str, dict]:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception as e:
        log.error(f"could not parse {STATE_FILE}: {e} — starting empty")
        return {}


def save_state(state: dict[str, dict]) -> None:
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2, sort_keys=True)
    os.replace(tmp, STATE_FILE)


# ── RECONCILIATION (state vs. exchange) ──────────────────────────────────────

def reconcile_state(exchange: ccxt.binance, state: dict[str, dict]) -> list[str]:
    """Cross-reference local state with live exchange positions.

    For each pair the state claims to hold:
      * if BOTH legs show zero contracts on the exchange AND the entry is
        older than RECONCILE_GRACE_SECONDS, the limit-maker entry orders
        evidently never filled — drop the pair from state and warn.
      * if exactly ONE leg shows exposure, that's a partial fill / split
        state. We do NOT auto-fix this; we log loudly and leave it to a
        human, because closing one leg of a half-built spread blindly is
        worse than the symptom.
      * if both legs are present, leave it alone.

    Grace period exists so we don't race the exchange matching engine on a
    very-fresh entry. The bot is single-pass and runs from cron, so by the
    next invocation the grace will have elapsed naturally.

    Returns the list of dropped keys (callers persist after).
    """
    if not state:
        return []
    try:
        positions = exchange.fetch_positions()
    except Exception as e:
        log.error(f"reconcile: fetch_positions failed: {e} — skipping reconciliation this cycle")
        return []

    pos_size: dict[str, float] = {}
    for p in positions:
        sym = p.get("symbol")
        if not sym:
            continue
        # ccxt normalises 'contracts' as the absolute position size in coin units
        contracts = p.get("contracts")
        if contracts is None:
            continue
        try:
            size = abs(float(contracts))
        except (TypeError, ValueError):
            continue
        if size > 0:
            pos_size[sym] = size

    now = datetime.now(timezone.utc)
    dropped: list[str] = []
    for key, entry in list(state.items()):
        try:
            entry_time = datetime.fromisoformat(entry["entry_time"])
            age = (now - entry_time).total_seconds()
        except Exception:
            age = float("inf")

        token_a = entry["token_a"]
        token_b = entry["token_b"]
        a_size = pos_size.get(token_a, 0.0)
        b_size = pos_size.get(token_b, 0.0)

        if a_size > 0 and b_size > 0:
            log.info(f"reconcile: {key} ✓ (a={a_size} b={b_size})")
            continue

        if age < RECONCILE_GRACE_SECONDS:
            log.info(
                f"reconcile: {key} within grace ({age:.0f}s < {RECONCILE_GRACE_SECONDS}s) — "
                f"a={a_size} b={b_size}, deferring to next cycle"
            )
            continue

        if a_size <= 0 and b_size <= 0:
            # Safety: if entry_orders show real exchange IDs (not dryrun),
            # the market orders filled successfully. fetch_positions may
            # lag behind on isolated-margin accounts. Do NOT drop entries
            # that we know filled — doing so creates orphan positions the
            # bot can't manage, consuming margin silently.
            order_a_id = entry.get("entry_orders", {}).get("a", "")
            order_b_id = entry.get("entry_orders", {}).get("b", "")
            has_real_fills = (
                order_a_id and order_b_id
                and not str(order_a_id).startswith("dryrun")
                and not str(order_b_id).startswith("dryrun")
            )
            if has_real_fills:
                log.warning(
                    f"reconcile: {key} — exchange shows zero but entry_orders "
                    f"have real IDs (a={order_a_id}, b={order_b_id}). "
                    f"Likely a fetch_positions lag on isolated margin. "
                    f"KEEPING in state to avoid orphan positions."
                )
                continue
            log.warning(
                f"State Reconciled: Unfilled Entry Cleared — {key} "
                f"(state claimed size_a={entry['size_a']:.6f} size_b={entry['size_b']:.6f}, "
                f"exchange shows zero on both legs after {age:.0f}s)"
            )
            dropped.append(key)
        else:
            # PARTIAL POSITION: legging risk. Patch A — auto-flatten the
            # orphaned leg with a reduce-only market order rather than
            # leaving naked-directional exposure for human intervention.
            #
            # Determine which side has exposure and what side opened it
            # so we know how to close it. The bot's `direction` tells us:
            #   long_spread  → A was BUY,  B was SELL
            #   short_spread → A was SELL, B was BUY
            direction = entry.get("direction", "")
            if direction == "long_spread":
                a_open_side, b_open_side = "buy", "sell"
            else:
                a_open_side, b_open_side = "sell", "buy"

            partial_msg = (f"PARTIAL POSITION DETECTED: {key} a={a_size} b={b_size} "
                           f"(age {age:.0f}s) — auto-flattening orphaned leg")
            log.error(partial_msg)
            notify_critical(partial_msg)
            flattened_ok = True
            if a_size > 0 and b_size <= 0:
                flattened_ok = flatten_leg(
                    exchange, token_a, a_open_side, a_size,
                    f"{key} reconcile A-only"
                )
            elif b_size > 0 and a_size <= 0:
                flattened_ok = flatten_leg(
                    exchange, token_b, b_open_side, b_size,
                    f"{key} reconcile B-only"
                )
            else:
                # Both have exposure but at least one was below epsilon —
                # treat as both-present and leave the pair alone, the next
                # cycle's exit logic will handle it normally.
                log.info(
                    f"reconcile: {key} both legs near-zero edge case, leaving in state"
                )
                continue

            if flattened_ok:
                log.warning(
                    f"State Reconciled: Orphaned Leg Flattened — {key} "
                    f"(legging risk repaired via market reduce-only)"
                )
                dropped.append(key)
            # If flattening failed, flatten_leg() already logged
            # MANUAL INTERVENTION REQUIRED at ERROR level. Leave the pair
            # in state so the next cycle retries or so a human notices.

    for key in dropped:
        state.pop(key, None)
    return dropped


# ── EXCHANGE PRIMITIVES ───────────────────────────────────────────────────────

def ensure_isolated_1x(exchange: ccxt.binance, symbol: str) -> None:
    """Force 1× isolated margin for the symbol. Both calls are idempotent
    on Binance and will error harmlessly if the setting is already in place."""
    try:
        exchange.set_leverage(LEVERAGE, symbol)
    except Exception as e:
        log.debug(f"set_leverage({symbol}) — already set or rejected: {e}")
    try:
        exchange.set_margin_mode(MARGIN_MODE, symbol)
    except Exception as e:
        log.debug(f"set_margin_mode({symbol}) — already set or rejected: {e}")


def best_bid_ask(exchange: ccxt.binance, symbol: str) -> tuple[float, float]:
    t = exchange.fetch_ticker(symbol)
    bid = float(t["bid"]) if t.get("bid") else float(t["last"])
    ask = float(t["ask"]) if t.get("ask") else float(t["last"])
    if bid <= 0 or ask <= 0 or ask < bid:
        raise RuntimeError(f"degenerate ticker for {symbol}: bid={bid} ask={ask}")
    return bid, ask


def tick_size(exchange: ccxt.binance, symbol: str) -> float:
    """PRICE_FILTER tickSize for the symbol (e.g. 0.1 for BTC futures, 0.001
    for NEAR futures). Must use exchange.market() not the markets dict: with
    defaultType='future', market() routes 'BTC/USDT' to the swap entry, while
    markets['BTC/USDT'] still points at the spot entry (10× finer tick)."""
    return float(exchange.market(symbol)["precision"]["price"])


def passive_maker_price(
    exchange: ccxt.binance, symbol: str, side: str, bid: float, ask: float
) -> float:
    """Return a price 1 tick outside the touch so a post-only (GTX) order
    cannot cross even if the top-of-book shifts between fetch and placement.
    SELL rests one tick above the ask; BUY rests one tick below the bid."""
    tick = tick_size(exchange, symbol)
    if side == "sell":
        return ask + tick
    if side == "buy":
        return bid - tick
    raise ValueError(f"unknown side {side}")


def place_limit_maker(
    exchange: ccxt.binance,
    symbol: str,
    side: str,
    amount: float,
    price: float,
    reduce_only: bool = False,
) -> dict:
    """Post-only limit order. Quantises amount and price to Binance precision
    and tags GTX so the exchange refuses anything that would cross the book."""
    qty = float(exchange.amount_to_precision(symbol, amount))
    px = float(exchange.price_to_precision(symbol, price))
    params: dict[str, Any] = {"timeInForce": "GTX"}  # post-only on Binance USDⓈ-M
    if reduce_only:
        params["reduceOnly"] = True
    log.info(f"ORDER {side.upper()} {symbol} qty={qty} @ {px} reduceOnly={reduce_only}")
    try:
        order = exchange.create_order(symbol, "limit", side, qty, px, params)
    except Exception as e:
        log.error(f"ORDER FAILED {side} {symbol} qty={qty} @ {px}: {e}")
        raise
    log.info(f"  → id={order.get('id')}  status={order.get('status')}")
    return order


def place_market_reduce(
    exchange: ccxt.binance,
    symbol: str,
    side: str,
    amount: float,
) -> dict:
    """Reduce-only market order — always taker, always shrinks position.

    Used by the legging-risk repair path and by structural-break / time-stop
    exits. Binance enforces reduceOnly server-side: the exchange caps the
    fill at the actual open position size and rejects with -2022 if there's
    nothing to reduce. We rely on that — never combine with closePosition.
    """
    qty = float(exchange.amount_to_precision(symbol, amount))
    params: dict[str, Any] = {"reduceOnly": True}
    log.info(f"MARKET REDUCE {side.upper()} {symbol} qty={qty}")
    try:
        order = exchange.create_order(symbol, "market", side, qty, None, params)
    except Exception as e:
        log.error(f"MARKET REDUCE FAILED {side} {symbol} qty={qty}: {e}")
        raise
    log.info(f"  → id={order.get('id')}  status={order.get('status')}  filled={order.get('filled')}")
    return order


def cancel_order_safely(exchange: ccxt.binance, order_id: str, symbol: str) -> None:
    """Cancel an order, swallowing 'already done' / 'not found' errors.
    Used in cleanup paths where the order may have filled, expired, or been
    cancelled by the exchange between the time we placed it and the time
    we noticed."""
    if not order_id:
        return
    try:
        exchange.cancel_order(order_id, symbol)
        log.info(f"  cancelled order {order_id} on {symbol}")
    except Exception as e:
        msg = str(e).lower()
        if any(s in msg for s in ("unknown order", "order does not exist",
                                   "-2011", "already filled", "already canceled",
                                   "cancel rejected")):
            log.debug(f"  cancel {order_id} on {symbol}: already done ({e})")
        else:
            log.warning(f"  cancel {order_id} on {symbol}: {e}")


def flatten_leg(
    exchange: ccxt.binance,
    symbol: str,
    entry_side: str,
    amount: float,
    label: str,
) -> bool:
    """Close an orphaned leg with a reduce-only market order.

    `entry_side` is the side that OPENED the position ('buy' for a long,
    'sell' for a short); we flip it to compute the closing side. Returns
    True on success. On failure logs MANUAL INTERVENTION REQUIRED at ERROR
    level — at that point we have unhedged exposure and human eyes are
    needed.
    """
    close_side = "sell" if entry_side == "buy" else "buy"
    log.warning(
        f"LEGGING RISK FLATTEN [{label}]: closing {symbol} via market-reduce "
        f"({close_side} {amount}) — was opened {entry_side}"
    )
    try:
        place_market_reduce(exchange, symbol, close_side, amount)
        return True
    except Exception as e:
        msg = (f"MANUAL INTERVENTION REQUIRED: failed to flatten orphaned leg "
               f"{symbol} ({close_side} {amount}): {e}. Position is unhedged.")
        log.error(msg)
        notify_critical(msg)
        return False


# ── FUNDING (Patch B) ────────────────────────────────────────────────────────

def fetch_current_funding_rate(exchange: ccxt.binance, symbol: str) -> float | None:
    """Upcoming funding rate for the next settlement window. Market-level
    quantity (not signed for any user). Returns None on API failure so the
    caller can decide whether to skip or proceed without the screen."""
    try:
        info = exchange.fetch_funding_rate(symbol)
        rate = info.get("fundingRate")
        return float(rate) if rate is not None else None
    except Exception as e:
        log.warning(f"fetch_funding_rate({symbol}) failed: {e}")
        return None


def compute_expected_funding_cost(
    direction: str,
    beta: float,
    notional_a: float,
    half_life_hours: float,
    rate_a: float,
    rate_b: float,
) -> float:
    """Forecast net funding cost in USDT over the expected hold window.

    Sign convention: positive return = COST (we pay), negative = credit
    (we receive). Built up explicitly per leg to make the long/short logic
    auditable rather than relying on a black-box sign flip.

    Per-leg cost per cycle = position_notional × funding_rate, signed by
    whether we are long (we pay positive funding) or short (we receive it).
    """
    # Number of 8-hour funding settlements in expected hold
    expected_hold_hours = EXPECTED_HOLD_FACTOR * half_life_hours
    cycles = expected_hold_hours / FUNDING_SETTLEMENT_HOURS
    notional_b = notional_a * abs(beta)

    if direction == "long_spread":
        # long A, short B
        cost_a_per_cycle = +notional_a * rate_a   # long pays positive rate
        cost_b_per_cycle = -notional_b * rate_b   # short receives positive rate
    else:  # short_spread
        cost_a_per_cycle = -notional_a * rate_a   # short receives positive rate
        cost_b_per_cycle = +notional_b * rate_b   # long pays positive rate

    return (cost_a_per_cycle + cost_b_per_cycle) * cycles


def compute_expected_gross_profit(
    stats: dict, notional_a: float
) -> float:
    """Forecast gross spread P&L if the position reverts to z=0.

    profit ≈ notional_a × |entry_z| × σ_spread × capture_factor

    σ_spread is the std of the spread series over the z-window — i.e. the
    same yardstick used to compute the entry z. capture_factor < 1 reflects
    that not every entry rides all the way back to z=0 (some hit time stops,
    some get cut early at small profits).
    """
    spread = stats["spread"]
    window = int(stats["z_window"])
    if len(spread) < window:
        return 0.0
    sigma = float(spread.iloc[-window:].std())
    if not np.isfinite(sigma) or sigma <= 0:
        return 0.0
    return notional_a * abs(float(stats["current_z"])) * sigma * PROFIT_CAPTURE_FACTOR


def fetch_accumulated_funding(
    exchange: ccxt.binance,
    symbol: str,
    since_iso: str,
) -> float:
    """Sum of actual funding payments on `symbol` since `since_iso`.

    fetchFundingHistory returns records with `amount` ALREADY signed from
    the user's perspective: negative = we paid, positive = we received.
    Binance flips the sign automatically based on whether the position was
    long or short at settlement. So this is just a straight sum, no further
    sign manipulation. Returns USDT (negative = drag on the position).
    """
    try:
        since_dt = datetime.fromisoformat(since_iso)
        since_ms = int(since_dt.timestamp() * 1000)
    except Exception:
        return 0.0
    try:
        history = exchange.fetch_funding_history(symbol, since=since_ms)
    except Exception as e:
        log.warning(f"fetch_funding_history({symbol}) failed: {e}")
        return 0.0
    total = 0.0
    for rec in history or []:
        amt = rec.get("amount")
        if amt is not None:
            try:
                total += float(amt)
            except (TypeError, ValueError):
                pass
    return total


def update_accumulated_funding(
    exchange: ccxt.binance,
    entry: dict,
) -> None:
    """Refresh the accumulated_funding_usdt field on a held pair entry,
    throttled to once per FUNDING_UPDATE_INTERVAL_SECS to avoid hammering
    the API. Mutates `entry` in place. Caller should save state after."""
    now = time.time()
    last_update = entry.get("funding_last_update_ts", 0)
    if last_update and (now - last_update) < FUNDING_UPDATE_INTERVAL_SECS:
        return
    funding_a = fetch_accumulated_funding(exchange, entry["token_a"], entry["entry_time"])
    funding_b = fetch_accumulated_funding(exchange, entry["token_b"], entry["entry_time"])
    total = funding_a + funding_b
    entry["accumulated_funding_usdt"] = round(total, 6)
    entry["funding_last_update_ts"] = now
    log.info(
        f"  funding update [{entry['token_a']}/{entry['token_b']}]: "
        f"a={funding_a:+.4f} b={funding_b:+.4f} total={total:+.4f} USDT"
    )


# ── FEES (Patch B) ────────────────────────────────────────────────────────

def fetch_fees_for_window(
    exchange: ccxt.binance,
    symbol: str,
    since_iso: str,
) -> float:
    """Sum the fee.cost across all our trades on `symbol` since entry time.
    Captures both the maker rebate (negative cost = received) on the entry
    and the taker fee (positive cost = paid) on a defensive exit.

    Returns USDT (positive = net fee paid). Assumes fees are paid in USDT;
    if the user has BNB-discount on, fees come back in BNB and we'd need
    to convert — for now we log a warning and skip non-USDT fees.
    """
    try:
        since_dt = datetime.fromisoformat(since_iso)
        since_ms = int(since_dt.timestamp() * 1000)
    except Exception:
        return 0.0
    try:
        trades = exchange.fetch_my_trades(symbol, since=since_ms)
    except Exception as e:
        log.warning(f"fetch_my_trades({symbol}) failed: {e}")
        return 0.0
    total = 0.0
    for t in trades or []:
        fee = t.get("fee") or {}
        cost = fee.get("cost")
        currency = fee.get("currency")
        if cost is None:
            continue
        if currency and currency != "USDT":
            log.warning(f"  non-USDT fee on {symbol}: {cost} {currency} (skipped)")
            continue
        try:
            total += float(cost)
        except (TypeError, ValueError):
            pass
    return total


# ── CLOSED PAIRS LEDGER (JSONL append-only) ──────────────────────────────────


def compute_pair_pnl(
    exchange: ccxt.binance,
    entry: dict,
    exit_prices: dict,
    exit_time_iso: str,
    exit_reason: str,
    exit_z: float | None,
) -> dict:
    """Build a complete P&L breakdown for a closed pair.

    Pulls actual fees from fetchMyTrades and actual funding from
    fetchFundingHistory — never theoretical numbers. Returns a record
    suitable for direct insertion into closed_pairs.json.
    """
    token_a = entry["token_a"]
    token_b = entry["token_b"]
    direction = entry["direction"]
    size_a = float(entry["size_a"])
    size_b = float(entry["size_b"])
    entry_a = float(entry["entry_prices"]["a"])
    entry_b = float(entry["entry_prices"]["b"])
    exit_a = float(exit_prices["a"])
    exit_b = float(exit_prices["b"])

    # Per-leg P&L in USDT, signed from our perspective.
    # long_spread: long A (profit when price up), short B (profit when price down)
    # short_spread: short A (profit when price down), long B (profit when price up)
    if direction == "long_spread":
        leg_a_pnl = size_a * (exit_a - entry_a)
        leg_b_pnl = size_b * (entry_b - exit_b)
    else:  # short_spread
        leg_a_pnl = size_a * (entry_a - exit_a)
        leg_b_pnl = size_b * (exit_b - entry_b)

    spread_pnl_gross = leg_a_pnl + leg_b_pnl

    # Actual funding (signed: negative = drag)
    funding_a = fetch_accumulated_funding(exchange, token_a, entry["entry_time"])
    funding_b = fetch_accumulated_funding(exchange, token_b, entry["entry_time"])
    accumulated_funding = funding_a + funding_b

    # Actual fees (positive = paid)
    fees_a = fetch_fees_for_window(exchange, token_a, entry["entry_time"])
    fees_b = fetch_fees_for_window(exchange, token_b, entry["entry_time"])
    fees_usdt = fees_a + fees_b

    # Net = gross + funding (signed) - fees
    net_pnl = spread_pnl_gross + accumulated_funding - fees_usdt

    try:
        et = datetime.fromisoformat(entry["entry_time"])
        xt = datetime.fromisoformat(exit_time_iso)
        hold_hours = (xt - et).total_seconds() / 3600.0
    except Exception:
        hold_hours = None

    return {
        "token_a": token_a,
        "token_b": token_b,
        "direction": direction,
        "beta": float(entry.get("beta", 0)),
        "z_window": int(entry.get("z_window", 0)),
        "half_life_hours": float(entry.get("half_life_hours", 0)),
        "entry_time": entry["entry_time"],
        "exit_time": exit_time_iso,
        "hold_hours": round(hold_hours, 3) if hold_hours is not None else None,
        "exit_reason": exit_reason,
        "entry_z": float(entry.get("entry_z", 0)),
        "exit_z": float(exit_z) if exit_z is not None else None,
        "entry_prices": {"a": entry_a, "b": entry_b},
        "exit_prices": {"a": exit_a, "b": exit_b},
        "size_a": size_a,
        "size_b": size_b,
        "leg_a_pnl_usdt": round(leg_a_pnl, 6),
        "leg_b_pnl_usdt": round(leg_b_pnl, 6),
        "spread_pnl_gross": round(spread_pnl_gross, 6),
        "accumulated_funding_usdt": round(accumulated_funding, 6),
        "fees_usdt": round(fees_usdt, 6),
        "net_pnl_usdt": round(net_pnl, 6),
    }


def record_closed_pair(record: dict) -> None:
    """Append a P&L record to closed_pairs.jsonl as a single JSON line.

    Append-only JSONL avoids the read-modify-write race of the prior dict
    format and is crash-safer: a power loss mid-write loses at most the
    one in-flight line, never the whole ledger.

    A single line is a single write() syscall on a file opened with
    O_APPEND, which POSIX guarantees atomic for writes ≤ PIPE_BUF (4096
    bytes). Our records are ~600-800 bytes, comfortably under the limit,
    so concurrent writers (e.g. a future second strategy) will interleave
    cleanly without corrupting lines.
    """
    key = f"{record['token_a']}|{record['token_b']}|{record['entry_time']}"
    line = json.dumps(record, sort_keys=True) + "\n"
    with open(CLOSED_PAIRS_FILE, "a", encoding="utf-8") as f:
        f.write(line)
    log.info(
        f"LEDGER [{key}]: gross=${record['spread_pnl_gross']:+.4f} "
        f"funding=${record['accumulated_funding_usdt']:+.4f} "
        f"fees=${record['fees_usdt']:.4f} → net=${record['net_pnl_usdt']:+.4f}"
    )


# ── MATH (live z-score for held pairs) ────────────────────────────────────────

def live_zscore(panel: pd.DataFrame, entry: dict) -> tuple[float | None, float | None]:
    """Recompute the live z-score for a held pair using the FROZEN entry
    beta and z-window. Returns (smoothed, raw) — smoothed is the canonical
    decision input, raw is for visibility/logging.

    The smoothing is the Patch C phantom-wick defense: a single-bar wick on
    the spread series produces a brief jump in raw z but the EMA absorbs it
    over 1-2 bars. A real sustained move converges through the EMA within
    the same window.
    """
    a, b = entry["token_a"], entry["token_b"]
    if a not in panel.columns or b not in panel.columns:
        log.warning(f"missing leg in panel for {a}/{b}")
        return None, None
    log_a = np.log(panel[a])
    log_b = np.log(panel[b])
    spread = log_a - entry["beta"] * log_b
    window = int(entry["z_window"])
    if len(spread) < window + 1:
        return None, None
    z_raw_series = rolling_zscore(spread, window)
    z_smooth_series = smooth_zscore_series(z_raw_series)
    z_raw = z_raw_series.iloc[-1]
    z_smooth = z_smooth_series.iloc[-1]
    if not np.isfinite(z_smooth):
        return None, None
    return float(z_smooth), float(z_raw if np.isfinite(z_raw) else 0.0)


# ── SIZING ────────────────────────────────────────────────────────────────────

def compute_sizes(beta: float, price_a: float, price_b: float) -> tuple[float, float]:
    """Token A is allocated the base notional. Token B's notional is scaled by
    the log-hedge ratio (β as elasticity → dollar-neutral hedge ratio)."""
    notional_a = BASE_NOTIONAL_USDT
    notional_b = BASE_NOTIONAL_USDT * abs(beta)
    size_a = notional_a / price_a
    size_b = notional_b / price_b
    return size_a, size_b


def check_min_amount_feasible(
    exchange: ccxt.binance,
    token_a: str, size_a: float,
    token_b: str, size_b: float,
    beta: float,
) -> str | None:
    """Return a skip reason string if either beta-scaled leg quantises below
    the exchange's minimum contract size; return None if both legs are
    tradable.

    Guards against the BTC-as-Leg-B beta-shrinkage case: when β is small,
    BASE_NOTIONAL * β / price can floor to 0.000 after `amount_to_precision`,
    which ccxt then rejects. Bumping Leg B up to the min would break the
    hedge ratio (Option B), so we skip structurally un-tradable pairs
    cleanly instead (Option A).
    """
    for sym, size, label in (
        (token_a, size_a, "A"),
        (token_b, size_b, "B"),
    ):
        market = exchange.market(sym)
        min_amount = float((market.get("limits", {}).get("amount", {}) or {}).get("min") or 0.0)
        if min_amount <= 0:
            continue
        qty = float(exchange.amount_to_precision(sym, size))
        if qty < min_amount:
            return (
                f"Beta-scaled leg {label} ({sym}) qty {qty} below exchange min "
                f"{min_amount} (β={beta:.4f}, base=${BASE_NOTIONAL_USDT:.0f})"
            )
    return None


def enforce_min_notional(
    exchange: ccxt.binance, symbol: str, size: float, price: float
) -> float:
    """Quantise `size` to symbol precision and ensure the resulting notional
    clears Binance's per-symbol minimum cost filter. If post-quantisation
    notional is below the floor, ceil up by whole amount-precision steps.

    Without this, BTC/USDT in particular silently breaks: BASE_NOTIONAL=$100
    rounds 0.0014 → 0.001 BTC which at >$71k = $71 < $100 min, and Binance
    rejects the order. Other symbols in the universe have lower min costs
    ($5–$20) and are unaffected, but we apply the rule uniformly for safety.
    """
    market = exchange.market(symbol)
    step = float(market["precision"]["amount"])
    min_cost = float(market["limits"]["cost"]["min"] or 0.0)

    qty = float(exchange.amount_to_precision(symbol, size))
    if min_cost <= 0 or qty * price >= min_cost:
        return qty

    # Ceil up to the smallest qty that satisfies min_cost. Add a 1% buffer
    # so price drift between sizing and order placement doesn't re-breach.
    needed = (min_cost * 1.01) / price
    steps = math.ceil(needed / step)
    bumped = float(exchange.amount_to_precision(symbol, steps * step))
    log.warning(
        f"  size bumped for min_notional [{symbol}]: "
        f"{qty} → {bumped} (notional ${qty*price:.2f} → ${bumped*price:.2f}, floor ${min_cost})"
    )
    return bumped


# ── ENTRY ─────────────────────────────────────────────────────────────────────

def enter_pair(
    exchange: ccxt.binance,
    token_a: str,
    token_b: str,
    stats: dict,
    direction: str,
    dry_run: bool,
) -> dict | None:
    """Open a new spread position. Returns the state entry to persist."""
    beta = stats["beta"]
    if beta <= 0:
        log.warning(f"SKIP {token_a}/{token_b}: negative log-hedge ratio "
                    f"β={beta:.4f} — not a true hedge in this universe")
        return None

    # ── Pre-entry funding screen (Patch B) ──
    # Reject toxic environments where forecast funding drag would eat
    # more than half the expected gross profit. Computed BEFORE we touch
    # any orders so a high-funding regime never burns capital.
    if not dry_run:
        rate_a = fetch_current_funding_rate(exchange, token_a)
        rate_b = fetch_current_funding_rate(exchange, token_b)
        if rate_a is not None and rate_b is not None:
            expected_gross = compute_expected_gross_profit(stats, BASE_NOTIONAL_USDT)
            expected_funding = compute_expected_funding_cost(
                direction, beta, BASE_NOTIONAL_USDT,
                stats["half_life"], rate_a, rate_b,
            )
            log.info(
                f"  funding screen [{token_a}/{token_b}]: "
                f"rate_a={rate_a:+.5f} rate_b={rate_b:+.5f} | "
                f"expected_gross=${expected_gross:.4f} expected_funding=${expected_funding:+.4f}"
            )
            if expected_gross > 0 and expected_funding > FUNDING_DRAG_THRESHOLD * expected_gross:
                log.warning(
                    f"SKIP: Funding drag exceeds {int(FUNDING_DRAG_THRESHOLD*100)}% of expected edge "
                    f"[{token_a}/{token_b}] — forecast cost ${expected_funding:.4f} "
                    f"vs gross ${expected_gross:.4f}"
                )
                return None

    bid_a, ask_a = best_bid_ask(exchange, token_a)
    bid_b, ask_b = best_bid_ask(exchange, token_b)
    # mid for sizing (independent of which side we're hitting)
    mid_a = (bid_a + ask_a) / 2.0
    mid_b = (bid_b + ask_b) / 2.0
    size_a, size_b = compute_sizes(beta, mid_a, mid_b)

    skip_reason = check_min_amount_feasible(
        exchange, token_a, size_a, token_b, size_b, beta
    )
    if skip_reason:
        log.warning(f"SKIP {token_a}/{token_b}: {skip_reason}")
        return None

    if not dry_run:
        size_a = enforce_min_notional(exchange, token_a, size_a, mid_a)
        size_b = enforce_min_notional(exchange, token_b, size_b, mid_b)

    if direction == "long_spread":
        side_a, side_b = "buy", "sell"
    elif direction == "short_spread":
        side_a, side_b = "sell", "buy"
    else:
        raise ValueError(f"unknown direction {direction}")
    log.info(
        f"ENTRY [{direction}] {token_a}/{token_b} | z={stats['current_z']:+.3f} "
        f"β={beta:.4f} hl={stats['half_life']:.1f}h zwin={stats['z_window']} | "
        f"size_a={size_a:.6f} {token_a.split('/')[0]} (~${BASE_NOTIONAL_USDT:.0f}) "
        f"size_b={size_b:.6f} {token_b.split('/')[0]} (~${BASE_NOTIONAL_USDT*abs(beta):.0f})"
    )

    if dry_run:
        log.info("  (dry-run — no orders sent)")
        return {
            "token_a": token_a,
            "token_b": token_b,
            "direction": direction,
            "beta": float(beta),
            "half_life_hours": float(stats["half_life"]),
            "z_window": int(stats["z_window"]),
            "entry_z": float(stats["current_z"]),
            "entry_time": datetime.now(timezone.utc).isoformat(),
            "entry_prices": {"a": float(mid_a), "b": float(mid_b)},
            "size_a": float(size_a),
            "size_b": float(size_b),
            "entry_orders": {"a": "dryrun-A", "b": "dryrun-B"},
        }

    ensure_isolated_1x(exchange, token_a)
    ensure_isolated_1x(exchange, token_b)

    # ── Market-order entry (both legs taker) ──
    # The edge is in the z-score convergence (~$1-2), not in saving the
    # taker fee (~$0.05). Maker-maker entry was too fragile: the less-liquid
    # leg kept timing out, causing repeated legging-risk flattens.
    qty_a = float(exchange.amount_to_precision(token_a, size_a))
    qty_b = float(exchange.amount_to_precision(token_b, size_b))

    # ── Post-quantization margin check ──
    # Uses the ACTUAL quantities after enforce_min_notional + precision
    # rounding, not the theoretical BASE_NOTIONAL. This prevents -2019
    # rejections when the BTC min-notional bump inflates the real cost.
    #
    # IMPORTANT: use Binance's raw availableBalance, NOT ccxt's "free".
    # In isolated-margin mode, each open position locks notional into its
    # own isolated wallet. ccxt's "free" doesn't always subtract those
    # isolated allocations, so it can report "enough" when Binance will
    # reject with -2019. availableBalance is authoritative.
    actual_notional = qty_a * mid_a + qty_b * mid_b
    try:
        bal = exchange.fetch_balance()
        # Prefer raw availableBalance from Binance API (accounts for isolated locks)
        raw_info = bal.get("info", {})
        avail = None
        if isinstance(raw_info, dict):
            # fapi v2 returns availableBalance at top level
            avail = raw_info.get("availableBalance")
        if isinstance(raw_info, list):
            # some ccxt versions wrap assets in a list
            for asset in raw_info:
                if isinstance(asset, dict) and asset.get("asset") == "USDT":
                    avail = asset.get("availableBalance")
                    break
        if avail is not None:
            free_margin = float(avail)
        else:
            free_margin = float(bal.get("USDT", {}).get("free", 0))
        log.info(
            f"  margin check [{token_a}/{token_b}]: "
            f"available=${free_margin:.2f} needed=${actual_notional:.2f} "
            f"({'OK' if free_margin >= actual_notional else 'INSUFFICIENT'}) "
            f"(source={'availableBalance' if avail is not None else 'ccxt_free'})"
        )
        if free_margin < actual_notional:
            log.warning(
                f"  SKIP [{token_a}/{token_b}]: insufficient margin "
                f"(available=${free_margin:.2f} < actual_notional=${actual_notional:.2f})"
            )
            return None
    except Exception as e:
        log.warning(f"  margin check failed: {e} — attempting entry anyway")

    log.info(f"ORDER MARKET {side_a.upper()} {token_a} qty={qty_a}")
    try:
        order_a = exchange.create_order(token_a, "market", side_a, qty_a, None)
    except Exception as e:
        log.error(f"ORDER FAILED market {side_a} {token_a} qty={qty_a}: {e}")
        return None
    filled_a = float(order_a.get("filled") or 0)
    log.info(f"  → id={order_a.get('id')}  status={order_a.get('status')}  filled={filled_a}")

    log.info(f"ORDER MARKET {side_b.upper()} {token_b} qty={qty_b}")
    try:
        order_b = exchange.create_order(token_b, "market", side_b, qty_b, None)
    except Exception as e:
        log.error(f"ORDER FAILED market {side_b} {token_b} qty={qty_b}: {e}")
        # Leg A already filled — flatten it immediately
        msg = (f"LEGGING RISK [{token_a}/{token_b}]: leg A filled ({filled_a} {token_a}) "
               f"but leg B market order failed — flattening A")
        log.error(msg)
        notify_critical(msg)
        flatten_leg(exchange, token_a, side_a, filled_a, f"{token_a}/{token_b} A-only")
        return None
    filled_b = float(order_b.get("filled") or 0)
    log.info(f"  → id={order_b.get('id')}  status={order_b.get('status')}  filled={filled_b}")

    log.info(
        f"  ENTRY OK [{token_a}/{token_b}]: filled_a={filled_a} filled_b={filled_b}"
    )
    return {
        "token_a": token_a,
        "token_b": token_b,
        "direction": direction,
        "beta": float(beta),
        "half_life_hours": float(stats["half_life"]),
        "z_window": int(stats["z_window"]),
        "entry_z": float(stats["current_z"]),
        "entry_time": datetime.now(timezone.utc).isoformat(),
        "entry_prices": {"a": float(mid_a), "b": float(mid_b)},
        "size_a": float(filled_a),
        "size_b": float(filled_b),
        "entry_orders": {"a": order_a.get("id"), "b": order_b.get("id")},
    }


# ── EXIT ──────────────────────────────────────────────────────────────────────

def exit_pair(
    exchange: ccxt.binance,
    entry: dict,
    reason: str,
    current_z: float | None,
    dry_run: bool,
) -> dict:
    """Close a held pair and (on success) return a dict with exit metadata
    suitable for ledger recording.

    Returns:
        {"filled": True,  "exit_prices": {"a": X, "b": Y}, "exit_kind": "maker|market"}
        {"filled": False, "reason": "not_confirmed|error"}

    "filled": True is returned ONLY after both legs' closing orders are
    confirmed filled on the exchange. Callers should record to the ledger
    only in that case. If filled=False the pair stays in active_pairs.json
    and the next cycle retries.
    """
    token_a = entry["token_a"]
    token_b = entry["token_b"]
    direction = entry["direction"]
    size_a = entry["size_a"]
    size_b = entry["size_b"]

    # Reverse the entry sides for the closing legs.
    if direction == "long_spread":
        side_a = "sell"
        side_b = "buy"
    else:  # short_spread
        side_a = "buy"
        side_b = "sell"

    # ALL exits use TAKER (market) orders. Post-Only maker exits caused a
    # brutal -5022 reject loop on volatile pairs (158 rejects on ETH/NEAR
    # before this was caught, 2026-04-16). The taker fee cost is negligible
    # compared to being trapped in a position indefinitely.
    use_market = True
    exec_kind = "market"

    z_str = f"{current_z:+.3f}" if current_z is not None else "n/a"
    log.info(
        f"EXIT [{direction}] {token_a}/{token_b} | reason={reason} z={z_str} "
        f"entry_z={entry['entry_z']:+.3f} | exec={exec_kind.upper()}"
    )

    if dry_run:
        log.info("  (dry-run — no orders sent)")
        return {"filled": True, "exit_prices": {"a": 0.0, "b": 0.0}, "exit_kind": exec_kind}

    order_a = None
    order_b = None
    try:
        if use_market:
            order_a = place_market_reduce(exchange, token_a, side_a, size_a)
            order_b = place_market_reduce(exchange, token_b, side_b, size_b)
        else:
            bid_a, ask_a = best_bid_ask(exchange, token_a)
            bid_b, ask_b = best_bid_ask(exchange, token_b)
            price_a = passive_maker_price(exchange, token_a, side_a, bid_a, ask_a)
            price_b = passive_maker_price(exchange, token_b, side_b, bid_b, ask_b)
            order_a = place_limit_maker(exchange, token_a, side_a, size_a, price_a, reduce_only=True)
            order_b = place_limit_maker(exchange, token_b, side_b, size_b, price_b, reduce_only=True)
    except Exception as e:
        log.error(f"EXIT ORDER PLACEMENT FAILED [{token_a}/{token_b}]: {e}")
        # Best-effort cleanup of whichever leg did place
        if order_a:
            cancel_order_safely(exchange, order_a.get("id"), token_a)
        if order_b:
            cancel_order_safely(exchange, order_b.get("id"), token_b)
        return {"filled": False, "reason": "error"}

    # ── Fill confirmation ──
    # Market orders fill immediately on Binance (reduceOnly checks on the
    # server, then executes); one fetch is usually enough. Maker orders
    # need polling up to EXIT_FILL_TIMEOUT_MAKER.
    timeout = 5 if use_market else EXIT_FILL_TIMEOUT_MAKER
    deadline = time.time() + timeout
    final_a = final_b = None
    while time.time() < deadline:
        try:
            final_a = exchange.fetch_order(order_a["id"], token_a)
            final_b = exchange.fetch_order(order_b["id"], token_b)
        except Exception as e:
            log.warning(f"  fetch_order during exit poll failed: {e}")
            time.sleep(EXIT_FILL_POLL_INTERVAL)
            continue
        st_a = (final_a.get("status") or "").lower()
        st_b = (final_b.get("status") or "").lower()
        if st_a in ("closed", "canceled") and st_b in ("closed", "canceled"):
            break
        time.sleep(EXIT_FILL_POLL_INTERVAL)

    # For maker exits that didn't fill, cancel and leave the pair in
    # active_pairs.json — the next cycle will re-evaluate and retry. We do
    # NOT auto-escalate to market because a take-profit that didn't fill
    # isn't dangerous (we're still delta-neutral, just still in-position).
    if not use_market:
        cancel_order_safely(exchange, order_a.get("id"), token_a)
        cancel_order_safely(exchange, order_b.get("id"), token_b)
        try:
            final_a = exchange.fetch_order(order_a["id"], token_a)
            final_b = exchange.fetch_order(order_b["id"], token_b)
        except Exception:
            pass

    filled_a_amt = float((final_a or {}).get("filled") or 0)
    filled_b_amt = float((final_b or {}).get("filled") or 0)
    price_a_avg = float((final_a or {}).get("average") or 0)
    price_b_avg = float((final_b or {}).get("average") or 0)

    # Require both legs fully closed (within tolerance) to consider the
    # exit confirmed and eligible for ledger recording.
    a_done = filled_a_amt >= size_a * 0.99
    b_done = filled_b_amt >= size_b * 0.99
    if not (a_done and b_done):
        log.warning(
            f"EXIT NOT CONFIRMED [{token_a}/{token_b}] via {exec_kind}: "
            f"filled_a={filled_a_amt}/{size_a} filled_b={filled_b_amt}/{size_b} — "
            f"will retry next cycle"
        )
        return {"filled": False, "reason": "not_confirmed"}

    log.info(
        f"EXIT CONFIRMED [{token_a}/{token_b}]: "
        f"a={filled_a_amt}@{price_a_avg} b={filled_b_amt}@{price_b_avg}"
    )
    return {
        "filled": True,
        "exit_prices": {"a": price_a_avg, "b": price_b_avg},
        "exit_kind": exec_kind,
    }


def should_exit(entry: dict, current_z: float | None) -> str | None:
    """Return a reason string if any exit trigger fires, else None."""
    # Time stop is independent of z-score availability.
    try:
        entry_time = datetime.fromisoformat(entry["entry_time"])
    except Exception:
        entry_time = None
    if entry_time is not None:
        held_hours = (datetime.now(timezone.utc) - entry_time).total_seconds() / 3600.0
        if held_hours > TIME_STOP_HALFLIFE_MULT * entry["half_life_hours"]:
            return f"time_stop ({held_hours:.1f}h > {TIME_STOP_HALFLIFE_MULT}×hl)"

    if current_z is None:
        return None

    if abs(current_z) >= STRUCTURAL_BREAK_Z:
        return f"structural_break (|z|={abs(current_z):.2f} ≥ {STRUCTURAL_BREAK_Z})"

    direction = entry["direction"]
    if direction == "long_spread" and current_z >= EXIT_Z_TP:
        return f"take_profit (z={current_z:+.3f} crossed {EXIT_Z_TP})"
    if direction == "short_spread" and current_z <= EXIT_Z_TP:
        return f"take_profit (z={current_z:+.3f} crossed {EXIT_Z_TP})"
    return None


# ── MAIN PASS ─────────────────────────────────────────────────────────────────

def preflight_check(exchange: ccxt.binance) -> None:
    """Verify the API key has working READ + FUTURES-TRADE permission before
    we run the scanner. Catches the regression we hit on 2026-04-07 where a
    .env edit replaced the key with a read-only one and the bot silently
    looped on -2015 errors for ~11 hours.

    Probes (in order of escalating permission required):
      1. fetch_balance       — signed read; catches missing key / IP block
      2. set_leverage        — idempotent FAPI write; catches missing
                               "Enable Futures" trading permission

    set_leverage is the cheapest write that exercises the same permission
    a real createOrder would. It does NOT open any position, does NOT move
    money, and is safe to call every cycle. Pages on failure and re-raises
    so main() exits non-zero.
    """
    probe_symbol = UNIVERSE[0]
    try:
        exchange.fetch_balance()
    except Exception as e:
        msg = f"PREFLIGHT FAIL [fetch_balance]: {type(e).__name__}: {e}"
        log.error(msg)
        notify_critical(msg)
        raise
    try:
        exchange.set_leverage(LEVERAGE, probe_symbol)
    except Exception as e:
        msg = (f"PREFLIGHT FAIL [set_leverage {probe_symbol} {LEVERAGE}x]: "
               f"{type(e).__name__}: {e} — API key likely missing Futures trade permission")
        log.error(msg)
        notify_critical(msg)
        raise
    log.info(f"preflight: balance + set_leverage({probe_symbol},{LEVERAGE}x) OK")


def run(dry_run: bool) -> int:
    log.info("=" * 70)
    log.info(f"pairs_bot pass starting | dry_run={dry_run}")
    log.info(f"universe={len(UNIVERSE)} symbols  base_notional=${BASE_NOTIONAL_USDT:.0f}  "
             f"entry|z|≥{ENTRY_Z}  break|z|≥{STRUCTURAL_BREAK_Z}  "
             f"time_stop={TIME_STOP_HALFLIFE_MULT}×hl  margin={MARGIN_MODE} {LEVERAGE}x")

    state = load_state()
    log.info(f"loaded state: {len(state)} active pair(s)")

    exchange = make_exchange()
    exchange.load_markets()

    # Skip the write probe in dry-run so the strategy can be tested without
    # production credentials. The whole point of preflight is catching live
    # regressions, not blocking offline testing.
    if not dry_run:
        preflight_check(exchange)

    # ── 0) Reconcile state with exchange ──
    dropped = reconcile_state(exchange, state)
    if dropped:
        save_state(state)
        log.info(f"reconcile: dropped {len(dropped)} unfilled entry/entries from state")

    panel = build_price_panel(exchange, UNIVERSE)
    log_panel = np.log(panel)

    # ── 1) Manage open positions ──
    closed_keys: list[str] = []
    for key, entry in list(state.items()):
        cz, cz_raw = live_zscore(panel, entry)
        z_str = f"{cz:+.3f}" if cz is not None else "n/a"
        z_raw_str = f"{cz_raw:+.3f}" if cz_raw is not None else "n/a"
        # Surface both so the operator can see when smoothing is dampening
        # a transient spike vs. catching a real sustained move.
        log.info(f"HELD {key} | z={z_str} (raw={z_raw_str}) entry_z={entry['entry_z']:+.3f} "
                 f"dir={entry['direction']} hl={entry['half_life_hours']:.1f}h")

        # Patch B: refresh accumulated funding on every cycle (throttled
        # internally to once per hour) so the dashboard sees fresh drag.
        if not dry_run:
            try:
                update_accumulated_funding(exchange, entry)
            except Exception as e:
                log.warning(f"  funding update failed for {key}: {e}")

        reason = should_exit(entry, cz)
        if reason:
            result = exit_pair(exchange, entry, reason, cz, dry_run)
            if result.get("filled"):
                # Patch B: record the closed pair to the ledger BEFORE
                # dropping from state. compute_pair_pnl() pulls actual fees
                # and funding from the exchange, never theoretical numbers.
                if not dry_run:
                    try:
                        exit_time_iso = datetime.now(timezone.utc).isoformat()
                        record = compute_pair_pnl(
                            exchange, entry, result["exit_prices"],
                            exit_time_iso, reason, cz,
                        )
                        record["exit_kind"] = result.get("exit_kind", "unknown")
                        record_closed_pair(record)
                    except Exception as e:
                        log.error(f"  P&L recording failed for {key}: {e}")
                closed_keys.append(key)
            # If not filled, leave in state — next cycle retries.

    for key in closed_keys:
        state.pop(key, None)
    if not dry_run:
        save_state(state)  # persist any funding-update mutations on held entries

    # ── 2) Look for new entries ──
    if len(state) >= MAX_OPEN_PAIRS:
        log.warning(
            f"Maximum portfolio capacity reached. Skipping new entries. "
            f"({len(state)}/{MAX_OPEN_PAIRS} active)"
        )
    else:
        held_keys = set(state.keys())
        new_entries: list[tuple[str, dict]] = []
        candidates = []  # (abs_z, a, b, stats) for sorting
        from itertools import combinations
        for a, b in combinations(panel.columns, 2):
            stats = compute_pair_stats(log_panel[a], log_panel[b])
            if stats is None:
                continue
            candidates.append((abs(stats["current_z"]), a, b, stats))

        candidates.sort(key=lambda r: -r[0])
        log.info(f"scanner: {len(candidates)} pair(s) passed p≤{PVALUE_THRESHOLD} "
                 f"& hl≤{MAX_HALF_LIFE_HOURS}h")

        for absz, a, b, stats in candidates:
            key = pair_key(a, b)
            if key in held_keys:
                log.info(f"  {key}: |z|={absz:.3f} — already held, skip")
                continue
            if absz < ENTRY_Z:
                log.info(f"  {key}: |z|={absz:.3f} below entry threshold {ENTRY_Z}")
                continue
            if len(state) + len(new_entries) >= MAX_OPEN_PAIRS:
                log.warning(
                    f"Maximum portfolio capacity reached mid-scan. Skipping new entries. "
                    f"({len(state) + len(new_entries)}/{MAX_OPEN_PAIRS} active)"
                )
                break
            direction = "long_spread" if stats["current_z"] <= -ENTRY_Z else "short_spread"
            new_entry = enter_pair(exchange, a, b, stats, direction, dry_run)
            if new_entry is not None:
                new_entries.append((key, new_entry))
                held_keys.add(key)

        for key, entry in new_entries:
            state[key] = entry

    save_state(state)
    log.info(f"pass done | active pairs after: {len(state)}")
    log.info("=" * 70)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="run all decision logic but skip order placement")
    args = parser.parse_args()
    try:
        return run(args.dry_run)
    except Exception as e:
        log.exception(f"fatal error: {e}")
        notify_critical(f"FATAL CRASH: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
