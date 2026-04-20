# pairs-bot

A cointegration-based statistical arbitrage bot for Binance USDⓈ-M perps.
Scans a fixed universe of liquid alt perps, finds pairs whose log prices
are cointegrated (Engle-Granger, p ≤ 0.01), and trades mean-reversion on
the spread z-score with limit-maker orders.

> ⚠️ **This bot lost money and was retired after 10 days of live
> trading without closing a single round-trip.** The loop opened
> positions but the exit conditions never triggered, so margin stayed
> hostage. It's published as a field artifact, not a production
> template. Read the write-up before you decide to run it:
> **[My First Bot Never Made a Single Trade](https://…)** _(link TBD)_.
>
> If you run it anyway, **do it on a tiny sleeve** and add a time-stop
> before you take it live. The one shipping here is what actually ran.

---

## How it works

**One pass, every 5 minutes** (scheduled externally via systemd timer
or cron — there is no internal `while True` loop):

1. Load currently open pair positions from `active_pairs.json`.
2. Fetch 1h OHLCV for the symbol universe (default: 10 liquid L1/L2
   perps).
3. For each **held** pair, recompute the z-score using the entry's
   frozen β and z-window, and check three exit triggers:
   - **Take-profit**: `z` crosses `EXIT_Z_TP` (default 0.0).
   - **Structural-break stop**: `|z| ≥ STRUCTURAL_BREAK_Z` (default 3.5)
     — cointegration has probably broken.
   - **Time stop**: held longer than `TIME_STOP_HALFLIFE_MULT × half_life`
     (default 3×).
4. For **non-held** pairs that pass the scanner (p ≤ 0.01, half-life
   ≤ 168h), open a new position if `|z| ≥ ENTRY_Z` (default 2.0) and
   the portfolio isn't at `MAX_OPEN_PAIRS`.
5. Persist state.

**Order execution**: Limit-Maker (`postOnly` / GTX) at the current
best bid/ask, 1× isolated margin, reduce-only on closing legs. There's
a 30-second fill-timeout with partial-fill reconciliation to defend
against legging risk.

**Sizing**: `BASE_NOTIONAL_USDT` (default $100) on Token A, hedged by
the log-elasticity β on Token B. For β ≈ 1.2, one pair consumes
~$220 of margin.

---

## Requirements

- Python 3.11+
- A Binance Futures (USDⓈ-M) account with an API key
- Linux/macOS for the systemd scheduling examples (any OS for manual runs)

---

## Setup

```bash
git clone https://github.com/Passive-Income-Engineering/pairs-bot.git
cd pairs-bot

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Create your .env from the template
cp .env.example .env
# then edit .env and fill in your Binance API credentials
```

### Environment variables

The bot reads these from a `.env` file placed next to the scripts.
`pairs_scanner.py` calls `load_dotenv()` with a path resolved relative
to the script location, so wherever you cloned the repo, the `.env`
just needs to sit in the same directory as `pairs_bot.py`.

| Variable | Required | Purpose |
|---|---|---|
| `BINANCE_API_KEY` | **yes** | Binance API key. |
| `BINANCE_SECRET` | **yes** | Binance API secret. |
| `PAIRS_BOT_STATE_FILE` | no | Override path for the open-positions state file. Defaults to `./active_pairs.json`. |
| `PAIRS_BOT_CLOSED_FILE` | no | Override path for the closed-trades JSONL. Defaults to `./closed_pairs.jsonl`. |
| `PAIRS_BOT_LOG_FILE` | no | Override path for the bot log. Defaults to `./pairs_bot.log`. |

**Binance API key permissions**: enable *Reading* + *Futures*.
**Do not** enable withdrawal. Lock the key to your server's IP.

---

## Running

### Scanner only (read-only, no orders)

Lists the current cointegrated pairs and their z-scores. Safe to run
anytime — it doesn't touch your account except to pull OHLCV.

```bash
python pairs_scanner.py
```

Example output:
```
Token A      Token B         P-Value    Log-Hedge   Half-Life(h)   Z-Win   Z-Raw   Z-Smooth
AVAX/USDT    SUI/USDT         0.0007       0.8421          16.3      33   -1.842     -1.890
LINK/USDT    ATOM/USDT        0.0090       1.1203          25.5      51    0.214      0.198
```

### Bot — dry-run (no orders placed)

Runs one scan + evaluate cycle, logs everything it *would* do, but
doesn't send any orders.

```bash
python pairs_bot.py --dry-run
```

Use this to sanity-check the entire flow before flipping to live.

### Bot — live (places real orders)

```bash
python pairs_bot.py
```

**One pass**. Intended to be invoked by a scheduler (see below). Does
not loop.

### Scheduled (systemd timer, every 5 minutes)

Example unit files live in [`systemd/`](systemd/). They use
placeholders — substitute in your own values:

```bash
# Substitute placeholders into copies in /etc/systemd/system
sed \
  -e "s|%USER%|$(whoami)|g" \
  -e "s|%REPO_DIR%|$(pwd)|g" \
  systemd/pairs-bot.service | sudo tee /etc/systemd/system/pairs-bot.service
sudo cp systemd/pairs-bot.timer /etc/systemd/system/pairs-bot.timer

sudo systemctl daemon-reload
sudo systemctl enable --now pairs-bot.timer
```

The service is `Type=oneshot` — the timer fires every 5 minutes, the
service runs a single scan, exits, and waits for the next tick.

### Cron equivalent

```cron
*/5 * * * * cd /path/to/pairs-bot && venv/bin/python pairs_bot.py >> cron.log 2>&1
```

---

## Checking logs and state

### Live bot log

The bot's application-level logs (pair decisions, fills, z-scores,
rejections) go to `pairs_bot.log`:

```bash
tail -f pairs_bot.log
```

### systemd stdout/stderr

When running under the systemd unit, process-level output goes to
`pairs_bot_daemon.log`:

```bash
tail -f pairs_bot_daemon.log
```

You can also use journalctl:

```bash
journalctl -u pairs-bot.service -f
sudo systemctl list-timers pairs-bot.timer
```

### Open positions

Currently open pair positions are kept in `active_pairs.json`:

```bash
cat active_pairs.json | python -m json.tool
```

### Closed trades

Every closed pair appends one JSON line to `closed_pairs.jsonl` with
the realized PnL, exit reason, and final z-score:

```bash
tail closed_pairs.jsonl | python -m json.tool
# or for a PnL summary:
jq -s 'map(.realized_pnl_usdt) | add' closed_pairs.jsonl
```

---

## Configuration knobs

All tunables live at the top of [`pairs_bot.py`](pairs_bot.py) and
[`pairs_scanner.py`](pairs_scanner.py). The most important ones:

| Constant | File | Default | Meaning |
|---|---|---|---|
| `UNIVERSE` | `pairs_scanner.py` | 10 L1/L2 perps | Symbols the scanner considers. |
| `TIMEFRAME` | `pairs_scanner.py` | `"1h"` | OHLCV bar timeframe. |
| `LOOKBACK_BARS` | `pairs_scanner.py` | `1000` | Bars used for cointegration fit. |
| `PVALUE_THRESHOLD` | `pairs_scanner.py` | `0.01` | Engle-Granger p-value cutoff. |
| `MAX_HALF_LIFE_HOURS` | `pairs_scanner.py` | `168` | Reject pairs slower than 7 days. |
| `BASE_NOTIONAL_USDT` | `pairs_bot.py` | `100.0` | Per-leg notional on Token A. |
| `MAX_OPEN_PAIRS` | `pairs_bot.py` | `3` | Portfolio concurrency cap. |
| `ENTRY_Z` | `pairs_bot.py` | `2.0` | `|z|` trigger for new entries. |
| `EXIT_Z_TP` | `pairs_bot.py` | `0.0` | z-level that triggers take-profit. |
| `STRUCTURAL_BREAK_Z` | `pairs_bot.py` | `3.5` | z at which to bail (regime change). |
| `TIME_STOP_HALFLIFE_MULT` | `pairs_bot.py` | `3.0` | Held > N × half-life → bail. |
| `FUNDING_DRAG_THRESHOLD` | `pairs_bot.py` | `0.5` | Reject entry if forecast funding > 0.5× expected gross. |

---

## Known issues and limitations

- **Zero closed round-trips in 10 days of live running.** The original
  deployment opened pairs and then sat on them — the take-profit
  condition (`z` crossing zero) is stricter than the historical
  mean-reversion behavior of these alt pairs supports. The time-stop
  at 3× half-life exists in the code but wasn't tight enough to matter.
- **No integrated backtest harness.** The strategy's exit distribution
  should be validated against history before any live run. That's not
  part of this repo.
- **Binance-only.** Abstracting the exchange is doable via ccxt but
  the min-notional / precision logic has Binance-specific fixups.
- **Single-process, single-account.** No portfolio-level risk manager,
  no cross-bot coordination. If you run other bots on the same Binance
  account, this bot doesn't know about them.

---

## License

MIT. See [LICENSE](LICENSE).

---

## Disclaimer

This software is published for educational and archival purposes. It
is **not** financial advice. Running it on a live Binance account
places real capital at risk. Losses are yours. Audit the code before
you trust it with money.
