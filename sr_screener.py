#!/usr/bin/env python3
"""Hourly Support/Resistance market scanner for Gate.io data + Bybit execution validation.

Pipeline: CoinPaprika market cap -> Gate USDT futures turnover -> Bybit USDT
perpetual/24H turnover -> 1D directional context -> 4H S/R reversal, breakout
and persisted retest -> market-regime, RVOL and OI context.

The scanner is intentionally a watchlist generator, not an automatic entry system.
All market thresholds are configurable via environment variables.
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any
from datetime import datetime, timezone, timedelta

import aiohttp
import numpy as np
from oi_screener import classify_regime, compute_regime_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sr")

GATE = "https://api.gateio.ws/api/v4/futures/usdt"
COINPAPRIKA = "https://api.coinpaprika.com/v1"
BYBIT = "https://api.bybit.com/v5/market"
MAP_FILE = Path(__file__).with_name("marketcap_symbol_map.json")
STATE_FILE = Path(__file__).with_name("sr_state.json")
BYBIT_SYMBOLS_FILE = Path(__file__).with_name("bybit_symbols.json")

# First-pass defaults; adjust only after observing scan volume and false positives.
MIN_MARKET_CAP = float(os.getenv("SR_MIN_MARKET_CAP", "1000000000"))
MIN_GATE_TURNOVER = float(os.getenv("SR_MIN_GATE_TURNOVER", "1000000"))
MIN_BYBIT_TURNOVER = float(os.getenv("SR_MIN_BYBIT_TURNOVER", "5000000"))
MIN_RVOL_ACTIVITY = float(os.getenv("SR_MIN_RVOL_ACTIVITY", "1.20"))
MIN_OI_CONFIRM_PCT = float(os.getenv("SR_MIN_OI_ACTIVITY_PCT", "0.10"))
BREAKOUT_CONFIRM_BARS = max(2, min(3, int(os.getenv("SR_BREAKOUT_CONFIRM_BARS", "2"))))
MIN_BREAKOUT_RVOL_4H = float(os.getenv("SR_MIN_BREAKOUT_RVOL_4H", "1.50"))
MIN_BREAKOUT_OI_4H_PCT = float(os.getenv("SR_MIN_BREAKOUT_OI_4H_PCT", "0.50"))
MAX_VENUE_BASIS_PCT = float(os.getenv("SR_MAX_VENUE_BASIS_PCT", "1.00"))
REVERSAL_WICK_BODY_RATIO = float(os.getenv("SR_REVERSAL_WICK_BODY_RATIO", "0.80"))
NEAR_ATR = float(os.getenv("SR_NEAR_ATR", "0.50"))
BREAKOUT_MAX_ATR = float(os.getenv("SR_BREAKOUT_MAX_ATR", "1.20"))
MIN_LEVEL_STRENGTH = float(os.getenv("SR_MIN_LEVEL_STRENGTH", "1.5"))
DAILY_ADX_TREND = float(os.getenv("SR_DAILY_ADX_TREND", "20"))
DAILY_ER_TREND = float(os.getenv("SR_DAILY_ER_TREND", "0.30"))
MIN_RR = float(os.getenv("SR_MIN_RR", "2.0"))
STOP_BUFFER_ATR = float(os.getenv("SR_STOP_BUFFER_ATR", "0.25"))
DEDUPE_HOURS = float(os.getenv("SR_DEDUPE_HOURS", "4"))
MAX_ALERTS = int(os.getenv("SR_MAX_ALERTS", "5"))
MAX_UNIVERSE = int(os.getenv("SR_MAX_UNIVERSE", "250"))
BREADTH_SAMPLE = 40
MARKET_CAP_CACHE_TTL = int(os.getenv("SR_MARKET_CAP_CACHE_TTL", str(24 * 3600)))
MARKET_CAP_NEGATIVE_CACHE_TTL = int(os.getenv("SR_MARKET_CAP_NEGATIVE_CACHE_TTL", str(6 * 3600)))
BREAKOUT_STATE_TTL = int(os.getenv("SR_BREAKOUT_STATE_TTL", str(7 * 24 * 3600)))
SEM_N = int(os.getenv("SR_CONCURRENCY", "6"))
HTTP_TIMEOUT = int(os.getenv("SR_HTTP_TIMEOUT", "18"))
RETRIES = int(os.getenv("SR_RETRIES", "3"))

SECS = {"1h": 3600, "4h": 14400, "1d": 86400}

TG_TOKEN = (os.getenv("OI_TELEGRAM_TOKEN") or "").strip()
TG_CHAT = (os.getenv("OI_TELEGRAM_CHAT_ID") or "").strip()


def num(value: Any, default: float | None = None) -> float | None:
    try:
        if value is None or value == "":
            return default
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


async def get_json(
    session: aiohttp.ClientSession,
    url: str,
    params: dict[str, Any] | None = None,
    label: str = "request",
    return_http_status: bool = False,
) -> Any:
    last_status: int | None = None
    for attempt in range(RETRIES):
        try:
            timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT)
            async with session.get(url, params=params, timeout=timeout) as response:
                last_status = response.status
                if response.status == 200:
                    body = await response.json()
                    return (response.status, body) if return_http_status else body
                if response.status in (403, 451):
                    log.warning("%s blocked (HTTP %s)", label, response.status)
                    return (response.status, None) if return_http_status else None
                if response.status == 429:
                    await asyncio.sleep(2 + attempt * 2)
                elif response.status >= 500:
                    await asyncio.sleep(1 + attempt)
                else:
                    body = (await response.text())[:240]
                    log.warning("%s HTTP %s: %s", label, response.status, body)
                    return (response.status, None) if return_http_status else None
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            log.warning("%s attempt %s: %s", label, attempt + 1, exc)
        if attempt < RETRIES - 1:
            await asyncio.sleep(1 + attempt)
    return (last_status, None) if return_http_status else None


def normalize_bybit_symbol(value: Any) -> str | None:
    """Normalize a linear USDT symbol; discard values that cannot be symbols."""
    if not isinstance(value, str):
        return None
    symbol = "".join(value.split()).upper()
    if not symbol.endswith("USDT") or len(symbol) <= 4:
        return None
    return symbol


def load_bybit_symbols(path: Path | None = None) -> set[str] | None:
    """Load and validate the historical allowlist; None means invalid/unavailable."""
    source = path or BYBIT_SYMBOLS_FILE
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        log.error("Bybit symbol allowlist missing: %s; scanner stopped.", source.name)
        return None
    except (OSError, json.JSONDecodeError) as exc:
        log.error("Bybit symbol allowlist unreadable or malformed (%s): %s; scanner stopped.",
                  source.name, exc)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("symbols"), list):
        log.error("Bybit symbol allowlist has invalid structure (%s); scanner stopped.", source.name)
        return None

    raw_symbols = data["symbols"]
    declared_count = data.get("count")
    if declared_count is not None and (
        not isinstance(declared_count, int) or isinstance(declared_count, bool)
        or declared_count != len(raw_symbols)
    ):
        log.error("Bybit symbol allowlist count does not match its list (%s); scanner stopped.",
                  source.name)
        return None

    normalized: list[str] = []
    invalid = 0
    for value in raw_symbols:
        symbol = normalize_bybit_symbol(value)
        if symbol is None:
            invalid += 1
        else:
            normalized.append(symbol)
    if invalid:
        log.error("Bybit symbol allowlist contains %d invalid symbol(s) (%s); scanner stopped.",
                  invalid, source.name)
        return None
    result = set(normalized)
    log.info("Local Bybit allowlist loaded: %d symbols (%d unique, %d duplicate entr%s).",
             len(raw_symbols), len(result), len(raw_symbols) - len(result),
             "y" if len(raw_symbols) - len(result) == 1 else "ies")
    return result


def partition_bybit_allowlist(
    rows: list[dict], allowlist: set[str],
) -> tuple[list[dict], list[dict]]:
    matched, unmatched = [], []
    for row in rows:
        symbol = normalize_bybit_symbol(row.get("symbol"))
        (matched if symbol in allowlist else unmatched).append(row)
    return matched, unmatched


def venue_basis_pct(bybit_price: float, gate_price: float) -> float | None:
    if bybit_price <= 0 or gate_price <= 0:
        return None
    return abs(bybit_price / gate_price - 1.0) * 100.0


def venue_basis_passes(bybit_price: float, gate_price: float) -> bool:
    basis = venue_basis_pct(bybit_price, gate_price)
    return basis is not None and basis <= MAX_VENUE_BASIS_PCT


def load_symbol_overrides() -> dict[str, str]:
    """Explicit Gate base symbol -> CoinPaprika coin id overrides."""
    try:
        data = json.loads(MAP_FILE.read_text(encoding="utf-8"))
        return {str(k).upper(): str(v) for k, v in data.items() if k and v and not str(k).startswith("_")}
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError, AttributeError):
        log.warning("%s invalid; exact unique-symbol matching only", MAP_FILE.name)
        return {}


async def fetch_market_caps(session: aiohttp.ClientSession) -> tuple[dict[str, list[dict]], dict[str, dict]]:
    """CoinPaprika free tickers list: up to top 2,000 assets, one request per run."""
    data = await get_json(session, f"{COINPAPRIKA}/tickers", {"quotes": "USD", "limit": 2000}, "CoinPaprika tickers")
    by_symbol: dict[str, list[dict]] = {}
    by_id: dict[str, dict] = {}
    if not isinstance(data, list):
        log.error("CoinPaprika market-cap data unavailable; fail closed (no alerts).")
        return by_symbol, by_id
    for item in data:
        if not isinstance(item, dict):
            continue
        symbol = str(item.get("symbol") or "").upper()
        coin_id = str(item.get("id") or "")
        quote = (item.get("quotes") or {}).get("USD") or {}
        cap = num(quote.get("market_cap"))
        if not symbol or not coin_id or cap is None:
            continue
        record = {"id": coin_id, "name": item.get("name") or symbol, "symbol": symbol,
                  "market_cap": cap, "rank": item.get("rank")}
        by_symbol.setdefault(symbol, []).append(record)
        by_id[coin_id] = record
    log.info("CoinPaprika market caps loaded: %d symbols / %d assets.", len(by_symbol), len(by_id))
    return by_symbol, by_id


def resolve_market_cap(
    base: str,
    by_symbol: dict[str, list[dict]],
    by_id: dict[str, dict],
    overrides: dict[str, str],
) -> dict | None:
    if base in overrides:
        return by_id.get(overrides[base])
    matches = by_symbol.get(base, [])
    # Never guess when symbols collide across assets.
    return matches[0] if len(matches) == 1 else None


async def market_caps_for_universe(
    session: aiohttp.ClientSession,
    rows: list[dict],
    overrides: dict[str, str],
    state: dict,
) -> tuple[dict[str, dict | None], int]:
    """Resolve symbols using a persisted TTL cache and one provider fetch for misses."""
    now = time.time()
    cache = state.setdefault("market_caps", {})
    result: dict[str, dict | None] = {}
    missing: list[str] = []
    for base in dict.fromkeys(row["base"] for row in rows):
        entry = cache.get(base)
        if not isinstance(entry, dict):
            missing.append(base)
            continue
        override = overrides.get(base, "")
        ttl = MARKET_CAP_CACHE_TTL if entry.get("record") else MARKET_CAP_NEGATIVE_CACHE_TTL
        fetched_at = num(entry.get("fetched_at"))
        if (entry.get("override", "") == override and fetched_at is not None
                and 0 <= now - fetched_at < ttl):
            result[base] = entry.get("record")
        else:
            missing.append(base)

    if missing:
        log.info("Market-cap cache: %d hit(s), %d miss(es).", len(result), len(missing))
        by_symbol, by_id = await fetch_market_caps(session)
        if by_id:
            for base in missing:
                record = resolve_market_cap(base, by_symbol, by_id, overrides)
                result[base] = record
                cache[base] = {"fetched_at": now, "override": overrides.get(base, ""),
                               "record": record}
        else:
            log.warning("CoinPaprika unavailable; unresolved market caps fail closed.")
            for base in missing:
                result[base] = None
    active = set(result)
    state["market_caps"] = {k: v for k, v in cache.items() if k in active}
    resolved = sum(isinstance(v, dict) for v in result.values())
    return result, resolved


async def fetch_gate_universe(session: aiohttp.ClientSession) -> list[dict]:
    data = await get_json(session, f"{GATE}/tickers", label="Gate futures tickers")
    if not isinstance(data, list):
        return []
    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue
        contract = str(item.get("contract") or "").upper()
        if not contract.endswith("_USDT"):
            continue
        base = contract[:-5]
        last = num(item.get("last"), 0.0) or 0.0
        turnover = num(item.get("volume_24h_quote"), num(item.get("volume_24h_settle"), 0.0)) or 0.0
        if last <= 0 or turnover < MIN_GATE_TURNOVER:
            continue
        rows.append({"contract": contract, "symbol": base + "USDT", "base": base,
                     "last": last, "gate_turnover": turnover,
                     "funding": num(item.get("funding_rate"))})
    rows.sort(key=lambda x: x["gate_turnover"], reverse=True)
    return rows[:MAX_UNIVERSE]


async def fetch_bybit_1h(
    session: aiohttp.ClientSession,
    symbol: str,
    semaphore: asyncio.Semaphore,
) -> dict | None:
    """A successful, fresh linear K-line validates the tradable Bybit symbol.
    Turnover is summed across 24 completed 1H candles, in USDT for linear pairs.
    """
    async with semaphore:
        status, data = await get_json(
            session, f"{BYBIT}/kline",
            {"category": "linear", "symbol": symbol, "interval": "60", "limit": 30},
            f"Bybit K-line {symbol}",
            return_http_status=True,
        )
    if status in (403, 451):
        return {"verification_status": f"http_{status}"}
    if status != 200:
        return {"verification_status": "request_failed"}
    if not isinstance(data, dict) or data.get("retCode") != 0:
        return {"verification_status": "api_unverified"}
    result = data.get("result")
    if not isinstance(result, dict) or not isinstance(result.get("list"), list):
        return {"verification_status": "api_unverified"}
    raw = result["list"]
    candles = []
    now_ms = int(time.time() * 1000)
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 7:
            continue
        try:
            start_ms = int(item[0])
        except (TypeError, ValueError):
            continue
        close = num(item[4])
        turnover = num(item[6])
        if (close is not None and close > 0 and turnover is not None and turnover >= 0
                and start_ms + 3_600_000 <= now_ms):
            candles.append((start_ms, turnover, close))
    candles.sort(key=lambda x: x[0])
    candles = candles[-24:]
    if len(candles) < 24:
        return {"verification_status": "insufficient_candles"}
    latest_age = (now_ms - candles[-1][0]) / 1000
    if latest_age > 2 * 3600:
        return {"verification_status": "stale_data"}
    return {
        "verification_status": "verified",
        "bybit_turnover": sum(x[1] for x in candles), "bybit_bars": len(candles),
        "bybit_last_close": candles[-1][2], "bybit_prev_close": candles[-2][2],
    }


async def fetch_gate_candles(
    session: aiohttp.ClientSession,
    contract: str,
    interval: str,
    limit: int,
    semaphore: asyncio.Semaphore,
) -> list[dict] | None:
    async with semaphore:
        data = await get_json(
            session, f"{GATE}/candlesticks",
            {"contract": contract, "interval": interval, "limit": min(limit + 3, 1000)},
            f"Gate {interval} {contract}",
        )
    if not isinstance(data, list):
        return None
    now = time.time()
    rows = []
    for item in data:
        try:
            ts = int(item.get("t"))
            close = float(item.get("c"))
            high = float(item.get("h"))
            low = float(item.get("l"))
            open_ = float(item.get("o"))
            base_vol = num(item.get("v"), 0.0) or 0.0
            quote_vol = num(item.get("sum"), base_vol * close) or (base_vol * close)
        except (AttributeError, TypeError, ValueError):
            continue
        if ts + SECS[interval] <= now and close > 0 and high >= low:
            rows.append({"t": ts, "open": open_, "high": high, "low": low,
                         "close": close, "volume": quote_vol})
    rows.sort(key=lambda x: x["t"])
    # deduplicate timestamp; keep the last valid representation
    unique = {x["t"]: x for x in rows}
    rows = [unique[k] for k in sorted(unique)]
    return rows[-limit:] if len(rows) >= min(limit, 30) else None


def compute_market_regime(pct_up_1h: float | None, pct_up_4h: float | None) -> dict:
    """Use the OI screener's 1H/4H breadth formula without treating it as a filter."""
    if pct_up_1h is None or pct_up_4h is None:
        return {"label": "DATA TIDAK CUKUP", "score": None, "conflict": False}
    score, has_cross_confirm = compute_regime_score(pct_up_1h, pct_up_4h)
    label = classify_regime(score, has_cross_confirm)[0]
    return {"label": label, "score": score, "conflict": not has_cross_confirm}


async def market_regime(session: aiohttp.ClientSession, universe: list[dict], sem: asyncio.Semaphore) -> dict:
    """Breadth from the top 40 Gate contracts using only completed 1H and 4H bars."""
    sample = universe[:BREADTH_SAMPLE]

    async def change(item: dict, interval: str) -> float | None:
        rows = await fetch_gate_candles(session, item["contract"], interval, 3, sem)
        if not rows or len(rows) < 2 or rows[-2]["close"] <= 0:
            return None
        return (rows[-1]["close"] / rows[-2]["close"] - 1.0) * 100.0

    pairs = await asyncio.gather(*[
        asyncio.gather(change(item, "1h"), change(item, "4h")) for item in sample
    ], return_exceptions=True)
    changes_1h, changes_4h = [], []
    for result in pairs:
        if isinstance(result, BaseException):
            continue
        one, four = result
        if isinstance(one, (float, int)) and math.isfinite(one):
            changes_1h.append(float(one))
        if isinstance(four, (float, int)) and math.isfinite(four):
            changes_4h.append(float(four))
    min_valid = max(1, math.ceil(BREADTH_SAMPLE / 2))
    pct_1h = (sum(x > 0 for x in changes_1h) / len(changes_1h) * 100.0
              if len(changes_1h) >= min_valid else None)
    pct_4h = (sum(x > 0 for x in changes_4h) / len(changes_4h) * 100.0
              if len(changes_4h) >= min_valid else None)
    if pct_1h is None or pct_4h is None:
        log.warning("Market-regime breadth insufficient: 1H %d/%d, 4H %d/%d valid.",
                    len(changes_1h), len(sample), len(changes_4h), len(sample))
    else:
        log.info("Market-regime breadth: 1H %.1f%% (%d/%d), 4H %.1f%% (%d/%d), %s.",
                 pct_1h, len(changes_1h), len(sample), pct_4h, len(changes_4h),
                 len(sample), compute_market_regime(pct_1h, pct_4h)["label"])
    result = compute_market_regime(pct_1h, pct_4h)
    result.update({"pct_up_1h": pct_1h, "pct_up_4h": pct_4h,
                   "n_1h": len(changes_1h), "n_4h": len(changes_4h)})
    return result


async def fetch_gate_oi(session: aiohttp.ClientSession, contract: str, semaphore: asyncio.Semaphore) -> list[float] | None:
    async with semaphore:
        data = await get_json(
            session, f"{GATE}/contract_stats",
            {"contract": contract, "interval": "15m", "limit": 22},
            f"Gate OI {contract}",
        )
    if not isinstance(data, list):
        return None
    try:
        data = sorted(data, key=lambda x: int(x.get("time", 0)))
    except (TypeError, ValueError, AttributeError):
        return None
    values = [num(x.get("open_interest_usd"), num(x.get("open_interest"))) for x in data]
    if len(values) < 17 or any(x is None or x <= 0 for x in values[-17:]):
        return None
    return [float(x) for x in values[-17:]]


def ema(values: np.ndarray, period: int) -> np.ndarray:
    alpha = 2.0 / (period + 1.0)
    out = np.empty(len(values), dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1 - alpha) * out[i - 1]
    return out


def atr(candles: list[dict], period: int = 14) -> float:
    if len(candles) < period + 1:
        return 0.0
    h = np.array([x["high"] for x in candles], dtype=float)
    l = np.array([x["low"] for x in candles], dtype=float)
    c = np.array([x["close"] for x in candles], dtype=float)
    prev = np.r_[c[0], c[:-1]]
    tr = np.maximum.reduce([h - l, np.abs(h - prev), np.abs(l - prev)])
    return float(np.mean(tr[-period:]))


def daily_trend(candles: list[dict]) -> dict:
    """Closed 1D EMA50/200, ADX, DI and ER as directional context."""
    plus, minus, adx, er = daily_indicators(candles)
    context = {"bias": "NEUTRAL", "adx": adx, "di_plus": plus, "di_minus": minus, "er": er}
    if len(candles) < 210:
        return context
    close = np.array([x["close"] for x in candles], dtype=float)
    e50, e200 = ema(close, 50), ema(close, 200)
    trend_strength = (adx is not None and adx >= DAILY_ADX_TREND
                      and er is not None and er >= DAILY_ER_TREND)
    bull = (trend_strength and close[-1] > e50[-1] > e200[-1] and e50[-1] > e50[-6]
            and plus is not None and minus is not None and plus > minus)
    bear = (trend_strength and close[-1] < e50[-1] < e200[-1] and e50[-1] < e50[-6]
            and plus is not None and minus is not None and minus > plus)
    if bull:
        context["bias"] = "BULLISH"
    elif bear:
        context["bias"] = "BEARISH"
    return context


def daily_bias(candles: list[dict]) -> str:
    return daily_trend(candles)["bias"]


def daily_indicators(candles: list[dict], period: int = 14, er_period: int = 20) -> tuple[float | None, float | None, float | None, float | None]:
    """Wilder ADX/DI and efficiency ratio from completed daily candles."""
    if len(candles) < max(period * 2, er_period + 1):
        return None, None, None, None
    high = np.asarray([x["high"] for x in candles], dtype=float)
    low = np.asarray([x["low"] for x in candles], dtype=float)
    close = np.asarray([x["close"] for x in candles], dtype=float)
    prev_close = np.r_[close[0], close[:-1]]
    tr = np.maximum.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])
    up = np.diff(high, prepend=high[0])
    down = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    def rma(values: np.ndarray) -> np.ndarray:
        out = np.empty(len(values), dtype=float)
        out[0] = values[0]
        for i in range(1, len(values)):
            out[i] = (out[i - 1] * (period - 1) + values[i]) / period
        return out

    atr_values = rma(tr)
    plus = 100.0 * rma(plus_dm) / np.maximum(atr_values, 1e-12)
    minus = 100.0 * rma(minus_dm) / np.maximum(atr_values, 1e-12)
    dx = 100.0 * np.abs(plus - minus) / np.maximum(plus + minus, 1e-12)
    adx = rma(dx)
    path = float(np.abs(np.diff(close[-er_period - 1:])).sum())
    er = float(abs(close[-1] - close[-1 - er_period]) / path) if path > 0 else 0.0
    return float(plus[-1]), float(minus[-1]), float(adx[-1]), er


def confirmed_swings(candles: list[dict], swing: int = 3) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    highs = [x["high"] for x in candles]
    lows = [x["low"] for x in candles]
    piv_hi, piv_lo = [], []
    for i in range(swing, len(candles) - swing):
        if highs[i] > max(highs[i - swing:i]) and highs[i] >= max(highs[i + 1:i + swing + 1]):
            piv_hi.append((i, float(highs[i])))
        if lows[i] < min(lows[i - swing:i]) and lows[i] <= min(lows[i + 1:i + swing + 1]):
            piv_lo.append((i, float(lows[i])))
    return piv_hi, piv_lo


def cluster_levels(
    points: list[tuple[int, float]],
    atr4: float,
    side: str,
    total_bars: int,
) -> list[dict]:
    if not points:
        return []
    points = sorted(points, key=lambda x: x[1])
    tolerance = max(0.30 * atr4, 0.0015 * points[-1][1])
    clusters: list[list[tuple[int, float, float]]] = []
    for index, price in points:
        weight = 0.8 + 0.7 * (index / max(total_bars - 1, 1))
        if not clusters:
            clusters.append([(index, price, weight)])
            continue
        last = clusters[-1]
        center = sum(p * w for _, p, w in last) / sum(w for _, _, w in last)
        if abs(price - center) <= tolerance:
            last.append((index, price, weight))
        else:
            clusters.append([(index, price, weight)])
    output = []
    for group in clusters:
        weights = sum(x[2] for x in group)
        center = sum(x[1] * x[2] for x in group) / weights
        pad = max(0.08 * atr4, center * 0.0005)
        lo = min(x[1] for x in group) - pad
        hi = max(x[1] for x in group) + pad
        strength = weights
        if strength >= MIN_LEVEL_STRENGTH:
            output.append({"side": side, "price": center, "lo": lo, "hi": hi,
                           "touches": len(group), "strength": strength})
    return output


def build_sr_levels(candles4: list[dict]) -> tuple[list[dict], float]:
    """Build zones from completed history preceding the latest three 4H bars.

    Excluding the bars currently being evaluated prevents the breakout candles
    from moving their own resistance/support reference levels (look-ahead bias).
    """
    candles4 = candles4[-143:-3] if len(candles4) > 43 else candles4[:-3]
    candles4 = candles4[-140:]
    atr4 = atr(candles4)
    if atr4 <= 0 or len(candles4) < 40:
        return [], atr4
    piv_hi, piv_lo = confirmed_swings(candles4, 3)
    # Include range extremes as meaningful reference points without counting every wick.
    recent_hi = max(range(len(candles4) - 100, len(candles4)), key=lambda i: candles4[i]["high"])
    recent_lo = min(range(len(candles4) - 100, len(candles4)), key=lambda i: candles4[i]["low"])
    piv_hi.append((recent_hi, candles4[recent_hi]["high"]))
    piv_lo.append((recent_lo, candles4[recent_lo]["low"]))
    levels = cluster_levels(piv_hi, atr4, "RESISTANCE", len(candles4))
    levels += cluster_levels(piv_lo, atr4, "SUPPORT", len(candles4))
    return levels, atr4


def nearest_level(levels: list[dict], side: str, price: float, atr4: float) -> tuple[dict, float] | None:
    eligible = []
    for level in levels:
        if level["side"] != side:
            continue
        if side == "SUPPORT":
            if price < level["lo"]:
                continue
            distance = max(0.0, price - level["hi"]) / atr4
        else:
            if price > level["hi"]:
                continue
            distance = max(0.0, level["lo"] - price) / atr4
        eligible.append((distance, level))
    if not eligible:
        return None
    distance, level = min(eligible, key=lambda x: x[0])
    return level, distance


def estimate_rr(
    levels: list[dict],
    bias: str,
    selected_level: dict,
    entry: float,
    atr4: float,
) -> dict | None:
    """Estimate RR to the nearest meaningful opposing S/R zone.

    Uses the current completed 1H close as estimated entry, a stop beyond the
    selected zone, and the first strong opposing zone as a conservative target.
    The target is the near edge of that zone (first likely reaction point).
    """
    if atr4 <= 0 or entry <= 0:
        return None
    buffer = STOP_BUFFER_ATR * atr4
    if bias == "BULLISH":
        stop = float(selected_level["lo"]) - buffer
        risk = entry - stop
        targets = [x for x in levels if x["side"] == "RESISTANCE"
                   and x["strength"] >= MIN_LEVEL_STRENGTH and x["lo"] > entry]
        if risk <= 0 or not targets:
            return None
        target = min(targets, key=lambda x: x["lo"] - entry)
        target_price = float(target["lo"])
        reward = target_price - entry
    elif bias == "BEARISH":
        stop = float(selected_level["hi"]) + buffer
        risk = stop - entry
        targets = [x for x in levels if x["side"] == "SUPPORT"
                   and x["strength"] >= MIN_LEVEL_STRENGTH and x["hi"] < entry]
        if risk <= 0 or not targets:
            return None
        target = min(targets, key=lambda x: entry - x["hi"])
        target_price = float(target["hi"])
        reward = entry - target_price
    else:
        return None
    if reward <= 0:
        return None
    ratio = reward / risk
    return {
        "entry": float(entry), "stop": float(stop), "target": float(target_price),
        "risk": float(risk), "reward": float(reward), "rr": float(ratio),
        "target_level": target,
        "valid": bool(ratio >= MIN_RR),
    }


def rvol_1h(candles1: list[dict]) -> float | None:
    """Latest completed 1H candle volume versus the previous 20 completed bars."""
    if len(candles1) < 21:
        return None
    baseline = float(np.mean([x["volume"] for x in candles1[-21:-1]]))
    return candles1[-1]["volume"] / baseline if baseline > 0 else None


def rvol_4h(candles4: list[dict], confirmation_bars: int) -> float | None:
    """Average volume of the confirmed breakout bars versus the 20 bars before them."""
    confirmation_bars = max(2, min(3, int(confirmation_bars)))
    if len(candles4) < 20 + confirmation_bars:
        return None
    baseline_rows = candles4[-(20 + confirmation_bars):-confirmation_bars]
    signal_rows = candles4[-confirmation_bars:]
    baseline = float(np.mean([x["volume"] for x in baseline_rows]))
    signal = float(np.mean([x["volume"] for x in signal_rows]))
    return signal / baseline if baseline > 0 else None


def scale_price_rows(rows: list[dict], factor: float) -> list[dict]:
    """Return price-scaled copies; volume and timestamps remain unchanged."""
    scaled = []
    for row in rows:
        copy = dict(row)
        for key in ("open", "high", "low", "close"):
            copy[key] = float(copy[key]) * factor
        scaled.append(copy)
    return scaled


def bullish_rejection(candle: dict, level: dict, atr4: float) -> bool:
    """A completed 1H bullish rejection at support, not a mere proximity signal."""
    o, h, low, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
    body = abs(c - o)
    lower_wick = min(o, c) - low
    span = h - low
    if body <= 0 or span <= 0:
        return False
    close_position = (c - low) / span
    touched = low <= level["hi"] + 0.10 * atr4
    reclaimed = c > level["hi"]
    return bool(touched and c > o and lower_wick >= REVERSAL_WICK_BODY_RATIO * body
                and close_position >= 0.60 and reclaimed)


def bearish_rejection(candle: dict, level: dict, atr4: float) -> bool:
    """A completed 1H bearish rejection at resistance, not a mere proximity signal."""
    o, h, low, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
    body = abs(c - o)
    upper_wick = h - max(o, c)
    span = h - low
    if body <= 0 or span <= 0:
        return False
    close_position = (c - low) / span
    touched = h >= level["lo"] - 0.10 * atr4
    rejected = c < level["lo"]
    return bool(touched and c < o and upper_wick >= REVERSAL_WICK_BODY_RATIO * body
                and close_position <= 0.40 and rejected)


def bullish_breakout_retest(candle: dict, level: dict, atr4: float) -> bool:
    """Retest of broken resistance: tests the zone, then closes back above it."""
    o, h, low, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
    body = abs(c - o)
    lower_wick = min(o, c) - low
    span = h - low
    if body <= 0 or span <= 0:
        return False
    close_position = (c - low) / span
    touched = low <= level["hi"] + 0.10 * atr4
    held_above = c > level["hi"]
    return bool(touched and held_above and c > o and lower_wick >= 0.40 * body
                and close_position >= 0.55)


def bearish_breakdown_retest(candle: dict, level: dict, atr4: float) -> bool:
    """Retest of broken support: tests the zone, then closes back below it."""
    o, h, low, c = (float(candle[k]) for k in ("open", "high", "low", "close"))
    body = abs(c - o)
    upper_wick = h - max(o, c)
    span = h - low
    if body <= 0 or span <= 0:
        return False
    close_position = (c - low) / span
    touched = h >= level["lo"] - 0.10 * atr4
    held_below = c < level["lo"]
    return bool(touched and held_below and c < o and upper_wick >= 0.40 * body
                and close_position <= 0.45)


def confirmed_breakout(
    candles4: list[dict], levels: list[dict], direction: str, atr4: float,
) -> tuple[dict, int, float] | None:
    """Find a 4H breakout confirmed by 2-3 consecutive candle bodies outside a zone.

    Wicks alone never qualify. For LONG, the entire body (min(open, close)) must
    be above resistance.hi. For SHORT, the entire body (max(open, close)) must
    be below support.lo. The nearest broken zone to current price is selected.
    """
    if len(candles4) < BREAKOUT_CONFIRM_BARS or atr4 <= 0:
        return None
    latest = candles4[-1]
    if direction == "LONG":
        candidates = []
        for level in levels:
            if level["side"] != "RESISTANCE":
                continue
            count = 0
            for candle in reversed(candles4[-3:]):
                if min(candle["open"], candle["close"]) > level["hi"]:
                    count += 1
                else:
                    break
            if count < BREAKOUT_CONFIRM_BARS:
                continue
            distance = max(0.0, latest["close"] - level["hi"]) / atr4
            candidates.append((level, count, distance))
        if not candidates:
            return None
        level, count, distance = max(candidates, key=lambda x: x[0]["price"])
    elif direction == "SHORT":
        candidates = []
        for level in levels:
            if level["side"] != "SUPPORT":
                continue
            count = 0
            for candle in reversed(candles4[-3:]):
                if max(candle["open"], candle["close"]) < level["lo"]:
                    count += 1
                else:
                    break
            if count < BREAKOUT_CONFIRM_BARS:
                continue
            distance = max(0.0, level["lo"] - latest["close"]) / atr4
            candidates.append((level, count, distance))
        if not candidates:
            return None
        level, count, distance = min(candidates, key=lambda x: x[0]["price"])
    else:
        return None
    return level, count, distance


def cmf_1h(candles1: list[dict], period: int = 20) -> float | None:
    if len(candles1) < period:
        return None
    rows = candles1[-period:]
    numerator = denominator = 0.0
    for row in rows:
        spread = row["high"] - row["low"]
        if spread <= 0:
            continue
        multiplier = ((row["close"] - row["low"]) - (row["high"] - row["close"])) / spread
        volume = row["volume"]
        numerator += multiplier * volume
        denominator += volume
    return numerator / denominator if denominator > 0 else None


def oi_changes(oi_values: list[float] | None) -> tuple[float | None, float | None]:
    if not oi_values or len(oi_values) < 17:
        return None, None
    now = oi_values[-1]
    one = ((now - oi_values[-5]) / oi_values[-5] * 100) if oi_values[-5] > 0 else None
    four = ((now - oi_values[-17]) / oi_values[-17] * 100) if oi_values[-17] > 0 else None
    return one, four


def oi_quadrant(px_change: float, oi_change: float | None) -> str:
    if oi_change is None or abs(px_change) < 0.03 or abs(oi_change) < 0.10:
        return "MIXED / LOW CHANGE"
    if px_change > 0 and oi_change > 0:
        return "LONG BUILDUP"
    if px_change < 0 and oi_change > 0:
        return "SHORT BUILDUP"
    if px_change > 0 and oi_change < 0:
        return "SHORT COVERING"
    return "LONG UNWINDING"


def activity_confirmation(
    direction: str,
    rvol_value: float | None,
    oi_change: float | None,
    price_change: float | None,
    min_rvol: float,
    min_oi: float | None = None,
) -> tuple[bool, str]:
    """Volume confirms directly; OI confirms only when price and OI align.

    Flat/normal OI is acceptable when volume confirms. Rising OI is not treated
    as bullish/bearish by itself: price must move in the setup direction too.
    """
    volume_ok = rvol_value is not None and rvol_value >= min_rvol
    if volume_ok:
        return True, "VOLUME"
    price_aligned = (
        price_change is not None
        and ((direction == "LONG" and price_change > 0) or
             (direction == "SHORT" and price_change < 0))
    )
    oi_threshold = MIN_OI_CONFIRM_PCT if min_oi is None else min_oi
    oi_ok = (oi_change is not None and oi_change >= oi_threshold
             and price_aligned)
    return (True, "OI") if oi_ok else (False, "")


def oi_status(direction: str, price_change: float | None, oi_change: float | None) -> str:
    """Short, human-readable OI context for the Telegram alert."""
    if oi_change is None:
        return "OI N/A"
    if abs(oi_change) < MIN_OI_CONFIRM_PCT:
        return "OI NORMAL"
    quadrant = oi_quadrant(price_change or 0.0, oi_change)
    return "OI MIXED" if quadrant == "MIXED / LOW CHANGE" else quadrant


def breakout_is_active(record: dict, candles4: list[dict]) -> bool:
    direction = record.get("direction")
    level = record.get("level")
    confirmed_at = num(record.get("confirmed_at"))
    if direction not in ("LONG", "SHORT") or not isinstance(level, dict) or confirmed_at is None:
        return False
    lo, hi = num(level.get("lo")), num(level.get("hi"))
    if lo is None or hi is None:
        return False
    for candle in candles4:
        if candle["t"] < confirmed_at:
            continue
        if direction == "LONG" and candle["close"] < lo:
            return False
        if direction == "SHORT" and candle["close"] > hi:
            return False
    return time.time() - confirmed_at <= BREAKOUT_STATE_TTL


def evaluate_candidate(
    item: dict,
    candles1: list[dict],
    candles4: list[dict],
    candles1d: list[dict],
    oi_values: list[float] | None,
    breakout_state: dict | None = None,
) -> list[dict]:
    """Evaluate both directions; daily trend and market regime are context only."""
    if not candles1 or not candles4:
        return []
    trend = daily_trend(candles1d)
    bias = trend["bias"]

    # Rebase Gate structure to the latest completed Bybit 1H close.
    gate_close = float(candles1[-1]["close"])
    price = num(item.get("bybit_last_close"), gate_close) or gate_close
    if gate_close <= 0 or price <= 0:
        return []
    basis_pct = venue_basis_pct(price, gate_close)
    if basis_pct is None or basis_pct > MAX_VENUE_BASIS_PCT:
        log.info("%s rejected: Gate/Bybit price basis %s exceeds %.2f%% or is invalid.",
                 item["symbol"], "n/a" if basis_pct is None else f"{basis_pct:.3f}%",
                 MAX_VENUE_BASIS_PCT)
        return []
    basis = price / gate_close
    c1 = scale_price_rows(candles1, basis)
    c4 = scale_price_rows(candles4, basis)
    levels, atr4 = build_sr_levels(c4)
    if atr4 <= 0 or not levels:
        return []

    rvol1 = rvol_1h(candles1)
    oi1, oi4 = oi_changes(oi_values)
    prev_close = num(item.get("bybit_prev_close"), c1[-2]["close"] if len(c1) >= 2 else price) or price
    px1 = (price / prev_close - 1.0) * 100.0 if prev_close > 0 else 0.0
    prev_4h_close = c4[-2]["close"] if len(c4) >= 2 else c4[-1]["close"]
    px4 = (c4[-1]["close"] / prev_4h_close - 1.0) * 100.0 if prev_4h_close > 0 else 0.0
    saved_breakouts = breakout_state if breakout_state is not None else {}
    candidates = []

    for direction in ("LONG", "SHORT"):
        key = f"{item['symbol']}|{direction}"
        old = saved_breakouts.get(key)
        if old and not breakout_is_active(old, candles4):
            saved_breakouts.pop(key, None)
            old = None

        br = confirmed_breakout(c4, levels, direction, atr4)
        rvol4 = None
        current_breakout = None
        breakout_source = ""
        if br:
            level, count, break_distance = br
            rvol4 = rvol_4h(candles4, count)
            breakout_ok, breakout_source = activity_confirmation(
                direction, rvol4, oi4, px4, MIN_BREAKOUT_RVOL_4H,
                MIN_BREAKOUT_OI_4H_PCT,
            )
            price_outside = price > level["hi"] if direction == "LONG" else price < level["lo"]
            if breakout_ok and price_outside:
                old_price = num(old.get("level", {}).get("price")) if old else None
                same_level = (old_price is not None and
                              abs(old_price - float(level["price"])) <= max(0.3 * atr4, 0.0015 * price))
                if same_level:
                    current_breakout = old
                else:
                    current_breakout = {
                        "direction": direction, "level": level,
                        "confirmed_at": float(c4[-1]["t"] + SECS["4h"]),
                        "confirm_bars": count,
                    }
                    saved_breakouts[key] = current_breakout
            else:
                break_distance = math.inf
        active = current_breakout or old
        setup = selected = None
        distance = None
        confirm_count = 0
        activity_source = ""
        oi_for_alert, px_for_oi, rvol_for_alert, rvol_tf = oi1, px1, rvol1, "1H"

        if active:
            level = active["level"]
            confirm_count = int(active.get("confirm_bars", BREAKOUT_CONFIRM_BARS))
            retest_after_confirm = c1[-1]["t"] + SECS["1h"] > float(active["confirmed_at"])
            retest_ok, retest_source = activity_confirmation(
                direction, rvol1, oi1, px1, MIN_RVOL_ACTIVITY
            )
            retest_candle = (bullish_breakout_retest(c1[-1], level, atr4) if direction == "LONG"
                             else bearish_breakdown_retest(c1[-1], level, atr4))
            if retest_after_confirm and retest_candle and retest_ok:
                setup = "BREAKOUT RETEST" if direction == "LONG" else "BREAKDOWN RETEST"
                selected = level
                distance = (max(0.0, price - level["hi"]) if direction == "LONG"
                            else max(0.0, level["lo"] - price)) / atr4
                activity_source = retest_source
            elif (current_breakout and br and break_distance <= BREAKOUT_MAX_ATR):
                setup = "BREAKOUT UP" if direction == "LONG" else "BREAKDOWN"
                selected = level
                distance = break_distance
                activity_source = breakout_source
                oi_for_alert, px_for_oi, rvol_for_alert, rvol_tf = oi4, px4, rvol4, "4H"

        if setup is None:
            side = "SUPPORT" if direction == "LONG" else "RESISTANCE"
            reversal = nearest_level(levels, side, price, atr4)
            activity_ok, reversal_source = activity_confirmation(
                direction, rvol1, oi1, px1, MIN_RVOL_ACTIVITY
            )
            rejection = (bullish_rejection(c1[-1], reversal[0], atr4) if direction == "LONG" and reversal
                         else bearish_rejection(c1[-1], reversal[0], atr4) if reversal else False)
            if reversal and reversal[1] <= NEAR_ATR and rejection and activity_ok:
                selected, distance = reversal
                setup = "SUPPORT REVERSAL" if direction == "LONG" else "RESISTANCE REVERSAL"
                activity_source = reversal_source

        if setup is None or selected is None or distance is None:
            continue
        directional_bias = "BULLISH" if direction == "LONG" else "BEARISH"
        rr_data = estimate_rr(levels, directional_bias, selected, price, atr4)
        if rr_data is None or not rr_data["valid"]:
            continue
        candidates.append({
            **item, "price": price, "bias": bias, "direction": direction,
            "daily_trend": trend, "setup": setup, "level": selected,
            "distance_atr": distance, "atr4": atr4, "rvol": rvol1,
            "rvol4": rvol4, "oi1": oi1, "oi4": oi4,
            "oi_status": oi_status(direction, px_for_oi, oi_for_alert),
            "oi_alert_change": oi_for_alert,
            "oi_alert_tf": "4H" if rvol_tf == "4H" else "1H",
            "rvol_alert": rvol_for_alert, "rvol_alert_tf": rvol_tf,
            "px1": px1, "px4": px4, "venue_basis_pct": basis_pct,
            "rr_data": rr_data, "activity_source": activity_source,
            "confirm_bars": confirm_count,
        })
    return candidates


def usd(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value >= 1e9:
        return f"${value / 1e9:.2f}B"
    if value >= 1e6:
        return f"${value / 1e6:.1f}M"
    return f"${value / 1e3:.0f}K"


def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def render_alert(rows: list[dict], regime: dict) -> str:
    """Compact Telegram alert; detailed diagnostics stay in the logs/code."""
    now_wib = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=7)))
    lines = [
        f"📡 <b>S/R SCANNER · {now_wib:%d %b %H:%M} WIB</b>",
        f"{len(rows)} kandidat lolos · RR minimum 1:{MIN_RR:g}",
        "",
    ]
    score = regime.get("score")
    if score is None:
        lines.append("MARKET DATA TIDAK CUKUP")
    else:
        lines.append(f"MARKET {regime['label']} · skor {score:+.2f}")
        p1, p4 = regime.get("pct_up_1h"), regime.get("pct_up_4h")
        if p1 is not None and p4 is not None:
            lines.append(f"1H {p1:.0f}% naik / 4H {p4:.0f}% naik")
        if regime.get("conflict"):
            lines.append("Arah 1H dan 4H berbeda; regime dianggap CHOPPY.")
    lines.append("")
    for r in rows:
        rr = r["rr_data"]
        long_side = r["direction"] == "LONG"
        icon = "🟢" if long_side else "🔴"
        direction = "LONG" if long_side else "SHORT"
        setup_label = {
            "SUPPORT REVERSAL": "SUPPORT REVERSAL",
            "RESISTANCE REVERSAL": "RESISTANCE REVERSAL",
            "BREAKOUT UP": "4H BREAKOUT",
            "BREAKDOWN": "4H BREAKDOWN",
            "BREAKOUT RETEST": "BREAKOUT RETEST",
            "BREAKDOWN RETEST": "BREAKDOWN RETEST",
        }.get(r["setup"], r["setup"])
        lines.append(f"{icon} <b>{html.escape(r['symbol'])}</b> · {direction} · {setup_label}")
        lines.append(
            f"Entry {rr['entry']:.8g} · SL {rr['stop']:.8g} · TP {rr['target']:.8g} "
            f"· <b>RR 1:{rr['rr']:.2f}</b>"
        )
        regime_direction = ("BULLISH" if (score or 0) > 0.10 else
                            "BEARISH" if (score or 0) < -0.10 else None)
        alignment = ("REGIME N/A" if score is None else
                     "REGIME UNCLEAR" if regime_direction is None else
                     "REGIME ALIGNED" if direction == ("LONG" if regime_direction == "BULLISH" else "SHORT")
                     else "COUNTER-REGIME")
        if r["setup"] in ("BREAKOUT UP", "BREAKDOWN"):
            confirmation = f"{r['confirm_bars']}x 4H BODY CLOSE"
        elif r["setup"] in ("BREAKOUT RETEST", "BREAKDOWN RETEST"):
            confirmation = f"1H RETEST · {r['confirm_bars']}x 4H BODY"
        else:
            confirmation = f"1H REJECTION · S/R {r['distance_atr']:.2f} ATR"
        lines.append(f"1D {r['bias']} · {alignment}")
        lines.append(confirmation)
        vol_value = r.get("rvol_alert")
        vol_tf = r.get("rvol_alert_tf", "1H")
        oi_tf = r.get("oi_alert_tf", "1H")
        vol_text = f"{vol_tf} VOL {vol_value:.1f}x" if vol_value is not None else f"{vol_tf} VOL n/a"
        lines.append(
            f"{vol_text} · {oi_tf} {r.get('oi_status', 'OI N/A')} · "
            f"MC {usd(r['market_cap'])} · Bybit 24H {usd(r['bybit_turnover'])}"
        )
        lines.append("")
    return "\n".join(lines)


def load_state() -> dict:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError, AttributeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    cutoff = time.time() - DEDUPE_HOURS * 3600
    if isinstance(data.get("alerts"), dict):
        alert_data = data["alerts"]
    else:
        # Preserve the original flat alert-dedupe state format.
        alert_data = data
    alerts = {k: float(v) for k, v in alert_data.items()
              if isinstance(k, str) and isinstance(v, (int, float)) and float(v) >= cutoff}
    breakouts = data.get("breakouts", {})
    if not isinstance(breakouts, dict):
        breakouts = {}
    breakout_cutoff = time.time() - BREAKOUT_STATE_TTL
    breakouts = {k: v for k, v in breakouts.items()
                 if isinstance(k, str) and isinstance(v, dict)
                 and num(v.get("confirmed_at"), -1) >= breakout_cutoff}
    market_caps = data.get("market_caps", {})
    if not isinstance(market_caps, dict):
        market_caps = {}
    return {"alerts": alerts, "breakouts": breakouts, "market_caps": market_caps}


def save_state(state: dict) -> bool:
    clean = {"alerts": state.get("alerts", {}),
             "breakouts": state.get("breakouts", {}),
             "market_caps": state.get("market_caps", {})}
    encoded = json.dumps(clean, indent=2, sort_keys=True)
    try:
        existing = json.dumps(json.loads(STATE_FILE.read_text(encoding="utf-8")),
                              indent=2, sort_keys=True)
        if existing == encoded:
            return False
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        pass
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(encoded, encoding="utf-8")
    tmp.replace(STATE_FILE)
    return True


async def send_telegram(session: aiohttp.ClientSession, message: str, dry_run: bool = False) -> bool:
    if dry_run:
        log.info("Telegram dry-run: preview printed; no message sent.")
        print(message)
        return True
    if not TG_TOKEN or not TG_CHAT:
        log.error("Telegram credentials missing; delivery skipped.")
        return False
    chunks, current = [], ""
    for line in message.split("\n"):
        if len(current) + len(line) + 1 > 3800:
            chunks.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        chunks.append(current)
    for chunk in chunks:
        try:
            async with session.post(
                f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT, "text": chunk, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=aiohttp.ClientTimeout(total=20),
            ) as response:
                if response.status != 200:
                    log.error("Telegram HTTP %s: %s", response.status, (await response.text())[:300])
                    return False
                result = await response.json()
                if not isinstance(result, dict) or result.get("ok") is not True:
                    log.error("Telegram API did not confirm delivery.")
                    return False
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.error("Telegram error: %s", exc)
            return False
        await asyncio.sleep(0.3)
    log.info("Telegram delivery confirmed: %d message chunk(s).", len(chunks))
    return True


async def _scan_with_state(
    session: aiohttp.ClientSession,
    dry_run: bool,
    state: dict,
    bybit_allowlist: set[str],
) -> int:
    overrides = load_symbol_overrides()
    gate_rows = await fetch_gate_universe(session)
    if not gate_rows:
        log.info("Gate universe unavailable or empty; no Telegram message sent.")
        return 0
    sem = asyncio.Semaphore(SEM_N)
    regime_task = market_regime(session, gate_rows, sem)
    caps_task = market_caps_for_universe(session, gate_rows, overrides, state)
    regime, (caps, _) = await asyncio.gather(regime_task, caps_task)

    universe = []
    for row in gate_rows:
        cap_data = caps.get(row["base"])
        if cap_data is None:
            log.info("Market cap missing or ticker ambiguous for %s; excluded.", row["base"])
            continue
        if cap_data["market_cap"] < MIN_MARKET_CAP:
            log.info("Market cap below minimum for %s; excluded.", row["base"])
            continue
        universe.append({**row, "market_cap": cap_data["market_cap"],
                         "coin_name": cap_data["name"], "coin_id": cap_data["id"]})
    log.info("Gate eligible=%d | market-cap +$1B verified=%d | regime=%s",
             len(gate_rows), len(universe), regime["label"])
    if not universe:
        log.info("No asset passed market-cap + Gate turnover filters.")
        return 0

    allowlisted, unmatched = partition_bybit_allowlist(universe, bybit_allowlist)
    log.info("Local Bybit allowlist matched: %d | unmatched: %d (market-cap-qualified set)",
             len(allowlisted), len(unmatched))
    for item in unmatched:
        log.info("%s is not in local historical Bybit allowlist; excluded before live check.",
                 item["symbol"])
    if not allowlisted:
        log.info("No market-cap-qualified symbol is in local Bybit allowlist.")
        log.info("Live Bybit verified: 0 | Bybit HTTP 403: 0 | turnover qualified: 0 | final candidates: 0")
        return 0

    bybit_results = await asyncio.gather(*[
        fetch_bybit_1h(session, x["symbol"], sem) for x in allowlisted
    ], return_exceptions=True)
    validated = []
    live_verified = http_403 = http_451 = request_unverified = turnover_below = 0
    for item, result in zip(allowlisted, bybit_results):
        if isinstance(result, BaseException):
            request_unverified += 1
            log.warning("%s local allowlist matched; live Bybit verification failed: %s",
                        item["symbol"], result)
            continue
        if not isinstance(result, dict):
            request_unverified += 1
            log.warning("%s local allowlist matched; live Bybit verification returned no result.",
                        item["symbol"])
            continue
        verification = result.get("verification_status")
        if verification == "http_403":
            http_403 += 1
            log.warning("%s is in the local historical allowlist; live Bybit availability, "
                        "turnover, and price basis are unverified (HTTP 403).", item["symbol"])
            continue
        if verification == "http_451":
            http_451 += 1
            log.warning("%s is in the local historical allowlist; live Bybit availability, "
                        "turnover, and price basis are unverified (HTTP 451).", item["symbol"])
            continue
        if verification != "verified":
            request_unverified += 1
            log.info("%s local allowlist matched; live Bybit validation incomplete: %s.",
                     item["symbol"], verification or "unknown")
            continue
        live_verified += 1
        if result["bybit_turnover"] >= MIN_BYBIT_TURNOVER:
            validated.append({**item, **result})
        else:
            turnover_below += 1
            log.info("%s live Bybit verified, but 24H turnover %s is below minimum %s.",
                     item["symbol"], usd(result["bybit_turnover"]), usd(MIN_BYBIT_TURNOVER))
    log.info("Live Bybit verified: %d | Bybit HTTP 403: %d | HTTP 451: %d | "
             "other live-unverified: %d | turnover below minimum: %d | turnover qualified: %d",
             live_verified, http_403, http_451, request_unverified, turnover_below, len(validated))
    if http_403 or http_451:
        log.warning("Allowlist membership is historical only; blocked symbols remain live-unverified, "
                    "not confirmed unavailable.")
    if not validated:
        log.info("No asset passed Bybit availability + turnover filter.")
        log.info("Setup detection and RR calculation not reached; final candidates: 0.")
        return 0

    breakout_state = state.setdefault("breakouts", {})

    async def analyze_one(item: dict) -> list[dict]:
        c1, c4, c1d, oi = await asyncio.gather(
            fetch_gate_candles(session, item["contract"], "1h", 40, sem),
            fetch_gate_candles(session, item["contract"], "4h", 140, sem),
            fetch_gate_candles(session, item["contract"], "1d", 260, sem),
            fetch_gate_oi(session, item["contract"], sem),
        )
        if not c1 or not c4 or not c1d:
            log.warning("Historical candle data incomplete for %s; candidate analysis skipped.",
                        item["symbol"])
            return []
        if oi is None:
            log.info("OI data unavailable for %s; only volume may confirm activity.", item["symbol"])
        return evaluate_candidate(item, c1, c4, c1d, oi, breakout_state)

    analyzed = await asyncio.gather(*[analyze_one(x) for x in validated], return_exceptions=True)
    candidates = []
    for item, result in zip(validated, analyzed):
        if isinstance(result, BaseException):
            log.warning("Candidate analysis failed for %s: %s", item["symbol"], result)
        elif isinstance(result, list):
            candidates.extend(result)
    for candidate in candidates:
        score = regime.get("score")
        market_direction = "BULLISH" if score is not None and score > 0.10 else (
            "BEARISH" if score is not None and score < -0.10 else None)
        candidate["regime_alignment"] = (
            "REGIME N/A" if score is None else "REGIME UNCLEAR" if market_direction is None else
            "REGIME ALIGNED" if candidate["direction"] == ("LONG" if market_direction == "BULLISH" else "SHORT")
            else "COUNTER-REGIME"
        )
    candidates.sort(key=lambda x: (
        x["distance_atr"], -x["level"]["strength"], -x["rr_data"]["rr"],
        -(x.get("rvol_alert") or 0.0),
        -(abs(x["oi1"]) if x["oi1"] is not None else 0.0),
    ))
    log.info("Setup and RR analysis completed for %d Bybit turnover-qualified asset(s).", len(validated))
    log.info("Final candidates: %d", len(candidates))
    if not candidates:
        log.info("No S/R setup passed. No Telegram message sent.")
        return 0

    now = time.time()
    alerts = state.setdefault("alerts", {})
    fresh = [candidate for candidate in candidates
             if f"{candidate['symbol']}|{candidate['setup']}" not in alerts][:MAX_ALERTS]
    if not fresh:
        log.info("Setups exist, but all are within deduplication window. No alert sent.")
        return 0
    log.info("Sending %d fresh candidate(s) to Telegram (maximum %d).", len(fresh), MAX_ALERTS)
    sent = await send_telegram(session, render_alert(fresh, regime), dry_run)
    if sent and not dry_run:
        for candidate in fresh:
            alerts[f"{candidate['symbol']}|{candidate['setup']}"] = now
    return 0 if sent else 1


async def scan(dry_run: bool = False) -> int:
    bybit_allowlist = load_bybit_symbols()
    if bybit_allowlist is None:
        return 2
    state = load_state()
    headers = {"Accept": "application/json", "User-Agent": "crypto-ai-agent-sr/1.0"}
    connector = aiohttp.TCPConnector(limit=SEM_N * 2, ttl_dns_cache=300)
    try:
        async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
            return await _scan_with_state(session, dry_run, state, bybit_allowlist)
    finally:
        if not dry_run and save_state(state):
            log.info("S/R state updated.")


def selftest() -> int:
    # Keep the synthetic assertions stable even when the live workflow is
    # configured to require three 4H confirmation candles.
    global BREAKOUT_CONFIRM_BARS
    configured_confirmation_bars = BREAKOUT_CONFIRM_BARS
    BREAKOUT_CONFIRM_BARS = 2
    # Synthetic rising/falling daily series and confirmed 4H pivots.
    up = np.linspace(100, 300, 260)
    down = np.linspace(300, 100, 260)
    mk = lambda values: [{"close": float(c), "high": float(c * 1.01),
                          "low": float(c * 0.99), "open": float(c),
                          "volume": 100.0, "t": i} for i, c in enumerate(values)]
    assert daily_bias(mk(up)) == "BULLISH"
    assert daily_bias(mk(down)) == "BEARISH"
    assert daily_bias(mk(up[:100])) == "NEUTRAL"
    pdi, mdi, adx_value, er_value = daily_indicators(mk(up))
    assert pdi is not None and mdi is not None and adx_value is not None and er_value is not None
    assert pdi > mdi and adx_value > 0 and 0 <= er_value <= 1
    regime = compute_market_regime(88.0, 82.0)
    assert regime["label"] == "BULLISH KUAT" and regime["score"] >= 0.30
    conflict = compute_market_regime(70.0, 30.0)
    assert conflict["label"] == "CHOPPY" and conflict["score"] == 0.0 and conflict["conflict"]
    assert compute_market_regime(60.0, None)["label"] == "DATA TIDAK CUKUP"
    sample = mk(np.array([100, 102, 105, 102, 100, 103, 107, 103, 101, 104, 108, 104, 102, 105, 109, 105] * 10, dtype=float))
    hi, lo = confirmed_swings(sample, 3)
    assert all(i < len(sample) - 3 for i, _ in hi + lo)
    assert oi_quadrant(0.5, 1.0) == "LONG BUILDUP"
    assert oi_quadrant(-0.5, 1.0) == "SHORT BUILDUP"
    assert oi_quadrant(0.5, -1.0) == "SHORT COVERING"
    assert oi_quadrant(-0.5, -1.0) == "LONG UNWINDING"
    assert oi_status("LONG", 0.1, 0.02) == "OI NORMAL"

    support = {"side": "SUPPORT", "lo": 96.0, "hi": 97.0, "price": 96.5, "strength": 3.0, "touches": 4}
    resistance = {"side": "RESISTANCE", "lo": 110.0, "hi": 111.0, "price": 110.5, "strength": 3.0, "touches": 5}
    long_rr = estimate_rr([support, resistance], "BULLISH", support, 100.0, 1.0)
    assert long_rr and long_rr["valid"] and long_rr["rr"] >= 2.0
    short_resistance = {"side": "RESISTANCE", "lo": 103.0, "hi": 104.0, "price": 103.5, "strength": 3.0, "touches": 4}
    short_support = {"side": "SUPPORT", "lo": 89.0, "hi": 90.0, "price": 89.5, "strength": 3.0, "touches": 5}
    short_rr = estimate_rr([short_resistance, short_support], "BEARISH", short_resistance, 100.0, 1.0)
    assert short_rr and short_rr["valid"] and short_rr["rr"] >= 2.0
    no_target = estimate_rr([support], "BULLISH", support, 100.0, 1.0)
    assert no_target is None
    weak_target = {"side": "RESISTANCE", "lo": 106.0, "hi": 107.0, "price": 106.5, "strength": 3.0, "touches": 3}
    weak_rr = estimate_rr([support, weak_target], "BULLISH", support, 100.0, 1.0)
    assert weak_rr is not None and not weak_rr["valid"]

    # Confirmed 4H breakout: two full candle bodies above resistance pass, even
    # if their wicks revisit the zone. Wick-only / body-overlap does not pass.
    resistance_zone = {"side": "RESISTANCE", "lo": 99.0, "hi": 100.0, "price": 99.5, "strength": 3.0, "touches": 4}
    two_body_closes = [
        {"open": 100.6, "high": 102.0, "low": 99.8, "close": 101.2, "volume": 180.0},
        {"open": 101.0, "high": 103.0, "low": 99.9, "close": 102.0, "volume": 220.0},
    ]
    found = confirmed_breakout(two_body_closes, [resistance_zone], "LONG", 2.0)
    assert found is not None and found[1] == 2
    wick_only = [
        {"open": 98.8, "high": 101.5, "low": 98.0, "close": 99.4, "volume": 180.0},
        {"open": 99.2, "high": 102.0, "low": 98.5, "close": 99.8, "volume": 220.0},
    ]
    assert confirmed_breakout(wick_only, [resistance_zone], "LONG", 2.0) is None
    partial_body = [
        {"open": 100.1, "high": 102.0, "low": 99.0, "close": 101.0, "volume": 180.0},
        {"open": 99.8, "high": 102.0, "low": 99.0, "close": 101.2, "volume": 220.0},
    ]
    assert confirmed_breakout(partial_body, [resistance_zone], "LONG", 2.0) is None

    support_zone = {"side": "SUPPORT", "lo": 99.0, "hi": 100.0, "price": 99.5, "strength": 3.0, "touches": 4}
    two_body_breakdown = [
        {"open": 98.8, "high": 99.2, "low": 97.0, "close": 98.0, "volume": 180.0},
        {"open": 98.5, "high": 99.4, "low": 96.0, "close": 97.5, "volume": 220.0},
    ]
    found_down = confirmed_breakout(two_body_breakdown, [support_zone], "SHORT", 2.0)
    assert found_down is not None and found_down[1] == 2
    breakout_time = time.time() - 100.0
    active_breakout = {"direction": "LONG", "level": resistance_zone,
                       "confirmed_at": breakout_time, "confirm_bars": 2}
    assert breakout_is_active(active_breakout, [{"t": breakout_time, "close": 101.0}])
    assert not breakout_is_active(active_breakout, [{"t": breakout_time, "close": 98.0}])

    bullish_reject = {"open": 97.0, "high": 100.0, "low": 95.0, "close": 99.0}
    bearish_reject = {"open": 103.0, "high": 105.0, "low": 100.0, "close": 101.0}
    assert bullish_rejection(bullish_reject, support, 2.0)
    assert bearish_rejection(bearish_reject, short_resistance, 2.0)
    assert not bullish_rejection({"open": 96.0, "high": 100.0, "low": 95.0, "close": 96.9}, support, 2.0)
    assert not bearish_rejection({"open": 104.0, "high": 105.2, "low": 102.3, "close": 103.1}, short_resistance, 2.0)

    vols = [{"volume": 100.0} for _ in range(22)]
    vols[-1]["volume"] = 200.0
    assert rvol_1h(vols) == 2.0
    assert rvol_4h(vols, 2) > 1.0
    # Activity rules: strong volume can confirm with normal OI; OI-only
    # confirmation requires OI expansion and price moving in the same direction.
    assert activity_confirmation("LONG", MIN_RVOL_ACTIVITY, 0.0, 0.2, MIN_RVOL_ACTIVITY)[0]
    assert activity_confirmation("SHORT", MIN_RVOL_ACTIVITY, 0.0, -0.2, MIN_RVOL_ACTIVITY)[0]
    assert activity_confirmation("LONG", 0.9, MIN_OI_CONFIRM_PCT, 0.2, MIN_RVOL_ACTIVITY)[0]
    assert activity_confirmation("SHORT", 0.9, MIN_OI_CONFIRM_PCT, -0.2, MIN_RVOL_ACTIVITY)[0]
    assert not activity_confirmation("LONG", 0.9, MIN_OI_CONFIRM_PCT, -0.2, MIN_RVOL_ACTIVITY)[0]
    assert not activity_confirmation("SHORT", 0.9, MIN_OI_CONFIRM_PCT, 0.2, MIN_RVOL_ACTIVITY)[0]
    assert not activity_confirmation("LONG", 0.9, 0.0, 0.2, MIN_RVOL_ACTIVITY)[0]
    assert activity_confirmation("LONG", 1.0, MIN_BREAKOUT_OI_4H_PCT, 0.2,
                                  MIN_BREAKOUT_RVOL_4H, MIN_BREAKOUT_OI_4H_PCT)[0]
    assert not activity_confirmation("LONG", 1.0, MIN_BREAKOUT_OI_4H_PCT - 0.01, 0.2,
                                     MIN_BREAKOUT_RVOL_4H, MIN_BREAKOUT_OI_4H_PCT)[0]

    # Post-breakout retests must revisit the zone and close back outside it.
    bullish_retest = {"open": 100.8, "high": 102.0, "low": 99.8, "close": 101.4}
    bearish_retest = {"open": 99.2, "high": 100.2, "low": 98.0, "close": 98.5}
    assert bullish_breakout_retest(bullish_retest, resistance_zone, 2.0)
    assert bearish_breakdown_retest(bearish_retest, support_zone, 2.0)
    failed_bull_retest = {"open": 100.8, "high": 102.0, "low": 99.0, "close": 99.7}
    failed_bear_retest = {"open": 99.2, "high": 101.0, "low": 98.0, "close": 100.2}
    assert not bullish_breakout_retest(failed_bull_retest, resistance_zone, 2.0)
    assert not bearish_breakdown_retest(failed_bear_retest, support_zone, 2.0)
    three_body_closes = two_body_closes + [
        {"open": 101.2, "high": 103.0, "low": 100.8, "close": 102.0, "volume": 250.0},
    ]
    found_three = confirmed_breakout(three_body_closes, [resistance_zone], "LONG", 2.0)
    assert found_three is not None and found_three[1] == 3
    BREAKOUT_CONFIRM_BARS = 3
    assert confirmed_breakout(two_body_closes, [resistance_zone], "LONG", 2.0) is None
    assert confirmed_breakout(three_body_closes, [resistance_zone], "LONG", 2.0) is not None
    BREAKOUT_CONFIRM_BARS = configured_confirmation_bars
    assert oi_status("LONG", 0.2, 0.02) == "OI NORMAL"
    compact_message = render_alert([{
        "symbol": "ETHUSDT", "setup": "BREAKOUT RETEST", "bias": "BULLISH", "direction": "LONG",
        "level": resistance_zone, "distance_atr": 0.12,
        "rr_data": {"entry": 101.4, "stop": 98.0, "target": 108.2, "rr": 2.0},
        "confirm_bars": 2, "rvol_alert": 1.4, "oi_status": "OI NORMAL",
        "market_cap": 4_300_000_000, "bybit_turnover": 12_600_000,
        "funding": None,
    }], {"label": "BEARISH KUAT", "score": -0.76, "pct_up_1h": 12.0,
         "pct_up_4h": 12.0, "conflict": False})
    assert "BREAKOUT RETEST" in compact_message and "1H RETEST" in compact_message
    assert "1H VOL 1.4x · 1H OI NORMAL" in compact_message
    assert "MARKET BEARISH KUAT · skor -0.76" in compact_message
    assert "COUNTER-REGIME" in compact_message
    assert "CMF" not in compact_message and "Funding" not in compact_message

    # Historical Bybit allowlist is a filter only; live K-line checks remain required.
    assert normalize_bybit_symbol(" eth usdt \t") == "ETHUSDT"
    assert normalize_bybit_symbol(" ") is None
    real_allowlist = load_bybit_symbols()
    assert real_allowlist is not None and "ETHUSDT" in real_allowlist
    gate_test_rows = [{"symbol": " ethusdt "}, {"symbol": "NOTLISTEDUSDT"}]
    matched, unmatched = partition_bybit_allowlist(gate_test_rows, {"ETHUSDT"})
    assert len(matched) == 1 and matched[0] == gate_test_rows[0]
    assert len(unmatched) == 1 and unmatched[0] == gate_test_rows[1]
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        assert load_bybit_symbols(folder / "missing.json") is None
        malformed = folder / "malformed.json"
        malformed.write_text("{not-json", encoding="utf-8")
        assert load_bybit_symbols(malformed) is None
        duplicates = folder / "duplicates.json"
        duplicates.write_text(json.dumps({"count": 2,
                                          "symbols": [" ethusdt ", "ETHUSDT"]}),
                              encoding="utf-8")
        duplicate_symbols = load_bybit_symbols(duplicates)
        assert duplicate_symbols == {"ETHUSDT"}

    global get_json
    original_get_json = get_json
    now_ms = int(time.time() * 1000)
    last_closed_start = (now_ms // 3_600_000 - 1) * 3_600_000

    def mocked_kline_response(turnover_per_bar: float) -> dict:
        rows = []
        for index in range(24):
            start_ms = last_closed_start - (23 - index) * 3_600_000
            rows.append([str(start_ms), "100", "101", "99", "100", "10",
                         str(turnover_per_bar)])
        return {"retCode": 0, "result": {"list": rows}}

    async def mocked_bybit_get_json(_session, _url, params=None, _label=None, **kwargs):
        if params["symbol"] == "TEST403USDT":
            return 403, None
        if params["symbol"] == "TESTLOWUSDT":
            return 200, mocked_kline_response(100_000.0)
        return 200, mocked_kline_response(250_000.0)

    get_json = mocked_bybit_get_json
    try:
        mock_sem = asyncio.Semaphore(1)
        blocked = asyncio.run(fetch_bybit_1h(None, "TEST403USDT", mock_sem))
        verified = asyncio.run(fetch_bybit_1h(None, "TESTOKUSDT", mock_sem))
        low_turnover = asyncio.run(fetch_bybit_1h(None, "TESTLOWUSDT", mock_sem))
    finally:
        get_json = original_get_json
    assert blocked == {"verification_status": "http_403"}
    assert verified["verification_status"] == "verified" and verified["bybit_bars"] == 24
    assert verified["bybit_turnover"] >= MIN_BYBIT_TURNOVER
    assert low_turnover["verification_status"] == "verified"
    assert low_turnover["bybit_turnover"] < MIN_BYBIT_TURNOVER
    assert venue_basis_passes(100.5, 100.0)
    assert not venue_basis_passes(101.1, 100.0)

    global STATE_FILE
    original_state_file = STATE_FILE
    try:
        with tempfile.TemporaryDirectory() as directory:
            STATE_FILE = Path(directory) / "sr_state.json"
            test_state = {"alerts": {"ETHUSDT|BREAKOUT RETEST": time.time()},
                          "breakouts": {"ETHUSDT|LONG": active_breakout},
                          "market_caps": {"ETH": {"fetched_at": time.time(),
                                                   "override": "", "record": {"id": "eth"}}}}
            assert save_state(test_state)
            assert load_state()["breakouts"]["ETHUSDT|LONG"]["direction"] == "LONG"
            assert not save_state(test_state)
    finally:
        STATE_FILE = original_state_file
    global TG_TOKEN, TG_CHAT
    original_tg = TG_TOKEN, TG_CHAT
    try:
        TG_TOKEN, TG_CHAT = "", ""
        assert not asyncio.run(send_telegram(None, "mock alert", dry_run=False))
    finally:
        TG_TOKEN, TG_CHAT = original_tg
    print("SELFTEST OK: S/R strategy, Bybit allowlist validation/matching, 403 handling, "
          "live 24-candle verification, turnover and basis filters, persisted breakout/dedupe state")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hourly S/R scanner (Gate data + Bybit validation)")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print Telegram message without sending")
    args = parser.parse_args()
    if args.selftest:
        raise SystemExit(selftest())
    raise SystemExit(asyncio.run(scan(dry_run=args.dry_run)))
