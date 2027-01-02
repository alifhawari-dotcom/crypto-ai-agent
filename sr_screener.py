#!/usr/bin/env python3
"""Hourly Support/Resistance market scanner for Gate.io data + Bybit execution validation.

Pipeline: CoinPaprika market cap -> Gate USDT futures turnover -> Bybit USDT
perpetual availability/24h turnover -> 1D trend -> 4H S/R -> RVOL/OI context.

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
import time
from pathlib import Path
from typing import Any
from datetime import datetime, timezone, timedelta

import aiohttp
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sr")

GATE = "https://api.gateio.ws/api/v4/futures/usdt"
COINPAPRIKA = "https://api.coinpaprika.com/v1"
BYBIT = "https://api.bybit.com/v5/market"
MAP_FILE = Path(__file__).with_name("marketcap_symbol_map.json")
STATE_FILE = Path(__file__).with_name("sr_state.json")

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
MIN_RR = float(os.getenv("SR_MIN_RR", "2.0"))
STOP_BUFFER_ATR = float(os.getenv("SR_STOP_BUFFER_ATR", "0.25"))
DEDUPE_HOURS = float(os.getenv("SR_DEDUPE_HOURS", "4"))
MAX_ALERTS = int(os.getenv("SR_MAX_ALERTS", "5"))
MAX_UNIVERSE = int(os.getenv("SR_MAX_UNIVERSE", "250"))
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
) -> Any:
    for attempt in range(RETRIES):
        try:
            timeout = aiohttp.ClientTimeout(total=HTTP_TIMEOUT)
            async with session.get(url, params=params, timeout=timeout) as response:
                if response.status == 200:
                    return await response.json()
                if response.status in (403, 451):
                    log.warning("%s blocked (HTTP %s)", label, response.status)
                    return None
                if response.status == 429:
                    await asyncio.sleep(2 + attempt * 2)
                elif response.status >= 500:
                    await asyncio.sleep(1 + attempt)
                else:
                    body = (await response.text())[:240]
                    log.warning("%s HTTP %s: %s", label, response.status, body)
                    return None
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
            log.warning("%s attempt %s: %s", label, attempt + 1, exc)
        if attempt < RETRIES - 1:
            await asyncio.sleep(1 + attempt)
    return None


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


async def fetch_gate_universe(session: aiohttp.ClientSession) -> list[dict]:
    data = await get_json(session, f"{GATE}/tickers", label="Gate futures tickers")
    if not isinstance(data, list):
        return []
    rows = []
    for item in data:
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
        data = await get_json(
            session, f"{BYBIT}/kline",
            {"category": "linear", "symbol": symbol, "interval": "60", "limit": 30},
            f"Bybit K-line {symbol}",
        )
    if not isinstance(data, dict) or data.get("retCode") != 0:
        return None
    raw = ((data.get("result") or {}).get("list")) or []
    candles = []
    now_ms = int(time.time() * 1000)
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 7:
            continue
        try:
            start_ms = int(item[0])
            close = float(item[4])
            turnover = float(item[6])
        except (TypeError, ValueError):
            continue
        if start_ms + 3_600_000 <= now_ms and close > 0:
            candles.append((start_ms, turnover, close))
    candles.sort(key=lambda x: x[0])
    candles = candles[-24:]
    if len(candles) < 20:
        return None
    latest_age = (now_ms - candles[-1][0]) / 1000
    if latest_age > 2 * 3600:
        return None
    return {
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


def daily_bias(candles: list[dict]) -> str:
    """Simple major-trend filter. Neutral or insufficient history is not alerted."""
    if len(candles) < 210:
        return "NEUTRAL"
    close = np.array([x["close"] for x in candles], dtype=float)
    e50, e200 = ema(close, 50), ema(close, 200)
    bull = close[-1] > e50[-1] > e200[-1] and e50[-1] > e50[-6]
    bear = close[-1] < e50[-1] < e200[-1] and e50[-1] < e50[-6]
    if bull:
        return "BULLISH"
    if bear:
        return "BEARISH"
    return "NEUTRAL"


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
    reclaimed = c >= level["price"]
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
    rejected = c <= level["price"]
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
            if distance <= BREAKOUT_MAX_ATR:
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
            if distance <= BREAKOUT_MAX_ATR:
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


def evaluate_candidate(
    item: dict,
    candles1: list[dict],
    candles4: list[dict],
    candles1d: list[dict],
    oi_values: list[float] | None,
) -> dict | None:
    bias = daily_bias(candles1d)
    if bias == "NEUTRAL" or not candles1 or not candles4:
        return None

    # Rebase Gate's historical price structure to the latest Bybit completed 1H
    # close. This keeps S/R, ATR, candle confirmation and estimated execution price
    # on a comparable price basis while preserving Gate volume/OI context.
    gate_close = float(candles1[-1]["close"])
    price = num(item.get("bybit_last_close"), gate_close) or gate_close
    if gate_close <= 0 or price <= 0:
        return None
    basis = price / gate_close
    basis_pct = abs(basis - 1.0) * 100.0
    if basis_pct > MAX_VENUE_BASIS_PCT:
        return None
    c1 = scale_price_rows(candles1, basis)
    c4 = scale_price_rows(candles4, basis)
    levels, atr4 = build_sr_levels(c4)
    if atr4 <= 0 or not levels:
        return None

    rvol1 = rvol_1h(candles1)
    cmf = cmf_1h(candles1)
    oi1, oi4 = oi_changes(oi_values)
    prev_close = num(item.get("bybit_prev_close"), c1[-2]["close"] if len(c1) >= 2 else price) or price
    px1 = (price / prev_close - 1) * 100 if prev_close > 0 else 0.0
    prev_4h_close = c4[-2]["close"] if len(c4) >= 2 else c4[-1]["close"]
    px4 = (c4[-1]["close"] / prev_4h_close - 1) * 100 if prev_4h_close > 0 else 0.0
    setup = None
    selected = None
    distance = None
    confirm_count = 0
    rvol4 = None
    activity_source = None
    signal_tf = None
    oi_for_alert = oi1
    px_for_oi = px1
    rvol_for_alert = rvol1
    rvol_tf = "1H"

    if bias == "BULLISH":
        # Setup A: confirmed breakout. A post-breakout retest is labeled
        # separately and gets its own 1H activity confirmation when present.
        br = confirmed_breakout(c4, levels, "LONG", atr4)
        if br:
            level, count, _ = br
            rvol4 = rvol_4h(candles4, count)
            breakout_ok, breakout_source = activity_confirmation(
                "LONG", rvol4, oi4, px4, MIN_BREAKOUT_RVOL_4H,
                MIN_BREAKOUT_OI_4H_PCT,
            )
            current_distance = max(0.0, price - level["hi"]) / atr4
            if breakout_ok and price > level["hi"] and current_distance <= BREAKOUT_MAX_ATR:
                confirm_count = count
                retest_activity, retest_source = activity_confirmation(
                    "LONG", rvol1, oi1, px1, MIN_RVOL_ACTIVITY
                )
                if bullish_breakout_retest(c1[-1], level, atr4) and retest_activity:
                    selected = level
                    distance = current_distance
                    setup = "BREAKOUT RETEST"
                    signal_tf = "1H breakout retest"
                    activity_source = retest_source
                else:
                    selected = level
                    distance = current_distance
                    setup = "BREAKOUT UP"
                    signal_tf = f"{count}x 4H body close"
                    activity_source = breakout_source
                    oi_for_alert, px_for_oi = oi4, px4
                    rvol_for_alert, rvol_tf = rvol4, "4H"

        # Setup B: ordinary support reversal if no breakout signal qualified.
        if setup is None:
            support = nearest_level(levels, "SUPPORT", price, atr4)
            activity_ok, activity_source = activity_confirmation(
                "LONG", rvol1, oi1, px1, MIN_RVOL_ACTIVITY
            )
            if (support and support[1] <= NEAR_ATR
                    and bullish_rejection(c1[-1], support[0], atr4) and activity_ok):
                selected, distance = support
                setup = "SUPPORT REVERSAL"
                signal_tf = "1H rejection"
    elif bias == "BEARISH":
        # Setup A: confirmed breakdown and optional, separately labeled retest.
        br = confirmed_breakout(c4, levels, "SHORT", atr4)
        if br:
            level, count, _ = br
            rvol4 = rvol_4h(candles4, count)
            breakdown_ok, breakdown_source = activity_confirmation(
                "SHORT", rvol4, oi4, px4, MIN_BREAKOUT_RVOL_4H,
                MIN_BREAKOUT_OI_4H_PCT,
            )
            current_distance = max(0.0, level["lo"] - price) / atr4
            if breakdown_ok and price < level["lo"] and current_distance <= BREAKOUT_MAX_ATR:
                confirm_count = count
                retest_activity, retest_source = activity_confirmation(
                    "SHORT", rvol1, oi1, px1, MIN_RVOL_ACTIVITY
                )
                if bearish_breakdown_retest(c1[-1], level, atr4) and retest_activity:
                    selected = level
                    distance = current_distance
                    setup = "BREAKDOWN RETEST"
                    signal_tf = "1H breakdown retest"
                    activity_source = retest_source
                else:
                    selected = level
                    distance = current_distance
                    setup = "BREAKDOWN"
                    signal_tf = f"{count}x 4H body close"
                    activity_source = breakdown_source
                    oi_for_alert, px_for_oi = oi4, px4
                    rvol_for_alert, rvol_tf = rvol4, "4H"

        # Setup B: ordinary resistance reversal if no breakdown signal qualified.
        if setup is None:
            resistance = nearest_level(levels, "RESISTANCE", price, atr4)
            activity_ok, activity_source = activity_confirmation(
                "SHORT", rvol1, oi1, px1, MIN_RVOL_ACTIVITY
            )
            if (resistance and resistance[1] <= NEAR_ATR
                    and bearish_rejection(c1[-1], resistance[0], atr4) and activity_ok):
                selected, distance = resistance
                setup = "RESISTANCE REVERSAL"
                signal_tf = "1H rejection"

    if setup is None or selected is None or distance is None:
        return None

    rr_data = estimate_rr(levels, bias, selected, price, atr4)
    if rr_data is None or not rr_data["valid"]:
        return None

    return {
        **item, "price": price, "bias": bias, "setup": setup,
        "level": selected, "distance_atr": distance, "atr4": atr4,
        "rvol": rvol1, "rvol4": rvol4, "cmf": cmf, "oi1": oi1, "oi4": oi4,
        "oi_status": oi_status(
            "LONG" if bias == "BULLISH" else "SHORT", px_for_oi, oi_for_alert
        ),
        "oi_alert_change": oi_for_alert, "oi_alert_tf": "4H" if rvol_tf == "4H" else "1H",
        "rvol_alert": rvol_for_alert, "rvol_alert_tf": rvol_tf,
        "px1": px1, "px4": px4, "venue_basis_pct": basis_pct, "rr_data": rr_data,
        "activity_source": activity_source, "signal_tf": signal_tf,
        "confirm_bars": confirm_count,
    }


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


def render_alert(rows: list[dict], universe_count: int, after_bybit: int) -> str:
    """Compact Telegram alert; detailed diagnostics stay in the logs/code."""
    now_wib = datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=7)))
    lines = [
        f"📡 <b>S/R SCANNER · {now_wib:%d %b %H:%M} WIB</b>",
        f"{len(rows)} kandidat lolos · RR minimum 1:{MIN_RR:g}",
        "",
    ]
    for r in rows:
        lv = r["level"]
        rr = r["rr_data"]
        long_side = r["bias"] == "BULLISH"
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
        if r["setup"] in ("BREAKOUT UP", "BREAKDOWN"):
            confirmation = f"{r['confirm_bars']}x 4H BODY CLOSE"
        elif r["setup"] in ("BREAKOUT RETEST", "BREAKDOWN RETEST"):
            confirmation = f"1H RETEST · {r['confirm_bars']}x 4H BODY"
        else:
            confirmation = "1H REJECTION"
        lines.append(f"1D {r['bias']} · {confirmation}")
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


def load_state() -> dict[str, float]:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        cutoff = time.time() - DEDUPE_HOURS * 3600
        return {k: float(v) for k, v in data.items()
                if isinstance(v, (int, float)) and float(v) >= cutoff}
    except (FileNotFoundError, OSError, json.JSONDecodeError, AttributeError):
        return {}


def save_state(state: dict[str, float]) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(STATE_FILE)


async def send_telegram(session: aiohttp.ClientSession, message: str, dry_run: bool = False) -> bool:
    if dry_run or not TG_TOKEN or not TG_CHAT:
        log.warning("Telegram credentials missing or dry-run; message printed only")
        print(message)
        return True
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
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            log.error("Telegram error: %s", exc)
            return False
        await asyncio.sleep(0.3)
    return True


async def scan(dry_run: bool = False) -> int:
    headers = {"Accept": "application/json", "User-Agent": "crypto-ai-agent-sr/1.0"}
    connector = aiohttp.TCPConnector(limit=SEM_N * 2, ttl_dns_cache=300)
    async with aiohttp.ClientSession(headers=headers, connector=connector) as session:
        by_symbol, by_id = await fetch_market_caps(session)
        if not by_id:
            log.error("Stopping: market-cap source unavailable.")
            return 2
        overrides = load_symbol_overrides()
        gate_rows = await fetch_gate_universe(session)
        universe = []
        ambiguous = 0
        for row in gate_rows:
            cap_data = resolve_market_cap(row["base"], by_symbol, by_id, overrides)
            if cap_data is None:
                if row["base"] in by_symbol and len(by_symbol[row["base"]]) > 1:
                    ambiguous += 1
                continue
            if cap_data["market_cap"] < MIN_MARKET_CAP:
                continue
            universe.append({**row, "market_cap": cap_data["market_cap"],
                             "coin_name": cap_data["name"], "coin_id": cap_data["id"]})
        log.info("Gate eligible=%d | market-cap matched=%d | ambiguous symbols=%d",
                 len(gate_rows), len(universe), ambiguous)
        if not universe:
            log.info("No asset passed market-cap + Gate turnover filters.")
            return 0

        sem = asyncio.Semaphore(SEM_N)
        bybit_results = await asyncio.gather(*[
            fetch_bybit_1h(session, x["symbol"], sem) for x in universe
        ], return_exceptions=True)
        validated = []
        for item, result in zip(universe, bybit_results):
            if isinstance(result, dict) and result["bybit_turnover"] >= MIN_BYBIT_TURNOVER:
                validated.append({**item, **result})
        log.info("Bybit verified with turnover >= %s: %d/%d", usd(MIN_BYBIT_TURNOVER), len(validated), len(universe))
        if not validated:
            log.info("No asset passed Bybit availability + turnover filter.")
            return 0

        async def analyze_one(item: dict) -> dict | None:
            c1, c4, c1d, oi = await asyncio.gather(
                fetch_gate_candles(session, item["contract"], "1h", 40, sem),
                fetch_gate_candles(session, item["contract"], "4h", 140, sem),
                fetch_gate_candles(session, item["contract"], "1d", 260, sem),
                fetch_gate_oi(session, item["contract"], sem),
            )
            if not c1 or not c4 or not c1d:
                return None
            return evaluate_candidate(item, c1, c4, c1d, oi)

        analyzed = await asyncio.gather(*[analyze_one(x) for x in validated], return_exceptions=True)
        candidates = [x for x in analyzed if isinstance(x, dict)]
        candidates.sort(key=lambda x: (
            x["distance_atr"], -x["level"]["strength"],
            -x["rr_data"]["rr"], -(x.get("rvol_alert") or 0.0),
            -(abs(x["oi1"]) if x["oi1"] is not None else 0.0),
        ))
        log.info("Setups found: %d/%d Bybit-validated assets", len(candidates), len(validated))
        if not candidates:
            log.info("No S/R setup passed. No Telegram message sent.")
            return 0

        state = load_state()
        fresh = []
        now = time.time()
        for candidate in candidates:
            key = f"{candidate['symbol']}|{candidate['setup']}"
            if key in state:
                continue
            fresh.append(candidate)
        if not fresh:
            log.info("Setups exist, but all are within deduplication window. No alert sent.")
            return 0
        fresh = fresh[:MAX_ALERTS]
        message = render_alert(fresh, len(gate_rows), len(validated))
        sent = await send_telegram(session, message, dry_run)
        if sent and not dry_run:
            for candidate in fresh:
                key = f"{candidate['symbol']}|{candidate['setup']}"
                state[key] = now
            save_state(state)
        return 0 if sent else 1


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
    sample = mk(np.array([100, 102, 105, 102, 100, 103, 107, 103, 101, 104, 108, 104, 102, 105, 109, 105] * 10, dtype=float))
    hi, lo = confirmed_swings(sample, 3)
    assert all(i < len(sample) - 3 for i, _ in hi + lo)
    assert oi_quadrant(0.5, 1.0) == "LONG BUILDUP"
    assert oi_quadrant(-0.5, 1.0) == "SHORT BUILDUP"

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

    bullish_reject = {"open": 97.0, "high": 100.0, "low": 95.0, "close": 99.0}
    bearish_reject = {"open": 103.0, "high": 105.0, "low": 100.0, "close": 101.0}
    assert bullish_rejection(bullish_reject, support, 2.0)
    assert bearish_rejection(bearish_reject, short_resistance, 2.0)

    vols = [{"volume": 100.0} for _ in range(22)]
    vols[-2]["volume"] = 200.0
    vols[-1]["volume"] = 200.0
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
        "symbol": "ETHUSDT", "setup": "BREAKOUT RETEST", "bias": "BULLISH",
        "level": resistance_zone, "distance_atr": 0.12,
        "rr_data": {"entry": 101.4, "stop": 98.0, "target": 108.2, "rr": 2.0},
        "confirm_bars": 2, "rvol_alert": 1.4, "oi_status": "OI NORMAL",
        "market_cap": 4_300_000_000, "bybit_turnover": 12_600_000,
        "funding": None,
    }], 100, 30)
    assert "BREAKOUT RETEST" in compact_message and "1H RETEST" in compact_message
    assert "1H VOL 1.4x · 1H OI NORMAL" in compact_message
    assert "CMF" not in compact_message and "Funding" not in compact_message
    print("SELFTEST OK: daily bias, S/R, reversal rejection, confirmed 4H breakout/breakdown, post-breakout retest, wick rejection, directional volume/OI confirmation, compact alerts and RR filter")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hourly S/R scanner (Gate data + Bybit validation)")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="print Telegram message without sending")
    args = parser.parse_args()
    if args.selftest:
        raise SystemExit(selftest())
    raise SystemExit(asyncio.run(scan(dry_run=args.dry_run)))
