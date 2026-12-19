"""Event-driven 1h backtester. Signals on closed bars, fills next open."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HOUR_MS = 3_600_000


@dataclass
class Position:
    symbol: str
    side: int
    qty: float
    entry_price: float
    entry_time: int
    signal_time: int
    margin: float
    stop: float
    take: float
    atr: float
    hold_bars: int = 0
    fees: float = 0.0
    funding: float = 0.0
    slip_cost: float = 0.0
    exit_style: str = "trend"


@dataclass
class Pending:
    symbol: str
    side: int
    signal_time: int
    atr: float
    vol_ratio: float
    reverse: bool = False
    stop_price: float | None = None


@dataclass
class Book:
    cash: float
    positions: dict = field(default_factory=dict)
    trades: list = field(default_factory=list)
    equity_rows: list = field(default_factory=list)


def _fee_rate(cfg: dict) -> float:
    return cfg["costs"]["taker_fee"] if cfg["costs"]["use_taker"] else cfg["costs"]["maker_fee"]


def _slip_price(price: float, side: int, is_entry: bool, slip: float) -> float:
    buying = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price * (1.0 + slip) if buying else price * (1.0 - slip)


def _liq_price(entry: float, side: int, leverage: float, mmr: float) -> float:
    if side == 1:
        return entry * (1.0 - 1.0 / leverage + mmr)
    return entry * (1.0 + 1.0 / leverage - mmr)


def _mark_equity(book: Book, marks: dict[str, float]) -> float:
    eq = book.cash
    for pos in book.positions.values():
        px = marks.get(pos.symbol, pos.entry_price)
        upnl = pos.side * pos.qty * (px - pos.entry_price)
        eq += pos.margin + upnl
    return eq


def _close_position(book: Book, pos: Position, raw_price: float, fill_time: int, reason: str, cfg: dict) -> None:
    slip = cfg["costs"]["slippage"]
    fee_rate = _fee_rate(cfg)
    px = _slip_price(raw_price, pos.side, is_entry=False, slip=slip)
    notional = pos.qty * px
    fee = notional * fee_rate
    pnl = pos.side * pos.qty * (px - pos.entry_price)
    slip_cost = pos.qty * abs(px - raw_price)
    book.cash += pos.margin + pnl - fee
    trade = {
        "symbol": pos.symbol,
        "side": "long" if pos.side == 1 else "short",
        "signal_time": pd.to_datetime(pos.signal_time, unit="ms", utc=True).isoformat(),
        "fill_time": pd.to_datetime(pos.entry_time, unit="ms", utc=True).isoformat(),
        "fill_price": pos.entry_price,
        "exit_signal_time": pd.to_datetime(fill_time, unit="ms", utc=True).isoformat(),
        "exit_time": pd.to_datetime(fill_time, unit="ms", utc=True).isoformat(),
        "exit_price": px,
        "exit_reason": reason,
        "qty": pos.qty,
        "fee": pos.fees + fee,
        "funding": pos.funding,
        "slippage": pos.slip_cost + slip_cost,
        "gross_pnl": pos.side * pos.qty * (raw_price - pos.entry_price),
        "net_pnl": pnl - pos.fees - fee + pos.funding,
        "hold_bars": pos.hold_bars,
        "signal_ts_ms": int(pos.signal_time),
        "fill_ts_ms": int(pos.entry_time),
        "exit_ts_ms": int(fill_time),
    }
    if not (trade["signal_ts_ms"] < trade["fill_ts_ms"]):
        raise AssertionError(
            f"lookahead: signal {trade['signal_ts_ms']} >= fill {trade['fill_ts_ms']}"
        )
    book.trades.append(trade)
    del book.positions[pos.symbol]


def pocket_take_price(side: int, entry: float, atr: float, window: list[tuple[float, float]], cfg: dict) -> float:
    """Pocket take-profit from the last closed 1h window. window items are (high, low)."""
    look_bps = float(cfg["strategy"].get("pocket_min_bps", 50.0))
    lift_atr = float(cfg["strategy"].get("pocket_lift_atr", 0.5))
    floor_atr = float(cfg["strategy"].get("pocket_floor_atr", 1.0))
    min_dist = entry * look_bps / 10000.0
    if side == -1:
        cands = [low for _high, low in window if low < entry]
        if not cands:
            dist = floor_atr * atr
        else:
            dist = entry - max(cands)
            if dist < min_dist or dist < lift_atr * atr:
                dist = max(floor_atr * atr, min_dist)
        return entry - dist
    cands = [high for high, _low in window if high > entry]
    if not cands:
        dist = floor_atr * atr
    else:
        dist = min(cands) - entry
        if dist < min_dist or dist < lift_atr * atr:
            dist = max(floor_atr * atr, min_dist)
    return entry + dist


def _recent_1h_window(pocket_src: dict | None, symbol: str, fill_time: int, lookback: int) -> list[tuple[float, float]]:
    if not pocket_src or symbol not in pocket_src:
        return []
    rows = pocket_src[symbol]
    closed = [r for r in rows if r[0] < fill_time]
    chosen = closed[-lookback:]
    return [(r[1], r[2]) for r in chosen]


def _open_position(
    book: Book,
    symbol: str,
    side: int,
    raw_price: float,
    fill_time: int,
    signal_time: int,
    atr: float,
    equity: float,
    cfg: dict,
    pocket_src: dict | None = None,
    stop_price: float | None = None,
) -> bool:
    if symbol in book.positions:
        return False
    if len(book.positions) >= cfg["portfolio"]["max_positions"]:
        return False
    if not (signal_time < fill_time):
        raise AssertionError("lookahead on entry")
    if atr is None or not np.isfinite(atr) or atr <= 0:
        return False
    slip = cfg["costs"]["slippage"]
    fee_rate = _fee_rate(cfg)
    px = _slip_price(raw_price, side, is_entry=True, slip=slip)
    margin = equity * cfg["portfolio"]["margin_frac"]
    notional = margin * cfg["portfolio"]["leverage"]
    if margin <= 0 or book.cash < margin + notional * fee_rate:
        return False
    qty = notional / px
    fee = notional * fee_rate
    book.cash -= margin + fee
    stop_atr = cfg["strategy"]["stop_atr"]
    take_atr = cfg["strategy"]["take_atr"]
    use_take = bool(cfg["strategy"].get("use_take", True))
    if side == 1:
        stop = px - stop_atr * atr
        take = px + take_atr * atr if use_take else float("inf")
    else:
        stop = px + stop_atr * atr
        take = px - take_atr * atr if use_take else float("-inf")
    if stop_price is not None and np.isfinite(stop_price):
        if side == 1 and stop_price >= px:
            book.cash += margin + fee
            return False
        if side == -1 and stop_price <= px:
            book.cash += margin + fee
            return False
        stop = float(stop_price)
    if cfg["strategy"].get("take_mode") == "pocket":
        window = _recent_1h_window(
            pocket_src,
            symbol,
            fill_time,
            int(cfg["strategy"].get("pocket_lookback", 8)),
        )
        take = pocket_take_price(side, px, atr, window, cfg)
    book.positions[symbol] = Position(
        symbol=symbol,
        side=side,
        qty=qty,
        entry_price=px,
        entry_time=fill_time,
        signal_time=signal_time,
        margin=margin,
        stop=stop,
        take=take,
        atr=atr,
        fees=fee,
        slip_cost=qty * abs(px - raw_price),
        exit_style=str(cfg["strategy"].get("exit_style", "trend")),
    )
    return True


def generate_signals(hourly: dict, cfg: dict, hypothesis: str) -> dict[str, dict[int, tuple[int, float, float]]]:
    out: dict[str, dict[int, tuple[int, float, float]]] = {}
    st = cfg["strategy"]
    for symbol, df in hourly.items():
        mapping: dict[int, tuple[int, float, float]] = {}
        if df is None or df.empty:
            out[symbol] = mapping
            continue
        d = df
        atr_ok = d["atr"].notna() & (d["atr"] > 0)
        if hypothesis in ("H1", "H2"):
            vol_ok = d["vol_ratio"] > st["volume_mult"]
            long_m = atr_ok & vol_ok & (d["direction"] == 1) & (d["close"] > d["donchian_high"])
            short_m = atr_ok & vol_ok & (d["direction"] == -1) & (d["close"] < d["donchian_low"])
            if hypothesis == "H2":
                long_m = long_m & (d["btc_direction"] == 1)
                short_m = short_m & (d["btc_direction"] == -1)
        elif hypothesis == "R1":
            long_m = (
                atr_ok
                & (d["direction"] == 1)
                & (d["prev_low"] <= d["prev_ema20"])
                & (d["close"] > d["ema20"])
                & (d["close"] > d["open"])
            )
            short_m = (
                atr_ok
                & (d["direction"] == -1)
                & (d["prev_high"] >= d["prev_ema20"])
                & (d["close"] < d["ema20"])
                & (d["close"] < d["open"])
            )
        elif hypothesis == "M1":
            long_m = (
                atr_ok
                & (d["direction"] == 0)
                & (d["prev_zscore"] < -2.0)
                & (d["zscore"] > -2.0)
                & (d["zscore"] < 0.0)
                & (d["close"] > d["open"])
            )
            short_m = (
                atr_ok
                & (d["direction"] == 0)
                & (d["prev_zscore"] > 2.0)
                & (d["zscore"] < 2.0)
                & (d["zscore"] > 0.0)
                & (d["close"] < d["open"])
            )
        elif hypothesis == "M2":
            long_m = atr_ok & (d["direction"] == 1) & (d["close"] > d["donchian_high"])
            short_m = atr_ok & (d["direction"] == -1) & (d["close"] < d["donchian_low"])
        elif hypothesis == "M3":
            trend_long = atr_ok & (d["direction"] == 1) & (d["close"] > d["donchian_high"])
            trend_short = atr_ok & (d["direction"] == -1) & (d["close"] < d["donchian_low"])
            fade_long = (
                atr_ok
                & (d["direction"] == 0)
                & (d["prev_zscore"] < -2.0)
                & (d["zscore"] > -2.0)
                & (d["zscore"] < 0.0)
                & (d["close"] > d["open"])
            )
            fade_short = (
                atr_ok
                & (d["direction"] == 0)
                & (d["prev_zscore"] > 2.0)
                & (d["zscore"] < 2.0)
                & (d["zscore"] > 0.0)
                & (d["close"] < d["open"])
            )
            long_m = trend_long | fade_long
            short_m = trend_short | fade_short
        elif hypothesis == "M4":
            long_m = (
                atr_ok
                & (d["direction"] == 1)
                & (d["prev_low"] <= d["prev_ema20"])
                & (d["close"] > d["ema20"])
                & (d["close"] > d["open"])
            )
            short_m = (
                atr_ok
                & (d["direction"] == -1)
                & (d["prev_high"] >= d["prev_ema20"])
                & (d["close"] < d["ema20"])
                & (d["close"] < d["open"])
            )
        elif hypothesis == "H3":
            vol_ok = d["vol_ratio"] > st["pullback_volume_mult"]
            long_m = (
                atr_ok
                & vol_ok
                & (d["direction"] == 1)
                & (d["prev_close"] < d["prev_ema20"])
                & (d["close"] > d["ema20"])
                & (d["close"] > d["open"])
            )
            short_m = (
                atr_ok
                & vol_ok
                & (d["direction"] == -1)
                & (d["prev_close"] > d["prev_ema20"])
                & (d["close"] < d["ema20"])
                & (d["close"] < d["open"])
            )
        else:
            raise ValueError(hypothesis)
        side = np.where(long_m, 1, np.where(short_m, -1, 0))
        cols = ["open_time", "atr"]
        if "vol_ratio" in d.columns:
            cols.append("vol_ratio")
        hit = d.loc[side != 0, cols].copy()
        hit["side"] = side[side != 0]
        for row in hit.itertuples(index=False):
            vol_ratio = float(row.vol_ratio) if hasattr(row, "vol_ratio") and pd.notna(row.vol_ratio) else 1.0
            mapping[int(row.open_time)] = (int(row.side), float(row.atr), vol_ratio)
        out[symbol] = mapping
    return out


def _index_frames(hourly: dict) -> dict:
    indexed = {}
    for symbol, df in hourly.items():
        if df is None or df.empty:
            indexed[symbol] = {}
            continue
        indexed[symbol] = {int(r.open_time): r for r in df.itertuples(index=False)}
    return indexed


def _funding_map(funding: dict) -> dict:
    out = {}
    for symbol, df in funding.items():
        rows = []
        if df is not None and not df.empty:
            for r in df.itertuples(index=False):
                rows.append((int(r.calc_time), float(r.last_funding_rate)))
        rows.sort()
        out[symbol] = rows
    return out


def run_backtest(
    hourly: dict,
    funding: dict,
    master: pd.DataFrame,
    cfg: dict,
    hypothesis: str = "H1",
    signal_override: dict | None = None,
    pocket_src: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = _index_frames(hourly)
    fund = _funding_map(funding)
    signals = signal_override if signal_override is not None else generate_signals(hourly, cfg, hypothesis)
    times = master["open_time"].astype("int64").tolist()
    book = Book(cash=float(cfg["portfolio"]["initial_equity"]))
    pending_entries: list[Pending] = []
    pending_exits: dict[str, str] = {}
    lev = cfg["portfolio"]["leverage"]
    mmr = cfg["portfolio"]["mmr"]
    max_hold = int(cfg["strategy"].get("max_hold_bars") or 0)
    exit_on_ema_cross = bool(cfg["strategy"].get("exit_on_ema_cross", False))
    prev_close_marks: dict[str, float] = {}
    fund_idx = {symbol: 0 for symbol in fund}

    for i, t in enumerate(times):
        t = int(t)
        open_marks = dict(prev_close_marks)
        bars = {}
        for symbol, mp in frames.items():
            bar = mp.get(t)
            if bar is not None:
                bars[symbol] = bar
                open_marks[symbol] = float(bar.open)

        next_bound = int(times[i + 1]) if i + 1 < len(times) else t + 1
        for symbol, pos in list(book.positions.items()):
            events = fund.get(symbol, [])
            idx = fund_idx.get(symbol, 0)
            px = open_marks.get(symbol, pos.entry_price)
            while idx < len(events) and events[idx][0] < t:
                idx += 1
            while idx < len(events) and events[idx][0] < next_bound:
                rate = events[idx][1]
                payment = -pos.side * pos.qty * px * rate
                book.cash += payment
                pos.funding += payment
                idx += 1
            fund_idx[symbol] = idx

        for symbol, reason in list(pending_exits.items()):
            pos = book.positions.get(symbol)
            bar = bars.get(symbol)
            if pos is None or bar is None:
                continue
            _close_position(book, pos, float(bar.open), t, reason, cfg)
        pending_exits.clear()

        equity_for_size = _mark_equity(book, open_marks)
        for pend in pending_entries:
            bar = bars.get(pend.symbol)
            if bar is None:
                continue
            open_cfg = cfg
            if cfg["strategy"].get("exit_style") == "auto":
                open_cfg = dict(cfg)
                open_cfg["strategy"] = dict(cfg["strategy"])
                open_cfg["strategy"]["exit_style"] = "fade" if int(getattr(bar, "direction", 0) or 0) == 0 else "trend"
            opened = _open_position(
                book,
                pend.symbol,
                pend.side,
                float(bar.open),
                t,
                pend.signal_time,
                pend.atr,
                equity_for_size,
                open_cfg,
                pocket_src=pocket_src,
                stop_price=pend.stop_price,
            )
            if opened:
                equity_for_size = _mark_equity(book, open_marks)
        pending_entries = []

        for symbol, pos in list(book.positions.items()):
            bar = bars.get(symbol)
            if bar is None:
                continue
            high = float(bar.high)
            low = float(bar.low)
            opn = float(bar.open)
            liq = _liq_price(pos.entry_price, pos.side, lev, mmr)
            exit_reason = None
            exit_raw = None
            if pos.side == 1:
                if opn <= pos.stop:
                    exit_reason, exit_raw = "stop_gap", opn
                elif opn <= liq:
                    exit_reason, exit_raw = "liquidation", opn
                else:
                    hit_stop = low <= pos.stop
                    hit_take = high >= pos.take
                    hit_liq = low <= liq
                    if hit_liq and (not hit_stop or liq >= pos.stop):
                        exit_reason, exit_raw = "liquidation", liq
                    elif hit_stop:
                        exit_reason, exit_raw = "stop", pos.stop
                    elif hit_take:
                        exit_reason, exit_raw = "take", pos.take
            else:
                if opn >= pos.stop:
                    exit_reason, exit_raw = "stop_gap", opn
                elif opn >= liq:
                    exit_reason, exit_raw = "liquidation", opn
                else:
                    hit_stop = high >= pos.stop
                    hit_take = low <= pos.take
                    hit_liq = high >= liq
                    if hit_liq and (not hit_stop or liq <= pos.stop):
                        exit_reason, exit_raw = "liquidation", liq
                    elif hit_stop:
                        exit_reason, exit_raw = "stop", pos.stop
                    elif hit_take:
                        exit_reason, exit_raw = "take", pos.take
            if exit_reason:
                fill_time = int(bar.close_time)
                if fill_time <= pos.entry_time:
                    fill_time = pos.entry_time + 1
                if fill_time <= pos.signal_time:
                    fill_time = pos.signal_time + 1
                _close_position(book, pos, float(exit_raw), fill_time, exit_reason, cfg)

        close_marks = dict(prev_close_marks)
        candidates = []
        for symbol, bar in bars.items():
            close_marks[symbol] = float(bar.close)
            pos = book.positions.get(symbol)
            if pos is not None:
                pos.hold_bars += 1
            sig = signals.get(symbol, {}).get(int(bar.open_time))
            signal_time = int(bar.close_time)
            direction = int(getattr(bar, "direction", 0) or 0)
            ema20 = getattr(bar, "ema20", None)
            zscore = getattr(bar, "zscore", None)
            if pos is not None:
                style = pos.exit_style
                if max_hold > 0 and pos.hold_bars >= max_hold:
                    pending_exits[symbol] = "max_hold"
                elif style == "fade" and direction != 0:
                    pending_exits[symbol] = "regime_left_flat"
                elif style != "fade" and direction != pos.side:
                    pending_exits[symbol] = "direction_off"
                elif cfg["strategy"].get("exit_on_rank") and int(getattr(bar, "rank_hold", 0) or 0) != 1:
                    pending_exits[symbol] = "rank_off"
                elif (
                    cfg["strategy"].get("exit_on_swing_break")
                    and (
                        (pos.side == 1 and pd.notna(getattr(bar, "swing_low", np.nan)) and float(bar.close) < float(bar.swing_low))
                        or (pos.side == -1 and pd.notna(getattr(bar, "swing_high", np.nan)) and float(bar.close) > float(bar.swing_high))
                    )
                ):
                    pending_exits[symbol] = "swing_break"
                elif (
                    style != "fade"
                    and exit_on_ema_cross
                    and ema20 is not None
                    and pd.notna(ema20)
                    and ((pos.side == 1 and float(bar.close) < float(ema20)) or (pos.side == -1 and float(bar.close) > float(ema20)))
                ):
                    pending_exits[symbol] = "structure_fail"
                elif (
                    style == "fade"
                    and zscore is not None
                    and pd.notna(zscore)
                    and cfg["strategy"].get("take_mode") != "pocket"
                    and ((pos.side == 1 and float(zscore) >= 0.0) or (pos.side == -1 and float(zscore) <= 0.0))
                ):
                    pending_exits[symbol] = "mean_revert"
                elif sig is not None and sig[0] == -pos.side:
                    pending_exits[symbol] = "reverse"
                    candidates.append(Pending(symbol, sig[0], signal_time, sig[1], sig[2], reverse=True, stop_price=sig[3] if len(sig) > 3 else None))
            elif sig is not None:
                candidates.append(Pending(symbol, sig[0], signal_time, sig[1], sig[2], reverse=False, stop_price=sig[3] if len(sig) > 3 else None))

        next_t = int(times[i + 1]) if i + 1 < len(times) else None
        if next_t is None:
            pending_exits.clear()
            pending_entries = []
        else:
            pending_entries = sorted(
                candidates, key=lambda p: (-p.vol_ratio, p.symbol, 0 if p.reverse else 1)
            )

        eq = _mark_equity(book, close_marks)
        book.equity_rows.append(
            {
                "time": pd.to_datetime(t, unit="ms", utc=True).isoformat(),
                "time_ms": t,
                "equity": eq,
                "cash": book.cash,
                "n_positions": len(book.positions),
            }
        )
        prev_close_marks = close_marks

    if times:
        last_t = int(times[-1])
        for symbol, pos in list(book.positions.items()):
            px = prev_close_marks.get(symbol, pos.entry_price)
            fill_time = last_t + HOUR_MS - 1
            if fill_time <= pos.signal_time:
                fill_time = pos.signal_time + 1
            _close_position(book, pos, float(px), fill_time, "eod_flat", cfg)
        if book.equity_rows:
            book.equity_rows[-1]["equity"] = book.cash
            book.equity_rows[-1]["n_positions"] = 0
            book.equity_rows[-1]["cash"] = book.cash

    trades = pd.DataFrame(book.trades)
    equity = pd.DataFrame(book.equity_rows)
    if not trades.empty:
        bad = trades[trades["signal_ts_ms"] >= trades["fill_ts_ms"]]
        if not bad.empty:
            raise AssertionError("lookahead trades present")
    return trades, equity


def random_direction_signals(base_signals: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for symbol, mapping in base_signals.items():
        new = {}
        for t, item in mapping.items():
            atr, vol_ratio = item[1], item[2]
            rnd = 1 if rng.random() < 0.5 else -1
            stop = item[3] if len(item) > 3 else None
            new[t] = (rnd, atr, vol_ratio) if stop is None else (rnd, atr, vol_ratio, stop)
        out[symbol] = new
    return out


def random_entry_signals(hourly: dict, base_signals: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed + 1)
    out = {}
    for symbol, df in hourly.items():
        mapping = {}
        n = len(base_signals.get(symbol, {}))
        if df is None or df.empty or n == 0:
            out[symbol] = mapping
            continue
        valid = df.dropna(subset=["atr"]).copy()
        valid = valid[valid["atr"] > 0]
        if valid.empty:
            out[symbol] = mapping
            continue
        take = min(n, len(valid))
        chosen = valid.sample(n=take, random_state=int(rng.integers(0, 1_000_000_000)))
        for row in chosen.itertuples(index=False):
            side = 1 if rng.random() < 0.5 else -1
            mapping[int(row.open_time)] = (side, float(row.atr), 1.0)
        out[symbol] = mapping
    return out
