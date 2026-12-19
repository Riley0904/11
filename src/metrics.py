"""Performance summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _trade_stats(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {
            "trades": 0,
            "win_rate": None,
            "avg_win": None,
            "avg_loss": None,
            "payoff": None,
            "profit_factor": None,
            "net_pnl": 0.0,
        }
    pnl = trades["net_pnl"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl <= 0]
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    payoff = (avg_win / abs(avg_loss)) if avg_win is not None and avg_loss not in (None, 0) else None
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float((-losses).sum()) if len(losses) else 0.0
    pf = (gross_win / gross_loss) if gross_loss > 0 else None
    return {
        "trades": int(len(trades)),
        "win_rate": float((pnl > 0).mean()),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff": payoff,
        "profit_factor": pf,
        "net_pnl": float(pnl.sum()),
    }


def _dd(equity: pd.Series) -> tuple[float, float]:
    if equity.empty:
        return 0.0, 0.0
    peak = equity.cummax()
    dd = equity - peak
    dd_pct = dd / peak.replace(0, np.nan)
    return float(dd.min()), float(dd_pct.min()) if dd_pct.notna().any() else 0.0


def split_bounds(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(cfg["data"]["start"])
    end = pd.Timestamp(cfg["data"]["end"])
    split = start + (end - start) * float(cfg["split"]["in_sample_frac"])
    return start, split, end


def assign_split(trades: pd.DataFrame, split: pd.Timestamp) -> pd.DataFrame:
    if trades.empty:
        trades = trades.copy()
        trades["sample"] = []
        return trades
    out = trades.copy()
    fill = pd.to_datetime(out["fill_time"], utc=True)
    out["sample"] = np.where(fill < split, "in_sample", "out_of_sample")
    out["year"] = fill.dt.year
    return out


def equity_slice(equity: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if equity.empty:
        return equity
    t = pd.to_datetime(equity["time"], utc=True)
    return equity[(t >= start) & (t < end)].copy()


def summarize(trades: pd.DataFrame, equity: pd.DataFrame, cfg: dict) -> dict:
    start, split, end = split_bounds(cfg)
    trades = assign_split(trades, split)
    is_tr = trades[trades["sample"] == "in_sample"] if not trades.empty else trades
    oos_tr = trades[trades["sample"] == "out_of_sample"] if not trades.empty else trades
    is_eq = equity_slice(equity, start, split)
    oos_eq = equity_slice(equity, split, end)
    is_dd_amt, is_dd_pct = _dd(is_eq["equity"]) if not is_eq.empty else (0.0, 0.0)
    oos_dd_amt, oos_dd_pct = _dd(oos_eq["equity"]) if not oos_eq.empty else (0.0, 0.0)
    full_dd_amt, full_dd_pct = _dd(equity["equity"]) if not equity.empty else (0.0, 0.0)
    init = float(cfg["portfolio"]["initial_equity"])
    final = float(equity["equity"].iloc[-1]) if not equity.empty else init

    def pack(tr, eq, dd_amt, dd_pct, start_eq, end_eq):
        st = _trade_stats(tr)
        st["max_dd_amt"] = dd_amt
        st["max_dd_pct"] = dd_pct
        st["start_equity"] = start_eq
        st["end_equity"] = end_eq
        st["return_pct"] = (end_eq / start_eq - 1.0) if start_eq else None
        return st

    is_start = float(is_eq["equity"].iloc[0]) if not is_eq.empty else init
    is_end = float(is_eq["equity"].iloc[-1]) if not is_eq.empty else init
    oos_start = float(oos_eq["equity"].iloc[0]) if not oos_eq.empty else is_end
    oos_end = float(oos_eq["equity"].iloc[-1]) if not oos_eq.empty else oos_start

    by_symbol = []
    by_year = []
    by_side = []
    if not trades.empty:
        for key, g in trades.groupby("symbol"):
            row = _trade_stats(g)
            row["symbol"] = key
            by_symbol.append(row)
        for key, g in trades.groupby("year"):
            row = _trade_stats(g)
            row["year"] = int(key)
            by_year.append(row)
        for key, g in trades.groupby("side"):
            row = _trade_stats(g)
            row["side"] = key
            by_side.append(row)

    return {
        "split_utc": split.isoformat(),
        "full": pack(trades, equity, full_dd_amt, full_dd_pct, init, final),
        "in_sample": pack(is_tr, is_eq, is_dd_amt, is_dd_pct, is_start, is_end),
        "out_of_sample": pack(oos_tr, oos_eq, oos_dd_amt, oos_dd_pct, oos_start, oos_end),
        "by_symbol": by_symbol,
        "by_year": by_year,
        "by_side": by_side,
        "insufficient_full": int(len(trades) < cfg["report"]["min_trades"]),
        "insufficient_is": int(len(is_tr) < cfg["report"]["min_trades"]),
        "insufficient_oos": int(len(oos_tr) < cfg["report"]["min_trades"]),
    }
