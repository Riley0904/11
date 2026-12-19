"""Lookahead and fill-timing checks."""

from __future__ import annotations

import pandas as pd

from src.engine import run_backtest


def _toy_cfg():
    return {
        "strategy": {
            "stop_atr": 1.5,
            "take_atr": 3.0,
            "max_hold_bars": 48,
        },
        "portfolio": {
            "initial_equity": 10000.0,
            "margin_frac": 0.10,
            "leverage": 3.0,
            "max_positions": 3,
            "mmr": 0.005,
        },
        "costs": {
            "taker_fee": 0.0005,
            "maker_fee": 0.0002,
            "slippage": 0.0005,
            "use_taker": True,
        },
    }


def test_fill_after_signal_and_next_open():
    times = [1_704_067_200_000 + i * 3_600_000 for i in range(6)]
    rows = []
    for i, t in enumerate(times):
        rows.append(
            {
                "open_time": t,
                "open": 100 + i,
                "high": 101 + i,
                "low": 99 + i,
                "close": 100.5 + i,
                "close_time": t + 3_600_000 - 1,
                "atr": 1.0,
                "direction": 1,
                "vol_ratio": 2.0,
            }
        )
    hourly = {"ETHUSDT": pd.DataFrame(rows)}
    master = pd.DataFrame({"open_time": times})
    signals = {"ETHUSDT": {times[1]: (1, 1.0, 2.0)}}
    trades, _ = run_backtest(hourly, {"ETHUSDT": pd.DataFrame()}, master, _toy_cfg(), signal_override=signals)
    assert len(trades) >= 1
    tr = trades.iloc[0]
    assert tr["signal_ts_ms"] < tr["fill_ts_ms"]
    assert tr["fill_ts_ms"] == times[2]
    assert abs(tr["fill_price"] - (102 * 1.0005)) < 1e-9


if __name__ == "__main__":
    test_fill_after_signal_and_next_open()
    print("ok")
