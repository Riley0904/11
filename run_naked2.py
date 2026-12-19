#!/usr/bin/env python3
"""Run pre-registered second-round combinations D1-D8."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_naked import concentrated, judge, naked_config, prepare
from src.data import add_confirmed_swings, add_hourly_features, attach_design_direction, build_daily_from_hourly, load_config, load_symbol_klines, resample_complete_bars
from src.engine import random_direction_signals, run_backtest
from src.metrics import summarize

ROOT = Path(__file__).resolve().parent
ORDER = ["D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8"]


def naked_signals(hourly: dict, long_only: bool = False) -> dict:
    out = {}
    for symbol, df in hourly.items():
        mapping = {}
        if df is None or df.empty:
            out[symbol] = mapping
            continue
        for row in df.itertuples(index=False):
            if pd.isna(row.atr) or float(row.atr) <= 0:
                continue
            direction = int(row.direction)
            o, h, l, c = float(row.open), float(row.high), float(row.low), float(row.close)
            body = abs(c - o)
            upper = h - max(o, c)
            lower = min(o, c) - l
            swing_low = float(row.swing_low) if pd.notna(row.swing_low) else np.nan
            swing_high = float(row.swing_high) if pd.notna(row.swing_high) else np.nan
            side = 0
            stop = None
            if direction == 1 and np.isfinite(swing_low) and l <= swing_low and c > swing_low and c > o and lower > body:
                side, stop = 1, l
            elif (not long_only) and direction == -1 and np.isfinite(swing_high) and h >= swing_high and c < swing_high and c < o and upper > body:
                side, stop = -1, h
            if side:
                mapping[int(row.open_time)] = (side, float(row.atr), 1.0, float(stop))
        out[symbol] = mapping
    return out


def attach_rank_hold(hourly: dict) -> dict:
    frames = []
    for symbol, df in hourly.items():
        if df is None or df.empty:
            continue
        tmp = df[["open_time", "close", "direction"]].copy()
        tmp["symbol"] = symbol
        tmp["day"] = pd.to_datetime(tmp["open_time"], unit="ms", utc=True).dt.floor("D")
        tmp["ret20"] = tmp["close"] / tmp.groupby("symbol")["close"].shift(24 * 20) - 1.0
        frames.append(tmp)
    allr = pd.concat(frames, ignore_index=True)
    # Rank on the last hour of each day, then carry that day's rank through the next day.
    last = allr.sort_values("open_time").groupby(["symbol", "day"], as_index=False).tail(1)
    last["rank"] = last.groupby("day")["ret20"].rank(ascending=False, method="first")
    last["rank_hold"] = ((last["direction"] == 1) & (last["rank"] <= 2)).astype(int)
    last["usable_day"] = last["day"] + pd.Timedelta(days=1)
    out = {}
    for symbol, df in hourly.items():
        if df is None or df.empty:
            out[symbol] = df
            continue
        h = df.copy()
        h["day"] = pd.to_datetime(h["open_time"], unit="ms", utc=True).dt.floor("D")
        m = last[last["symbol"] == symbol][["usable_day", "rank_hold"]]
        h = h.merge(m, left_on="day", right_on="usable_day", how="left")
        h["rank_hold"] = h["rank_hold"].fillna(0).astype(int)
        out[symbol] = h.drop(columns=["day", "usable_day"])
    return out


def rank_signals(hourly: dict) -> dict:
    frames = []
    for symbol, df in hourly.items():
        if df is None or df.empty:
            continue
        daily = df.copy()
        daily["day"] = pd.to_datetime(daily["open_time"], unit="ms", utc=True).dt.floor("D")
        # Use the last 1h bar of each UTC day as the decision bar.
        last = daily.sort_values("open_time").groupby("day", as_index=False).tail(1)
        last["symbol"] = symbol
        last["ret20"] = last["close"] / last["close"].shift(20) - 1.0
        # shift(20) on daily last-bars is 20 days.
        frames.append(last)
    allr = pd.concat(frames, ignore_index=True)
    allr["rank"] = allr.groupby("day")["ret20"].rank(ascending=False, method="first")
    chosen = allr[(allr["direction"] == 1) & (allr["rank"] <= 2) & allr["atr"].notna() & (allr["atr"] > 0)]
    out = {symbol: {} for symbol in hourly}
    for row in chosen.itertuples(index=False):
        out[row.symbol][int(row.open_time)] = (1, float(row.atr), 1.0, None)
    return out


def prepare_daily(cfg: dict):
    btc = load_symbol_klines(cfg["data"]["benchmark"], cfg)
    btc_daily = build_daily_from_hourly(btc)
    hourly, funding, pocket = {}, {}, {}
    master = None
    from src.data import load_symbol_funding
    for symbol in cfg["data"]["trade_symbols"]:
        kl = load_symbol_klines(symbol, cfg)
        funding[symbol] = load_symbol_funding(symbol, cfg)
        pocket[symbol] = [(int(r.close_time), float(r.high), float(r.low)) for r in kl.itertuples(index=False)] if not kl.empty else []
        if kl.empty:
            hourly[symbol] = kl
            continue
        bars = resample_complete_bars(kl, 24)
        feat = add_hourly_features(bars, cfg)
        feat = add_confirmed_swings(feat)
        feat = attach_design_direction(feat, build_daily_from_hourly(kl), btc_daily, True)
        hourly[symbol] = feat
        idx = feat[["open_time"]].copy()
        master = idx if master is None else master.merge(idx, on="open_time", how="outer")
    master = master.sort_values("open_time").drop_duplicates().reset_index(drop=True)
    return hourly, funding, master, pocket


def main() -> None:
    cfg0 = naked_config(load_config())
    cfg0["report"]["output_dir"] = "outputs_naked2"
    out = ROOT / "outputs_naked2"
    out.mkdir(parents=True, exist_ok=True)

    pack_1h = prepare(cfg0, 1, True)
    pack_4h = prepare(cfg0, 4, True)
    pack_1d = prepare_daily(cfg0)

    payload = {"order": ORDER, "results": {}, "note": "D1/D4/D5/D7 long-only after seeing prior short-side failure"}
    lines = [
        "# 第二轮挖掘",
        "",
        "规则见 `PRE_REGISTER_NAKED2.md`。D1、D4、D5、D7 只做多，是在已知空头方向样本内失败之后才立项的。",
        "",
        "| 组合 | 交易次数 | 样本内 | 样本外 | 全样本 | 全样本收益率 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    for name in ORDER:
        cfg = copy.deepcopy(cfg0)
        if name in ("D1", "D4"):
            hourly, funding, master, pocket, _, _ = pack_1h
            signals = naked_signals(hourly, long_only=True)
        elif name in ("D2", "D5"):
            hourly, funding, master, pocket = pack_1d
            signals = naked_signals(hourly, long_only=(name == "D5"))
        elif name == "D3":
            hourly, funding, master, pocket, _, _ = pack_1h
            signals = naked_signals(hourly, long_only=False)
        elif name == "D6":
            hourly, funding, master, pocket, _, _ = pack_1h
            rebuilt = {}
            for symbol, df in hourly.items():
                rebuilt[symbol] = add_confirmed_swings(df.drop(columns=["swing_low", "swing_high"]), left=3, right=3) if df is not None and not df.empty else df
            hourly = rebuilt
            signals = naked_signals(hourly, long_only=False)
        elif name == "D7":
            hourly, funding, master, pocket, _, _ = pack_4h
            signals = naked_signals(hourly, long_only=True)
        elif name == "D8":
            hourly, funding, master, pocket, _, _ = pack_1h
            hourly = attach_rank_hold(hourly)
            signals = rank_signals(hourly)
            cfg["strategy"]["exit_style"] = "trend"
            cfg["strategy"]["exit_on_rank"] = True
        else:
            raise ValueError(name)

        if name in ("D3", "D4", "D5"):
            cfg["strategy"]["use_take"] = False
            cfg["strategy"]["take_mode"] = "none"
        if name in ("D3", "D4"):
            cfg["strategy"]["max_hold_bars"] = 240
        if name == "D8":
            cfg["strategy"]["use_take"] = False
            cfg["strategy"]["take_mode"] = "none"
            cfg["strategy"]["max_hold_bars"] = 0

        print(name, "signals", sum(len(v) for v in signals.values()))
        trades, equity = run_backtest(hourly, funding, master, cfg, signal_override=signals, pocket_src=pocket)
        summary = summarize(trades, equity, cfg)
        bsig = random_direction_signals(signals, cfg["seed"])
        if name in ("D1", "D4", "D5", "D7", "D8"):
            # Keep long-only books long-only even in the random baseline.
            bsig = {sym: {t: (1, item[1], item[2], item[3] if len(item) > 3 else None) for t, item in mp.items()} for sym, mp in signals.items()}
        b_trades, b_equity = run_backtest(hourly, funding, master, cfg, signal_override=bsig, pocket_src=pocket)
        b_summary = summarize(b_trades, b_equity, cfg)
        verdict = judge(summary, b_summary, trades)
        dest = out / name
        dest.mkdir(parents=True, exist_ok=True)
        trades.to_csv(dest / "trades.csv", index=False)
        equity.to_csv(dest / "equity.csv", index=False)
        payload["results"][name] = {"summary": summary, "baseline": b_summary, "verdict": verdict}
        lines.append(
            f"| {name} | {summary['full']['trades']} | {summary['in_sample']['net_pnl']:.2f} | {summary['out_of_sample']['net_pnl']:.2f} | "
            f"{summary['full']['net_pnl']:.2f} | {100 * (summary['full']['return_pct'] or 0):.2f}% | {verdict} |"
        )
        print(name, summary["full"]["trades"], round(summary["full"]["net_pnl"], 2), verdict)

    passed = [k for k, v in payload["results"].items() if v["verdict"] == "达标"]
    payload["passed"] = passed
    payload["batch_verdict"] = ("本轮达标：" + "、".join(passed)) if passed else "本轮 D1 到 D8 全部不达标。停止，不追加新组合。"
    lines += ["", "## 本轮结论", "", payload["batch_verdict"], ""]
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(payload["batch_verdict"])


if __name__ == "__main__":
    main()
