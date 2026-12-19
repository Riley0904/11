#!/usr/bin/env python3
"""Run pre-registered naked-K combinations. Stop at the first passing set."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    add_confirmed_swings,
    add_hourly_features,
    attach_design_direction,
    build_daily_from_hourly,
    label_design_direction,
    load_config,
    load_symbol_funding,
    load_symbol_klines,
    resample_complete_bars,
)
from src.engine import random_direction_signals, run_backtest
from src.metrics import split_bounds, summarize

ROOT = Path(__file__).resolve().parent
ORDER = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8"]


def naked_config(base: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["strategy"]["use_take"] = True
    cfg["strategy"]["take_mode"] = "pocket"
    cfg["strategy"]["pocket_lookback"] = 8
    cfg["strategy"]["pocket_min_bps"] = 50.0
    cfg["strategy"]["pocket_lift_atr"] = 0.5
    cfg["strategy"]["pocket_floor_atr"] = 1.0
    cfg["strategy"]["max_hold_bars"] = 0
    cfg["strategy"]["exit_style"] = "trend"
    cfg["strategy"]["exit_on_ema_cross"] = False
    cfg["strategy"]["exit_on_swing_break"] = False
    cfg["report"]["output_dir"] = "outputs_naked"
    return cfg


def prepare(cfg: dict, bar_hours: int, require_btc: bool):
    btc = load_symbol_klines(cfg["data"]["benchmark"], cfg)
    btc_daily = build_daily_from_hourly(btc)
    hourly, funding, pocket = {}, {}, {}
    master = None
    raw = {}
    for symbol in cfg["data"]["trade_symbols"]:
        kl = load_symbol_klines(symbol, cfg)
        raw[symbol] = kl
        funding[symbol] = load_symbol_funding(symbol, cfg)
        pocket[symbol] = [(int(r.close_time), float(r.high), float(r.low)) for r in kl.itertuples(index=False)] if not kl.empty else []
        if kl.empty:
            hourly[symbol] = kl
            continue
        bars = kl if bar_hours == 1 else resample_complete_bars(kl, bar_hours)
        feat = add_hourly_features(bars, cfg)
        feat = add_confirmed_swings(feat)
        feat = attach_design_direction(feat, build_daily_from_hourly(kl), btc_daily, require_btc)
        hourly[symbol] = feat
        idx = feat[["open_time"]].copy()
        master = idx if master is None else master.merge(idx, on="open_time", how="outer")
    master = master.sort_values("open_time").drop_duplicates().reset_index(drop=True)
    return hourly, funding, master, pocket, raw, btc_daily


def _body(o, c):
    return abs(c - o)


def signals_for(name: str, hourly: dict, funding: dict) -> dict:
    out = {}
    rets = None
    if name == "C7":
        frames = []
        for symbol, df in hourly.items():
            if df is None or df.empty:
                continue
            tmp = df[["open_time", "close"]].copy()
            tmp["symbol"] = symbol
            tmp["ret24"] = tmp["close"] / tmp["close"].shift(24) - 1.0
            frames.append(tmp)
        allr = pd.concat(frames, ignore_index=True)
        allr["rank_desc"] = allr.groupby("open_time")["ret24"].rank(ascending=False, method="first")
        allr["rank_asc"] = allr.groupby("open_time")["ret24"].rank(ascending=True, method="first")
        rets = {(r.symbol, int(r.open_time)): (r.rank_desc, r.rank_asc) for r in allr.itertuples(index=False)}

    fund_last = {}
    if name == "C8":
        for symbol, fd in funding.items():
            fund_last[symbol] = fd.sort_values("calc_time") if fd is not None and not fd.empty else pd.DataFrame()

    for symbol, df in hourly.items():
        mapping = {}
        if df is None or df.empty:
            out[symbol] = mapping
            continue
        prev_broke_high = False
        prev_broke_low = False
        last_high = np.nan
        last_low = np.nan
        rows = list(df.itertuples(index=False))
        for i, row in enumerate(rows):
            atr = float(row.atr) if pd.notna(row.atr) else np.nan
            if not np.isfinite(atr) or atr <= 0:
                continue
            direction = int(row.direction)
            o, h, l, c = float(row.open), float(row.high), float(row.low), float(row.close)
            body = _body(o, c)
            upper = h - max(o, c)
            lower = min(o, c) - l
            swing_low = float(row.swing_low) if pd.notna(row.swing_low) else np.nan
            swing_high = float(row.swing_high) if pd.notna(row.swing_high) else np.nan
            side = 0
            stop = None
            if name in ("C1", "C2", "C5", "C6", "C7", "C8"):
                if direction == 1 and np.isfinite(swing_low) and l <= swing_low and c > swing_low and c > o and lower > body:
                    side, stop = 1, l
                elif direction == -1 and np.isfinite(swing_high) and h >= swing_high and c < swing_high and c < o and upper > body:
                    side, stop = -1, h
            elif name == "C3":
                if np.isfinite(swing_high) and c > swing_high:
                    prev_broke_high = True
                    last_high = swing_high
                if np.isfinite(swing_low) and c < swing_low:
                    prev_broke_low = True
                    last_low = swing_low
                if direction == 1 and prev_broke_high and np.isfinite(last_high) and l <= last_high and c > last_high and c > o:
                    side, stop = 1, l
                elif direction == -1 and prev_broke_low and np.isfinite(last_low) and h >= last_low and c < last_low and c < o:
                    side, stop = -1, h
            elif name == "C4":
                if i == 0:
                    continue
                prev = rows[i - 1]
                po, pc = float(prev.open), float(prev.close)
                bull_engulf = c > o and pc < po and c >= po and o <= pc
                bear_engulf = c < o and pc > po and c <= po and o >= pc
                if direction == 1 and np.isfinite(swing_low) and l <= swing_low and c > swing_low and bull_engulf:
                    side, stop = 1, l
                elif direction == -1 and np.isfinite(swing_high) and h >= swing_high and c < swing_high and bear_engulf:
                    side, stop = -1, h
            if side == 0:
                continue
            if name == "C7" and rets is not None:
                ranks = rets.get((symbol, int(row.open_time)))
                if ranks is None:
                    continue
                if side == 1 and not (ranks[0] <= 3):
                    continue
                if side == -1 and not (ranks[1] <= 3):
                    continue
            if name == "C8":
                fd = fund_last.get(symbol)
                if fd is None or fd.empty:
                    continue
                known = fd[fd["calc_time"] <= int(row.close_time)]
                if known.empty:
                    continue
                rate = float(known["last_funding_rate"].iloc[-1])
                if side == 1 and rate > 0:
                    continue
                if side == -1 and rate < 0:
                    continue
            mapping[int(row.open_time)] = (side, atr, 1.0, float(stop))
        out[symbol] = mapping
    return out


def direction_study(cfg: dict, btc_daily: pd.DataFrame) -> list[dict]:
    start, split, end = split_bounds(cfg)
    rows = []
    for symbol in cfg["data"]["trade_symbols"]:
        daily = label_design_direction(build_daily_from_hourly(load_symbol_klines(symbol, cfg)), cfg)
        btc = label_design_direction(btc_daily, cfg)[["day", "direction"]].rename(columns={"direction": "btc_direction"})
        daily = daily.merge(btc, on="day", how="left")
        daily["btc_direction"] = daily["btc_direction"].fillna(0).astype(int)
        daily.loc[daily["direction"] != daily["btc_direction"], "direction"] = 0
        daily = daily[(daily["day"] >= start) & (daily["day"] < end) & daily["complete"]]
        for sample, part in (("in_sample", daily[daily["day"] < split]), ("out_of_sample", daily[daily["day"] >= split]), ("full", daily)):
            for regime, label in ((1, "long"), (-1, "short")):
                sub = part[part["direction"] == regime]
                for horizon in ("fwd_5", "fwd_20"):
                    vals = sub[horizon].dropna()
                    signed = vals if regime == 1 else -vals
                    rows.append({
                        "symbol": symbol,
                        "sample": sample,
                        "regime": label,
                        "horizon": horizon,
                        "n": int(len(vals)),
                        "mean_signed": float(signed.mean()) if len(vals) else None,
                    })
    frame = pd.DataFrame(rows)
    pooled = []
    for sample in ("in_sample", "out_of_sample", "full"):
        for regime in ("long", "short"):
            for horizon in ("fwd_5", "fwd_20"):
                part = frame[(frame["sample"] == sample) & (frame["regime"] == regime) & (frame["horizon"] == horizon)]
                n = int(part["n"].sum())
                mean_signed = float((part["mean_signed"].fillna(0) * part["n"]).sum() / n) if n else None
                pooled.append({"sample": sample, "regime": regime, "horizon": horizon, "n": n, "mean_signed": mean_signed})
    return pooled


def concentrated(trades: pd.DataFrame, net: float, split: str, oos: bool) -> bool:
    if trades is None or trades.empty or net <= 0:
        return False
    part = trades
    if oos:
        part = trades[pd.to_datetime(trades["fill_time"], utc=True) >= pd.Timestamp(split)]
    if part.empty:
        return False
    return bool(part.groupby("symbol")["net_pnl"].sum().max() > net)


def judge(summary: dict, baseline: dict, trades: pd.DataFrame) -> str:
    if summary["insufficient_full"] or summary["insufficient_oos"]:
        return "样本不足"
    oos = summary["out_of_sample"]["net_pnl"]
    reasons = []
    if oos <= 0:
        reasons.append("样本外不为正")
    if oos <= baseline["out_of_sample"]["net_pnl"]:
        reasons.append("样本外未优于随机方向")
    if summary["in_sample"]["net_pnl"] <= 0:
        reasons.append("样本内不为正")
    if summary["full"]["net_pnl"] <= 0:
        reasons.append("全样本不为正")
    if concentrated(trades, summary["full"]["net_pnl"], summary["split_utc"], False) or concentrated(trades, oos, summary["split_utc"], True):
        reasons.append("利润依赖单一品种")
    return "达标" if not reasons else "不达标：" + "；".join(reasons)


def main() -> None:
    cfg0 = naked_config(load_config())
    out = ROOT / "outputs_naked"
    out.mkdir(parents=True, exist_ok=True)
    cache = {}
    payload = {"order": ORDER, "results": {}, "stopped_early": False}
    lines = ["# 裸 K 组合挖掘", "", "规则见 `PRE_REGISTER_NAKED.md`。", ""]

    # Direction study uses BTC daily from first prepare.
    base_pack = prepare(cfg0, 1, True)
    cache[(1, True)] = base_pack
    pooled = direction_study(cfg0, base_pack[5])
    payload["direction_study"] = pooled
    lines += ["## 方向层", "", "| 区间 | 方向 | 窗口 | 样本数 | 顺方向平均收益 |", "|---|---|---|---:|---:|"]
    for row in pooled:
        mean = "NA" if row["mean_signed"] is None else f"{100 * row['mean_signed']:.2f}%"
        lines.append(f"| {row['sample']} | {row['regime']} | {row['horizon']} | {row['n']} | {mean} |")
    lines += ["", "## 组合结果", "", "| 组合 | 交易次数 | 样本内 | 样本外 | 全样本 | 全样本收益率 | 判定 |", "|---|---:|---:|---:|---:|---:|---|"]

    for name in ORDER:
        bar_hours = 4 if name == "C5" else 1
        require_btc = name != "C6"
        key = (bar_hours, require_btc)
        if key not in cache:
            cache[key] = prepare(cfg0, bar_hours, require_btc)
        hourly, funding, master, pocket, _raw, _btc = cache[key]
        cfg = copy.deepcopy(cfg0)
        cfg["strategy"]["exit_on_swing_break"] = name == "C2"
        signals = signals_for(name, hourly, funding)
        print(name, "signals", sum(len(v) for v in signals.values()))
        trades, equity = run_backtest(hourly, funding, master, cfg, hypothesis="C1", signal_override=signals, pocket_src=pocket)
        summary = summarize(trades, equity, cfg)
        bsig = random_direction_signals(signals, cfg["seed"])
        # random_direction keeps tuple tail if we only rewrite side; check implementation.
        b_trades, b_equity = run_backtest(hourly, funding, master, cfg, hypothesis="C1", signal_override=bsig, pocket_src=pocket)
        b_summary = summarize(b_trades, b_equity, cfg)
        verdict = judge(summary, b_summary, trades)
        dest = out / name
        dest.mkdir(parents=True, exist_ok=True)
        trades.to_csv(dest / "trades.csv", index=False)
        equity.to_csv(dest / "equity.csv", index=False)
        payload["results"][name] = {"summary": summary, "baseline": b_summary, "verdict": verdict, "signals": sum(len(v) for v in signals.values())}
        lines.append(
            f"| {name} | {summary['full']['trades']} | {summary['in_sample']['net_pnl']:.2f} | {summary['out_of_sample']['net_pnl']:.2f} | "
            f"{summary['full']['net_pnl']:.2f} | {100 * summary['full']['return_pct']:.2f}% | {verdict} |"
        )
        print(name, summary["full"]["trades"], round(summary["full"]["net_pnl"], 2), verdict)
        if verdict == "达标":
            payload["stopped_early"] = True
            payload["winner"] = name
            break

    if payload.get("winner"):
        payload["batch_verdict"] = f"{payload['winner']} 达到预注册门槛，停止继续换组合。"
    else:
        payload["batch_verdict"] = "本批 C1 到 C8 全部不达标。停止，不追加新组合。"
    lines += ["", "## 本批结论", "", payload["batch_verdict"], ""]
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(payload["batch_verdict"])


if __name__ == "__main__":
    main()
