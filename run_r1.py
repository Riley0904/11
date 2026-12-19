#!/usr/bin/env python3
"""Run pre-registered R1: regime first, then pullback continuation."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    add_hourly_features,
    attach_daily_regime,
    build_daily_from_hourly,
    label_daily_regime,
    load_config,
    load_symbol_funding,
    load_symbol_klines,
)
from src.engine import generate_signals, random_direction_signals, random_entry_signals, run_backtest
from src.metrics import split_bounds, summarize

ROOT = Path(__file__).resolve().parent


def r1_config(base: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["strategy"]["name"] = "R1"
    cfg["strategy"]["use_take"] = False
    cfg["strategy"]["max_hold_bars"] = 0
    cfg["strategy"]["exit_on_ema_cross"] = True
    cfg["strategy"]["regime_lookback"] = 20
    cfg["report"]["output_dir"] = "outputs_r1"
    return cfg


def prepare_r1(cfg: dict):
    hourly = {}
    funding = {}
    master = None
    daily_map = {}
    for symbol in list(cfg["data"]["trade_symbols"]) + [cfg["data"]["benchmark"]]:
        kl = load_symbol_klines(symbol, cfg)
        daily_map[symbol] = label_daily_regime(build_daily_from_hourly(kl), cfg) if not kl.empty else pd.DataFrame()
        if symbol == cfg["data"]["benchmark"]:
            continue
        funding[symbol] = load_symbol_funding(symbol, cfg)
        if kl.empty:
            hourly[symbol] = kl
            continue
        feat = add_hourly_features(kl, cfg)
        feat = attach_daily_regime(feat, build_daily_from_hourly(kl), cfg, prefix="")
        hourly[symbol] = feat
        idx = feat[["open_time"]].copy()
        master = idx if master is None else master.merge(idx, on="open_time", how="outer")
    master = master.sort_values("open_time").drop_duplicates().reset_index(drop=True)
    return hourly, funding, master, daily_map


def regime_study(daily_map: dict, cfg: dict) -> dict:
    start, split, end = split_bounds(cfg)
    rows = []
    for symbol, daily in daily_map.items():
        if daily is None or daily.empty:
            continue
        d = daily.copy()
        d = d[(d["day"] >= start) & (d["day"] < end) & d["complete"]]
        for sample, mask in (
            ("in_sample", d["day"] < split),
            ("out_of_sample", d["day"] >= split),
            ("full", pd.Series(True, index=d.index)),
        ):
            sub = d[mask]
            for regime, name in ((1, "long"), (-1, "short"), (0, "flat")):
                part = sub[sub["direction"] == regime]
                for horizon in ("fwd_5", "fwd_20"):
                    vals = part[horizon].dropna()
                    signed = vals if regime >= 0 else -vals
                    if regime == 0:
                        signed = vals
                    rows.append(
                        {
                            "symbol": symbol,
                            "sample": sample,
                            "regime": name,
                            "horizon": horizon,
                            "n": int(len(vals)),
                            "mean_raw": float(vals.mean()) if len(vals) else None,
                            "mean_signed": float(signed.mean()) if len(signed) else None,
                            "hit_rate": float((signed > 0).mean()) if len(signed) else None,
                        }
                    )
    frame = pd.DataFrame(rows)
    pooled = []
    for sample in ("in_sample", "out_of_sample", "full"):
        for regime in ("long", "short", "flat"):
            for horizon in ("fwd_5", "fwd_20"):
                part = frame[
                    (frame["sample"] == sample)
                    & (frame["regime"] == regime)
                    & (frame["horizon"] == horizon)
                    & (frame["symbol"] != cfg["data"]["benchmark"])
                ]
                # Recompute pooled mean from symbol means weighted by n.
                n = int(part["n"].sum())
                if n == 0:
                    mean_signed = None
                else:
                    mean_signed = float((part["mean_signed"] * part["n"]).sum() / n)
                pooled.append(
                    {
                        "sample": sample,
                        "regime": regime,
                        "horizon": horizon,
                        "n": n,
                        "mean_signed": mean_signed,
                    }
                )
    return {"by_symbol": rows, "pooled": pooled}


def _fmt_pct(x):
    return "NA" if x is None else f"{100 * x:.2f}%"


def _fmt_num(x, nd=2):
    return "NA" if x is None else f"{x:.{nd}f}"


def write_summary(path: Path, payload: dict) -> None:
    r1 = payload["R1"]
    lines = []
    if r1["insufficient_full"] or r1["insufficient_oos"]:
        lines += ["样本不足，结论不可靠", ""]
    lines += [
        "# R1 回测摘要",
        "",
        "规则见 PRE_REGISTER_R1.md。参数事先固定，样本外只评估一次。",
        "",
        f"- 样本切分点 UTC: {r1['split_utc']}",
        f"- 参数组合总数: {payload['param_combo_count']}",
        "",
        "## 行情状态区分度（交易池，不含 BTC）",
        "",
        "| 区间 | 状态 | 窗口 | 样本数 | 顺状态平均收益 |",
        "|---|---|---|---:|---:|",
    ]
    for row in payload["regime"]["pooled"]:
        lines.append(
            f"| {row['sample']} | {row['regime']} | {row['horizon']} | {row['n']} | {_fmt_pct(row['mean_signed'])} |"
        )
    lines += [
        "",
        "## R1 主结果",
        "",
        "| 区间 | 交易次数 | 胜率 | 平均盈利 | 平均亏损 | 盈亏比 | Profit Factor | 净盈亏 | 收益率 | 最大回撤金额 | 最大回撤比例 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [("in_sample", "样本内"), ("out_of_sample", "样本外"), ("full", "全样本")]:
        s = r1[key]
        lines.append(
            f"| {label} | {s['trades']} | {_fmt_pct(s['win_rate'])} | {_fmt_num(s['avg_win'])} | "
            f"{_fmt_num(s['avg_loss'])} | {_fmt_num(s['payoff'])} | {_fmt_num(s['profit_factor'])} | "
            f"{_fmt_num(s['net_pnl'])} | {_fmt_pct(s['return_pct'])} | {_fmt_num(s['max_dd_amt'])} | "
            f"{_fmt_pct(s['max_dd_pct'])} |"
        )
    lines += ["", "## 按品种", "", "| 品种 | 交易次数 | 胜率 | Profit Factor | 净盈亏 |", "|---|---:|---:|---:|---:|"]
    for row in r1["by_symbol"]:
        lines.append(
            f"| {row['symbol']} | {row['trades']} | {_fmt_pct(row['win_rate'])} | {_fmt_num(row['profit_factor'])} | {_fmt_num(row['net_pnl'])} |"
        )
    lines += ["", "## 按年份", "", "| 年份 | 交易次数 | 胜率 | Profit Factor | 净盈亏 |", "|---|---:|---:|---:|---:|"]
    for row in r1["by_year"]:
        lines.append(
            f"| {row['year']} | {row['trades']} | {_fmt_pct(row['win_rate'])} | {_fmt_num(row['profit_factor'])} | {_fmt_num(row['net_pnl'])} |"
        )
    lines += ["", "## 按方向", "", "| 方向 | 交易次数 | 胜率 | Profit Factor | 净盈亏 |", "|---|---:|---:|---:|---:|"]
    for row in r1["by_side"]:
        lines.append(
            f"| {row['side']} | {row['trades']} | {_fmt_pct(row['win_rate'])} | {_fmt_num(row['profit_factor'])} | {_fmt_num(row['net_pnl'])} |"
        )
    lines += ["", "## 对照", "", "| 名称 | 全样本净盈亏 | 样本外净盈亏 | 样本外 PF |", "|---|---:|---:|---:|"]
    for name in ["R1", "baseline_random_direction", "baseline_random_entry"]:
        s = payload[name]
        lines.append(
            f"| {name} | {_fmt_num(s['full']['net_pnl'])} | {_fmt_num(s['out_of_sample']['net_pnl'])} | {_fmt_num(s['out_of_sample']['profit_factor'])} |"
        )
    lines += ["", "## 判定", "", payload["verdict"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def judge(r1: dict, b1: dict, b2: dict, trades: pd.DataFrame) -> str:
    if r1["insufficient_oos"] or r1["insufficient_full"]:
        return "样本不足，结论不可靠。R1 不能判定为达标。"
    oos = r1["out_of_sample"]["net_pnl"]
    beats = oos > b1["out_of_sample"]["net_pnl"] and oos > b2["out_of_sample"]["net_pnl"]
    full_ok = r1["full"]["net_pnl"] > 0
    is_ok = r1["in_sample"]["net_pnl"] > 0
    concentrated = False
    if trades is not None and not trades.empty:
        by = trades.groupby("symbol")["net_pnl"].sum()
        if r1["full"]["net_pnl"] > 0 and by.max() > r1["full"]["net_pnl"]:
            concentrated = True
        oos_tr = trades[pd.to_datetime(trades["fill_time"], utc=True) >= pd.Timestamp(r1["split_utc"])]
        if oos > 0 and not oos_tr.empty:
            oos_by = oos_tr.groupby("symbol")["net_pnl"].sum()
            if oos_by.max() > oos:
                concentrated = True
    if oos > 0 and beats and full_ok and is_ok and not concentrated:
        return "R1 达到预注册门槛：样本内外和全样本净盈亏为正，样本外优于随机基线，且利润不靠单一品种。"
    reasons = []
    if oos <= 0:
        reasons.append("样本外净盈亏不为正")
    if not beats:
        reasons.append("样本外未同时优于两条随机基线")
    if not is_ok:
        reasons.append("样本内净盈亏不为正")
    if not full_ok:
        reasons.append("全样本净盈亏不为正")
    if concentrated:
        reasons.append("利润依赖单一品种")
    return "R1 不达标：" + "；".join(reasons) + "。不改规则凑结论。"


def main() -> None:
    cfg = r1_config(load_config())
    out_dir = ROOT / cfg["report"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    hourly, funding, master, daily_map = prepare_r1(cfg)
    regime = regime_study(daily_map, cfg)
    (out_dir / "regime_study.json").write_text(json.dumps(regime, indent=2, ensure_ascii=False), encoding="utf-8")

    signals = generate_signals(hourly, cfg, "R1")
    for symbol, mapping in signals.items():
        signals[symbol] = {t: (side, atr, 1.0) for t, (side, atr, _vol) in mapping.items()}
    print("R1 signals", sum(len(v) for v in signals.values()))

    payload = {"regime": regime, "param_combo_count": 1}
    runs = {
        "R1": None,
        "baseline_random_direction": random_direction_signals(signals, cfg["seed"]),
        "baseline_random_entry": random_entry_signals(hourly, signals, cfg["seed"]),
    }
    trades_r1 = None
    for name, override in runs.items():
        trades, equity = run_backtest(hourly, funding, master, cfg, hypothesis="R1", signal_override=override)
        summary = summarize(trades, equity, cfg)
        dest = out_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        trades.to_csv(dest / "trades.csv", index=False)
        equity.to_csv(dest / "equity.csv", index=False)
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        payload[name] = summary
        if name == "R1":
            trades_r1 = trades
            trades.to_csv(out_dir / "trades.csv", index=False)
            equity.to_csv(out_dir / "equity.csv", index=False)
        print(name, "trades", summary["full"]["trades"], "net", round(summary["full"]["net_pnl"], 2), "oos", round(summary["out_of_sample"]["net_pnl"], 2))

    payload["verdict"] = judge(payload["R1"], payload["baseline_random_direction"], payload["baseline_random_entry"], trades_r1)
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary(out_dir / "summary.md", payload)
    print(payload["verdict"])


if __name__ == "__main__":
    main()
