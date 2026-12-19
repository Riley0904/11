#!/usr/bin/env python3
"""Run pre-registered M1-M4 mining batch with pocket take-profit."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd

from src.data import (
    add_hourly_features,
    attach_daily_regime,
    build_daily_from_hourly,
    load_config,
    load_symbol_funding,
    load_symbol_klines,
    resample_complete_bars,
)
from src.engine import generate_signals, random_direction_signals, run_backtest
from src.metrics import summarize

ROOT = Path(__file__).resolve().parent


def mine_config(base: dict) -> dict:
    cfg = copy.deepcopy(base)
    cfg["strategy"]["use_take"] = True
    cfg["strategy"]["take_mode"] = "pocket"
    cfg["strategy"]["pocket_lookback"] = 8
    cfg["strategy"]["pocket_min_bps"] = 50.0
    cfg["strategy"]["pocket_lift_atr"] = 0.5
    cfg["strategy"]["pocket_floor_atr"] = 1.0
    cfg["strategy"]["max_hold_bars"] = 0
    cfg["strategy"]["regime_lookback"] = 20
    cfg["report"]["output_dir"] = "outputs_mine"
    return cfg


def prepare_frames(cfg: dict, bar_hours: int):
    hourly = {}
    funding = {}
    pocket_src = {}
    master = None
    for symbol in cfg["data"]["trade_symbols"]:
        kl = load_symbol_klines(symbol, cfg)
        funding[symbol] = load_symbol_funding(symbol, cfg)
        if kl.empty:
            hourly[symbol] = kl
            pocket_src[symbol] = []
            continue
        pocket_src[symbol] = [
            (int(r.close_time), float(r.high), float(r.low)) for r in kl.itertuples(index=False)
        ]
        bars = kl if bar_hours == 1 else resample_complete_bars(kl, bar_hours)
        feat = add_hourly_features(bars, cfg)
        feat = attach_daily_regime(feat, build_daily_from_hourly(kl), cfg, prefix="")
        hourly[symbol] = feat
        idx = feat[["open_time"]].copy()
        master = idx if master is None else master.merge(idx, on="open_time", how="outer")
    master = master.sort_values("open_time").drop_duplicates().reset_index(drop=True)
    return hourly, funding, master, pocket_src


def style_for(name: str) -> dict:
    if name == "M1":
        return {"exit_style": "fade", "exit_on_ema_cross": False}
    if name == "M2":
        return {"exit_style": "trend", "exit_on_ema_cross": True}
    if name == "M3":
        return {"exit_style": "auto", "exit_on_ema_cross": True}
    if name == "M4":
        return {"exit_style": "trend", "exit_on_ema_cross": True}
    raise ValueError(name)


def concentrated(trades: pd.DataFrame, net: float, split: str, sample: str) -> bool:
    if trades is None or trades.empty or net <= 0:
        return False
    part = trades
    if sample == "oos":
        part = trades[pd.to_datetime(trades["fill_time"], utc=True) >= pd.Timestamp(split)]
    if part.empty:
        return False
    return bool(part.groupby("symbol")["net_pnl"].sum().max() > net)


def judge(summary: dict, baseline: dict, trades: pd.DataFrame) -> str:
    if summary["insufficient_oos"] or summary["insufficient_full"]:
        return "样本不足，结论不可靠。"
    oos = summary["out_of_sample"]["net_pnl"]
    reasons = []
    if oos <= 0:
        reasons.append("样本外净盈亏不为正")
    if oos <= baseline["out_of_sample"]["net_pnl"]:
        reasons.append("样本外未优于随机方向")
    if summary["in_sample"]["net_pnl"] <= 0:
        reasons.append("样本内净盈亏不为正")
    if summary["full"]["net_pnl"] <= 0:
        reasons.append("全样本净盈亏不为正")
    if concentrated(trades, summary["full"]["net_pnl"], summary["split_utc"], "full") or concentrated(
        trades, oos, summary["split_utc"], "oos"
    ):
        reasons.append("利润依赖单一品种")
    if not reasons:
        return "达到本批预注册门槛。"
    return "不达标：" + "；".join(reasons) + "。"


def fmt(x, pct=False):
    if x is None:
        return "NA"
    return f"{100 * x:.2f}%" if pct else f"{x:.2f}"


def main() -> None:
    cfg0 = mine_config(load_config())
    out_dir = ROOT / cfg0["report"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    frames_1h = prepare_frames(cfg0, 1)
    frames_4h = prepare_frames(cfg0, 4)

    payload = {"param_combo_count": 8, "results": {}}
    lines = [
        "# 换组合挖掘摘要",
        "",
        "规则见 `PRE_REGISTER_MINE.md`。本批止盈统一为口袋止盈。参数事先固定。",
        "",
        "| 组合 | 样本内净盈亏 | 样本外净盈亏 | 全样本净盈亏 | 全样本收益率 | 交易次数 | 随机方向样本外 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for name in ("M1", "M2", "M3", "M4"):
        cfg = copy.deepcopy(cfg0)
        cfg["strategy"].update(style_for(name))
        hourly, funding, master, pocket_src = frames_4h if name == "M4" else frames_1h
        signals = generate_signals(hourly, cfg, name)
        print(name, "signals", sum(len(v) for v in signals.values()))
        trades, equity = run_backtest(
            hourly, funding, master, cfg, hypothesis=name, pocket_src=pocket_src
        )
        summary = summarize(trades, equity, cfg)
        base_sig = random_direction_signals(signals, cfg["seed"])
        b_trades, b_equity = run_backtest(
            hourly,
            funding,
            master,
            cfg,
            hypothesis=name,
            signal_override=base_sig,
            pocket_src=pocket_src,
        )
        b_summary = summarize(b_trades, b_equity, cfg)
        verdict = judge(summary, b_summary, trades)
        dest = out_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        trades.to_csv(dest / "trades.csv", index=False)
        equity.to_csv(dest / "equity.csv", index=False)
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        payload["results"][name] = {"summary": summary, "baseline": b_summary, "verdict": verdict}
        lines.append(
            f"| {name} | {fmt(summary['in_sample']['net_pnl'])} | {fmt(summary['out_of_sample']['net_pnl'])} | "
            f"{fmt(summary['full']['net_pnl'])} | {fmt(summary['full']['return_pct'], pct=True)} | "
            f"{summary['full']['trades']} | {fmt(b_summary['out_of_sample']['net_pnl'])} | {verdict} |"
        )
        print(name, "net", round(summary["full"]["net_pnl"], 2), "oos", round(summary["out_of_sample"]["net_pnl"], 2), verdict)

    passed = [k for k, v in payload["results"].items() if v["verdict"].startswith("达到")]
    payload["passed"] = passed
    payload["batch_verdict"] = (
        "本批有组合达到预注册门槛：" + "、".join(passed)
        if passed
        else "本批 4 个组合全部不达标。不在这批结果上改规则。"
    )
    lines += ["", "## 本批结论", "", payload["batch_verdict"], ""]
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(payload["batch_verdict"])


if __name__ == "__main__":
    main()
