#!/usr/bin/env python3
"""Run pre-registered UM futures research backtests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import yaml

from src.data import prepare_universe, write_quality_report, load_config, add_hourly_features, attach_daily_direction, build_daily_from_hourly, load_symbol_klines
from src.engine import generate_signals, random_direction_signals, random_entry_signals, run_backtest
from src.metrics import split_bounds, summarize

ROOT = Path(__file__).resolve().parent


def _rebuild_hourly(cfg: dict, hourly_raw_cache: dict) -> dict:
    """Rebuild features after a neighborhood parameter change."""
    bench = cfg["data"]["benchmark"]
    btc_hourly = hourly_raw_cache[bench]
    btc_daily = build_daily_from_hourly(btc_hourly)
    btc_dir = attach_daily_direction(btc_hourly[["open_time"]].copy(), btc_daily, cfg, prefix="btc_")[
        ["open_time", "btc_direction"]
    ]
    out = {}
    for symbol in cfg["data"]["trade_symbols"]:
        kl = hourly_raw_cache[symbol]
        if kl.empty:
            out[symbol] = kl
            continue
        feat = add_hourly_features(kl, cfg)
        daily = build_daily_from_hourly(kl)
        feat = attach_daily_direction(feat, daily, cfg, prefix="")
        feat = feat.merge(btc_dir, on="open_time", how="left")
        feat["btc_direction"] = feat["btc_direction"].fillna(0).astype(int)
        out[symbol] = feat
    return out


def _save_run(out_dir: Path, name: str, trades: pd.DataFrame, equity: pd.DataFrame, summary: dict) -> None:
    dest = out_dir / name
    dest.mkdir(parents=True, exist_ok=True)
    trades.to_csv(dest / "trades.csv", index=False)
    equity.to_csv(dest / "equity.csv", index=False)
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _fmt_pct(x):
    return "NA" if x is None else f"{100 * x:.2f}%"


def _fmt_num(x, nd=2):
    return "NA" if x is None else f"{x:.{nd}f}"


def write_summary_md(path: Path, payload: dict, cfg: dict) -> None:
    h1 = payload["H1"]
    lines = []
    if h1["insufficient_full"] or h1["insufficient_oos"]:
        lines.append("样本不足，结论不可靠")
        lines.append("")
    lines += [
        "# 回测摘要",
        "",
        "主判定只看预注册假设 H1。H2 / H3 与随机基线是对照，不用于事后改 H1。",
        "",
        f"- 样本切分点 UTC: {h1['split_utc']}",
        f"- 参数组合总数: {payload['param_combo_count']}",
        f"- 其中主规则固定组合: 1",
        f"- 邻域稳定性检查组合: {payload['neighborhood_count']}",
        f"- 对照假设: H2, H3",
        "",
        "## H1 主结果",
        "",
        "| 区间 | 交易次数 | 胜率 | 平均盈利 | 平均亏损 | 盈亏比 | Profit Factor | 净盈亏 | 收益率 | 最大回撤金额 | 最大回撤比例 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, label in [("in_sample", "样本内"), ("out_of_sample", "样本外"), ("full", "全样本")]:
        s = h1[key]
        lines.append(
            f"| {label} | {s['trades']} | {_fmt_pct(s['win_rate'])} | {_fmt_num(s['avg_win'])} | "
            f"{_fmt_num(s['avg_loss'])} | {_fmt_num(s['payoff'])} | {_fmt_num(s['profit_factor'])} | "
            f"{_fmt_num(s['net_pnl'])} | {_fmt_pct(s['return_pct'])} | {_fmt_num(s['max_dd_amt'])} | "
            f"{_fmt_pct(s['max_dd_pct'])} |"
        )
    lines += ["", "## H1 按品种", "", "| 品种 | 交易次数 | 胜率 | Profit Factor | 净盈亏 |", "|---|---:|---:|---:|---:|"]
    for row in h1["by_symbol"]:
        lines.append(
            f"| {row['symbol']} | {row['trades']} | {_fmt_pct(row['win_rate'])} | {_fmt_num(row['profit_factor'])} | {_fmt_num(row['net_pnl'])} |"
        )
    lines += ["", "## H1 按年份", "", "| 年份 | 交易次数 | 胜率 | Profit Factor | 净盈亏 |", "|---|---:|---:|---:|---:|"]
    for row in h1["by_year"]:
        lines.append(
            f"| {row['year']} | {row['trades']} | {_fmt_pct(row['win_rate'])} | {_fmt_num(row['profit_factor'])} | {_fmt_num(row['net_pnl'])} |"
        )
    lines += ["", "## H1 按方向", "", "| 方向 | 交易次数 | 胜率 | Profit Factor | 净盈亏 |", "|---|---:|---:|---:|---:|"]
    for row in h1["by_side"]:
        lines.append(
            f"| {row['side']} | {row['trades']} | {_fmt_pct(row['win_rate'])} | {_fmt_num(row['profit_factor'])} | {_fmt_num(row['net_pnl'])} |"
        )

    lines += ["", "## 对照", "", "| 名称 | 全样本交易 | 全样本净盈亏 | 样本外交易 | 样本外净盈亏 | 样本外 PF |", "|---|---:|---:|---:|---:|---:|"]
    for name in ["H1", "H2", "H3", "baseline_random_direction", "baseline_random_entry"]:
        s = payload[name]
        lines.append(
            f"| {name} | {s['full']['trades']} | {_fmt_num(s['full']['net_pnl'])} | "
            f"{s['out_of_sample']['trades']} | {_fmt_num(s['out_of_sample']['net_pnl'])} | {_fmt_num(s['out_of_sample']['profit_factor'])} |"
        )

    lines += ["", "## 样本内邻域（不改主规则）", "", "| 变动 | 样本内交易 | 样本内净盈亏 | 样本内 PF |", "|---|---:|---:|---:|"]
    for row in payload["neighborhood"]:
        lines.append(
            f"| {row['label']} | {row['in_sample']['trades']} | {_fmt_num(row['in_sample']['net_pnl'])} | {_fmt_num(row['in_sample']['profit_factor'])} |"
        )

    verdict = payload["verdict"]
    lines += ["", "## 判定", "", verdict, ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    cfg = load_config()
    out_dir = ROOT / cfg["report"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    hourly, funding, master, kq, fq = prepare_universe(cfg)
    write_quality_report(out_dir / "data_quality.md", kq, fq, cfg)
    pd.DataFrame(kq).to_csv(out_dir / "data_quality_klines.csv", index=False)
    pd.DataFrame(fq).to_csv(out_dir / "data_quality_funding.csv", index=False)

    raw_cache = {cfg["data"]["benchmark"]: load_symbol_klines(cfg["data"]["benchmark"], cfg)}
    for symbol in cfg["data"]["trade_symbols"]:
        raw_cache[symbol] = load_symbol_klines(symbol, cfg)

    payload = {}
    h1_signals = generate_signals(hourly, cfg, "H1")

    runs = {
        "H1": ("H1", None),
        "H2": ("H2", None),
        "H3": ("H3", None),
        "baseline_random_direction": ("H1", random_direction_signals(h1_signals, cfg["seed"])),
        "baseline_random_entry": ("H1", random_entry_signals(hourly, h1_signals, cfg["seed"])),
    }
    for name, (hyp, override) in runs.items():
        trades, equity = run_backtest(hourly, funding, master, cfg, hypothesis=hyp, signal_override=override)
        summary = summarize(trades, equity, cfg)
        _save_run(out_dir, name, trades, equity, summary)
        payload[name] = summary
        print(name, "trades", summary["full"]["trades"], "net", round(summary["full"]["net_pnl"], 2), "oos", round(summary["out_of_sample"]["net_pnl"], 2))

    # Canonical outputs required by the task: H1
    h1_dir = out_dir / "H1"
    (out_dir / "trades.csv").write_text((h1_dir / "trades.csv").read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "equity.csv").write_text((h1_dir / "equity.csv").read_text(encoding="utf-8"), encoding="utf-8")

    neighborhood = []
    base = cfg["strategy"]
    variants = []
    for n in (15, 20, 25):
        if n != base["donchian"]:
            variants.append(("donchian", n, f"donchian={n}"))
    for v in (1.2, 1.5, 1.8):
        if v != base["volume_mult"]:
            variants.append(("volume_mult", v, f"volume_mult={v}"))
    for s in (1.2, 1.5, 1.8):
        if s != base["stop_atr"]:
            variants.append(("stop_atr", s, f"stop_atr={s}"))
    # Include the locked center for reference.
    variants.append(("locked", None, "locked_H1"))

    for key, value, label in variants:
        cfg_i = copy.deepcopy(cfg)
        need_rebuild = False
        if key == "donchian":
            cfg_i["strategy"]["donchian"] = int(value)
            cfg_i["strategy"]["volume_ma"] = int(value)
            need_rebuild = True
        elif key == "volume_mult":
            cfg_i["strategy"]["volume_mult"] = float(value)
        elif key == "stop_atr":
            cfg_i["strategy"]["stop_atr"] = float(value)
        hourly_i = _rebuild_hourly(cfg_i, raw_cache) if need_rebuild else hourly
        trades, equity = run_backtest(hourly_i, funding, master, cfg_i, hypothesis="H1")
        summary = summarize(trades, equity, cfg_i)
        neighborhood.append({"label": label, "in_sample": summary["in_sample"], "full": summary["full"]})
        print("neigh", label, "IS net", round(summary["in_sample"]["net_pnl"], 2))

    h1 = payload["H1"]
    b1 = payload["baseline_random_direction"]
    b2 = payload["baseline_random_entry"]
    oos_net = h1["out_of_sample"]["net_pnl"]
    beats = oos_net > b1["out_of_sample"]["net_pnl"] and oos_net > b2["out_of_sample"]["net_pnl"]
    if h1["insufficient_oos"]:
        verdict = "样本外交易次数不足，结论不可靠。H1 不能判定为成立。"
    elif oos_net > 0 and beats:
        verdict = (
            "H1 刚过预注册窄门槛：样本外净期望为正，且优于两条随机基线。"
            "这只说明它比乱做稍好。是否具备稳定预测能力，还要看全样本、样本内、品种分散和成本，不能只看这一条。"
        )
    else:
        verdict = "H1 在预注册判定下不成立：样本外净期望未同时满足为正且优于随机基线。不改规则凑结论。"

    payload["neighborhood"] = neighborhood
    payload["neighborhood_count"] = len(neighborhood)
    payload["param_combo_count"] = 1 + len(neighborhood) + 2
    payload["verdict"] = verdict
    payload["split"] = {
        "start": cfg["data"]["start"],
        "split": split_bounds(cfg)[1].isoformat(),
        "end": cfg["data"]["end"],
        "in_sample_frac": cfg["split"]["in_sample_frac"],
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_summary_md(out_dir / "summary.md", payload, cfg)
    print(verdict)


if __name__ == "__main__":
    main()
