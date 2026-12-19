"""Load archives, quality checks, indicators. No silent fill."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
HOUR_MS = 3_600_000
DAY_MS = 86_400_000


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _read_csvs(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        return pd.DataFrame()
    frames = [pd.read_csv(p) for p in files]
    return pd.concat(frames, ignore_index=True)


def load_symbol_klines(symbol: str, cfg: dict) -> pd.DataFrame:
    folder = ROOT / cfg["data"]["raw_dir"] / "klines" / symbol
    df = _read_csvs(folder)
    if df.empty:
        return df
    start_ms = int(pd.Timestamp(cfg["data"]["start"]).timestamp() * 1000)
    end_ms = int(pd.Timestamp(cfg["data"]["end"]).timestamp() * 1000)
    df = df[(df["open_time"] >= start_ms) & (df["open_time"] < end_ms)].copy()
    df = df.sort_values("open_time")
    return df.reset_index(drop=True)


def load_symbol_funding(symbol: str, cfg: dict) -> pd.DataFrame:
    folder = ROOT / cfg["data"]["raw_dir"] / "funding" / symbol
    df = _read_csvs(folder)
    if df.empty:
        return df
    start_ms = int(pd.Timestamp(cfg["data"]["start"]).timestamp() * 1000)
    end_ms = int(pd.Timestamp(cfg["data"]["end"]).timestamp() * 1000)
    df = df[(df["calc_time"] >= start_ms) & (df["calc_time"] < end_ms)].copy()
    df = df.sort_values("calc_time")
    return df.reset_index(drop=True)


def quality_for_klines(symbol: str, df: pd.DataFrame) -> dict:
    rec = {
        "symbol": symbol,
        "rows": int(len(df)),
        "first": None,
        "last": None,
        "duplicate_timestamps": 0,
        "gap_count": 0,
        "missing_bars": 0,
        "zero_volume": 0,
        "ohlc_invalid": 0,
        "listed": False,
    }
    if df.empty:
        return rec
    rec["listed"] = True
    rec["first"] = pd.to_datetime(df["open_time"].iloc[0], unit="ms", utc=True).isoformat()
    rec["last"] = pd.to_datetime(df["open_time"].iloc[-1], unit="ms", utc=True).isoformat()
    rec["duplicate_timestamps"] = int(df["open_time"].duplicated().sum())
    times = df["open_time"].drop_duplicates().to_numpy()
    if len(times) >= 2:
        delta = np.diff(times)
        gaps = delta[delta > HOUR_MS]
        rec["gap_count"] = int(len(gaps))
        rec["missing_bars"] = int(((gaps // HOUR_MS) - 1).sum()) if len(gaps) else 0
    rec["zero_volume"] = int((df["volume"] == 0).sum())
    invalid = (
        (df["high"] < df["low"])
        | (df["high"] < df["open"])
        | (df["high"] < df["close"])
        | (df["low"] > df["open"])
        | (df["low"] > df["close"])
        | df[["open", "high", "low", "close"]].isna().any(axis=1)
    )
    rec["ohlc_invalid"] = int(invalid.sum())
    return rec


def quality_for_funding(symbol: str, df: pd.DataFrame) -> dict:
    rec = {
        "symbol": symbol,
        "rows": int(len(df)),
        "duplicate_timestamps": 0,
        "gap_count": 0,
        "missing_prints": 0,
    }
    if df.empty:
        return rec
    rec["duplicate_timestamps"] = int(df["calc_time"].duplicated().sum())
    times = df["calc_time"].drop_duplicates().to_numpy()
    eight = 8 * HOUR_MS
    if len(times) >= 2:
        delta = np.diff(times)
        # Allow 1s jitter already snapped; gap if > 8h + 1h.
        gaps = delta[delta > eight + HOUR_MS]
        rec["gap_count"] = int(len(gaps))
        rec["missing_prints"] = int(((gaps // eight) - 1).sum()) if len(gaps) else 0
    return rec


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


def wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def build_daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    if hourly.empty:
        return hourly
    tmp = hourly.copy()
    tmp["dt"] = pd.to_datetime(tmp["open_time"], unit="ms", utc=True)
    tmp["day"] = tmp["dt"].dt.floor("D")
    grouped = tmp.groupby("day", sort=True)
    daily = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        bars=("open_time", "count"),
        first_open=("open_time", "min"),
        last_open=("open_time", "max"),
    ).reset_index()
    # A UTC day is complete only with 24 hourly bars and covering 00:00 and 23:00.
    daily["complete"] = (
        (daily["bars"] == 24)
        & (daily["first_open"] == (daily["day"].astype("int64") // 10**6))
        & (daily["last_open"] == (daily["day"].astype("int64") // 10**6 + 23 * HOUR_MS))
    )
    return daily


def add_hourly_features(hourly: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    st = cfg["strategy"]
    df = hourly.copy()
    df["ema20"] = ema(df["close"], st["pullback_ema"])
    df["atr"] = wilder_atr(df["high"], df["low"], df["close"], st["atr_period"])
    df["donchian_high"] = df["high"].shift(1).rolling(st["donchian"], min_periods=st["donchian"]).max()
    df["donchian_low"] = df["low"].shift(1).rolling(st["donchian"], min_periods=st["donchian"]).min()
    df["vol_ma"] = df["volume"].shift(1).rolling(st["volume_ma"], min_periods=st["volume_ma"]).mean()
    df["vol_ratio"] = df["volume"] / df["vol_ma"]
    # Window must be contiguous bars; otherwise features stay unusable.
    bar_ms = int(df["open_time"].diff().median()) if len(df) > 2 else HOUR_MS
    expected = df["open_time"] - df["open_time"].shift(st["donchian"])
    contiguous = expected == st["donchian"] * bar_ms
    df.loc[~contiguous, ["donchian_high", "donchian_low", "vol_ma", "vol_ratio"]] = np.nan
    df["prev_close"] = df["close"].shift(1)
    df["prev_ema20"] = df["ema20"].shift(1)
    df["prev_low"] = df["low"].shift(1)
    df["prev_high"] = df["high"].shift(1)
    sma = df["close"].rolling(20, min_periods=20).mean()
    std = df["close"].rolling(20, min_periods=20).std()
    df["zscore"] = (df["close"] - sma) / std.replace(0, np.nan)
    df["prev_zscore"] = df["zscore"].shift(1)
    bar_ms = int(df["open_time"].diff().median()) if len(df) > 2 else HOUR_MS
    expected_z = df["open_time"] - df["open_time"].shift(20)
    df.loc[expected_z != 20 * bar_ms, ["zscore", "prev_zscore"]] = np.nan
    return df


def resample_complete_bars(hourly: pd.DataFrame, hours: int) -> pd.DataFrame:
    if hourly.empty:
        return hourly
    tmp = hourly.copy()
    tmp["dt"] = pd.to_datetime(tmp["open_time"], unit="ms", utc=True)
    tmp["bucket"] = tmp["dt"].dt.floor(f"{hours}h")
    grouped = tmp.groupby("bucket", sort=True)
    out = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        bars=("open_time", "count"),
        first_open=("open_time", "min"),
        last_close=("close_time", "max"),
    ).reset_index()
    out = out[out["bars"] == hours].copy()
    out["open_time"] = out["first_open"].astype("int64")
    out["close_time"] = out["last_close"].astype("int64")
    return out[["open_time", "open", "high", "low", "close", "volume", "close_time"]].reset_index(drop=True)


def label_daily_regime(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    st = cfg["strategy"]
    look = int(st.get("regime_lookback", 20))
    d = daily.copy()
    d["ema_fast"] = ema(d["close"], st["ema_fast"])
    d["ema_slow"] = ema(d["close"], st["ema_slow"])
    d["hh"] = d["high"].rolling(look, min_periods=look).max()
    d["ll"] = d["low"].rolling(look, min_periods=look).min()
    d["hh_prev"] = d["hh"].shift(look)
    d["ll_prev"] = d["ll"].shift(look)
    long_ok = (
        d["complete"]
        & (d["close"] > d["ema_slow"])
        & (d["ema_fast"] > d["ema_slow"])
        & (d["hh"] > d["hh_prev"])
    )
    short_ok = (
        d["complete"]
        & (d["close"] < d["ema_slow"])
        & (d["ema_fast"] < d["ema_slow"])
        & (d["ll"] < d["ll_prev"])
    )
    d["direction"] = 0
    d.loc[long_ok, "direction"] = 1
    d.loc[short_ok, "direction"] = -1
    d["fwd_5"] = d["close"].shift(-5) / d["close"] - 1.0
    d["fwd_20"] = d["close"].shift(-20) / d["close"] - 1.0
    return d


def attach_daily_regime(hourly: pd.DataFrame, daily: pd.DataFrame, cfg: dict, prefix: str = "") -> pd.DataFrame:
    d = label_daily_regime(daily, cfg)
    d["usable_from"] = d["day"] + pd.Timedelta(days=1)
    use = d[["usable_from", "direction", "complete"]].rename(
        columns={"direction": f"{prefix}direction", "complete": f"{prefix}daily_complete"}
    )
    h = hourly.copy()
    h["dt"] = pd.to_datetime(h["open_time"], unit="ms", utc=True)
    h["day"] = h["dt"].dt.floor("D")
    merged = h.merge(use, left_on="day", right_on="usable_from", how="left")
    merged[f"{prefix}direction"] = merged[f"{prefix}direction"].fillna(0).astype(int)
    return merged.drop(columns=["usable_from"])


def label_design_direction(daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = daily.copy()
    d["ema_fast"] = ema(d["close"], 20)
    d["ema_slow"] = ema(d["close"], 50)
    d["ema_slow_prev"] = d["ema_slow"].shift(10)
    d["hh"] = d["high"].rolling(20, min_periods=20).max()
    d["ll"] = d["low"].rolling(20, min_periods=20).min()
    d["hh_prev"] = d["hh"].shift(20)
    d["ll_prev"] = d["ll"].shift(20)
    d["ret_5"] = d["close"] / d["close"].shift(5) - 1.0
    long_ok = (
        d["complete"]
        & (d["close"] > d["ema_slow"])
        & (d["ema_fast"] > d["ema_slow"])
        & (d["ema_slow"] > d["ema_slow_prev"])
        & (d["hh"] > d["hh_prev"])
    )
    short_ok = (
        d["complete"]
        & (d["close"] < d["ema_slow"])
        & (d["ema_fast"] < d["ema_slow"])
        & (d["ema_slow"] < d["ema_slow_prev"])
        & (d["ll"] < d["ll_prev"])
        & (d["ret_5"] < 0)
    )
    d["direction"] = 0
    d.loc[long_ok, "direction"] = 1
    d.loc[short_ok, "direction"] = -1
    d["fwd_5"] = d["close"].shift(-5) / d["close"] - 1.0
    d["fwd_20"] = d["close"].shift(-20) / d["close"] - 1.0
    return d


def attach_design_direction(hourly: pd.DataFrame, daily: pd.DataFrame, btc_daily: pd.DataFrame, require_btc: bool) -> pd.DataFrame:
    own = label_design_direction(daily, {})
    btc = label_design_direction(btc_daily, {})
    own["usable_from"] = own["day"] + pd.Timedelta(days=1)
    btc["usable_from"] = btc["day"] + pd.Timedelta(days=1)
    h = hourly.copy()
    h["dt"] = pd.to_datetime(h["open_time"], unit="ms", utc=True)
    h["day"] = h["dt"].dt.floor("D")
    h = h.merge(own[["usable_from", "direction"]], left_on="day", right_on="usable_from", how="left")
    h = h.drop(columns=["usable_from"])
    h = h.merge(
        btc[["usable_from", "direction"]].rename(columns={"direction": "btc_direction"}),
        left_on="day",
        right_on="usable_from",
        how="left",
    )
    h["direction"] = h["direction"].fillna(0).astype(int)
    h["btc_direction"] = h["btc_direction"].fillna(0).astype(int)
    if require_btc:
        h.loc[h["direction"] != h["btc_direction"], "direction"] = 0
    return h.drop(columns=["usable_from"])


def add_confirmed_swings(df: pd.DataFrame, left: int = 2, right: int = 2) -> pd.DataFrame:
    out = df.copy()
    lows = out["low"].to_numpy()
    highs = out["high"].to_numpy()
    n = len(out)
    swing_low = np.full(n, np.nan)
    swing_high = np.full(n, np.nan)
    last_low = np.nan
    last_high = np.nan
    for i in range(n):
        pivot = i - right
        if pivot >= left:
            left_lows = lows[pivot - left : pivot]
            right_lows = lows[pivot + 1 : pivot + right + 1]
            left_highs = highs[pivot - left : pivot]
            right_highs = highs[pivot + 1 : pivot + right + 1]
            if lows[pivot] < left_lows.min() and lows[pivot] < right_lows.min():
                last_low = lows[pivot]
            if highs[pivot] > left_highs.max() and highs[pivot] > right_highs.max():
                last_high = highs[pivot]
        swing_low[i] = last_low
        swing_high[i] = last_high
    out["swing_low"] = swing_low
    out["swing_high"] = swing_high
    return out


def attach_daily_direction(hourly: pd.DataFrame, daily: pd.DataFrame, cfg: dict, prefix: str = "") -> pd.DataFrame:
    st = cfg["strategy"]
    d = daily.copy()
    d["ema_fast"] = ema(d["close"], st["ema_fast"])
    d["ema_slow"] = ema(d["close"], st["ema_slow"])
    long_ok = d["complete"] & (d["close"] > d["ema_fast"]) & (d["ema_fast"] > d["ema_slow"])
    short_ok = d["complete"] & (d["close"] < d["ema_fast"]) & (d["ema_fast"] < d["ema_slow"])
    d["direction"] = 0
    d.loc[long_ok, "direction"] = 1
    d.loc[short_ok, "direction"] = -1
    # Direction of day D becomes usable only after D has fully closed, i.e. from D+1 00:00.
    d["usable_from"] = d["day"] + pd.Timedelta(days=1)
    use = d[["usable_from", "direction", "complete"]].rename(
        columns={"direction": f"{prefix}direction", "complete": f"{prefix}daily_complete"}
    )
    h = hourly.copy()
    h["dt"] = pd.to_datetime(h["open_time"], unit="ms", utc=True)
    h["day"] = h["dt"].dt.floor("D")
    merged = h.merge(use, left_on="day", right_on="usable_from", how="left")
    merged[f"{prefix}direction"] = merged[f"{prefix}direction"].fillna(0).astype(int)
    return merged.drop(columns=["usable_from"])


def prepare_universe(cfg: dict) -> tuple[dict, dict, pd.DataFrame, list[dict], list[dict]]:
    symbols = list(cfg["data"]["trade_symbols"])
    bench = cfg["data"]["benchmark"]
    kq, fq = [], []
    hourly = {}
    funding = {}
    btc_hourly = load_symbol_klines(bench, cfg)
    kq.append(quality_for_klines(bench, btc_hourly))
    btc_funding = load_symbol_funding(bench, cfg)
    fq.append(quality_for_funding(bench, btc_funding))
    btc_daily = build_daily_from_hourly(btc_hourly)
    btc_dir = attach_daily_direction(
        btc_hourly[["open_time"]].copy(), btc_daily, cfg, prefix="btc_"
    )[["open_time", "btc_direction"]]

    master = None
    for symbol in symbols:
        kl = load_symbol_klines(symbol, cfg)
        kq.append(quality_for_klines(symbol, kl))
        fd = load_symbol_funding(symbol, cfg)
        fq.append(quality_for_funding(symbol, fd))
        funding[symbol] = fd
        if kl.empty:
            hourly[symbol] = kl
            continue
        feat = add_hourly_features(kl, cfg)
        daily = build_daily_from_hourly(kl)
        feat = attach_daily_direction(feat, daily, cfg, prefix="")
        feat = feat.merge(btc_dir, on="open_time", how="left")
        feat["btc_direction"] = feat["btc_direction"].fillna(0).astype(int)
        hourly[symbol] = feat
        idx = feat[["open_time"]].copy()
        master = idx if master is None else master.merge(idx, on="open_time", how="outer")

    if master is None:
        master = btc_hourly[["open_time"]].copy()
    master = master.sort_values("open_time").drop_duplicates().reset_index(drop=True)
    return hourly, funding, master, kq, fq


def write_quality_report(path: Path, kq: list[dict], fq: list[dict], cfg: dict) -> None:
    lines = [
        "# 数据质量",
        "",
        f"- 来源: {cfg['data']['base_url']} USDT-M",
        f"- 区间: {cfg['data']['start']} 至 {cfg['data']['end']} （右开）",
        "- 处理原则: 缺口、重复、零成交量只统计，不填充、不插值。",
        "- 上市前缺失月归档记为未上市，不计入上市后缺口。",
        "",
        "## K 线",
        "",
        "| 品种 | 行数 | 起点 UTC | 终点 UTC | 重复时间戳 | 缺口段数 | 缺失根数 | 零成交量 | OHLC异常 |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for rec in kq:
        lines.append(
            f"| {rec['symbol']} | {rec['rows']} | {rec['first'] or '-'} | {rec['last'] or '-'} | "
            f"{rec['duplicate_timestamps']} | {rec['gap_count']} | {rec['missing_bars']} | "
            f"{rec['zero_volume']} | {rec['ohlc_invalid']} |"
        )
    lines += [
        "",
        "## 资金费",
        "",
        "| 品种 | 行数 | 重复时间戳 | 缺口段数 | 缺失结算次数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for rec in fq:
        lines.append(
            f"| {rec['symbol']} | {rec['rows']} | {rec['duplicate_timestamps']} | "
            f"{rec['gap_count']} | {rec['missing_prints']} |"
        )
    lines += [
        "",
        "## 清洗记录",
        "",
        "- 资金费 `calc_time` 的毫秒抖动四舍五入到秒，不改费率。",
        "- 日线仅在该 UTC 日拥有完整 24 根 1h 时视为收盘完成。",
        "- 指标窗口若跨越小时缺口，该根不产生信号。",
        "- 未做价格或成交量填充。",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
