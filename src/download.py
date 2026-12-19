#!/usr/bin/env python3
"""Download Binance USDT-M monthly klines and fundingRate archives."""

from __future__ import annotations

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def month_range(start: str, end: str) -> list[tuple[int, int]]:
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) - pd.Timedelta(days=1)
    months = []
    y, m = s.year, s.month
    while (y, m) <= (e.year, e.month):
        months.append((y, m))
        m += 1
        if m == 13:
            y += 1
            m = 1
    return months


def fetch_zip_csv(url: str) -> bytes | None:
    req = Request(url, headers={"User-Agent": "research-backtest/1.0"})
    try:
        with urlopen(req, timeout=60) as resp:
            return resp.read()
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise
    except URLError:
        raise


def read_zip_csv(blob: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            raw = fh.read()
    text = raw.decode("utf-8")
    first = text.splitlines()[0]
    header = 0 if first.lower().startswith("open_time") or first.lower().startswith("calc_time") else None
    return pd.read_csv(io.BytesIO(raw), header=header)


def kline_url(base: str, market: str, symbol: str, interval: str, year: int, month: int) -> str:
    stamp = f"{year:04d}-{month:02d}"
    return (
        f"{base}/data/{market}/monthly/klines/{symbol}/{interval}/"
        f"{symbol}-{interval}-{stamp}.zip"
    )


def funding_url(base: str, market: str, symbol: str, year: int, month: int) -> str:
    stamp = f"{year:04d}-{month:02d}"
    return (
        f"{base}/data/{market}/monthly/fundingRate/{symbol}/"
        f"{symbol}-fundingRate-{stamp}.zip"
    )


def normalize_klines(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time",
        "quote_volume",
        "count",
        "taker_buy_volume",
        "taker_buy_quote_volume",
        "ignore",
    ]
    if list(df.columns[:6]) != cols[:6]:
        df = df.copy()
        df.columns = cols[: len(df.columns)]
    out = df[cols[:8]].copy()
    for c in ["open_time", "close_time"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("int64")
    for c in ["open", "high", "low", "close", "volume", "quote_volume"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def normalize_funding(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["calc_time", "funding_interval_hours", "last_funding_rate"]
    if list(df.columns[:3]) != cols:
        df = df.copy()
        df.columns = cols[: len(df.columns)]
    out = df[cols].copy()
    out["calc_time"] = pd.to_numeric(out["calc_time"], errors="coerce").astype("int64")
    out["funding_interval_hours"] = pd.to_numeric(out["funding_interval_hours"], errors="coerce")
    out["last_funding_rate"] = pd.to_numeric(out["last_funding_rate"], errors="coerce")
    # Snap millisecond jitter to the nearest second, then keep exact ms.
    out["calc_time"] = (out["calc_time"] / 1000.0).round().astype("int64") * 1000
    return out


def download_one(kind: str, symbol: str, year: int, month: int, cfg: dict) -> dict:
    base = cfg["data"]["base_url"]
    market = cfg["data"]["market"]
    interval = cfg["data"]["interval"]
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    if kind == "klines":
        url = kline_url(base, market, symbol, interval, year, month)
        dest = raw_dir / "klines" / symbol / f"{symbol}-{interval}-{year:04d}-{month:02d}.csv"
    else:
        url = funding_url(base, market, symbol, year, month)
        dest = raw_dir / "funding" / symbol / f"{symbol}-fundingRate-{year:04d}-{month:02d}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return {"kind": kind, "symbol": symbol, "year": year, "month": month, "status": "cached"}
    blob = fetch_zip_csv(url)
    if blob is None:
        return {"kind": kind, "symbol": symbol, "year": year, "month": month, "status": "missing"}
    df = read_zip_csv(blob)
    if kind == "klines":
        df = normalize_klines(df)
    else:
        df = normalize_funding(df)
    df.to_csv(dest, index=False)
    return {"kind": kind, "symbol": symbol, "year": year, "month": month, "status": "ok", "rows": len(df)}


def main() -> None:
    cfg = load_config()
    symbols = list(cfg["data"]["trade_symbols"]) + [cfg["data"]["benchmark"]]
    months = month_range(cfg["data"]["start"], cfg["data"]["end"])
    jobs = []
    for symbol in symbols:
        for year, month in months:
            jobs.append(("klines", symbol, year, month))
            jobs.append(("funding", symbol, year, month))
    results = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(download_one, *job, cfg) for job in jobs]
        for fut in as_completed(futs):
            results.append(fut.result())
    summary = pd.DataFrame(results)
    out = ROOT / cfg["data"]["raw_dir"] / "download_log.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.sort_values(["symbol", "kind", "year", "month"]).to_csv(out, index=False)
    print(summary["status"].value_counts().to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
