"""每日用 Kronos 預測 watchlist.txt 裡的股票，結果寫到 data/<代號>.json。

用法：
  python forecast.py --market TW            # 只跑台股
  python forecast.py --market US            # 只跑美股
  python forecast.py --symbols "2330 NVDA"  # 只跑指定代號
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BACKTEST = DATA / "backtest"
INDEX = "all-stocks.json"

MODEL = "NeoQuasar/Kronos-small"
TOKENIZER = "NeoQuasar/Kronos-Tokenizer-base"
LOOKBACK = 90           # 餵給模型的歷史 K 棒數；用 evaluate.py 比過 90、200、400，90 誤差最小
HORIZON = 10            # 往後預測幾個交易日
SAMPLES = 40            # 抽樣幾條未來路徑，用來算區間與看漲比例
BACK_HORIZON = 5        # 回測看幾個交易日後的方向
BACK_SAMPLES = 8
BACK_WEEKS = 24         # 回測最近幾週
BACK_PER_RUN = 24       # 每次最多補算幾週
COLS = ["open", "high", "low", "close", "volume"]


def read_watchlist() -> list[dict]:
    rows = []
    for line in (ROOT / "watchlist.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            symbol, _, name = line.partition(",")
            symbol = symbol.strip().upper().replace(".", "-")
            rows.append({"symbol": symbol, "name": name.strip() or symbol, "market": market_of(symbol)})
    return rows


def market_of(symbol: str) -> str:
    return "TW" if symbol[:1].isdigit() else "US"


# ---------- 資料 ----------

def download(symbol: str) -> tuple[str, pd.DataFrame]:
    """還原股價日 K。台股先試上市 .TW，再試上櫃 .TWO。"""
    import yfinance as yf

    tickers = [symbol + ".TW", symbol + ".TWO"] if market_of(symbol) == "TW" else [symbol]
    error: Exception | None = None
    for attempt in range(3):
        for ticker in tickers:
            try:
                df = yf.Ticker(ticker).history(period="3y", interval="1d", auto_adjust=True)
                if len(df):
                    return ticker, tidy(df)
            except Exception as e:  # 限流或暫時性錯誤：稍後重試
                error = e
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{symbol}: 抓不到股價 ({error})")


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=str.lower)[COLS].copy()
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["volume"] = df["volume"].fillna(0)
    holes = df.index[df.isna().any(axis=1)]
    if len(holes):
        print("  略過沒有價格的日子：" + ", ".join(d.strftime("%Y-%m-%d") for d in holes[-5:]))
    return df.dropna()


def drop_unfinished(df: pd.DataFrame, market: str, now: datetime | None = None) -> pd.DataFrame:
    """盤中執行時，今天那根 K 棒還沒收，不能拿來預測。"""
    zone, close = ("Asia/Taipei", (13, 45)) if market == "TW" else ("America/New_York", (16, 15))
    local = pd.Timestamp(now or datetime.now(timezone.utc)).tz_convert(zone)
    if df.index[-1].date() == local.date() and (local.hour, local.minute) < close:
        return df.iloc[:-1]
    return df


def next_sessions(last: pd.Timestamp, n: int, market: str) -> pd.DatetimeIndex:
    """last 之後的 n 個交易日（含國定假日）；行事曆不夠長時退回一般工作日。"""
    try:
        import exchange_calendars as xc

        cal = xc.get_calendar("XTAI" if market == "TW" else "XNYS")
        days = cal.sessions_in_range(last + pd.Timedelta(days=1), last + pd.Timedelta(days=n * 3 + 15))
        if len(days) >= n:
            return pd.DatetimeIndex(days[:n]).tz_localize(None)
    except Exception as e:
        print(f"  行事曆無法使用，改用工作日：{e}")
    return pd.bdate_range(last + pd.Timedelta(days=1), periods=n)


# ---------- 模型 ----------

def load_predictor():
    sys.path.insert(0, str(ROOT / "kronos"))
    from model import Kronos, KronosPredictor, KronosTokenizer

    tokenizer = KronosTokenizer.from_pretrained(TOKENIZER).eval()
    model = Kronos.from_pretrained(MODEL).eval()
    return KronosPredictor(model, tokenizer, max_context=512)


def sample_closes(predictor, windows: list[pd.DataFrame], futures: list[pd.DatetimeIndex], samples: int) -> np.ndarray:
    """回傳 (視窗數, samples, 天數) 的收盤價。

    Kronos 的 sample_count 會在內部把路徑平均掉，拿不到分布；
    所以把同一段歷史重複 samples 次、每次只抽 1 條，保留每一條路徑。
    """
    dfs = [w for w in windows for _ in range(samples)]
    xs = [pd.Series(w.index) for w in windows for _ in range(samples)]
    ys = [pd.Series(f) for f in futures for _ in range(samples)]
    out = predictor.predict_batch(dfs, xs, ys, pred_len=len(futures[0]), T=1.0, top_p=0.9, sample_count=1, verbose=False)
    closes = np.stack([o["close"].to_numpy() for o in out])
    return closes.reshape(len(windows), samples, -1)


def forecast(predictor, df: pd.DataFrame, market: str) -> list[list]:
    """每個未來交易日一列：[日期, 低 (10%), 中位數, 高 (90%), 看漲的路徑比例]。"""
    days = next_sessions(df.index[-1], HORIZON, market)
    closes = sample_closes(predictor, [df.iloc[-LOOKBACK:]], [days], SAMPLES)[0]
    last = float(df["close"].iloc[-1])
    lo, mid, hi = np.percentile(closes, [10, 50, 90], axis=0)
    up = (closes > last).mean(axis=0)
    return [[d.strftime("%Y-%m-%d"), money(a), money(b), money(c), round(float(u), 3)] for d, a, b, c, u in zip(days, lo, mid, hi, up)]


def week_ends(df: pd.DataFrame) -> list[int]:
    """每週最後一個交易日的位置（還沒結束的這一週不算）。"""
    week = df.index.to_period("W-SUN")
    return [i for i in range(len(df) - 1) if week[i] != week[i + 1]]


def backtest(predictor, symbol: str, df: pd.DataFrame) -> dict:
    """在過去每週最後一個交易日，只用當時的資料預測 5 個交易日後的方向，再對答案。

    算過的週存在 data/backtest/，之後每次只補新的。
    """
    file = BACKTEST / f"{symbol}.json"
    setting = f"{MODEL} lookback={LOOKBACK} samples={BACK_SAMPLES}"
    saved = json.loads(file.read_text()) if file.exists() else {}
    log = saved.get("weeks", {}) if saved.get("setting") == setting else {}  # 換設定就重算
    ready = [i for i in week_ends(df) if i + BACK_HORIZON < len(df) and i + 1 >= LOOKBACK][-BACK_WEEKS:]
    keys = {i: df.index[i].strftime("%Y-%m-%d") for i in ready}
    todo = [i for i in reversed(ready) if keys[i] not in log][:BACK_PER_RUN]
    if todo:
        windows = [df.iloc[i + 1 - LOOKBACK:i + 1] for i in todo]
        futures = [df.index[i + 1:i + 1 + BACK_HORIZON] for i in todo]
        closes = sample_closes(predictor, windows, futures, BACK_SAMPLES)
        for i, paths in zip(todo, closes):
            base = float(df["close"].iloc[i])
            log[keys[i]] = [round(float(np.median(paths[:, -1])) / base - 1, 5), round(float(df["close"].iloc[i + BACK_HORIZON]) / base - 1, 5)]
    log = {k: log[k] for k in sorted(log) if k in set(keys.values())}
    BACKTEST.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"setting": setting, "weeks": log}, indent=0))
    if not log:
        return {"hits": 0, "n": 0, "days": BACK_HORIZON}
    pred, actual = np.array(list(log.values())).T
    return {
        "hits": int(((pred > 0) == (actual > 0)).sum()),
        "n": len(log),
        "days": BACK_HORIZON,
        "error": round(float(np.abs(pred - actual).mean()), 4),   # 平均誤差
        "naive": round(float(np.abs(actual).mean()), 4),          # 直接猜「股價不變」的平均誤差
    }


# ---------- 輸出 ----------

def money(v: float) -> float:
    return round(float(v), 2)


def run_one(predictor, row: dict) -> None:
    import torch

    ticker, df = download(row["symbol"])
    df = drop_unfinished(df, row["market"])
    if len(df) < LOOKBACK:
        raise RuntimeError(f"{row['symbol']}: 只有 {len(df)} 根日 K，至少要 {LOOKBACK} 根")
    as_of = df.index[-1]
    file = DATA / f"{row['symbol']}.json"
    if file.exists() and json.loads(file.read_text(encoding="utf-8"))["asOf"] > as_of.strftime("%Y-%m-%d"):
        print(f"  {row['symbol']}: 這次只抓到 {as_of:%Y-%m-%d}，保留較新的舊預測")  # Yahoo 偶爾會暫時少最新一天
        return
    torch.manual_seed(int(as_of.strftime("%Y%m%d")))  # 同一天重跑得到同樣結果
    result = {
        "symbol": row["symbol"],
        "ticker": ticker,
        "name": row["name"],
        "currency": "TWD" if row["market"] == "TW" else "USD",
        "model": MODEL.split("/")[1],
        "samples": SAMPLES,
        "asOf": as_of.strftime("%Y-%m-%d"),
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "close": money(df["close"].iloc[-1]),
        "history": [money(c) for c in df["close"].iloc[-60:]],
        "dates": [d.strftime("%Y-%m-%d") for d in df.index[-60:]],
        "path": forecast(predictor, df, row["market"]),
        "backtest": backtest(predictor, row["symbol"], df),
    }
    DATA.mkdir(exist_ok=True)
    file.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def write_index() -> None:
    """data/all-stocks.json：網頁版的下拉選單與總覽表，直接由各股票的 JSON 彙整。"""
    order = {row["symbol"]: i for i, row in enumerate(read_watchlist())}
    stocks = []
    for file in DATA.glob("*.json"):
        if file.name == INDEX:
            continue
        d = json.loads(file.read_text(encoding="utf-8"))
        b = d["backtest"]
        stocks.append({
            "symbol": d["symbol"], "name": d["name"], "market": market_of(d["symbol"]), "currency": d["currency"],
            "asOf": d["asOf"], "close": d["close"], "mid": [p[2] for p in d["path"]],
            "hits": b["hits"], "n": b["n"], "error": b.get("error"), "naive": b.get("naive"),
        })
    stocks.sort(key=lambda s: (order.get(s["symbol"], len(order)), s["symbol"]))
    (DATA / INDEX).write_text(json.dumps(stocks, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["TW", "US", "ALL"], default="ALL")
    ap.add_argument("--symbols", default="", help="以空白或逗號分隔；有填就忽略 --market")
    args = ap.parse_args()

    rows = read_watchlist()
    wanted = [s.upper().replace(".", "-") for s in args.symbols.replace(",", " ").split()]
    if wanted:
        known = {r["symbol"]: r for r in rows}
        rows = [known.get(s, {"symbol": s, "name": s, "market": market_of(s)}) for s in wanted]
    elif args.market != "ALL":
        rows = [r for r in rows if r["market"] == args.market]

    predictor = load_predictor()
    failed = []
    for row in rows:
        start = time.time()
        try:
            run_one(predictor, row)
            print(f"{row['symbol']} 完成，{time.time() - start:.0f} 秒", flush=True)
        except Exception as e:  # 一支失敗不影響其他支，舊的 JSON 保留
            failed.append(row["symbol"])
            print(f"{row['symbol']} 失敗：{e}", flush=True)
    write_index()
    if failed:
        print("失敗清單：" + ", ".join(failed))
    return 1 if len(failed) == len(rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
