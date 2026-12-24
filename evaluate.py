"""比較不同歷史長度 (LOOKBACK) 的 5 日預測誤差，用來決定 forecast.py 的設定。

  python evaluate.py --lookback 90 --weeks 12

每支股票在過去每週最後一個交易日，只用當時的資料預測 5 個交易日後的收盤價，
再和「股價不變」這個最簡單的猜法比誤差。
"""
import argparse

import numpy as np
import pandas as pd
import torch

import forecast as f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback", type=int, required=True)
    ap.add_argument("--weeks", type=int, default=12)
    ap.add_argument("--samples", type=int, default=8)
    args = ap.parse_args()

    predictor = f.load_predictor()
    torch.manual_seed(0)
    rows = []
    for row in f.read_watchlist():
        try:
            _, df = f.download(row["symbol"])
        except RuntimeError as e:
            print(e)
            continue
        df = f.drop_unfinished(df, row["market"])
        # 門檻固定用 400，讓每種 lookback 比的是同一批日期
        origins = [i for i in f.week_ends(df) if i + f.BACK_HORIZON < len(df) and i + 1 >= 400][-args.weeks:]
        windows = [df.iloc[i + 1 - args.lookback:i + 1] for i in origins]
        futures = [df.index[i + 1:i + 1 + f.BACK_HORIZON] for i in origins]
        paths = f.sample_closes(predictor, windows, futures, args.samples)[:, :, -1]
        for i, p in zip(origins, paths):
            base = df["close"].iloc[i]
            rows.append({"symbol": row["symbol"], "pred": np.median(p) / base - 1, "actual": df["close"].iloc[i + f.BACK_HORIZON] / base - 1})
    r = pd.DataFrame(rows)
    r["err"] = (r.pred - r.actual).abs()
    r["naive"] = r.actual.abs()
    r["hit"] = (r.pred > 0) == (r.actual > 0)
    print(r.groupby("symbol", sort=False).agg(pred_mean=("pred", "mean"), pred_max=("pred", lambda x: x.abs().max()), err=("err", "mean"), naive=("naive", "mean"), hit=("hit", "mean")).round(3).to_string())
    print(f"RESULT lookback={args.lookback} n={len(r)} 平均誤差={r.err.mean():.4f} 不變猜法誤差={r.naive.mean():.4f} 方向命中={r.hit.mean():.3f} 平均預測={r.pred.mean():+.4f} 預測超過15%的比例={(r.pred.abs() > 0.15).mean():.3f} 實際上漲比例={(r.actual > 0).mean():.3f}")


if __name__ == "__main__":
    main()
