# kronos-widget

每天收盤後用 [Kronos](https://github.com/shiyu-coder/Kronos)（MIT 授權的 K 線基礎模型）預測台股與美股，輸出 JSON 給 iPhone 小工具讀。

```
GitHub Actions（台股 15:17、美股隔天 06:23）
  → yfinance 抓還原日 K
  → Kronos-small 抽樣 40 條未來 10 個交易日的路徑
  → data/<代號>.json
  → 小工具讀 raw.githubusercontent.com
```

## 換股票

改 `watchlist.txt`，一行一支：`代號,顯示名稱`。存檔後到 Actions → forecast → Run workflow，在 symbols 填新代號就會立刻算；不填則跑整份清單。

## JSON 欄位

| 欄位 | 意思 |
|---|---|
| `asOf`、`close` | 預測依據的最後交易日與收盤價 |
| `history` | 最近 60 個交易日的收盤價，最後一個就是 `close` |
| `path` | 未來 10 個交易日 `[日期, 低, 中位數, 高, 上漲機率]`；低與高是 40 條路徑的第 10 與第 90 百分位 |
| `backtest` | 過去每週末只用當時資料預測 5 個交易日後的方向，`hits` / `n` 是猜對次數；每次執行補 6 週，最多 24 週 |

## 本機執行

```bash
git clone https://github.com/shiyu-coder/Kronos kronos
pip install torch -r requirements.txt
python tests/smoke_test.py              # 不連網，只驗流程
python forecast.py --symbols "2330"     # 真的下載權重與股價
```

## 注意

模型沒有針對台股或美股微調，輸出是統計推估，不是投資建議。回測次數很少，也沒有計入手續費與滑價。
