# kronos-widget

每天收盤後用 [Kronos](https://github.com/shiyu-coder/Kronos)（MIT 授權的 K 線基礎模型）預測台股與美股，輸出 JSON 給 iPhone 小工具和網頁版讀。

```
GitHub Actions（台股 15:17、美股隔天 06:23）
  → yfinance 抓還原日 K
  → Kronos-small 抽樣 40 條未來 10 個交易日的路徑
  → data/<代號>.json、data/all-stocks.json（總覽）
  → 小工具與 index.html 讀取
```

## 網頁版

`index.html` 是單一檔案（Vue 3，不用建置）：

- **直接點兩下開啟**：讀 GitHub 上的最新預測。
- **看本機算的結果**：在專案資料夾執行 `python -m http.server 8000`，開 http://localhost:8000 ，會改讀本機的 `data/`。
- **分享給別人**：到 Settings → Pages，Source 選 Deploy from a branch，Branch 選 `main` 和 `/ (root)`，存檔後網址是 https://brianchou7310.github.io/kronos-widget/ 。
- 網址加 `#NVDA` 可以直接開到那支股票，適合加書籤。

## 換股票

改 `watchlist.txt`，一行一支：`代號,顯示名稱`。存檔後到 Actions → forecast → Run workflow，在 symbols 填新代號就會立刻算；不填則跑整份清單。

## JSON 欄位

| 欄位 | 意思 |
|---|---|
| `asOf`、`close` | 預測依據的最後交易日與收盤價 |
| `history`、`dates` | 最近 60 個交易日的收盤價與日期，最後一個就是 `close` |
| `path` | 未來 10 個交易日 `[日期, 低, 中位數, 高, 看漲比例]`；低與高是 40 條模擬路徑的第 10 與第 90 百分位，看漲比例是收盤高於 `close` 的路徑占比。兩者都只反映模型自己的抽樣，不是校準過的機率 |
| `backtest` | 過去 24 週，每週末只用當時資料預測 5 個交易日後的收盤：`hits` / `n` 是方向猜對次數，`error` 是平均誤差，`naive` 是直接猜「股價不變」的平均誤差 |

`error` 比 `naive` 大，代表這支股票用 Kronos 還不如猜不變。

## 為什麼用 90 根 K 棒

2026-12-24 用 `evaluate.py` 對清單 27 支股票、最近 12 週各測一次（共 324 次）的 5 日預測：

| 歷史長度 | 平均誤差 | 方向命中 |
|---|---|---|
| 400 | 11.0% | 51% |
| 200 | 8.1% | 49% |
| **90** | **7.4%** | **56%** |
| 猜「股價不變」 | 6.2% | — |

歷史太長時，已經大漲一段的股票會離平均值太遠，模型會一直預測它跌回去（中華電每週都被預測跌一成多）。90 也是 Kronos 原作者日線微調用的長度。要重測：Actions → evaluate → Run workflow。

## 本機執行

```bash
git clone https://github.com/shiyu-coder/Kronos kronos
pip install torch -r requirements.txt
python tests/smoke_test.py              # 不連網，只驗流程
python forecast.py --symbols "2330"     # 真的下載權重與股價
python -m http.server 8000              # 用網頁看結果
```

## 注意

模型沒有針對台股或美股微調，整體誤差比猜「股價不變」還大。輸出是統計推估，不是投資建議，也沒有計入手續費與滑價。
