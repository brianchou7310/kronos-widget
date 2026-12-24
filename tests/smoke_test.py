"""不連網的流程測試：隨機權重的 Kronos + 假股價，只驗證流程與輸出格式，不代表預測能力。

  python tests/smoke_test.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import forecast as f  # noqa: E402


def fake_prices(symbol):
    rng = np.random.default_rng(1)
    days = pd.bdate_range(end="2026-12-23", periods=700)
    close = 1000 * np.exp(np.cumsum(rng.normal(0.0008, 0.015, len(days))))
    spread = close * 0.01
    df = pd.DataFrame({"Open": close - spread / 2, "High": close + spread, "Low": close - spread, "Close": close, "Volume": rng.integers(1e6, 5e6, len(days))}, index=days.tz_localize("Asia/Taipei"))
    return symbol + ".TW", f.tidy(df)


def fake_predictor():
    sys.path.insert(0, str(ROOT / "kronos"))
    from model import Kronos, KronosPredictor, KronosTokenizer

    tok = KronosTokenizer(d_in=6, d_model=256, n_heads=4, ff_dim=512, n_enc_layers=4, n_dec_layers=4, ffn_dropout_p=0.0, attn_dropout_p=0.0, resid_dropout_p=0.0, s1_bits=10, s2_bits=10, beta=0.05, gamma0=1.0, gamma=1.1, zeta=0.05, group_size=4).eval()
    model = Kronos(s1_bits=10, s2_bits=10, n_layers=8, d_model=512, n_heads=8, ff_dim=1024, ffn_dropout_p=0.25, attn_dropout_p=0.1, resid_dropout_p=0.25, token_dropout_p=0.1, learn_te=True).eval()
    return KronosPredictor(model, tok, max_context=512)


def main():
    import tempfile

    f.download = fake_prices
    f.DATA = Path(tempfile.mkdtemp())
    f.BACKTEST = f.DATA / "backtest"
    predictor = fake_predictor()
    row = {"symbol": "2330", "name": "台積電", "market": "TW"}

    start = time.time()
    f.run_one(predictor, row)
    first = json.loads((f.DATA / "2330.json").read_text(encoding="utf-8"))
    print(f"第一次 {time.time() - start:.0f} 秒")
    assert len(first["path"]) == f.HORIZON and len(first["history"]) == 60
    assert all(lo <= mid <= hi and 0 <= up <= 1 for _, lo, mid, hi, up in first["path"])
    assert first["path"][0][0] > first["asOf"] == "2026-12-23"
    assert "2026-12-25" not in [p[0] for p in first["path"]], "12/25 台股休市"
    assert first["backtest"]["n"] == f.BACK_WEEKS and first["backtest"]["error"] > 0

    f.run_one(predictor, row)
    second = json.loads((f.DATA / "2330.json").read_text(encoding="utf-8"))
    assert second["path"] == first["path"], "同一天重跑要一樣"
    assert second["backtest"] == first["backtest"], "算過的週要沿用"

    f.download = lambda symbol: (symbol + ".TW", fake_prices(symbol)[1].iloc[:-1])
    f.run_one(predictor, row)
    assert json.loads((f.DATA / "2330.json").read_text(encoding="utf-8")) == second, "少一天的資料不能蓋掉較新的預測"

    f.write_index()
    index = json.loads((f.DATA / f.INDEX).read_text(encoding="utf-8"))
    assert [i["symbol"] for i in index] == ["2330"] and len(index[0]["mid"]) == f.HORIZON
    assert len(second["dates"]) == 60 and second["dates"][-1] == second["asOf"]

    _, df = fake_prices("2330")
    assert len(f.drop_unfinished(df, "TW", pd.Timestamp("2026-12-23 10:00", tz="Asia/Taipei"))) == len(df) - 1
    assert len(f.drop_unfinished(df, "TW", pd.Timestamp("2026-12-23 15:00", tz="Asia/Taipei"))) == len(df)
    print("OK", json.dumps(second, ensure_ascii=False)[-420:])


if __name__ == "__main__":
    main()
