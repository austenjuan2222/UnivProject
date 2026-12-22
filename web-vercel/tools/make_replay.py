"""產生預測網頁的「歷史回放」資料（public/replay.json）。

桌機通道或 TDX 不在時，網頁仍能展示：拿測試段（模型訓練沒看過）某幾天的真實 5 分鐘車速，
用線上同一個 numpy 模型（api/_lib/model_bundle.json）在每個 5 分鐘算 +5／+10／+15 分鐘預測，
並附上實際值，讓網頁可以「預測 vs 實際」對照播放。

輸入是訓練用的前處理資料（data/vd-28d 分支的 data/processed_28d_32，和 bundle 的 data_dir 相同）。
執行（在 repo 根目錄）：
  python web-vercel/tools/make_replay.py --data-dir data/processed_28d_32
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WEB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEB / "api" / "_lib"))
import forecast_core as fc  # noqa: E402

WEEK = "一二三四五六日"
STEPS = 3  # +5、+10、+15 分鐘


def load_series(data_dir: Path, vds) -> pd.DataFrame:
    cols = {}
    for v in vds:
        df = pd.read_csv(data_dir / f"{v}.csv", parse_dates=["time"]).set_index("time")
        cols[v] = df["speed"].astype(float)
    return pd.DataFrame(cols)


def split_time(df: pd.DataFrame, train_frac: float = 0.8) -> pd.Timestamp:
    """和 data.split_series 相同：前 80% 筆訓練。回傳測試段第一個時間點。"""
    return df.index[int(len(df) * train_frac)]


def r1(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 1)


def replay_day(model, cfg, stats, df: pd.DataFrame, day: dt.date, start: str, end: str) -> dict:
    t0 = pd.Timestamp(f"{day} {start}")
    t1 = pd.Timestamp(f"{day} {end}")
    steps = pd.date_range(t0, t1, freq="5min")
    act_idx = pd.date_range(t0, t1 + pd.Timedelta(minutes=5 * STEPS), freq="5min")
    vds, err = [], {h: [] for h in range(STEPS)}
    naive = {h: [] for h in range(STEPS)}
    for v in df.columns:
        s = df[v]
        actual = [r1(s.get(t)) for t in act_idx]
        preds = []
        for i, t in enumerate(steps):
            hist = s.loc[:t]
            out = fc.forecast(model, cfg, hist, *stats[v], steps=STEPS)
            if not out:
                preds.append(None)
                continue
            preds.append([r1(k) for _, k in out])
            last = actual[i]
            for h, (_, k) in enumerate(out):
                a = actual[i + 1 + h]
                if a is not None and last is not None:
                    err[h].append(abs(k - a))
                    naive[h].append(abs(last - a))
        vds.append({"vdid": v, "actual": actual, "preds": preds})
    # 預設從壅塞最多的時刻前 30 分鐘開始播，比較看得出「預測慢下來」
    jams = [sum(1 for v in vds if v["actual"][i] is not None and v["actual"][i] < 40) for i in range(len(steps))]
    focus = max(0, int(np.argmax(jams)) - 6)
    mae = {f"+{5 * (h + 1)}": {"model": round(float(np.mean(err[h])), 2), "naive": round(float(np.mean(naive[h])), 2),
                                "n": len(err[h])} for h in range(STEPS) if err[h]}
    return {"date": f"{day}", "label": f"{day.month}/{day.day}（{WEEK[day.weekday()]}）",
            "start": f"{t0:%H:%M}", "steps": len(steps), "focus": focus, "vds": vds, "mae": mae}


def build(data_dir: Path, bundle: Path, days, start: str, end: str) -> dict:
    model, cfg, stats, b = fc.load_bundle(bundle)
    vds = sorted(stats)
    df = load_series(data_dir, vds)
    test_from = split_time(df)
    for d in days:
        if pd.Timestamp(f"{d} {start}") - pd.Timedelta(minutes=5 * cfg["lookback"]) < test_from:
            raise ValueError(f"{d} {start} 的輸入會用到訓練段（測試段從 {test_from} 開始），請換一天")
    return {
        "format": "univproject-replay/1",
        "note": "高公局國道 1 號北向 32 台 VD 的 5 分鐘平均車速（測試段，模型訓練沒看過）；預測用線上同一個模型。",
        "model_run": b["source"]["run_name"],
        "test_from": f"{test_from:%Y-%m-%d %H:%M}",
        "days": [replay_day(model, cfg, stats, df, d, start, end) for d in days],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--bundle", type=Path, default=WEB / "api" / "_lib" / "model_bundle.json")
    p.add_argument("--days", default="2024-03-28,2024-03-31", help="逗號分隔，需在測試段內")
    p.add_argument("--start", default="06:00")
    p.add_argument("--end", default="23:00")
    p.add_argument("--out", type=Path, default=WEB / "public" / "replay.json")
    a = p.parse_args(argv)
    days = [dt.date.fromisoformat(s) for s in a.days.split(",") if s]
    r = build(a.data_dir, a.bundle, days, a.start, a.end)
    a.out.write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for d in r["days"]:
        print(d["label"], d["mae"])
    print(f"寫入 {a.out}（{a.out.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
