#!/usr/bin/env python3
"""5G 導入估算：哪些設備透過 5G 傳什麼、多大、要多快，以及和 LoRaWAN 比差多少（對應期末專題說明第二節第 3 點、
Lecture 7 行動通訊、智慧交通講義的網路切片／MEC／端到端延遲）。

⚠ 5G 數字用 ITU-R M.2410（IMT-2020 最低技術需求）：使用者體驗速率上行 50 Mbit/s、下行 100 Mbit/s；
使用者平面延遲 eMBB 4 ms、URLLC 1 ms。這是特定測試條件下的無線段需求，不是端到端實測（講義也提醒這點），
所以另外列一個「壅塞基地台」情境（上下行都只剩 1 Mbit/s，假設值）看最壞量級。LoRaWAN 用 lpwan_budget.py 的公式。

  python scripts/fiveg_budget.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lpwan_budget import downlink_round_s, upload_cost  # noqa: E402
from mec import assign_mec, backhaul  # noqa: E402

# 本專案實測的訊息大小（lpwan_budget.py 同一組；+32 B HMAC 標籤、+64 B Ed25519 簽章）
UPLOAD = {"32 位元": 6276 + 32, "4 位元": 809 + 32}
DOWNLOAD = {"32 位元": 6276 + 64, "4 位元差值": 809 + 64}
N_PARAMS = 14 * 32 + 32 + 32 * 32 + 32 + 32 + 1  # 殘差 MLP 14→32→32→1 的參數個數（1569 × 4 B = 6276 B）

# 預測推播（V2N／可變標誌）：每台 VD × 3 個時距的車速（uint8）＋2 B VD 編號，加一個 Ed25519 簽章。這是本腳本的假設格式。
PREDICTION_PUSH = 32 * (2 + 3) + 64

# 即時資料的端到端時間（實測，報告 4.10 節、README 即時預測一節）：開放資料抓到時，最新 5 分鐘已結束多久
OPEN_DATA_DELAY_S = {"中位數": 249, "最久": 430}

PROFILES = {
    # 名稱: (上行 bit/s, 下行 bit/s, 單趟延遲 ms, 來源)
    "5G eMBB（ITU-R M.2410 最低需求）": (50e6, 100e6, 4.0, "ITU-R M.2410"),
    "5G URLLC 切片（延遲 1 ms；速率沿用 eMBB）": (50e6, 100e6, 1.0, "ITU-R M.2410"),
    "5G 壅塞基地台（假設 1 Mbit/s）": (1e6, 1e6, 20.0, "假設"),
}


def transfer_s(nbytes: int, rate_bps: float, latency_ms: float) -> float:
    return nbytes * 8 / rate_bps + latency_ms / 1000


def fiveg_round(up_bytes: int, down_bytes: int, n_vd: int, profile: str, unicast: bool = True) -> dict:
    """一輪：每台 VD 上傳（彼此同時，取一台的時間）＋ 伺服器下發全域模型（逐台時 n_vd 份共用下行，群播時 1 份）。"""
    ul, dl, lat, _ = PROFILES[profile]
    up = transfer_s(up_bytes, ul, lat)
    down = transfer_s(down_bytes * (n_vd if unicast else 1), dl, lat)
    return {"upload_s": up, "download_s": down, "total_s": up + down}


def lora_round(up_bytes: int, down_bytes: int, sf: int, n_vd: int = 32) -> dict:
    """LoRaWAN：上傳空中時間加 1% 工作週期的等待；下行用閘道器 10% 工作週期逐台送（lpwan_budget）。"""
    _, t_ms = upload_cost(up_bytes, sf)
    up = t_ms / 1000 / 0.01  # 1% 工作週期：發完要等 99 倍空中時間才能再發
    down = downlink_round_s(down_bytes, sf, n_vd)
    return {"upload_s": up, "download_s": down, "total_s": up + down}


def data_vs_model(days: float = 22.4, rounds: int = 20) -> dict:
    """訓練一次，一台 VD 上傳多少 bytes：直接交 5 分鐘車速，對照聯邦學習交模型更新（系展評審問「為什麼不用 4G」的延伸）。
    22.4 天＝28 天的前 80%（主實驗的訓練段）。車速一筆用 1 B（整數 km/h）或 4 B（float32），都不含時間戳與標頭。"""
    n = round(days * 288)
    return {"原始車速，1 B／筆": n, "原始車速，float32": 4 * n,
            "模型更新，4 位元": rounds * UPLOAD["4 位元"], "模型更新，32 位元": rounds * UPLOAD["32 位元"]}


def fmt(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.1f} ms"
    if s < 120:
        return f"{s:.1f} 秒"
    if s < 7200:
        return f"{s / 60:.1f} 分鐘"
    return f"{s / 3600:.1f} 小時"


def main() -> int:
    n_vd = 32
    print("## 每輪通訊時間（32 台 VD，伺服器逐台下發）\n")
    print("| 網路 | 上傳 | 下發 | 每輪合計 | 5 分鐘內能不能跑完一輪 |")
    print("|---|---|---|---|---|")
    for name, (ub, db) in {"32 位元": (UPLOAD["32 位元"], DOWNLOAD["32 位元"]),
                           "4 位元": (UPLOAD["4 位元"], DOWNLOAD["4 位元差值"])}.items():
        for prof in PROFILES:
            r = fiveg_round(ub, db, n_vd, prof)
            print(f"| {prof}，{name} | {fmt(r['upload_s'])} | {fmt(r['download_s'])} | {fmt(r['total_s'])} | "
                  f"{'可以' if r['total_s'] < 300 else '不行'} |")
        for sf in (7, 12):
            r = lora_round(ub, db, sf, n_vd)
            print(f"| LoRaWAN SF{sf}，{name} | {fmt(r['upload_s'])} | {fmt(r['download_s'])} | {fmt(r['total_s'])} | "
                  f"{'可以' if r['total_s'] < 300 else '不行'} |")

    print("\n## MEC 回程（雲端每輪收到的份數）\n")
    vds = [f"VD-N1-N-{i}.0-M" for i in range(n_vd)]
    for mode in ("size:16", "size:8"):
        b = backhaul(n_vd, assign_mec(vds, mode), N_PARAMS)
        print(f"- 每 {mode[5:]} 台一台 MEC：{b['flat_uploads']} 份 → {b['mec_uploads']} 份（少 {b['reduction']:.0%}）")

    print("\n## 訓練一次，每台 VD 上傳多少（28 天資料、20 輪）\n")
    for k, v in data_vs_model().items():
        print(f"- {k}：{v / 1000:.1f} KB")
    print("5 分鐘車速本來就很小，聯邦學習在這份資料上**不會**省流量；它的理由是資料不集中，不是頻寬。")

    print("\n## 預測推播的時間預算（V2N 推給車輛或可變標誌）\n")
    print(f"推播訊息 {PREDICTION_PUSH} B（32 處 × 3 個時距＋簽章，假設格式）。")
    for prof in PROFILES:
        _, dl, lat, _ = PROFILES[prof]
        print(f"- {prof}：{fmt(transfer_s(PREDICTION_PUSH, dl, lat))}")
    for k, s in OPEN_DATA_DELAY_S.items():
        print(f"- 對照：目前從開放資料取得最新 5 分鐘資料的延遲（{k}）{fmt(s)}")
    print("\n結論：無線段只占端到端時間的極小部分，瓶頸是「資料要等開放平台發布」。"
          "VD 直接經 5G 把 5 分鐘車速送到 MEC，可省下約 4 分鐘，horizon=1 才真的是提前 5 分鐘預測。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
