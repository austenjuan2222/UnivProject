# 期末簡報＋Demo 流程（至少 10 分鐘）

> 2026-12-21 草稿，依期末專題說明「一、簡報與實作展示」排。時間是建議值，總長約 12 分鐘，留一點緩衝。
> Demo 指令都在桌機 venv 跑（`C:\Users\TESTER\Documents\UnivProject-run`，先 `set PYTHONUTF8=1`）。

| 時間 | 段落 | 內容 | 要準備的畫面 |
|---|---|---|---|
| 0:00–1:30 | 應用場域與需求 | 國道 VD 每 5 分鐘車速；路段營運方不想把原始資料集中；目標是提前預測塞車並推給用路人 | 國道 1 號 VD 位置示意、問題一句話 |
| 1:30–3:30 | 系統架構 | VD（client）本地 DP-SGD → HMAC 簽更新 → MEC 層 Multi-Krum → 安全聚合到雲端 → Ed25519 簽全域模型回傳 | 架構圖（報告 5.3 節的 VD → MEC → 雲端） |
| 3:30–5:30 | Demo 1：預測 | 預測網頁：輸入最近 1 小時車速，輸出 +5／+10／+15 分鐘車速與壅塞顏色；回測模式同時列出實際值 | `python scripts/forecast_web.py --run-dir results/<批次>/dp_sigma1.1_seed1 --data-dir data/processed_28d_32`，瀏覽器開 http://127.0.0.1:8000 |
| 5:30–7:30 | Demo 2：資安事件紀錄 | 同一流程跑正常與攻擊兩個情境，逐項說明竄改、重送、冒用、鎖定、異常流量、模型驗簽失敗怎麼被擋 | `python scripts/security_demo.py --out results/security_demo`，開 `summary.md` 對照表（雲端版結果在 `docs/reports/security_demo_2026-12-21/`） |
| 7:30–9:00 | 結果與比較 | DP 2.183 vs naive 2.429（32 台、28 天）；攻擊下 FedAvg 壞掉、穩健聚合仍贏 naive；DP 代價不顯著但不說成沒有代價 | `docs/figures/security_32.png`、`privacy_tradeoff_256.png`、`dp_vs_nodp_by_vd.png` |
| 9:00–11:00 | 5G 導入 | 哪些設備傳什麼、接收端怎麼用、為何選 5G（25 ms vs LoRa 73 分鐘）；端到端瓶頸是開放資料晚 4 分鐘 | `python scripts/fiveg_budget.py` 輸出；報告 5.3 節的設備表 |
| 11:00–12:00 | 限制與結論 | MEC 轄區被入侵一半擋不住；只測國道北向；未來可接影像只上傳數字 | 一張限制頁 |

## 錄影前檢查

- 預測網頁需要網路抓高公局開放資料；若現場斷線，用回測模式（`forecast_live.py --at "2024-03-29 08:00"`）或 PR #7 的歷史回放。
- 錄影軟體要錄到瀏覽器與終端機兩個視窗；Demo 段落各自先跑一次，避免錄到第一次的下載等待。
- 每段 Demo 都要說「輸入是什麼、輸出是什麼、結果怎麼用」，這是期末說明明訂的。
