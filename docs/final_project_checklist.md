# 期末專題要求檢查表（截止 2026-12-31 23:59）

> 2026-12-21 依 TronClass「期末專題說明」逐項對照 `main`（已含 PR #8、#9）、分支 `claude/nationwide-eval`、草稿 PR #7。
> 狀態：✅ 已達成（附證據）／🟡 部分達成／❌ 缺少。Word 報告檔不在 repo，下面「報告」欄是指要寫進 Word 的內容有沒有素材。

## 總表

| # | 期末說明的要求 | 狀態 | 證據／還缺什麼 | 誰做 |
|---|---|---|---|---|
| 0a | 繳交：簡報 | ❌ | repo 沒有簡報檔。流程與每段畫面已寫好：`docs/demo_script.md` | Austen（桌機做 PPT） |
| 0b | 繳交：Word 書面報告 | 🟡 | Word 在桌機；5.3 節補充草稿 `/mnt/project-files/UnivProject/專題報告5.3節_補充草稿_2026-12-21.md`、參考文獻 `docs/references.md` 待貼入 | Austen |
| 0c | 繳交：簡報講解影片（含 Demo，≥10 分鐘） | ❌ | 要本人錄。時間分配 12 分鐘：`docs/demo_script.md` | Austen |
| 1a | 簡報：應用場域、實際需求 | ✅ 素材 | README 第 1 段；`docs/reports/報告逐字稿_給老師_2026-11-10.md` | 放進簡報 |
| 1b | 簡報：系統架構 | ✅ 素材 | README「專案結構」；`mec.py` 兩層架構（PR #9）；5.3 節草稿 | 畫一張架構圖（Austen） |
| 1c | 實作類型（IoT 資料集訓練＋資安） | ✅ | 高公局 VD 真實資料訓練聯邦模型（`data.py`、`task.py`）；資安：裝置身分驗證、存取控制、異常流量（`security.py`、`security_events.py`，PR #8） | — |
| 1d | Demo：展示輸入 → 處理 → 結果 → 怎麼用 | ✅ 程式／❌ 錄影 | 預測：`scripts/forecast_web.py`（PR #7 草稿加歷史回放，未合併）；資安：`scripts/security_demo.py`，雲端 12/21 重跑輸出 `docs/reports/security_demo_2026-12-21/` | 錄影（Austen） |
| 2.1 | 報告：應用情境（場域、對象、問題、預期改善） | ✅ 素材 | README 開頭、逐字稿；即時預測用途 README 第 7 節 | 確認 Word 已寫 |
| 2.2a | 報告：資料來源、技術選擇、實作流程 | ✅ | README 第 1～3 節；`vd_parse.py`／`vd_preprocess.py`／`data.py` | — |
| 2.2b | 自訓模型：前處理、訓練／測試劃分、模型表現 | ✅ | 依時間前 80%／後 20%、標準化只用訓練段（README 第 5 節「怎麼測試」）；DP 2.183 vs naive 2.429；72 項實驗 `docs/EXPERIMENTS.md`；全台測試 `claude/nationwide-eval`（未合併） | — |
| 2.2c | 資安實作：正常 vs 異常情境的紀錄與處理比較 | ✅ | `docs/reports/security_demo_2026-12-21/summary.md`：正常 48 筆全收；攻擊情境 12 種事件被記錄，每輪仍收 7～8 份。原始紀錄 `events_normal.jsonl`／`events_attack.jsonl` | 截表格放報告 |
| 2.2d | **附實作截圖與說明** | 🟡 | 只有 4 張結果圖 `docs/figures/`；**缺**預測網頁截圖、終端機輸出截圖、資安 Demo 畫面截圖 | Austen（桌機跑完截圖） |
| 2.3 | 5G：哪些設備傳什麼、接收端怎麼用、為何選 5G、離線資料的部署流程 | ✅ 素材 | `scripts/fiveg_budget.py`（雲端 12/21 重跑通過）、`mec.py`；設備表與理由在 5.3 節補充草稿「追加」段；EXPERIMENTS.md「依 Lecture 7 行動通訊…」 | 貼進 Word |
| 2.4 | 參考文獻（文獻、資料集、模型、程式碼、圖表來源） | 🟡→草稿 | 原本 repo 沒有整理好的清單；12/21 新增 `docs/references.md`（24 條）。需逐條核對、刪掉未引用的 | Austen 核對 |
| 3 | 選題符合範例方向 | ✅ | 對應「智慧交通｜車流預測＋路側設備經 5G 回傳交控中心」，並加了資安與隱私 | — |

## 雲端已補（分支 `claude/final-checklist`，未合併、未開 PR）

- `docs/final_project_checklist.md`：本表。
- `docs/references.md`：參考文獻草稿。
- `docs/demo_script.md`：10 分鐘以上簡報＋Demo 流程與指令。
- `docs/reports/security_demo_2026-12-21/`：`scripts/security_demo.py` 雲端實跑的正常／攻擊事件紀錄與對照表（2.2c 的證據）。

雲端實測：`tests/test_security_demo.py`、`tests/test_mec.py` 21 個通過；其他測試需要 flwr／torch，雲端沒裝，沒跑。

## 只能在桌機或本人做

1. 做簡報（PPT），照 `docs/demo_script.md` 的段落。
2. 跑預測網頁與資安 Demo，截圖放進報告 2.2 節（每張附一兩句說明）。
3. 錄 ≥10 分鐘講解影片（含 Demo）。
4. 把 5.3 節補充草稿、參考文獻貼進 Word，核對每條文獻。
5. 決定要不要合併 PR #7（預測網頁歷史回放，對錄影斷網時有用）和 `claude/nationwide-eval`；合併前依 AGENTS.md 要先同意。
6. EXPERIMENTS.md 提到的舊數字：桌機跑 `scripts/rerun_stale_r15.ps1`（若報告有引用那些數字）。
7. 上傳 TronClass（三個檔案），12/31 23:59 前。
