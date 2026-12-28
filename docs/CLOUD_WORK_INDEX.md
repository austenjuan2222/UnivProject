# 雲端（主頻道）做的 UnivProject 成果索引（2026-12-22）

全部都在 `claude/final-checklist` 分支，還沒合併到 main。桌機先 `git fetch origin && git checkout claude/final-checklist && git pull`。

| 內容 | 位置 |
|---|---|
| 期末專題要求檢查表 | `docs/final_project_checklist.md` |
| Demo 流程 | `docs/demo_script.md` |
| 參考文獻草稿（年份、會議未核對；12-28 加第 25～28 條 5G 規格） | `docs/references.md` |
| 資安 Demo 紀錄 | `docs/reports/security_demo_2026-12-21/` |
| 桌機實跑 Demo 截圖、2.2 節圖說、錄影檢查表（2026-12-22） | `docs/reports/final_demo_2026-12-22/` |
| 5.3 節補充草稿（未放進 Word） | `docs/report_5_3_draft.md` |
| 期末書面報告第 3 節「5G 行動通訊導入方式」全文、圖 3.1、Word 檔（2026-12-28） | `docs/report_section3_5g.md`、`docs/figures/fig3_1_5g_architecture.png`、`docs/reports/section3_5g_2026-12-28/`、`scripts/draw_5g_architecture.py`、`scripts/section_md_to_docx.py` |
| 期末書面報告完整版 1～4 節（2026-12-28）：應用情境、核心技術與實作成果（含截圖與說明）、5G、參考文獻（依全文引用順序重編 26 條） | 原稿 `docs/final_report_s12.md`（1、2 節）＋`docs/report_section3_5g.md`（3 節）；組合後 `docs/final_report.md`；Word 由 `REPORT_NAME=… REPORT_ID=… python scripts/build_final_report.py <out.docx>` 產生（姓名、學號不進 repo，Word 檔放 Claude Duet 專案檔案）；新圖 `docs/figures/report_vd_split.png`（`scripts/plot_report_data_split.py`，資料取自 `data/vd-28d` 分支） |
| 期末簡報（16 頁）與 AI 配音講解影片的產生程式、講稿（2026-12-28；成品 pptx／PDF／MP4 在 Claude Duet 專案資料夾，不進公開 repo） | `docs/slides/`、`scripts/slides/` |
| MEC 兩層聚合實驗結果（12 組） | `docs/reports/mec_2026-12-21/` |
| 全線多時段評估（原 claude/nationwide-eval） | `docs/nationwide_eval.md`、`docs/reports/nationwide_2026-12-21/`、`scripts/nationwide_eval.py` |
| 國道 3 號、國 1 全部 471 台、三種模型比較（2026-12-22） | `docs/road_n3_eval.md`、`docs/reports/roads_2026-12-22/`、`scripts/road_model_compare.py` |
| 誤差來源與改進（原 claude/weak-spot-fix） | `docs/weak_spot_fix.md`、`docs/reports/weak_spot_2026-12-21/`、`scripts/weak_spot_fix.py` |
| 智慧物聯網實務課程講義文字（期末說明、智慧交通、Lecture 3/4/6/7） | `docs/course_notes/` |
| MEC 兩層聚合程式（PR #9，已在 main） | `mec.py`、`scripts/mec_sim.py`、`tests/test_mec.py` |
| 安全講義缺口：記錄層、事件紀錄、資安 Demo（PR #8，已在 main） | `secure_record.py`、`security_events.py`、`scripts/security_demo.py`、`docs/security_lecture_gaps.md` |

`claude/nationwide-eval` 和 `claude/weak-spot-fix` 已併進這個分支，原分支保留不動。

沒併進這個分支的：
- 預測網頁歷史回放、模型說明、離線自動切回放：`claude/predict-web-polish`（PR #7，draft，未部署、未合併，等 Austen 決定）。

之後在 Claude Duet 做的 UnivProject 成果都會推到這個分支並更新這份索引。
