# 雲端（主頻道）做的 UnivProject 成果索引（2026-12-22）

全部都在 `claude/final-checklist` 分支，還沒合併到 main。桌機先 `git fetch origin && git checkout claude/final-checklist && git pull`。

| 內容 | 位置 |
|---|---|
| 期末專題要求檢查表 | `docs/final_project_checklist.md` |
| Demo 流程 | `docs/demo_script.md` |
| 參考文獻草稿（年份、會議未核對） | `docs/references.md` |
| 資安 Demo 紀錄 | `docs/reports/security_demo_2026-12-21/` |
| 桌機實跑 Demo 截圖、2.2 節圖說、錄影檢查表（2026-12-22） | `docs/reports/final_demo_2026-12-22/` |
| 5.3 節補充草稿（未放進 Word） | `docs/report_5_3_draft.md` |
| MEC 兩層聚合實驗結果（12 組） | `docs/reports/mec_2026-12-21/` |
| 全線多時段評估（原 claude/nationwide-eval） | `docs/nationwide_eval.md`、`docs/reports/nationwide_2026-12-21/`、`scripts/nationwide_eval.py` |
| 誤差來源與改進（原 claude/weak-spot-fix） | `docs/weak_spot_fix.md`、`docs/reports/weak_spot_2026-12-21/`、`scripts/weak_spot_fix.py` |
| 弱點改進第二輪：塞車、春節、471 台驗證（分支 claude/optimize-weak-spots） | `docs/weak_spot_v2.md`、`docs/reports/weak_spot_v2_2026-12-22/`、`scripts/weak_spot_v2.py` |
| LoRa 群播與上傳模擬、報告待更新的 LoRa 說法（分支 claude/project-thread-gje1yp） | `docs/lora_simulation.md`、`docs/reports/lora_sim_2026-12-22/`、`scripts/lpwan_multicast_sim.py` |
| 有隱私保護的相鄰測站分享（分支 claude/private-neighbor-sharing） | `docs/neighbor_privacy.md`、`docs/reports/neighbor_privacy_2026-12-22/`、`scripts/neighbor_privacy.py` |
| 連假壓力測試（清明、春節；分支 claude/holiday-stress-test） | `docs/holiday_eval.md`、`docs/reports/holiday_2026-12-22/`、`scripts/holiday_eval.py` |
| 智慧物聯網實務課程講義文字（期末說明、智慧交通、Lecture 3/4/6/7） | `docs/course_notes/` |
| 系展提問對照與補強：更新洩漏、微控制器模擬、流量（分支 `claude/project-thread-gje1yp`） | `docs/expo_questions.md`、`docs/reports/expo_questions_2026-12-22/`、`scripts/update_leakage.py`、`scripts/edge_mcu_qemu.py`、`scripts/direct_vs_recursive.py` |
| MEC 兩層聚合程式（PR #9，已在 main） | `mec.py`、`scripts/mec_sim.py`、`tests/test_mec.py` |
| 安全講義缺口：記錄層、事件紀錄、資安 Demo（PR #8，已在 main） | `secure_record.py`、`security_events.py`、`scripts/security_demo.py`、`docs/security_lecture_gaps.md` |

`claude/nationwide-eval` 和 `claude/weak-spot-fix` 已併進這個分支，原分支保留不動。

沒併進這個分支的：
- 預測網頁歷史回放、模型說明、離線自動切回放：`claude/predict-web-polish`（PR #7，draft，未部署、未合併，等 Austen 決定）。

之後在 Claude Duet 做的 UnivProject 成果都會推到這個分支並更新這份索引。
