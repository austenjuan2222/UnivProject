本回合 high: 1, medium: 0, low: 0

### [high] 指標未完整驗證型別，單一合法 VD 可讓伺服器聚合中止

**證據**

- `guard.py:105` 的 `_well_formed_metrics()` 只驗證 `partition-id`、`num-examples`，沒有檢查其餘指標。
- `security.py:312` 的 `canonical_metrics()` 允許列表，因此 `train-loss=[0.5]` 可以正常產生、通過 HMAC。
- `server_app.py:150` 將通過閘道的指標交給 `logger.on_train()`。
- `results_log.py:129` 的 `_complete()` 主要檢查欄位存在；`results_log.py:22` 的 `_wmean()` 隨後執行 `float(r[key])`，遇到列表會拋出未捕捉的 `TypeError`。
- `tests/test_metrics_auth.py`、`tests/test_malformed_update.py` 未涵蓋合法簽章搭配列表型 `train-loss` 的情境。

**為什麼是問題**

專案的威脅模型包含持有合法金鑰的被入侵 VD。攻擊者只需上傳正常模型參數、有效編號與筆數，再將 `train-loss` 改成 `[0.5]` 並簽章，就能通過目前檢查，在紀錄聚合階段使伺服器拋例外。HMAC 能確認來源，無法保證指標符合後續程式預期。

評估流程也有相同缺口，例如列表型 `mae-kmh` 會在紀錄時計算失敗。

**建議怎麼驗證或修**

- 新增 `test_signed_list_train_loss_is_rejected_without_aborting_round`：送入兩份正常回覆與一份合法簽章、`train-loss=[0.5]` 的回覆；使用實際紀錄聚合回呼，確認正常回覆仍完成聚合。
- 新增 `test_signed_list_eval_metric_is_rejected_without_aborting_round`，涵蓋 `mae-kmh`、`mse-kmh`。
- 在閘道依訓練／評估用途檢查所有會被使用的指標：純量數字、整數欄位及分母範圍；保留模型發散所需的 NaN 表示方式，並在紀錄入口補上防禦性檢查。

### 上回合追蹤

最新 `docs/review/round-08.md` 為空檔，因此追蹤最近有內容的 `round-07.md`：

- **Multi-Krum 斷線後可能全選惡意更新：靜態確認已修正。** `robust_agg.py` 已按當輪有效回覆數檢查參與門檻，並重新限制選取份數；兩個指定的斷線回歸測試也已加入。

本回合僅進行靜態唯讀審查，未修改檔案，未執行測試或會寫檔的指令。