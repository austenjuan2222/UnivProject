本回合 high: 1, medium: 1, low: 0

### 上回合追蹤

**round-08 的 high：595a218 靜態確認已修正。**

- `guard.py:115` 新增所有指標必須為數值純量的檢查，列表型 `train-loss`、`mae-kmh` 會被拒絕。
- `results_log.py:133` 補上必要欄位的數值型別檢查。
- `tests/test_malformed_update.py:166`、`:174` 與 `tests/test_results_log.py:87` 已加入對應測試。

原列表型指標漏洞已封住；下列是仍未涵蓋的數值範圍問題。

### [high] 整數用途指標仍接受 NaN／inf，合法 VD 可使聚合中止

**證據**

- `guard.py:115` 允許任何數值純量；`:119` 只限制 `partition-id`、`num-examples`，未限制其他計數欄位。
- `security.py:312` 的 `canonical_metrics()` 可序列化 NaN／inf，因此這些指標可以正常簽章。
- `results_log.py:30` 執行 `int(r.get("diverged", 0))`；`diverged=NaN` 會拋出 `ValueError`。
- `results_log.py:150` 執行 `int(r["dp-steps"])`；`dp-steps=inf` 會拋出 `OverflowError`。評估端的 `ft-diverged` 在 `:67`、`:185` 也有相同問題。
- `server_app.py:150` 將紀錄函式直接放在聚合回呼中，未捕捉上述例外。

**為什麼是問題**

持有合法金鑰的被入侵 VD，可上傳正常模型、合法筆數與簽章，只把 `diverged` 設為 NaN，就能通過閘道並使紀錄聚合拋例外。允許損失值為 NaN 以記錄發散是合理需求，但不能套用到之後必須轉成整數的計數欄位。

**建議怎麼驗證或修**

- 新增合法簽章測試，分別送入 `diverged=NaN`、`dp-steps=inf`、`ft-diverged=NaN`，使用實際紀錄回呼，確認惡意回覆被拒且正常回覆完成聚合。
- 依欄位用途檢查有限值、整數與範圍；發散旗標限於 0／1，步數限非負整數。紀錄入口同步補防禦性檢查。

### [medium] Krum 表宣稱所有組別微調後接近正常，與原始結果矛盾

**證據**

- `README.md:1820` 宣稱：「微調後 MAE 各組都在 2.116～2.160」。
- `results/krum32/a3_fedavg/summary.csv:2`、`:3`、`:4` 的 `finetuned_mae_kmh` 分別為 **134.320113、74.292242、64.641693**。
- 從這三列重算平均為 **91.084683**，遠超宣稱範圍。

**為什麼是問題**

這段文字會讓讀者以為即使 FedAvg 遭放大攻擊破壞，微調仍能恢復到正常準確度；實際數字顯示微調後仍嚴重失效。表中的攻擊失效結論與註解互相矛盾。

**建議怎麼驗證或修**

- 從表內各組 `summary.csv` 自動重算微調後平均，驗證文字所述範圍。
- 明列 FedAvg 攻擊組的例外；若範圍只指部分防禦組，明確列出適用組別。

本次未修改檔案。數字已直接核對並重算；漏洞屬靜態確認，測試未成功執行。

Python 最小重現未能啟動，後續執行授權也遭系統拒絕（`approval request failed`），因此不宣稱已動態重現。