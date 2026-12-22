# 資安事件紀錄：正常 vs 攻擊

8 台 VD、6 輪、上行 LoRa SF7（每包 ≤ 242 bytes）。

| 事件 | 等級 | 正常 | 攻擊 |
|---|---|---|---|
| accepted | info | 48 | 46 |
| bad_shape | warning | 0 | 1 |
| blocked_while_locked | warning | 0 | 3 |
| duplicate_from_node | warning | 0 | 5 |
| flood | warning | 0 | 2 |
| id_binding_mismatch | warning | 0 | 1 |
| lockout | warning | 0 | 1 |
| replay | warning | 0 | 1 |
| size_anomaly | warning | 0 | 7 |
| unknown_node | warning | 0 | 7 |
| bad_model_signature | fatal | 0 | 1 |
| bad_record_mac | fatal | 0 | 5 |

| 情境 | 每輪收下的更新數 |
|---|---|
| 正常 | 8 8 8 8 8 8 |
| 攻擊 | 8 7 8 8 7 8 |
