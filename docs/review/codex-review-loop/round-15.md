# 第 15 輪審查（2026-12-14）

Codex 額度用完，這一輪改由 Claude Code 的 Code Reviewer 子代理唯讀審查，結果由主控逐項核對原始碼後才修。

## 採納並修正
1. 開伺服器端 client-level DP 時，和全域模型完全相同的更新（長度 0，含 float32 下溢成 0 的 1e-30）會讓 Flower 裁剪時除以零、整輪當掉。現在在聚合前擋掉並計入 `n_rejected`（`guard.py`，測試在 `tests/test_malformed_update.py`）。
2. Flower 的自適應裁剪算的是「被裁掉的比例」，卻套用 Andrew 等人以「沒被裁掉比例」寫的公式，裁剪值往反方向調；加雜訊時又用更新後的裁剪值。新增 `robust_agg.AdaptiveClipping` 修正兩處（`tests/test_adaptive_clip.py`，Flower 原版三個測試都失敗、修正版通過）。
3. 聚合方式不是 FedAvg（中位數、截尾平均、Krum 系列）時，client-level DP 的 ε 推導不成立。`server_app.py` 現在不報 ε，改寫說明。

## 待辦（未做）
- README 中用 Flower 原版自適應裁剪得到的兩個數字（2.355、2.507）尚未用修正版重跑，已在 README 標註。

## 驗證
- 全部測試 410 通過、1 略過；煙霧測試通過。
- 主表「全部防禦」兩列用修正後程式重跑 3 seed（`results/night26/main32_r15/`）：2.278／2.294，配對差值 +0.024／+0.005／+0.020，小於 seed 間差距 0.073，不顯著。
