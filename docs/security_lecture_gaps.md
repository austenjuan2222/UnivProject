# 安全講義缺口對照（2026-12-21，分支 claude/security-lecture-gaps）

對照的講義：智慧物聯網實務 Lecture 3（物聯網安全簡介）、Lecture 4（應用架構與 SSL/TLS）、Lecture 6（RFID 系統安全）、期末專題說明。
專案原本已經做的，以 `docs/EXPERIMENTS.md`「依課程講義補強」一節為準；這份只列這次比對的結果與新增的部分。
Lecture 7（行動通訊、5G、工作金鑰）由另一條分支 `claude/mec-hierarchical-fl` 處理，這裡不重做。

## 1. 逐項比對

| 講義 | 項目 | 專案原本 | 這次 |
|---|---|---|---|
| L3 p.6–9、p.55 | CIA 三要素 | 已有（DP、HMAC、Ed25519、斷線容忍） | — |
| L3 p.10、p.55 | 鑑別、不可否認、可稽核、可歸責 | 已有（各 VD 金鑰、`update-auth='ed25519'`、`audit.jsonl`） | 事件紀錄加上等級，正常／攻擊可並排比較（`security_events.py`） |
| L3 p.34 | 「系統在〔假設〕下對〔威脅〕提供〔安全要求〕」的寫法 | 沒有整理成這個句型 | 第 2 節 |
| L3 p.31、p.38 | Risk = 影響 × 可能性，排序威脅 | 沒有 | 第 3 節（主觀評分） |
| L3 p.35 | ATM：PIN 錯三次鎖卡 | **缺**：驗不過的更新每輪只是拒絕，同一個節點可以無限次重試 | `AuthLockout`：同一節點連續 3 次失敗鎖定幾輪 |
| L3 p.32 | OWASP IoT Top 10 | 沒有逐條對照 | 第 4 節 |
| L3 p.5、p.9 | 阻斷服務 | 斷線容忍、每來源連線數與請求數上限（預報網頁） | `TrafficMonitor`：同一輪送太多份、大小異常、沒註冊的節點 |
| L3 p.50 | 更新未簽章（智慧集線器裝假更新） | 已有：全域模型 Ed25519 簽章、伺服器金鑰鏈 | — |
| L4 p.9–14 | MAC | 已有 HMAC-SHA256（不用投影片的 H(K‖M)） | — |
| L4 p.9 | **機密性**：原始資料與 MAC 用對稱式加密 | **缺**：只有部署模式的 gRPC TLS；LoRa／5G 經 MEC 轉送時更新是明文 | `secure_record.py`：ChaCha20-Poly1305 |
| L4 p.9、p.77–84 | 記錄協定：分段、MAC 含序號、加密、加標頭 | **缺** | `secure_record.py`：依鏈路 MTU 分段、9 bytes 標頭、序號滑動視窗擋重送 |
| L4 p.15–42、p.89–92 | pre-master → master → key material；PRF；client/server write key 分開 | 部分：另一分支有每輪單把 HMAC 工作金鑰 | `derive_keys`：HKDF 從 master＋雙方亂數導出兩個方向各一組金鑰與 IV |
| L4 p.76 | Alert：warning／fatal | 沒有等級 | `RecordError.level`、事件等級；預設 MAC 錯就 fatal（照 TLS），`strict=False` 照 DTLS 只丟那包 |
| L4 p.10 | 壓縮（可選） | 上傳量化（`compress.py`） | 記錄層刻意不壓縮：先壓縮再加密會從長度洩漏內容（CRIME） |
| L4 p.33 | Cipher suite 協商 | — | 不做：固定一組演算法、不協商，也就沒有降級攻擊；代價是換演算法要更新兩端程式 |
| L4 p.44–75 | 握手、憑證、雙向認證 | 已有：部署模式 TLS＋SuperNode 公鑰註冊 | Demo 改用「安裝時登記節點↔編號」，不靠第一次出現的 TOFU |
| L6 p.14–15 | 偽造標籤 | 已有：SuperNode 認證、編號綁節點 | Demo 示範偷到金鑰的節點被擋（`id_binding_mismatch`） |
| L6 p.24 | 竊聽 | 只有 TLS 那一段 | `secure_record.py` |
| L6 p.25、p.34–35 | 重送；XOR＋時間戳 | 已有：簽章綁執行編號與輪次 | 記錄層再加每段序號，同一輪重送一包也抓得到 |
| L6 p.27 | 阻斷服務 | 同 L3 | 同 L3 |
| L6 p.20 | 雙向挑戰–回應 | 已有：TLS＋SuperNode；另一分支的每輪 RAND | 記錄層的 server random 每輪換新，舊一輪的封包解不開 |
| L6 p.37 | Kill（永久停用） | 已有：`scripts/revoke_vd.py` | 一再被鎖時發 fatal 事件 `revoke_recommended`，撤銷仍由管理者做 |
| L6 p.38 | 休眠／喚醒 | **缺**：只有永久撤銷 | 鎖定＝休眠，冷卻到期或管理者 `wake()` |
| L6 p.39 | 密碼保護 | 每台 VD 隨機金鑰，沒有共用密碼 | — |
| L6 p.30–32 | Hash-Lock、固定 metaID 可被追蹤 | 沒做 | 不做：VD 是公共設施，編號與位置本來就公開；車載裝置才需要輪換假名 |
| L6 p.46–59 | 隱私 | 已有：差分隱私、資料不出端 | — |
| 期末說明 | 「比較正常與異常情境下的系統紀錄及處理結果」、Demo 用資安事件紀錄 | 有實驗數字，沒有現成的事件紀錄 Demo | `scripts/security_demo.py` |

## 2. 安全宣告（Lecture 3 p.34 的句型）

- 在「VD 金鑰沒有外洩、伺服器可信」的假設下，本系統對「網路上能竊聽、攔截、竄改、插入封包的攻擊者（Dolev-Yao）」提供上傳更新的機密性、完整性與防重送（記錄層 AEAD＋序號、HMAC 綁輪次）。
- 在「被入侵的 VD 少於約三分之一」的假設下，本系統對「持有合法金鑰、送惡意更新的 VD」提供模型可用性（中位數、截尾平均、Multi-Krum；10 台以上要搭配裁剪或 Multi-Krum，14 台守不住，見 README 第 5 節）。
- 在「伺服器的 Ed25519 私鑰沒有外洩、VD 安裝時釘住正確的 `server.pub`」的假設下，本系統對「下發假模型的攻擊者」提供完整性。
- 在「傳輸層節點身分可信（開 SuperNode 認證，或 5G SIM 認證）」的假設下，本系統對「線上猜金鑰、灌爆驗證」提供鎖定；節點身分能被冒用時（例如 LoRa 的 DevAddr 可偽造），攻擊者可以替誠實 VD 製造失敗讓它被鎖，所以冷卻時間短、撤銷只建議不自動執行。
- 不提供：對伺服器本身的保護（伺服器被入侵就全部失效）；前向保密（長期金鑰外洩，錄下的舊流量可解）；對原始 5 分鐘紀錄的端到端 DP 保證（見 README 第 4 節）。

## 3. 風險排序（Risk = 影響 × 可能性，各 1～3 分，主觀評分）

| 威脅 | 影響 | 可能性 | 風險 | 對策 |
|---|---|---|---|---|
| VD 被入侵送惡意更新 | 3（模型壞掉，MAE 約 296） | 2 | 6 | 穩健聚合、驗證集檢查、串通偵測、撤銷 |
| 中間人竄改上傳 | 3 | 2 | 6 | HMAC、記錄層 AEAD |
| 偷到金鑰的節點冒充 VD | 3 | 1 | 3 | 節點綁定、金鑰輪替與到期 |
| 竊聽模型更新 | 1（更新有 DP、資料是公開路況） | 3 | 3 | 記錄層加密、安全聚合 |
| 線上猜金鑰／灌爆驗證 | 1 | 2 | 2 | 鎖定、異常流量偵測 |
| 下發假模型 | 3 | 1 | 3 | Ed25519 簽章、金鑰鏈 |

## 4. OWASP IoT Top 10（Lecture 3 p.32）

| 項目 | 本專案 |
|---|---|
| I1 弱密碼、寫死的密碼 | 沒有密碼；每台 VD 隨機 32 bytes 金鑰，沒有共用主密鑰（`security.provision_keys`） |
| I2 不安全的網路服務 | 部署模式只開 TLS；預報網頁預設只聽本機、限制每來源連線數與請求數 |
| I3 不安全的生態系介面 | 預報網頁沒有登入，只適合展示（README 第 7 節）；沒補 |
| I4 缺乏安全更新機制 | 全域模型 Ed25519 簽章、伺服器金鑰鏈；VD 程式本身的更新沒有簽章流程，沒補 |
| I5 不安全或過時的元件 | 投影片的 SSL 3.0／MD5／SHA-1／3DES 都沒用；用 HMAC-SHA256、Ed25519、X25519、ChaCha20-Poly1305 |
| I6 隱私保護不足 | 差分隱私、資料不出端 |
| I7 不安全的傳輸與儲存 | 傳輸：TLS＋記錄層；儲存：金鑰檔權限 600，沒有加密（實際部署應放 TPM） |
| I8 缺乏裝置管理 | 撤銷、輪替、到期、鎖定／喚醒 |
| I9 不安全的預設值 | 更新驗證、模型簽章預設開；網頁預設只聽本機 |
| I10 缺乏實體防護 | 沒有處理（VD 機箱被打開、金鑰被讀出，靠撤銷與輪替止血） |

## 5. 怎麼跑

```bash
python -m pytest tests/test_secure_record.py tests/test_security_events.py tests/test_security_demo.py
python scripts/security_demo.py --out results/security_demo   # 事件紀錄與對照表（Demo 用）
python scripts/record_overhead.py                             # 記錄層在 LoRa／5G 的成本
```

`security_demo.py` 不需要 Flower 和 PyTorch，模型更新用隨機數字代替，金鑰與簽章是專案原本的 `security.py`。
它還沒接進 `guard.py`（真正的 Flower 伺服器）；接法是在 `GuardedStrategy` 驗 HMAC 前先問 `AuthLockout.allowed(src_node_id)`、
驗不過時呼叫 `failure`，每輪結束呼叫 `TrafficMonitor.close_round`。
