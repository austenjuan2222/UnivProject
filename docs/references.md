# 參考文獻（期末書面報告第四節草稿）

> 2026-12-21 依程式與文件實際用到的方法整理。放進 Word 前請逐條核對出處（年份、會議、頁碼），並刪掉報告沒有引用的條目。
> 格式暫用 APA 風格，老師若指定格式再改。

## 資料集

1. 交通部高速公路局（2024）。*交通資料庫：車輛偵測器 VD 即時與歷史資料（MOTC v2.0 VDLive）*。取自 https://tisvcloud.freeway.gov.tw/history/motc20/VD/ ——本專案國道 1 號北向／南向 VD 每分鐘資料（`scripts/download_vd.py`、`vd_parse.py`）。
2. 交通部（2020）。*即時路況資料標準 v2.0（VD 車輛偵測器資料格式）*。——`vd_parse.py` 解析欄位依此標準。

## 聯邦學習與框架

3. McMahan, B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). Communication-efficient learning of deep networks from decentralized data. *AISTATS 2017*. ——FedAvg（`server_app.py`、`robust_agg.py`）。
4. Beutel, D. J., et al. (2020). Flower: A friendly federated learning framework. *arXiv:2007.14390*. ——Flower 1.26（`client_app.py`、`server_app.py`）。
5. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*. ——模型與訓練（`task.py`）。

## 差分隱私

6. Abadi, M., et al. (2016). Deep learning with differential privacy. *ACM CCS 2016*. ——DP-SGD（逐樣本裁剪＋高斯雜訊）。
7. Mironov, I. (2017). Rényi differential privacy. *IEEE CSF 2017*. ——RDP accountant（`privacy.py`）。
8. Yousefpour, A., et al. (2021). Opacus: User-friendly differential privacy library in PyTorch. *arXiv:2109.12298*. ——Opacus。

## 穩健聚合與安全聚合

9. Blanchard, P., El Mhamdi, E. M., Guerraoui, R., & Stainer, J. (2017). Machine learning with adversaries: Byzantine tolerant gradient descent. *NeurIPS 2017*. ——Krum／Multi-Krum（`robust_agg.py`、`mec.py`）。
10. El Mhamdi, E. M., Guerraoui, R., & Rouault, S. (2018). The hidden vulnerability of distributed learning in Byzantium. *ICML 2018*. ——Bulyan。
11. Yin, D., Chen, Y., Ramchandran, K., & Bartlett, P. (2018). Byzantine-robust distributed learning: Towards optimal statistical rates. *ICML 2018*. ——座標中位數、截尾平均。
12. Bonawitz, K., et al. (2017). Practical secure aggregation for privacy-preserving machine learning. *ACM CCS 2017*. ——成對遮罩安全聚合（`secagg.py`）。
13. Shamir, A. (1979). How to share a secret. *Communications of the ACM, 22*(11), 612–613. ——斷線 VD 遮罩復原。

## 密碼學標準（通訊安全）

14. Krawczyk, H., Bellare, M., & Canetti, R. (1997). *HMAC: Keyed-hashing for message authentication*（RFC 2104）。——上傳更新 HMAC-SHA256（`security.py`）。
15. Josefsson, S., & Liusvaara, I. (2017). *Edwards-curve digital signature algorithm (EdDSA)*（RFC 8032）。——全域模型 Ed25519 簽章。
16. Langley, A., Hamburg, M., & Turner, S. (2016). *Elliptic curves for security*（RFC 7748）。——X25519 金鑰交換。
17. Krawczyk, H., & Eronen, P. (2010). *HMAC-based extract-and-expand key derivation function (HKDF)*（RFC 5869）。——`secure_record.py`。
18. Nir, Y., & Langley, A. (2018). *ChaCha20 and Poly1305 for IETF protocols*（RFC 8439）。——記錄層加密。

## 5G 與行動通訊

19. ITU-R (2017, November). *Minimum requirements related to technical performance for IMT-2020 radio interface(s)*（Report ITU-R M.2410-0）。——`scripts/fiveg_budget.py` 的 5G 速率與延遲假設：第 4.3 節使用者體驗速率（Dense Urban，下行 100／上行 50 Mbit/s）、第 4.7.1 節使用者平面延遲（eMBB 4 ms、URLLC 1 ms，無負載小封包）、第 4.8 節連線密度每平方公里 100 萬台。
20. LoRa Alliance (2017). *LoRaWAN 1.1 Specification*. ——LoRa 對照組（`scripts/lpwan_budget.py`）。
21. ETSI (2016). *Mobile Edge Computing (MEC); Framework and Reference Architecture*（ETSI GS MEC 003）。——兩層聚合 MEC 架構（`mec.py`）。

## 課程講義

22. 大同大學智慧物聯網實務課程講義：Lecture 3 物聯網安全簡介、Lecture 4 應用架構與 SSL/TLS、Lecture 6 RFID 系統安全、Lecture 7 行動通訊、智慧交通與智慧交通實作（115 學年度第 1 學期，TronClass）。

## 程式碼與工具

23. 本專案程式碼：austenjuan2222/UnivProject（GitHub）。
24. 圖表：`docs/figures/*.png` 皆由本專案 `scripts/plot_*.py` 產生，非引用他人圖表。

## 第 3 節「5G 行動通訊導入方式」新增（2026-12-28）

> 編號接在 24 之後，`docs/report_section3_5g.md` 用的就是這些編號。2026-12-28 已在 itu.int、etsi.org 官方文件核對標題、版本與日期；第 19 條同時核對。

25. ITU-R (2015, September). *IMT Vision – Framework and overall objectives of the future development of IMT for 2020 and beyond*（Recommendation ITU-R M.2083-0）。——5G 三種使用情境 eMBB／mMTC／URLLC。
26. ITU-R (2008). *Requirements related to technical performance for IMT-Advanced radio interface(s)*（Report ITU-R M.2134）。——第 4.5.2 節：4G 使用者平面延遲需求為無負載時小於 10 ms，與 5G 比較用。
27. 3GPP (2020). *System architecture for the 5G System (5GS)*（3GPP TS 23.501 V15.11.0, Release 15；ETSI TS 123 501 V15.11.0, 2020-10）。——第 5.13 節邊緣運算、第 5.15 節網路切片。
28. 3GPP (2020). *Security architecture and procedures for 5G System*（3GPP TS 33.501 V15.9.0, Release 15；ETSI TS 133 501 V15.9.0, 2020-08）。——第 6.1.3.2 節 5G AKA、第 6.12 節用戶身分保護（SUCI）。

第 3 節同時引用既有的 1、9、12、14、15、19、20、21、22。
