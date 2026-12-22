# MEC 兩層聚合實驗（64 VD、20 輪、σ=1.1、seeds [1, 2, 3]、被入侵 無）

5G 斷線情境：VD 上行遺失 0%、基地台（size:8）斷線 0%

基準：mec:direction-multikrum-cap-secagg；seed 間差距（基準組最大−最小）= 0.005

| 設定 | 雲端每輪收到份數 | Multi-Krum 的 f（各 MEC） | MAE 平均 | 各 seed | 對基準的配對差值 | 判讀 |
|---|---|---|---|---|---|---|
| mec:direction-multikrum-cap-secagg | 2 | 3/0 | 2.249 | 2.248 / 2.247 / 2.252 | +0.000 / +0.000 / +0.000 | — |

⚠ 有 MEC 轄區太小，Multi-Krum 只能假設少於 3 台被入侵（每組至少要 2f+3 台）；被入侵的 VD 若集中在同一台 MEC，超過該組 f 的部分擋不住。

naive（下一筆＝最後一筆）MAE：2.548

回程流量（每輪雲端收到的上傳，float32）：
- direction：64 份 392.2 KB → 2 份 12.3 KB（少 97%）
