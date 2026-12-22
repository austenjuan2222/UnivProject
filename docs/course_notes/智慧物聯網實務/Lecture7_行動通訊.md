# Lecture 7 行動通訊技術與安全機制演進（1G～5G）part 1
來源：TronClass 智慧物聯網實務 activity 923425「1151-智慧物聯網實務-Lecture 7 行動通訊技術與安全機制演進 part 1.pptx」，71 頁。預覽文字轉錄，無圖片；pptx 文字層偶有錯字或斷字，已依語意重排。

## p.1
01 行動通訊基礎。行動通訊讓使用者在移動時仍能交換語音、文字、影像與感測資料；早期以通話為主，後續增加簡訊、行動上網、影音串流及智慧物聯網。從 1G 到 5G，不只速率提升，無線接取、核心網路、訂戶管理與安全保護也持續演進。1G/2G：語音與簡訊｜3G：行動上網｜4G：高速 IP 封包網路｜5G：智慧物聯網。網路都要回答：誰可以連線？資料如何安全送達？

## p.2
什麼是行動通訊：通訊是把語音、文字、影像或感測資料從傳送端送到接收端，分有線與無線。行動通訊利用無線傳輸及移動性管理，讓手機、平板、車輛在移動中仍能用網路服務。流程：手機/物聯網設備 → 基地台 → 電信業者網路 → 遠端服務（火車上看影片並非直接與影片伺服器無線通訊）。

## p.3
網路基本組成：UE（User Equipment）收發無線訊號；基地台（Base Station）提供無線接取；核心網路（Core Network）管理訂戶身分、連線、位置與資料轉送並連外部網路；回傳網路（Backhaul）可用光纖或微波，整條路徑不全是無線。看影片速度也受基地台負載、回傳網路與遠端伺服器效能影響。

## p.4
蜂巢式網路（Cellular Network）把服務區劃分成多個 Cell，讓有限頻譜在不同地區重複使用。一座基地台可用不同方向天線或頻段服務多個 Cell。六邊形只是理論示意，實際涵蓋受地形、建物、發射功率、頻率與干擾影響。

## p.5
換手與位置更新：連線狀態移動時，網路依訊號量測、負載與政策協調換手（Handover）到適合的 Cell；閒置狀態（Idle Mode）手機依基地台廣播與訊號品質做 Cell Reselection；跨越位置管理區域時要更新位置，讓網路在有來電或資料時找得到手機。

## p.6
1G：類比訊號傳語音，可移動中通話；缺乏完善身分驗證與加密，容易被竊聽及門號遭冒用。2G：轉為數位通訊，提升品質與頻譜效率，支援簡訊與低速資料；GSM 導入訂戶身分驗證及無線介面加密；GPRS、EDGE 提供封包資料服務，具備基本行動上網。

## p.7
3G：因應網際網路需求提高速率，可瀏覽網頁、收發郵件、視訊通話、看影片。UMTS 同時支援電路交換與封包交換，並導入雙向認證及訊息完整性保護。

## p.8
4G：以 LTE（Long Term Evolution）及後續演進為代表，採以 IP 封包交換為基礎的架構，提升速率、降低延遲，高畫質串流、即時視訊、行動遊戲與雲端服務普及。語音可透過 VoLTE 在 IP 封包網路傳輸。

## p.9
5G：除了更高速率，也著重低延遲、高可靠度及大量設備連線。透過 NR（New Radio）、網路切片（Network Slicing）、邊緣運算（Edge Computing）及更具彈性的核心網路架構，把應用從個人手機延伸到智慧製造、智慧交通、智慧電網與工業物聯網。不同應用需求不同（影片要頻寬、機械手臂要指令在指定時間可靠送達、智慧電表要大量連線與低耗電），所以 5G 不只是更快的 4G，而是更具彈性的通訊系統。

## p.10 1G～5G 比較
| 世代 | 代表技術 | 主要服務 | 網路架構 | 安全機制 |
|---|---|---|---|---|
| 1G | AMPS | 類比語音 | 電路交換 | 缺乏完善認證與加密 |
| 2G | GSM | 語音、簡訊 | 電路交換；後續加入封包交換（GPRS/EDGE） | 單向認證、無線加密 |
| 3G | UMTS/WCDMA | 行動上網 | 電路交換與 IP 封包交換並存 | 雙向認證、訊令完整性 |
| 4G | LTE/LTE-A | 高速影音 | 全 IP 封包交換（All-IP） | EPS-AKA、分層安全 |
| 5G | NR/5GC | 智慧物聯網 | 全 IP；核心網路模組化、服務導向架構（SBA） | 5G-AKA 等、身分隱私 |
3G 已能用 IP 封包上網但語音仍主要用電路交換；4G 把語音與資料整合到 IP 封包網路；5G 延續並以更彈性的核心功能、網路切片、邊緣運算滿足不同需求。

## p.11
電路交換（Circuit Switching）：通訊前建立連線並保留網路資源到結束才釋放（保留的是傳輸資源，不一定是一條實體電線）。傳統電話與 GSM 語音為典型。優點：資源與傳輸特性容易預期；缺點：未使用的保留資源無法給其他連線。像預約一條專用車道。

## p.12
封包交換（Packet Switching）：資料切成封包（含資料與控制資訊），網路設備依資訊轉送。不同使用者共用資源，適合網頁、郵件、影音與物聯網；流量過大可能排隊增加延遲或遺失封包。封包可走相同或不同路徑，網路可用 QoS（Quality of Service）管理優先順序與資源。4G、5G 以封包交換為主。

## p.13 延伸觀念：CIA
機密性（只有授權者可讀，例如加密通話）、完整性（確認未被未授權修改，例如偵測控制指令被竄改）、可用性（合法使用者需要時能用，例如基地台故障時仍有其他服務）。加密不能單獨解決所有問題（基地台被干擾仍可能無法通話）。

## p.14 延伸觀念：無線通訊安全威脅
無線電波會向周遭傳播，未授權者可能接收。竊聽＝讀取；竄改＝改變；冒用＝以他人身分取得服務；阻斷服務＝使合法使用者無法連線。被動攻擊觀察資料，主動攻擊修改、插入或阻斷訊息。手機訊號有加密不代表不會被干擾或被假冒網路攻擊。

## p.15
1G 與安全風險：AMPS（Advanced Mobile Phone System）為代表，類比無線語音，認證與加密保護不完整。MIN（Mobile Identification Number）識別行動服務、ESN（Electronic Serial Number）識別設備，部分識別資訊可能在無線介面暴露造成冒用；類比語音可能遭未授權接收。數位化本身不等於加密。知道 MIN/ESN 不代表能證明是合法使用者，所以 2G GSM 導入秘密金鑰與身分驗證。

## p.16 延伸觀念：識別、身分驗證與授權
識別（Identification）＝提出身分（帳號、IMSI、設備序號）；身分驗證（Authentication）＝證明具有該身分（例如用秘密金鑰計算認證回應）；授權（Authorization）＝確認身分後判斷可否使用特定服務（上網、國際漫遊）。

## p.17
02 GSM 網路架構。2G 改為數位通訊，提升頻譜效率並導入錯誤更正與安全機制。GSM（Global System for Mobile Communications）為代表標準，其他有 IS-95（cdmaOne）、IS-136。提供數位語音、SMS、低速資料。

## p.18
GPRS（General Packet Radio Service，常稱 2.5G）在 GSM 上加入封包交換，依實際需求使用共用資源；EDGE（Enhanced Data Rates for GSM Evolution，常稱 2.75G）改進調變與編碼提高效率。兩者都是 GSM 的演進，為 3G 奠基。

## p.19
GSM 安全與國際漫遊：SIM（Subscriber Identity Module）保存訂戶識別資訊與長期秘密金鑰；GSM 主要是網路對訂戶的**單向認證**，手機無法驗證網路是否合法；無線介面加密不代表整條路徑受保護。國際漫遊需設備支援當地技術與頻段、訂戶有漫遊權限、業者間有合作協議。

## p.20
GSM 架構：MS（Mobile Station）、BSS（Base Station Subsystem）、NSS（Network and Switching Subsystem）。語音路徑 MS → BTS → BSC → MSC → 電話網路；HLR、VLR、AuC 是管理與認證支援，不轉送語音。

## p.21
MS＝ME（手機設備）＋SIM；BSS 含 BTS 與 BSC；NSS 負責交換、訂戶與認證管理。一個 MSC 服務多個 LA（Location Area），每個 LA 含多個 Cell；跨 LA 才可能需要更新位置。

## p.22 延伸觀念：秘密金鑰與安全晶片
金鑰是演算法參數（位元資料），不是登入密碼。SIM/USIM 與業者認證中心持有對應長期秘密金鑰；晶片在內部執行認證運算，不交出長期秘密；無線介面只傳挑戰與回應。演算法可以公開，安全性不應依賴隱藏演算法；金鑰需安全儲存、存取控制、生命週期管理。一般 App 不應能讀 SIM/USIM 的長期秘密。

## p.23
ME（Mobile Equipment）＝手機硬體；SIM 保存訂戶身分與長期秘密金鑰 Ki。IMSI（International Mobile Subscriber Identity）辨識訂戶；IMEI（International Mobile Equipment Identity）辨識設備；電話號碼是供他人撥打的服務號碼。IMSI＝MCC（行動國家碼）＋MNC（行動網路碼）＋MSIN（行動訂戶識別號）。換手機沿用 SIM 通常仍可用原門號。

## p.24
BTS（Base Transceiver Station）提供無線收發；BSC（Base Station Controller）管理多個 BTS 的無線資源與換手；MSC 負責較上層交換與移動管理。3G 由 RNC 扮演類似 BSC 角色；4G 把部分控制功能整合到基地台。

## p.25
核心網路：MSC（Mobile Switching Centre）負責電路交換、通話控制、移動性服務；HLR（Home Location Register）保存訂戶資料與服務位置；VLR（Visitor Location Register）保存目前服務區域的暫時資料，常與 MSC 整合；AuC（Authentication Centre）管理長期秘密金鑰、產生認證參數，不必交付長期金鑰。

## p.26
位置更新與來電尋呼：進入新 LA 時啟動位置更新（Location Updating）；有來電時在相關位置區域尋呼（Paging），手機回應後建立通話。手機讀取 LAI（Location Area Identity），不必每次閒置 Cell 改變都更新核心網路；網路只需知道大致區域，不需 GPS 座標。

## p.27 跨 VLR 位置更新
MS 送 TMSI/舊 LAI → 新 VLR 向舊 VLR 查詢 IMSI → 新 VLR 向 HLR 更新位置、取得訂戶資料 → 必要時重新認證、分配新 TMSI → HLR 通知舊 VLR 取消位置紀錄。

## p.28 來電路由
外部網路（PSTN、PLMN）把來電導向 GMSC（Gateway MSC）→ GMSC 依號碼向 HLR 查路由 → HLR 向目前 MSC/VLR 取得 MSRN（Mobile Station Roaming Number）→ 回覆 GMSC → GMSC 依 MSRN 路由至服務 MSC → 尋呼手機建立通話。MSRN 像總機的臨時轉接號碼。

## p.29 延伸觀念：永久與暫時識別碼
永久識別碼（IMSI）反覆在空中傳送會增加追蹤風險；暫時識別碼（TMSI）由網路分配並保留與永久身分的對應。暫時識別碼不是加密金鑰，也不是驗證憑證；首次接取或識別失敗時仍可能需要 IMSI。像取餐號碼：減少公開姓名，但不等於完全匿名。

## p.30
TMSI（Temporary Mobile Subscriber Identity）由服務網路分配，用於部分後續信令，降低 IMSI 在無線介面反覆出現。網路無法識別暫時身分時仍可能要求 IMSI。TMSI 不是把 IMSI 固定加密的值，也不是通訊加密金鑰，不保證完全匿名。

## p.31
03 GSM 安全機制。三個核心目標：身分驗證（Authentication）、機密性（Confidentiality）、完整性（Integrity）。三者不同：加密不必然能確認對方身分或偵測竄改。GSM 主要改進是訂戶認證與無線介面加密。授權決定已驗證身分可用哪些服務；訊息認證碼可用秘密金鑰檢查是否被修改。比喻：認證像驗票、機密性像不透明信封、完整性像防偽封條。

## p.32 延伸觀念：明文、密文與加密
明文（Plaintext）、密文（Ciphertext）；加密 E(K,M)＝C、解密 D(K,C)＝M。加密主要保護機密性；編碼、壓縮、轉二進位（如 Base64）不等於加密。

## p.33 延伸觀念：對稱與非對稱密碼學
對稱式用共享秘密，適合大量資料（AES 為常見區塊加密）；非對稱式用公鑰/私鑰，用於數位簽章、金鑰建立。GSM 與 UMTS AKA 建立在訂戶與認證中心共享的長期秘密上，不是公鑰認證。

## p.34 延伸觀念：長期秘密與工作金鑰
長期秘密金鑰（Long-term Key）於開通時建立，用於認證與金鑰衍生；工作金鑰（Session Key）由認證運算取得，用於特定連線，可更新。不同用途用不同金鑰以隔離風險。GSM：Ki＋RAND → Kc；UMTS：K＋RAND 等 → CK、IK。

## p.35 延伸觀念：位元、位元組與十六進位
1 bit＝0 或 1；8 bits＝1 byte；十六進位每位代表 4 bits（1010 1100＝AC）。128 bits＝16 bytes＝32 個十六進位數字。長度是資料大小，不代表演算法安全強度相同。

## p.36
GSM 的 A3、A8、A5：A3 以 Ki＋RAND 算 32 位元 SRES（Signed Response，認證回應）；A8 產生 64 位元 Kc（加密金鑰）；A5 用 Kc 與參數產生金鑰流保護無線介面。A3/A8 可合併實作但輸出用途不同；A5 有多種版本。SRES＝認證答案、Kc＝本次通訊加密金鑰、Ki＝長期秘密，不應混為一把金鑰。

## p.37
同上，以流程圖呈現：Ki＋RAND → A3 → SRES（身分驗證）；Ki＋RAND → A8 → Kc → A5 → 密文（加密準備），兩條分支可分開理解。

## p.38 延伸觀念：挑戰與回應
驗證端提出挑戰值，持有秘密的一方以密碼學函數計算回應，驗證端比對預期回應。RAND 不必保密，秘密金鑰才要保護；公開題目與答案也不能推算出秘密（實際用密碼學函數）。

## p.39 延伸觀念：亂數、序號與重播攻擊
重播攻擊（Replay Attack）：把以前截取的合法訊息再傳一次。RAND 不可預測使舊回應無法通過新挑戰；SQN（Sequence Number）用於判斷認證資料是否在可接受序號範圍（檢查是否過舊），功能與 RAND 不同。

## p.40
Challenge–Response：證明持有秘密而不傳送秘密。網路送 RAND（隨機挑戰值）→ SIM 用 Ki 與 RAND 算 SRES → 手機回傳 SRES（不傳 Ki）→ 網路比對預期 SRES。每次用新 RAND，舊回應不能重用。

## p.41
GSM 認證三元組（Authentication Triplet）：AuC 用長期 Ki 產生 RAND、SRES、Kc，經所屬電信網路提供服務網路。服務網路送 RAND 並比對回應；SIM 用同樣 Ki 算 SRES 與 Kc。AuC 提供的是三元組而非 Ki。

## p.42 GSM 訂戶身分驗證完整流程
MS →（接取請求/TMSI）→ VLR →（IMSI/認證請求）→ HLR/AuC → 回 RAND、SRES₁、Kc → VLR 把 RAND 傳給 MS → SIM 用本機 Ki 算 SRES₂ 與 Kc，回傳 SRES₂ → 比對 SRES₁ = SRES₂ 才通過。Ki 不傳給服務網路，也不經無線介面。

## p.43 延伸觀念：XOR
逐位元運算，相同為 0、不同為 1；可逆：(M ⊕ S) ⊕ S = M。例：1010 ⊕ 1100 = 0110；0110 ⊕ 1100 = 1010。XOR 本身不是完整的安全加密，安全性取決於金鑰流難以預測且不重複使用。A5 與 UMTS f8 都用金鑰流與資料做這類運算。

## p.44 延伸觀念：金鑰流與串流加密
金鑰流（Key Stream）由加密函數依金鑰及參數（方向、計數器等）產生；傳送端 M ⊕ S = C，接收端用相同金鑰流 C ⊕ S = M。不得任意重複使用同一段金鑰流。長期金鑰、工作金鑰、金鑰流是不同東西（Kc 或 CK 是工作金鑰，不直接拿來 XOR）。

## p.45
GSM 無線介面加密：A5 依 Kc 與無線參數產生金鑰流，與明文 XOR 得密文。保護範圍是 MS 與 BTS 之間的無線介面，**不是端對端加密**。

## p.46
SIM 與 AuC 各自用 Ki、RAND 透過 A8 得到相同 Kc；服務網路用三元組取得 Kc，不需長期秘密。加解密端點是 MS 與 BTS（不是 HLR）。資料離開基地台後仍需其他安全機制保護。

## p.47 延伸觀念：無線加密不等於端對端加密
無線介面加密保護手機與無線接取網路之間（傳統 GSM 終止於 BTS；UMTS 依協定層由 UE 與 RNC 等處理）；離開後仍經核心網路、外部網路、應用伺服器。HTTPS 用 TLS 保護用戶端到服務端，範圍不同，兩者可同時存在。登入網銀即使行動網路已加密仍應用 HTTPS。

## p.48
GSM 單向認證的限制：網路驗證訂戶，手機無法驗證網路，假冒網路（假基地台）成為重要風險。早期加密強度有限，一般信令缺乏密碼學完整性保護；降級（改用較舊或保護較弱的連線方式）可能失去新世代的安全能力。所以 3G 加入雙向認證。

## p.49 延伸觀念：單向、雙向認證與假冒網路
單向認證只驗證一方（GSM：網路驗證訂戶）；雙向認證（Mutual Authentication）雙方都能驗證，UMTS AKA 加入訂戶對網路認證資料的驗證。雙向認證可降低假冒網路風險，但不能保證阻止所有假基地台、降級或初始信令攻擊。

## p.50
從 GSM 進入 3G 要改進什麼：行動上網帶來更多資料與隱私保護需求。2G 已有加密；3G 新增**雙向認證**及**信令完整性**，並強化機密性。UMTS 延續共同持有長期秘密的設計，增加 UE 驗證認證權杖與序號有效範圍，並分離加密與完整性金鑰。重點不只是加密更強，而是手機也能驗證網路、檢查控制訊息是否被修改。

## p.51
04 3G 網路與安全。UMTS（Universal Mobile Telecommunications System）為代表 3G，無線介面含 WCDMA（Wideband Code Division Multiple Access）；其他 3G 技術有 CDMA2000、TD-SCDMA。本課以 UMTS 安全架構為主。3G 同時提供電路交換語音與封包資料。WCDMA 以不同碼序列區分共用頻率中的訊號。

## p.52
3G 發展目的：讓行動通訊整合網際網路功能，提供更快的資料傳輸（影片串流、線上遊戲），手機具備類似電腦的上網能力。

## p.53 3G 基本架構
Node B（3G 基地台，可服務一或多個 Cell）；RNC（Radio Network Controller，管轄一或多個 Node B，負責其間換手與無線資源管理）；核心網路：MSC 提供電路交換，SGSN（Serving GPRS Support Node）管理封包服務並經 GGSN 連外部資料網路；VLR 儲存目前服務區用戶資料；HLR 儲存所屬訂戶服務與位置資料。封包路徑為 RNC → SGSN → GGSN，不經 MSC。

## p.54
AuC：儲存所屬訂戶 IMSI 與對應認證金鑰。MS＝ME＋UICC 卡（Universal Integrated Circuit Card），UICC 內含 USIM（Universal Subscriber Identity Module），執行 f1～f5 認證與金鑰運算（代表性實作 MILENAGE）；ME 執行 f8、f9 等安全函數（代表性實作以 KASUMI 為基礎）。

## p.55
（圖頁）圖中省略 SGSN。正確 3G 封包路徑：UE → Node B → RNC → SGSN → GGSN。

## p.56 第三代行動系統的安全機制
2G GSM 只有網路對用戶的鑑別，沒有用戶對網路的鑑別（無法防止合法用戶進入非法網路）。3G 增加用戶對網路的鑑別，並強化機密性、新增控制信令完整性保護。
用戶身分隱密性：與 2G 相似，用 TMSI 識別身分，減少 IMSI 使用次數以降低被截取風險。

## p.57
VLR 可依程序重新分配新 TMSI 給 MS（TMSI 不是認證憑證）；重新分配時可透過已啟用的無線加密保護；MS 解出 TMSI 後更新 USIM 紀錄並回覆 VLR。用戶在不同 VLR 服務區時可執行雙向認證；新 VLR 在通過鑑別後指派新 TMSI 並更新舊對應紀錄。

## p.58
（圖：用戶身分隱密程序）原圖勘誤：SIM 應為 USIM；VLR 負責分配 TMSI；無線加解密由 UE 與 RNC 的安全機制處理。

## p.59 延伸觀念：雜湊與 MAC
雜湊函數把任意長度資料轉成固定長度摘要（如 SHA-256），難以反推；一般雜湊不用秘密金鑰，攻擊者改資料後可重算摘要。MAC（Message Authentication Code）用秘密金鑰與資料產生驗證值，持有金鑰的接收端可檢查是否被修改。Hash(M)＝檔案指紋；MAC(K,M)＝只有持有共同秘密的人能做的防偽封條；MAC 不等於加密。

## p.60 延伸觀念：AKA（Authentication and Key Agreement）
同時處理身分驗證與建立後續保護用的金鑰。AuC 用長期秘密 K 與 RAND 等產生認證向量；USIM 用相同秘密做對應運算。UMTS 認證五元組：RAND、XRES、CK、IK、AUTN。AUTN 讓 USIM 驗證網路的認證資料；XRES 讓服務網路驗證訂戶；CK/IK＝加密與完整性金鑰。五元組不含長期秘密 K。

## p.61 網路與用戶的雙向鑑別（AuC 產生鑑別參數）
1) 用戶進入新 VLR 區域時先用 TMSI 識別，必要時以挑戰與回應確認身分。
2) VLR 依 TMSI 向舊 VLR 查 IMSI，再由 AuC 查對應秘密金鑰 K，管理/產生序號 SQN、隨機挑戰值 RAND、認證管理欄位 AMF，經 f1～f5 五個演算法算出訊息驗證碼 MAC、期望回應 XRES、加解密金鑰 CK、完整性金鑰 IK、匿名金鑰 AK，組成 AUTN，把 RAND、XRES、CK、IK、AUTN 五元組提供給服務網路。

## p.62 延伸觀念：AUTN 組成
AUTN（Authentication Token，128 bits）＝ (SQN ⊕ AK)[48 bits] ‖ AMF[16 bits] ‖ MAC-A[64 bits]（‖ 表串接）。USIM 用 K 與 RAND 算 AK 還原 SQN，再算 XMAC 與 MAC-A 比對，接著檢查 SQN 是否在可接受範圍。AK 用於遮蔽 SQN；MAC-A 驗證認證資料，不是一般控制信令的 MAC-I。

## p.63 用戶端產生鑑別參數
3) VLR 傳 RAND 與 AUTN = (SQN ⊕ AK) ‖ AMF ‖ MAC 給用戶。USIM 存有相同 K，用 K 與 RAND 經 f2、f3、f4、f5 算出 RES、CK、IK、AK，用 AK 還原 SQN，再用 SQN、K、RAND、AMF 經 f1 算 XMAC。
4) 用戶確認 XMAC＝收到的 MAC，再檢查 SQN 範圍；正確就確信網路合法。
5) 完成網路鑑別後把 RES 送回 VLR。
6) VLR 比對 RES 與 AuC 給的 XRES，相同則確認用戶身分，不同則拒絕服務。
7) 通過鑑別後仍須依程序啟用安全機制，才進行受保護通訊。

## p.64 AMF（Authentication Management Field）
AUTN 的 16 位元欄位，由網路端設定，傳到 UE。作用：提供特定網路設定資訊（指示 UE 如何處理特定認證過程，用途須符合標準與業者定義）；確保認證彈性（部分位元可供業者依規範設定）；保護欄位完整性（AMF 參與 MAC 計算，USIM 可檢查是否被竄改）。

## p.65 AMF 實際例子
AMF 為 16 位元欄位，例如 0000 0000 0000 0000 僅為格式示例；實際位元意義依標準與業者定義，不能解讀為啟用全部安全功能。AMF 不是直接指定 KASUMI 的通用指令；漫遊時加密與完整性演算法由安全模式程序依設備能力與網路政策選擇。

## p.66 延伸觀念：AES、MILENAGE、KASUMI
AES（Advanced Encryption Standard）：對稱式區塊加密，區塊 128 位元。MILENAGE：以 AES-128 為基礎的一組 UMTS AKA 函數實作，用 K、RAND、OP/OPc 等參數產生不同認證值與金鑰。KASUMI：另一種區塊加密演算法，可作為 UMTS UEA1/UIA1 的基礎，用途與 AKA 函數不同。

## p.67 MILENAGE f1～f5
f1：產生 MAC（驗證 AKA 認證資料）｜f2：產生 RES（認證用戶身分）｜f3：產生 CK（機密性）｜f4：產生 IK（完整性）｜f5：產生 AK（隱藏 SQN，保護隱私）。五個函數共用同一台 AES，雖然共用 RAND 與 K，但用 OP/OPc 及不同資料轉換產生不同輸出。f1 的 MAC 用於 AKA 認證；一般控制信令完整性由 f9 處理。

## p.68 延伸觀念：MAC-A 與 MAC-I
MAC-A：AKA 中由 f1 產生，驗證 AUTN 的認證資料（用長期秘密 K）。MAC-I：UMTS 控制信令完整性的認證碼，由 f9 用 IK 及訊息、方向、計數器等產生；接收端算 XMAC-I 比對。f8 用 CK 做機密性。CK 與 IK 不應混用。

## p.69 控制信令完整性機制（f9）
IK 由 AuC 與用戶端以 K 與 RAND 經 f4 算出。傳送端把 Message、1 位元 Direction、32 位元時變序號 Count-I、32 位元網路端變數 Fresh 與 IK 經 f9 算出 MAC-I，連同控制訊息送出；驗證端以相同程序算 XMAC-I 比對，相同即驗證完整性。用戶與網路雙向的控制信令都可透過 MAC-I 驗證。原圖勘誤：MAC-1 應為 MAC-I。

## p.70 資料加解密機制（f8）
加密金鑰 CK 由 f3 算出。傳送端把 5 位元 Bearer 識別碼、1 位元 Direction、32 位元 Count-C、16 位元 Length 與 CK 經 f8 算出金鑰流區塊（Key Stream Block），與明文 XOR 得密文；接收端算出相同金鑰流 XOR 還原明文。

## p.71 2G/3G 資安觀念總結
GSM：Ki、RAND、A3/A8 取得認證回應與工作金鑰，A5 保護無線介面機密性。UMTS AKA：長期秘密 K、RAND、SQN、AUTN 建立雙向認證並取得 CK、IK；f8 加密、f9 控制信令完整性；暫時識別碼降低永久身分暴露。
| 目標 | 機制 |
|---|---|
| 身分驗證 | SRES/RES、XRES、AUTN |
| 機密性 | A5/f8；Kc/CK |
| 完整性 | f9；IK |
| 隱私及重播防護 | TMSI、RAND、SQN |
從 2G 到 3G 的重點不只是加密更強，而是認證方向、完整性保護與金鑰用途的分工更完整。

（備註：本份為 part 1，內容到 3G UMTS 為止；4G LTE／5G 的詳細架構與 5G-AKA 只在 p.1–10 概述。TronClass 上目前只有 part 1。）
