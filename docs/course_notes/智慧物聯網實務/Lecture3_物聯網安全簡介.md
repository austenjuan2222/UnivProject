# Lecture 3 物聯網安全簡介 v2（臺大 蕭旭君，教育部聯盟教材）
來源：TronClass 智慧物聯網實務 activity 906706「1151-智慧物聯網實務-Lecture 3 物聯網安全簡介 v2.pdf」，共 55 頁。文字由預覽轉錄，無圖片。

## p.1
物聯網安全簡介 Introduction to IoT security。National Taiwan University Hsu-Chun Hsiao。教育部補助 智慧晶片應用與聯網技術課程推廣計畫 / 智慧物聯基礎技術聯盟 [聯盟教材]

## p.2
單元目標：讓同學思考物聯網可能的資安弱點，及應達成之資安需求。完成後應能：
- 指出不同應用領域（如自動車與穿戴式裝置）的不同資安需求
- 透過真實攻擊案例，理解設計和實作防禦的困難點（如效能限制、成本考量、人為錯誤等）
- 了解物聯網技術對隱私或倫理可能帶來的影響

## p.3
Outline：What's new about IoT security? / IoT attack surface / Example: Samsung SmartThings / Challenges to securing IoTs / Practice。建議搭配實驗 Lab1: IoT search engine

## p.4
What's new about IoT security?

## p.5
What is security? Protect assets (e.g., data and communication) from unauthorized actions。Attackers = entities attempt to do unauthorized actions。Attacker may: Eavesdrop 竊聽、Manipulate 竄改、Denial of service 阻斷服務 …

## p.6
Security requirements = properties that the protection should achieve：保密性、完整性、可得性/可用性（The CIA triad）

## p.7
Confidentiality（保密性）：protection from unauthorized disclosure。Eavesdropping on messages violates confidentiality。例：Alice→Bob 經未加密通道傳期中考題，Eve 可竊聽。

## p.8
Integrity（完整性）：protection from unauthorized changes。Modification of messages violates integrity。例：「see you at 6pm」被改成「I don't want to see you again」。

## p.9
Availability（可用性）：ensures intended users can access service。Denial of Service violates availability。

## p.10
Other security requirements：Authorization 授權、Access control 存取控制、Accountability 可歸責性、Auditability 可稽核性、Authenticity 鑑別性、Non-repudiation 不可否認性、Anonymity 匿名、Privacy 隱私…
講者備註：物聯網中常沒做好的是存取控制和認證——沒有確認使用者身份，或確認方法過於簡單，以及沒有規範使用者是否有特定操作的權限。

## p.11
What is IoT? Things that connect to/via the Internet。萬物皆連網：燈泡、電視、門鎖、攝影機、汽車等可透過網路互相傳送資料、傳輸和接收指令。

## p.12
Things that interact with the physical world：Sensor → Processing → Actuator。Sensor 接收資料、Processor 分析、Actuator 依結果反應並影響環境。例：自駕車 sensor 取得 GPS、攝影機、雷達資料，判斷距離與目的地後變換車道、加減速，動作又回饋影響下一時間點的 sensor 資料。

## p.13
Why should we care about IoT security?「We are building an internet that senses, thinks, and acts.」— Bruce Schneier。Greater impact：網路攻擊影響實體世界。Larger scale：數十億可公開存取（且可被駭）的裝置。

## p.14
Greater Impact 例一：2015 年 Charlie Miller、Chris Valasek 利用車上娛樂系統漏洞，遠端控制 Jeep 的儀表板、方向盤、煞車、變速（Wired 報導）。

## p.15
例二：心律調節器 Pacemaker——駭客遠端耗盡電量或影響心跳。FDA 2017 年召回近 50 萬個有資安風險的心律調節器做韌體更新。其他植入式醫療裝置如胰島素幫浦也有相同風險。

## p.16
Greater Impact: Cyber attack affects physical world（Pacemakers、Thermostats、weapons、Self-driving car）。例：物聯網勒索軟體——被駭溫度調節器把室溫調得很熱或很冷，要求付錢才調回（傳統勒索軟體則是加密檔案、以比特幣付贖金換金鑰）。

## p.17
同上主題；參考：Physical adversarial examples for object detectors（UMich）。

## p.18
同上主題；參考：Black Hat 2015「When IoT Attacks: Hacking a Linux-Powered Rifle」。

## p.19
Larger Scale: Billions of hackable devices 更大規模。IoT botnet。參考：Mirai botnet（Antonakakis et al., "Understanding the Mirai Botnet," USENIX Security 2017）。

## p.20
Larger Scale: IoT botnet（續）。

## p.21
Larger Scale（續）：Strava heatmap 洩漏軍事基地位置（BBC 報導）。

## p.22
More examples of insecure IoT（IoT Hall of Shame）。

## p.23
IoT attack surface 物聯網攻擊面

## p.24
NIST's security and privacy goals for IoT（Draft NISTIR 8228）。CIA triad；與 IT 設備相比，更重視 integrity 與 availability。要保護的資產：Protect device security / Protect data security / Protect individuals' privacy。

## p.25
Perspective from IoT ecosystem 物聯網生態系統視角：不只保護裝置本身，還要保護 network + cloud + mobile + web。元件：Vendor backend、3rd party backend、Web/Mobile App、IoT Device（Storage、Physical/Web/Network/Admin interface）、Network traffic、comm. protocol、Update mechanism。

## p.26
各處常見弱點：Hardcoded credentials、No encryption、Updates not signed、Weak access control、SQL injection、Weak passwords、Reset to insecure state。

## p.27
Perspective from IoT stack 從物聯網網路堆疊角度（Schuster, Shmatikov, Tromer, "Situational Access Control in the IoT," ACM CCS 2018）。

## p.28
Perspective from IoT device capabilities（NISTIR 8228）：傳感器能力、數據能力、接口能力、支持能力。

## p.29
Security is only as strong as the weakest link。攻擊者只需找一個地方滲透；防守者要保護每一個地方。

## p.30
沒有白吃的午餐 – Cost of Security：開發和維護成本、系統效能降低、使用者抱怨。技術挑戰：讓安全機制更便宜、更快、更好用。

## p.31
可能的攻擊這麼多怎麼辦？沒辦法全防，但可盡量提升攻擊成功的難度。
- 定義合理的威脅模型 (threat model)，如依 risk 排序：Risk = impact of the attack × likelihood of the attack
- 善用共享資源及時修補已知、一般性漏洞（sharing intel；已知攻擊有很多 exploit kits，script kiddies 也能造成大損害）
- 把精力放在未知的、針對性的攻擊

## p.32
OWASP IoT Top 10：I1 Weak, Guessable, or Hardcoded Passwords / I2 Insecure Network Services / I3 Insecure Ecosystem Interfaces / I4 Lack of Secure Update Mechanism / I5 Use of Insecure or Outdated Components / I6 Insufficient Privacy Protection / I7 Insecure Data Transfer and Storage / I8 Lack of Device Management / I9 Insecure Default Settings / I10 Lack of Physical Hardening

## p.33
那要怎麼做到滴水不漏？Wrong question! 100% 安全實務上做不到：預算有限、效能需求、未知攻擊 (zero-day)、難以掌控的因素（如使用者的使用方式）。

## p.34
不要說「The system is 100% secure」，而要說「The system provides [Security Requirement] against [Threat Model] under [Assumption]」。Threat model = 對攻擊者能力、知識、資源的假設；Assumption = 無法控制的部分（例：客戶不把提款卡照片 po 上網或把密碼告訴別人），若被違反，系統安全性通常會受影響。

## p.35
例子：System = ATM 提款系統；Security requirement = 身份認證；Threat model = 撿到提款卡並亂試 PIN 碼；Assumption = 使用者沒把 PIN 碼寫在卡片套上或用生日當 PIN 碼。安全機制：PIN 輸入錯誤三次就鎖卡。

## p.36
合理的 threat model 很重要：車主以為偷車賊會整輛偷走，沒評估到只拿部分零件的可能；停車場收費閘門設計者以為使用者會排隊付錢，事實上很多人直接繞過閘門。

## p.37
Threat model：關於攻擊者的假設（我們無法對抗所有可能的攻擊）。知名模型：Chosen-plaintext attack (CPA)、chosen-ciphertext attack (CCA)；Honest-but-curious 誠實但好奇；Dolev-Yao model（假設攻擊者在網路中可以竊聽、攔截、竄改、插入封包）。

## p.38
Threat model：以攻擊者的 Capability（能做什麼，如 passive vs. active）、Knowledge（知道什麼，如 insider vs. outsider）、Resource（資源多少，如 script kiddies vs. government-funded groups）定義。合理的 threat model？看情況：Risk = impact × likelihood。

## p.39
Example: Samsung SmartThings

## p.40
IoT platforms are appified：第三方開發者可寫 IoT apps（SmartThings、Alexa、HomeKit；類比手機的 Android/iOS）。參考 Jia et al., "ContexIoT," NDSS 2017。SmartThings 架構三部分：cloud backend、hub、companion app。SmartApp 跑在雲端 Sandbox，與雲端上的 SmartDevice（實體裝置的軟體介面）互動；使用者用手機 companion app 與 SmartApp 互動。與手機 app 相同，IoT 平台也用 capability 權限控制。

## p.41
App Permission – Mobile：Android/iOS 以 capabilities 定義權限，每個 app 對系統資源有對應存取權限，使用者可關閉或動態啟用。

## p.42
App Permission – IoT（Fernandes, Jung, Prakash, "Security Analysis of Emerging Smart Home Applications," IEEE S&P 2016）：SmartThings 的每個 capability 對應 commands（指令，即裝置操作）與 attributes（屬性，即裝置狀態）。例：lock capability 的操作是上鎖/開鎖，屬性是鎖的狀態。

## p.43
Overprivilege in Mobile Apps：第三方網站下載的假 Pokemon Go! 要求打電話、傳簡訊、錄音等遊戲不需要的權限。

## p.44
Overprivilege in IoT Apps：自動上鎖 app 只需 capability.lock 的 lock()，但 SmartThings 架構中 lock 與 unlock 會同時取得，app 因此額外獲得開鎖能力。

## p.45
（圖，參考 ContexIoT, NDSS 2017）

## p.46
Challenges to Securing IoT：為什麼已知的 IoT 資安弱點還是很普遍？提升 IoT 安全會遇到什麼挑戰？

## p.47
現況：舊的資安議題仍存在且更嚴重（弱密碼、未及時更新、隱私外洩…）。針對傳統 IT 設備的防護可能不適用或無效（能力不同、需求不同）。

## p.48
缺乏金錢誘因：IoT 裝置便宜，製造商沒資源或不願投入資安；消費者選購時不考慮資安；沒有規範或罰則處罰產出不安全裝置的製造商。

## p.49
缺乏操作介面：一般使用者很難更新和管理。裝置種類太多：沒有通用解決方案，防禦開發成本高。

## p.50
未打補丁甚至無法打補丁：安裝後常無人看管；難以手動修補；大多不提供遠端韌體更新 (FOTA)；即使有，更新也常未經驗證（例：LightwaveRF 智慧集線器被騙安裝假更新）。

## p.51
更有趣的問題：要在開車時更新汽車嗎？每次更新都需要使用者同意嗎？

## p.52
Practice 課堂練習

## p.53
Practice 1：你有哪些（熟知哪些）物聯網裝置？如何跟實體世界互動？能否在公開網路上存取？有哪些已知或潛在資安威脅？

## p.54
Practice 2：描述一種針對物聯網的（已知或假設的）攻擊，或前一練習中裝置的威脅；哪一項資安要求被違反？（CIA triad 與其他要求列表）

## p.55
資訊安全本質三類：機密性 Confidentiality（只有授權者可取得資訊）、完整性 Integrity（資訊不受未授權竄改、處理方法正確）、可用性 Availability（授權使用者需要時可取得資訊與資產）。依業務另有：授權、存取控制、可歸責性 Accountability（動作可追蹤至執行者）、可稽核性、鑑別性 Authenticity（登入有適當驗證程序）、不可否認性 Non-repudiation（使用者無法否認已完成的作業）、可靠性 Reliability（作業結果一致）、匿名、隱私。
