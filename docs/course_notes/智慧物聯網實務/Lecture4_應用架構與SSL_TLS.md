# Lecture 4 物聯網應用架構與安全通訊（SSL & TLS）
來源：TronClass 智慧物聯網實務 activity 914191「1151-智慧物聯網實務-Lecture 4 物聯網應用架構與安全通訊(SSL&TLS).ppt」，96 頁（教材為 McGraw-Hill Forouzan 第 17 章 SSL/TLS 加上中文補充）。預覽文字轉錄，無圖片；大量頁面只有圖與標題，以「（圖）」標示。p.72–73 未取得文字（推測為圖頁）。

## p.1–8 物聯網應用架構與情境
- p.1–2 應用物聯網架構（圖）
- p.3 四種應用情境：①本地裝置間相互溝通 ②裝置上傳資料至物聯網平台 ③應用服務者要求使用物聯網應用 ④本地使用者要求存取裝置
- p.4–7 情境 1～4 各一頁（圖）
- p.8 物聯網安全控制（圖）

## p.9–12 SSL 服務（17.9 Security at the Transport Layer: SSL and TLS）
SSL 對應用層資料提供：
- **Fragmentation**：資料切成 2^14 bytes 以下的區塊
- **Compression**：每個片段用雙方協商的無損壓縮（可選）
- **Message Integrity**：用 keyed-hash function 產生 MAC
- **Confidentiality**：原始資料與 MAC 用對稱式加密
- **Framing**：加密後加上 header，交給可靠的傳輸層協定

## p.13–14 Message Authentication Code（MAC）
MAC 驗證文件是約定好的通訊方所傳、且傳遞過程未被篡改。張三與李四先協議共同秘密金鑰 K；張三傳 M 時計算 MAC = H(K‖M)，連同 M 送出；李四用 K 算 MAC′ = H(K‖M) 比對，相等即未被篡改。

## p.15–25 金鑰交換（Key Exchange）
- 交換認證與機密訊息，用戶端與伺服器需要 6 個密碼學秘密（4 把金鑰＋2 個初始向量 IV）；為此雙方先建立一個 **pre-master secret**。SSL 定義 6 種 key-exchange 方法。
- **Null**：不交換金鑰，未建立 pre-master secret。
- **RSA**：pre-master secret 是用戶端產生的 48-byte 亂數，用伺服器 RSA 公鑰加密後送出；伺服器需送 RSA 加解密憑證。
- **Anonymous Diffie-Hellman**（圖）。
- **Diffie-Hellman 金鑰協議**（p.20–22）：Diffie 與 Hellman 1976 年最早提出公開金鑰概念；不是用公鑰加解密訊息，而是用公鑰概念讓雙方安全協議出共同的交談金鑰（Session Key），實際加解密再用 DES、AES 等對稱式系統完成。
- **Ephemeral Diffie-Hellman**（圖，雙方各有 private key）；**Fixed Diffie-Hellman**（圖）。
- **Fortezza**：美國 NSA 註冊商標，為國防部開發的安全協定家族。

## p.26–30 加解密演算法
- CBC 加密模式：密文區塊 1 = 加密(明文區塊 1 ⊕ IV)；密文區塊 i = 加密(明文區塊 i ⊕ 密文區塊 i-1)。
- 3DES（Triple DES）：EEE3＝三把不同金鑰（168 位元）加密-加密-加密；EDE3＝三把金鑰加密-解密-加密；EEE2＝兩把不同金鑰（112 位元），任兩個 DES 金鑰相同，加密-加密-加密；EDE2＝第一與第三把相同、第二把不同，加密-解密-加密。

## p.31–34 雜湊與 Cipher Suite
- SSL 用雜湊提供訊息完整性：NULL（不用雜湊，訊息不被認證）、MD5（128 位元）、SHA-1（160 位元）。
- **Cipher Suite**：每個 SSL session 的金鑰交換＋雜湊＋加密演算法組合，例如 DHE_RSA（ephemeral DH＋RSA 簽章）配 DES_CBC 加密與 SHA 雜湊。p.34 SSL cipher suite list（表）。

## p.35–42 密碼參數產生與狀態
pre-master secret → master secret → key material → 抽出各個密碼學秘密（圖）。Session 與 connections；Session State 參數；Connection State 參數（圖表）。

## p.43 四個 SSL 協定
Handshake、ChangeCipherSpec、Alert、Record（圖）。

## p.44–75 Handshake Protocol（四個階段）
用訊息協商 cipher suite、必要時互相認證、交換建立密碼學秘密所需資訊。
- **Phase I**：
  - ClientHello：用戶端支援的最高 SSL 版本、32-byte 亂數（用於 master secret）、session ID、支援的 cipher suite 清單、壓縮方法清單。
  - ServerHello：雙方最高版本中較低者、伺服器 32-byte 亂數、session ID、從清單選出的 cipher set 與壓縮方法。
- **Phase II（伺服器認證與金鑰交換）**：
  - Certificate（需要時）：X.509 憑證鏈；anonymous DH 不需要。
  - ServerKeyExchange：伺服器對 pre-master secret 的貢獻；RSA 或 fixed DH 不需要。
  - CertificateRequest：要求用戶端在 Phase III 認證（anonymous DH 不可要求）。
  - ServerHelloDone：Phase II 結束。
  - 四種情況：**RSA**（送 RSA 公鑰憑證，第二則空；伺服器能用私鑰解出 pre-master secret 證明身分）；**Anonymous DH**（無憑證，送 DH 參數與 half-key，伺服器未被認證）；**Ephemeral DH**（送 RSA 或 DSS 簽章憑證，並用私鑰簽署 DH 參數與 half-key；認證來自簽章而非憑證本身，冒名者複製憑證也無法簽第二則訊息）；**Fixed DH**（送含已註冊 DH half-key 的憑證，由 CA 私鑰簽署，用戶端用 CA 公鑰驗證）。
- **Phase III（用戶端認證與金鑰交換）**：
  - Certificate：只有伺服器在 Phase II 要求時才送；無憑證則送 Alert，伺服器可繼續或中止。
  - ClientKeyExchange：用戶端對 pre-master secret 的貢獻（RSA：整個 pre-master secret 用伺服器公鑰加密；anonymous/ephemeral DH：送 half-key；Fortezza：送參數；fixed DH：空）。
  - CertificateVerify：對之前所有 handshake 訊息做雜湊並依憑證類型以 MD5 或 SHA-1 簽署。
  - 四種情況：RSA（除非被要求否則無 Certificate）；Anonymous DH（無憑證，用戶端未被認證）；Ephemeral DH（用戶端簽署 DH 參數與 half-key 而被認證；無憑證時送 Alert，若伺服器接受則以明文送 DH 參數）；Fixed DH（送 DH 憑證，第二則空）。
- **Phase IV**：用戶端送 ChangeCipherSpec（把 cipher suite 與參數從 pending 移到 active）與 Finished；伺服器同樣送 ChangeCipherSpec 與 Finished，握手完成。送出 ChangeCipherSpec 的一方把寫出（outbound）參數設為 active；收到的一方把讀入（inbound）參數設為 active。交換 Finished 後雙方都能雙向通訊。

## p.76 Alert Protocol
回報錯誤與異常，只有一種 Alert 訊息，描述問題與等級（warning 或 fatal）。

## p.77–84 Record Protocol
承載上層（Handshake、ChangeCipherSpec、Alert、應用層）訊息。
- Fragmentation/Combination：切成 2^14 bytes 區塊，接收端合併。
- Compression/Decompression：用協商的無損壓縮（可選）；解壓後超過 2^14 發出 fatal decompression Alert。
- Signing/Verifying：依 handshake 協商的方法（NULL、MD5、SHA-1）產生 MAC，雜湊做兩次：第一次串接 MAC write secret、Pad-1（0x36 重複 48 次 MD5／40 次 SHA-1）、序號、compressed type、compressed length、壓縮片段；第二次串接 MAC write secret、Pad-2（0x5C 重複 48／40 次）、第一次的雜湊。接收端重算比對。
- Encryption/Decryption：用 cipher write secret 加密壓縮片段與雜湊；區塊加密要 padding 成區塊大小倍數。
- Framing/Deframing：加密後加 Record header，接收端解密前移除。

## p.85–96 TLS
- TLS 是 IETF 標準化的 SSL，兩者很相似。版本：當時 SSL 3.0 ≈ TLS 1.0（SSLv3.0 與 TLSv1.0 相容）。
- Cipher Suite：TLS 不支援 Fortezza（金鑰交換與加解密都不支援）。p.88 TLS cipher suite（表）。
- 產生密碼學秘密比 SSL 複雜，定義兩個函數：**Data-expansion function**（用預先定義的 HMAC，MD5 或 SHA-1，把秘密擴展成更長）；**PRF（Pseudorandom Function）**＝兩個 data-expansion function 的組合（一個 MD5、一個 SHA-1）。
- pre-master secret 產生方式與 SSL 相同；master secret 與 key material 都用 PRF 產生。
- Handshake：CertificateVerify 與 Finished 訊息的雜湊計算方式不同（圖）。
- Record Protocol 唯一改變：用 **HMAC** 簽署訊息。

（備註：投影片版本較舊，SSL 3.0、MD5、SHA-1、3DES 現已不建議使用；實務上應用 TLS 1.2/1.3。此為抄錄者補充，非簡報內容。）
