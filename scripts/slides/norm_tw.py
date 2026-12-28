import re, sys
sys.path.insert(0, "/home/claude/scripts")
from norm import num_zh
# 只給台灣華語語音模型念（模型不會念英文），字幕仍用原講稿
PRE = [
 ("車輛偵測器，也就是 VD，", "車輛偵測器，"), ("MAE，也就是平均絕對誤差", "平均絕對誤差"), ("基準方法是 naive，", "基準方法是"),
 ("雜訊倍率 sigma 設為", "雜訊倍率設為"), ("MEC 邊緣節點", "邊緣運算節點"), ("每秒 1 Mbit", "每秒一百萬位元"), ("大約 6 KB", "大約六千位元組"),
 ("forecast_web 這支程式", "預測網頁這支程式"), ("security_demo 這支程式", "資安展示這支程式"), ("fiveg_budget 這支程式", "通訊估算這支程式"),
 ("導航 App", "導航軟體"), ("JSON 紀錄", "結構化紀錄"), ("殘差 MLP", "殘差多層感知器"), ("Ed25519 簽章", "數位簽章"),
 ("ITU 的 5G", "國際電信聯盟的5G"), ("第一段 Demo", "第一段展示"), ("第二段 Demo", "第二段展示"), ("三段 Demo", "三段展示"),
]
MAP = [
 ("Multi-Krum", "多重克倫演算法"), ("FedAvg", "聯邦平均"), ("HMAC", "訊息驗證碼"), ("MAC", "驗證碼"), ("Ed25519", "數位簽章"),
 ("LoRaWAN", "羅拉網路"), ("LoRa", "羅拉"), ("SF7", "擴頻因子七"), ("SF12", "擴頻因子十二"), ("eMBB", "增強型行動寬頻"),
 ("URLLC", "超低延遲"), ("mMTC", "大量物聯網連線"), ("MEC", "邊緣節點"), ("VD", "偵測器"), ("naive", "基準"), ("DP", "差分隱私"),
 ("MAE", "平均絕對誤差"), ("seed", "隨機種子"), ("ATM", "提款機"), ("km/h", "公里"), ("fatal", "致命等級"), ("5G", "五基"), ("4G", "四基"),
 ("Mbit", "百萬位元"), ("Demo", "展示"), ("sigma", ""), ("%", "%"),
]
def norm_tw(t):
    for a, b in PRE: t = t.replace(a, b)
    for a, b in MAP: t = t.replace(a, b)
    t = re.sub(r"(\d+(?:\.\d+)?)K", lambda m: m.group(1) + "公里", t)
    t = re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*%", lambda m: "百分之" + num_zh(re.match(r"[\d.,]+", m.group(1))), t)
    t = re.sub(r"\d[\d,]*(?:\.\d+)?", num_zh, t)
    t = t.replace("百分之", "百分之")
    t = re.sub(r"[「」『』（）()《》]", "，", t)
    t = re.sub(r"\s+", "", t)
    return t
if __name__ == "__main__":
    import json
    N = json.load(open("/home/claude/work/notes.json"))
    for k, v in N.items():
        for p, s in v.items():
            o = norm_tw(s); bad = re.findall(r"[A-Za-z_]+", o)
            if bad: print(k, p, bad)
