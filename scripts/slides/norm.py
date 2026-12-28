import re
DIG="零一二三四五六七八九"
def int_zh(n):
    n=int(n)
    if n==0: return "零"
    units=[(100000000,"億"),(10000,"萬"),(1000,"千"),(100,"百"),(10,"十")]
    def below(n):
        s="";zero=False
        for u,c in [(1000,"千"),(100,"百"),(10,"十")]:
            d=n//u; n%=u
            if d: 
                if zero: s+="零"
                s+=DIG[d]+c; zero=False
            elif s: zero=True
        if n:
            if zero and s: s+="零"
            s+=DIG[n]
        return s
    s=""
    for u,c in [(100000000,"億"),(10000,"萬")]:
        if n>=u: s+=below(n//u)+c; n%=u; 
    if n: s+=("零" if s and n<1000 else "")+below(n)
    if s.startswith("一十"): s=s[1:]
    return s
def num_zh(m):
    t=m.group(0).replace(",","")
    if "." in t:
        a,b=t.split(".");return int_zh(a)+"點"+"".join(DIG[int(c)] for c in b)
    return int_zh(t)
MAP=[("km/h","公里"),("Multi-Krum","malty crum"),("forecast_web","forecast web"),("security_demo","security demo"),("fiveg_budget","five g budget"),("JSON","j son"),("Mbit","m bit"),("6 KB","6 k b"),("App","app"),("MLP","m l p"),("SF7","s f 七"),("SF12","s f 十二"),("8000 埠","八千埠"),("K 附近","k 附近"),("26.8K","二十六點八 k"),("FedAvg","fed average"),("DP-SGD","d p s g d"),
("Ed25519","e d 二五五一九"),("HMAC","h mac"),("ChaCha20","chacha 二十"),("LoRaWAN","lora wan"),("LoRa","lora"),
("naive","naive"),("Demo","demo"),("5G","五 g"),("4G","四 g"),("eMBB","e m b b"),("URLLC","u r l l c"),("mMTC","m m t c"),
("Python","python"),("YOLO","yolo"),("Flower","flower"),("SF7","s f 七"),("SF12","s f 十二"),("V2X","v 二 x"),("C-V2X","c v 二 x"),
("σ","sigma "),("ε","epsilon "),("→","到"),("～","到"),("%","%")]
def acr(m):
    return " "+" ".join(m.group(0).lower())+" "
def norm(t):
    for a,b in MAP: t=t.replace(a,b)
    t=re.sub(r"(\d[\d,]*(?:\.\d+)?)\s*%",lambda m:"百分之"+num_zh(re.match(r"[\d.,]+",m.group(1))),t)
    t=re.sub(r"\d[\d,]*(?:\.\d+)?",num_zh,t)
    t=re.sub(r"\b[A-Z]{2,}\b",acr,t)
    t=re.sub(r"[「」『』（）()《》]"," ",t)
    t=re.sub(r"[ ]+"," ",t)
    return t
if __name__=="__main__":
    import sys; print(norm(sys.argv[1]))
