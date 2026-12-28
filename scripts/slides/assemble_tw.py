"""把逐句語音依目標總長調速、接成每段配音，並產生對齊的 SRT 字幕（字幕用原講稿文字）。"""
import json, os, re, subprocess, sys
import numpy as np, soundfile as sf

W = "/home/claude/work"; A = f"{W}/audio_tw"; os.makedirs(A, exist_ok=True)
meta = json.load(open(f"{W}/tw_meta.json"))
TARGET = float(os.environ.get("TARGET", "618")); PAD = float(os.environ.get("PAD", "1.0")); PS = float(os.environ.get("PAUSE_SCALE", "0.8"))
order = []
for i in range(1, 17):
    order.append(f"s{i}_lead")
    if f"s{i}_demo" in meta: order.append(f"s{i}_demo")
speech = sum(x["dur"] for k in order for x in meta[k])
pause = sum(PS * (0.35 if x["text"].endswith("。") else 0.2) for k in order for x in meta[k])
fixed = pause + PAD * len(order) + 0.6
F = speech / (TARGET - fixed)
print(f"speech {speech:.1f}s pauses {pause:.1f}s -> tempo {F:.3f}")

def tempo(path, f):
    out = path.replace(".wav", "_t.wav")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-filter:a", f"atempo={f:.4f}", out], check=True)
    return out

def chunks(s, maxlen=20):
    s = s.strip().rstrip("。；！？")
    parts = [p for p in re.split(r"(?<=[，、：；])", s) if p]
    out = []
    for p in parts:
        if out and len(out[-1]) + len(p) <= maxlen: out[-1] += p
        else: out.append(p)
    fin = []
    for p in out:
        while len(p) > maxlen + 6:
            fin.append(p[:maxlen]); p = p[maxlen:]
        fin.append(p)
    return [re.sub(r"[，、：；]$", "", c).strip() for c in fin if c.strip()]

dur = {}; cues = []; t_abs = 0.0
for k in order:
    sr = None; buf = []; t = 0.0
    seg_start = t_abs
    for x in meta[k]:
        y, sr = sf.read(tempo(x["wav"], F), dtype="float32")
        d = len(y) / sr; cs = chunks(x["text"]); tot = sum(len(c) for c in cs); c0 = seg_start + t
        for c in cs:
            cd = d * len(c) / tot; cues.append((c0, c0 + cd, c)); c0 += cd
        gap = PS * (0.35 if x["text"].endswith("。") else 0.2)
        buf += [y, np.zeros(int(sr * gap), dtype=np.float32)]; t += d + gap
    yy = np.concatenate(buf); sf.write(f"{A}/{k}.wav", yy, sr); dur[k] = round(len(yy) / sr, 3)
    t_abs = seg_start + dur[k] + PAD + (0.6 if k == "s1_lead" else 0)
json.dump(dur, open(f"{A}/dur.json", "w"), indent=1)

def ts(x):
    h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
    return f"{h:02d}:{m:02d}:{int(s):02d},{int(round((s - int(s)) * 1000)):03d}".replace(",1000", ",999")
with open(f"{W}/subs.srt", "w", encoding="utf-8") as f:
    for i, (a, b, c) in enumerate(cues, 1):
        f.write(f"{i}\n{ts(a)} --> {ts(min(b, a + 8) - 0.02)}\n{c}\n\n")
print("video length est", round(t_abs, 1), "cues", len(cues))
