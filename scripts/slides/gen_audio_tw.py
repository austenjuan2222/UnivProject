"""台灣華語（MediaTek Breeze2-VITS）逐句合成 → OpenVoice 轉男聲音色；存每句 wav 與原講稿句子，供配音與字幕。"""
import json, re, os, sys
sys.path.insert(0, "/home/claude/scripts")
import numpy as np, soundfile as sf, torch
from tts_tw import tts; from norm_tw import norm_tw
from ov_convert import convert
W = "/home/claude/work"; S = f"{W}/tw_sent"; os.makedirs(S, exist_ok=True)
N = json.load(open(f"{W}/notes.json"))
src = torch.load("/home/claude/ov/src_se.pth"); tgt = torch.load("/home/claude/ov/tgt_se.pth")
meta = {}
for k, v in N.items():
    for p, text in v.items():
        key = f"{k}_{p}"; sents = [s for s in re.split(r"(?<=[。？！；])", text) if s.strip()]; items = []
        for i, s in enumerate(sents):
            raw = f"{S}/{key}_{i:02d}_raw.wav"; out = f"{S}/{key}_{i:02d}.wav"
            a = tts.generate(norm_tw(s), sid=0, speed=1.0)
            sf.write(raw, np.array(a.samples, dtype=np.float32), a.sample_rate)
            convert(raw, src, tgt, out, tau=0.3)
            items.append({"text": s.strip(), "wav": out, "dur": round(sf.info(out).duration, 3)})
        meta[key] = items; print(key, round(sum(x["dur"] for x in items), 1), flush=True)
        json.dump(meta, open(f"{W}/tw_meta.json", "w"), ensure_ascii=False, indent=1)
print("total", round(sum(x["dur"] for v in meta.values() for x in v), 1))
