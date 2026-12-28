import json, os, subprocess, sys
sys.path.insert(0, "/home/claude/scripts")
import term
from term import make_clip, tables

W = "/home/claude/work"; A = os.environ.get("AUDIO_DIR", f"{W}/audio"); V = os.environ.get("VIDEO_DIR", f"{W}/video"); os.makedirs(V, exist_ok=True)
REPO = "/home/claude/univproject/"
dur = json.load(open(f"{A}/dur.json"))
FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
PAD = float(os.environ.get("PAD", "0.6"))

def run(*a): subprocess.run(list(a), check=True)

def still(img, d, out):
    run("ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-i", img, "-t", f"{d:.2f}", "-vf", "scale=1920:1080,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", "30", out)

def scroll(img, d, out, label):
    # 2560x2800 長截圖：由上往下慢慢捲
    lab = label.replace(":", "\\:")
    vf = (f"crop=2560:1440:0:'min(1360,max(0,1360*(t-1.5)/{d-3:.2f}))',scale=1920:1080,"
          f"drawbox=x=1340:y=1020:w=560:h=46:color=0xF2A900@1:t=fill,"
          f"drawtext=fontfile={FONT}:text='{lab}':x=1360:y=1028:fontsize=24:fontcolor=0x17212B,format=yuv420p")
    run("ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-i", img, "-t", f"{d:.2f}", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", "30", out)

def concat(parts, out):
    lst = out + ".txt"
    open(lst, "w").write("".join(f"file '{p}'\n" for p in parts))
    run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out)

def mux(video, audio, out, d):
    run("ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", audio, "-filter_complex", f"[1:a]apad=whole_dur={d:.2f},aresample=48000,aformat=channel_layouts=stereo[a]",
        "-map", "0:v", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-t", f"{d:.2f}", out)

slide = lambda n: f"{W}/hd/slide-{n:02d}.png"
lines = lambda p: tables([l.rstrip("\n").replace("\ufeff", "") for l in open(p, encoding="utf-8")])

def demo_visual(key, d):
    """回傳 demo 段落的畫面片段（長度 d）。"""
    parts = []
    if key == "s6":
        t1 = 4.5
        make_clip(f"{V}/s6_a.mp4", "python scripts/forecast_web.py --run-dir results/20261121-164226/dp_sigma1.1_seed1 --data-dir data/processed_28d_32",
                  ["打開 http://127.0.0.1:8000"], t1, "終端機 — UnivProject", "啟動指令示意", size=24, type_cps=50, reveal=0.3)
        scroll(REPO + "docs/reports/final_demo_2026-12-22/01_forecast_live.png", d - t1, f"{V}/s6_b.mp4", "桌機 2026-12-22 實跑畫面")
        parts = [f"{V}/s6_a.mp4", f"{V}/s6_b.mp4"]
    elif key == "s7":
        t1 = 9.0
        out = lines(REPO + "docs/reports/final_demo_2026-12-22/forecast_backtest.txt"); term.HL[:] = ["10.060", "26.780"]
        make_clip(f"{V}/s7_a.mp4", 'python scripts/forecast_live.py --run-dir results/20261121-164226/dp_sigma1.1_seed1 --data-dir data/processed_28d_32 --at "2024-03-29 08:00"',
                  out, t1, "終端機 — UnivProject", "桌機 2026-12-22 實跑輸出", size=17, type_cps=60, reveal=1.2)
        term.HL[:] = []; still(slide(7), d - t1, f"{V}/s7_b.mp4")
        parts = [f"{V}/s7_a.mp4", f"{V}/s7_b.mp4"]
    elif key == "s8":
        t1 = d * 0.62
        make_clip(f"{V}/s8_a.mp4", "python scripts/security_demo.py --out results/security_demo", lines(f"{W}/security_demo_console.txt"), t1,
                  "終端機 — UnivProject", "雲端實跑 2026-12-28", size=24, type_cps=30, reveal=1.5)
        make_clip(f"{V}/s8_b.mp4", "head -n 16 results/security_demo/events_attack.jsonl", lines(f"{W}/security_demo/events_attack.jsonl")[:16], d - t1,
                  "終端機 — UnivProject", "攻擊情境的原始事件紀錄", size=20, type_cps=30, reveal=1.0)
        parts = [f"{V}/s8_a.mp4", f"{V}/s8_b.mp4"]
    elif key == "s13":
        t1 = d * 0.5
        make_clip(f"{V}/s13_a.mp4", "python scripts/fiveg_budget.py", lines(f"{W}/fiveg.txt"), t1, "終端機 — UnivProject", "雲端實跑 2026-12-28（規劃值，非實測）",
                  size=21, type_cps=20, reveal=1.5, scroll_to=0)
        still(slide(13), d - t1, f"{V}/s13_b.mp4")
        parts = [f"{V}/s13_a.mp4", f"{V}/s13_b.mp4"]
    o = f"{V}/{key}_demo_v.mp4"; concat(parts, o); return o

segs = []; times = {}; t = 0.0
for i in range(1, 17):
    key = f"s{i}"; start = t
    d = dur[f"{key}_lead"] + PAD + (0.6 if i == 1 else 0)
    still(slide(i), d, f"{V}/{key}_lead_v.mp4"); mux(f"{V}/{key}_lead_v.mp4", f"{A}/{key}_lead.wav", f"{V}/{key}_lead.mp4", d)
    segs.append(f"{V}/{key}_lead.mp4"); t += d
    if f"{key}_demo" in dur:
        d = dur[f"{key}_demo"] + PAD
        v = demo_visual(key, d); mux(v, f"{A}/{key}_demo.wav", f"{V}/{key}_demo.mp4", d)
        segs.append(f"{V}/{key}_demo.mp4"); t += d
    times[key] = [round(start, 1), round(t, 1)]
    print(key, round(t, 1), flush=True)
concat(segs, os.environ.get("OUT", f"{W}/final.mp4"))
json.dump(times, open(os.environ.get("TIMES", f"{W}/times.json"), "w"), indent=1)
print("total", round(t, 1))
