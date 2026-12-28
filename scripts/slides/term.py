"""把真實終端機輸出做成「打指令 → 輸出逐行出現」的影片片段（只排版，不改任何數字）。"""
import subprocess, os, sys, shutil
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
W, H, FPS = 1920, 1080, 30


HL = []

def wrap_cols(s):  # 全形字算兩格
    return sum(2 if ord(c) > 0x2E80 else 1 for c in s)


def render(lines, cmd_typed, title, label, size, scroll=0):
    im = Image.new("RGB", (W, H), (24, 26, 30))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, size, index=1)  # Zen Hei Mono
    fl = ImageFont.truetype(FONT, 22, index=0)
    d.rectangle([0, 0, W, 48], fill=(45, 48, 54))
    for i, c in enumerate([(237, 106, 94), (245, 191, 79), (98, 197, 84)]):
        d.ellipse([20 + i * 30, 15, 38 + i * 30, 33], fill=c)
    d.text((130, 11), title, font=fl, fill=(200, 205, 210))
    lh = int(size * 1.45)
    y = 70 - scroll
    rows = [("$ ", cmd_typed, True)] + [("", l, False) for l in lines]
    for p, t, is_cmd in rows:
        if -lh < y < H - 60:
            if is_cmd:
                d.text((40, y), p, font=f, fill=(242, 169, 0))
                d.text((40 + f.getlength(p), y), t, font=f, fill=(235, 235, 235))
            else:
                col = (205, 210, 215)
                if "fatal" in t: col = (240, 120, 110)
                elif HL and any(h in t for h in HL): col = (242, 169, 0)
                elif t.startswith("#") or t.startswith("##"): col = (242, 169, 0)
                d.text((40, y), t, font=f, fill=col)
        y += lh
    if label:
        tw = fl.getlength(label) + 40
        d.rounded_rectangle([W - tw - 30, H - 62, W - 30, H - 18], 10, fill=(242, 169, 0))
        d.text((W - tw - 10, H - 55), label, font=fl, fill=(23, 33, 43))
    return im


def make_clip(out, cmd, output_lines, duration, title, label, size=24, type_cps=28, reveal=1.5, scroll_to=0, extra=None):
    """extra: 第二段 (cmd2, lines2, start_sec) 在同一畫面接著打第二個指令。"""
    tmp = out + ".frames"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    frames = []
    n_type = max(1, int(len(cmd) / type_cps * FPS))
    for k in range(n_type):
        frames.append(render([], cmd[: int(len(cmd) * (k + 1) / n_type)] + "▌", title, label, size))
    pause = int(0.4 * FPS)
    full = render([], cmd, title, label, size)
    frames += [full] * pause
    n_rev = int(reveal * FPS)
    for k in range(n_rev):
        frames.append(render(output_lines[: int(len(output_lines) * (k + 1) / n_rev)], cmd, title, label, size))
    done = render(output_lines, cmd, title, label, size)
    t_done = len(frames) / FPS
    hold_total = int(duration * FPS) - len(frames)
    if scroll_to:
        for k in range(max(1, hold_total)):
            frac = min(1, max(0, (k / FPS - 1.5) / max(1, hold_total / FPS - 3)))
            frames.append(render(output_lines, cmd, title, label, size, scroll=int(scroll_to * frac)) if k % 2 == 0 else frames[-1])
    else:
        frames += [done] * max(0, hold_total)
    for i, im in enumerate(frames):
        if i == 0 or im is not frames[i - 1]:
            im.save(f"{tmp}/{i:06d}.png")
        else:
            os.link(f"{tmp}/{i-1:06d}.png", f"{tmp}/{i:06d}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/%06d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20", out], check=True)
    shutil.rmtree(tmp)


def tables(lines):
    """把 markdown 表格排成等寬對齊的欄位（只排版，不改內容）。"""
    out, buf = [], []
    def flush():
        if not buf: return
        rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in buf if not set(l.replace("|", "").strip()) <= set("-: ")]
        n = max(len(r) for r in rows); w = [max(wrap_cols(r[i]) if i < len(r) else 0 for r in rows) for i in range(n)]
        for k, r in enumerate(rows):
            out.append("  ".join(c + " " * (w[i] - wrap_cols(c)) for i, c in enumerate(r)).rstrip())
            if k == 0: out.append("  ".join("-" * w[i] for i in range(n)))
        buf.clear()
    for l in lines:
        if l.strip().startswith("|"): buf.append(l)
        else: flush(); out.append(l)
    flush(); return out
