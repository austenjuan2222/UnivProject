import sys, types, torch
torch.jit.script = lambda f: f
sys.path.insert(0, "/home/claude/ov/OpenVoice")
m = types.ModuleType("openvoice.text"); m.text_to_sequence = None; sys.modules["openvoice.text"] = m
from openvoice.api import ToneColorConverter
C = "/home/claude/ov/ckpt/"
torch.set_num_threads(4)
conv = ToneColorConverter(C + "config.json", device="cpu", enable_watermark=False)
conv.load_ckpt(C + "checkpoint.pth")
def se(paths): return conv.extract_se(paths)
def convert(src, src_se, tgt_se, out, tau=0.3):
    conv.convert(audio_src_path=src, src_se=src_se, tgt_se=tgt_se, output_path=out, tau=tau)
