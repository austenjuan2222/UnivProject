import sys, sherpa_onnx, soundfile as sf, opencc
D="/home/claude/tts/kokoro-multi-lang-v1_1/"
cfg=sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
  model=D+"model.onnx",voices=D+"voices.bin",tokens=D+"tokens.txt",data_dir=D+"espeak-ng-data",dict_dir=D+"dict",
  lexicon=D+"lexicon-us-en.txt,"+D+"lexicon-zh.txt"),num_threads=8),
  rule_fsts=D+"date-zh.fst,"+D+"phone-zh.fst,"+D+"number-zh.fst",max_num_sentences=1)
tts=sherpa_onnx.OfflineTts(cfg)
cc=opencc.OpenCC('t2s')
def say(text,out,sid=50,speed=1.0):
    a=tts.generate(cc.convert(text),sid=sid,speed=speed)
    sf.write(out,a.samples,a.sample_rate); return len(a.samples)/a.sample_rate
if __name__=="__main__":
    t="大家好，這次期末專題做的是國道車速預測。我們用高公局的 VD 資料，搭配聯邦學習和差分隱私，再說明怎麼用 5G 和 MEC 部署。每輪通訊大約 25 毫秒，MAE 是 2.183 km/h。"
    for sid in [int(x) for x in sys.argv[1:]]:
        print(sid, say(t,f"/home/claude/tts/s{sid}.wav",sid))
