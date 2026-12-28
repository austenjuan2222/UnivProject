import sherpa_onnx, soundfile as sf, numpy as np
D="/home/claude/tts/breeze/"
cfg=sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=D+"breeze2-vits.onnx",lexicon=D+"lexicon.txt",tokens=D+"tokens.txt"),num_threads=4),max_num_sentences=1)
tts=sherpa_onnx.OfflineTts(cfg)
print("speakers",tts.num_speakers,"sr",tts.sample_rate)
