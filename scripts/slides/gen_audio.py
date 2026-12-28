import json,sys,os,re; sys.path.insert(0,"/home/claude/scripts")
from tts import tts, cc; from norm import norm
import numpy as np, soundfile as sf
N=json.load(open("/home/claude/work/notes.json")); out=os.environ.get("AUDIO_DIR","/home/claude/work/audio"); os.makedirs(out,exist_ok=True)
SID=int(os.environ.get("SID","45")); only=sys.argv[1:]
dur=json.load(open(f"{out}/dur.json")) if os.path.exists(f"{out}/dur.json") else {}
for k,v in N.items():
    for part,text in v.items():
        key=f"{k}_{part}"
        if only and key not in only: continue
        sents=[s for s in re.split(r"(?<=[。？！；])",text) if s.strip()]
        chunks=[]
        for s in sents:
            a=tts.generate(cc.convert(norm(s)),sid=SID,speed=float(os.environ.get("SPEED","1.0")))
            x=np.array(a.samples,dtype=np.float32); sr=a.sample_rate
            chunks += [x, np.zeros(int(sr*float(os.environ.get("PAUSE_SCALE","1"))*(0.35 if s.endswith("。") else 0.2)),dtype=np.float32)]
        y=np.concatenate(chunks); sf.write(f"{out}/{key}.wav",y,sr)
        dur[key]=round(len(y)/sr,2); print(key,dur[key],flush=True)
        json.dump(dur,open(f"{out}/dur.json","w"),indent=1)
print("total",sum(dur.values()))
