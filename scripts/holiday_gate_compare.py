"""連假結果的配對比較：ft+gate60 對 ft／sel／naive（按天重抽 95%）。用法：python scripts/holiday_gate_compare.py qm <results 資料夾>"""
import sys;sys.path.insert(0, 'scripts')
from pathlib import Path
import numpy as np,pandas as pd,holiday_eval as h
fold,out=sys.argv[1],Path(sys.argv[2]);f=h.FOLDS[fold];d=h.load_preds(out,[1,2,3],f)
g=pd.read_csv(out/'groups.csv')
print(g[g.period.isin(['連假','平常日'])&g.grouping.isin(['全部','極端'])].pivot_table(index=['period','group','n','naive'],columns='method',values='mae').round(3).to_string())
G='base+ft+gate60'
for o in ('base+ft','base+ft+sel','naive'):
  d['x']=np.mean([d[f'ae_{G}_s{s}']-(d['ae_naive'] if o=='naive' else d[f'ae_{o}_s{s}']) for s in (1,2,3)],axis=0)
  for p in ('連假','平常日'):
    for nm,m in (('全部',d.y>0),('塞車',d.y<60),('非塞車',d.y>=60)):
      k=d[m&d.date.isin(f['periods'][p])];a=k.groupby('date').x.agg(['sum','size'])
      b=h.boot(a['sum'].to_numpy(),a['size'].to_numpy(),np.random.default_rng(0))
      ps=[round(float((k[f'ae_{G}_s{s}']-(k['ae_naive'] if o=='naive' else k[f'ae_{o}_s{s}'])).mean()),3) for s in (1,2,3)]
      print(f'gate60-{o} {p} {nm} {k.x.mean():+.3f} [{np.percentile(b,2.5):+.3f},{np.percentile(b,97.5):+.3f}] seeds {ps}')
