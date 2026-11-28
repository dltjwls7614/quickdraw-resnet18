"""Add ten-bin stopping-time distributions for every candidate to the C result table."""
import csv,json,os,sys
from pathlib import Path
import numpy as np,joblib
ROOT=Path(__file__).resolve().parent; OUT=ROOT/'output'; NEW=ROOT/'output_followup'; CACHE=OUT/'cache'; MODELS=OUT/'models'
def main():
 z={k:[] for k in ('ids','probabilities','labels','prefix')}
 for p in sorted(CACHE.glob('*.npz')):
  with np.load(p) as a:
   for k in z:z[k].append(a[k])
 z={k:np.concatenate(v) for k,v in z.items()}; ids=np.load(OUT/'split_ids.npz')['C']; ix={int(v):i for i,v in enumerate(z['ids'])}; ix=np.asarray([ix[int(c)*2500+int(i)] for c,i in ids]); p=z['probabilities'][ix]; y=z['labels'][ix]; pref=z['prefix'][ix]; pred=p.argmax(2); conf=p.max(2); n=len(y)
 part=np.partition(p,-2,axis=2); f=np.concatenate([p,pred[...,None]/19.,(part[:,:,-1]-part[:,:,-2])[...,None]],2)
 unique=np.ones_like(pref,dtype=bool);unique[:,1:]=pref[:,1:]!=pref[:,:-1]
 dist={}
 def add(name,steps):dist[name]=np.bincount(steps,minlength=11)[1:11].tolist()
 fixed_names={'baseline maxprob >= 0.90':.9}
 for t in (.5,.6,.7,.8,.85,.9,.92,.94,.96,.98,.99):fixed_names[f'fixed threshold {t}']=t
 tune=json.loads((OUT/'fixed_threshold_tuning.json').read_text())['selected'];fixed_names[tune['name']]=tune['threshold']
 for name,th in fixed_names.items():
  hit=conf>=th; add(name,np.where(hit.any(1),hit.argmax(1)+1,10))
 rel={}
 for g in (1,10,100):
  rel[g]=np.zeros((n,10),bool)
  for t in range(10):rel[g][:,t]=joblib.load(MODELS/f'svm_g{g}_t{t}.pkl').predict(f[:,t])==1
 for g in (1,10,100):
  for v in (1,2,3,4,5):
   run=np.zeros(n,np.int16);last=np.full(n,-1,np.int16);st=np.full(n,10,np.int16)
   for t in range(10):
    active=unique[:,t]&(st==10);ok=active&rel[g][:,t];cls=pred[:,t];run=np.where(ok,np.where(cls==last,run+1,1),np.where(active,0,run));last=np.where(ok,cls,np.where(active,-1,last));st[(st==10)&ok&(run>=v)]=t+1
   add(f'TEASER gamma={g}, v={v}',st)
 for a in (0,.01,.03,.1,.3,1):
  wait=np.zeros((n,10),bool)
  for t in range(9):wait[:,t]=joblib.load(MODELS/f'kr_alpha_{a:g}_t{t}.pkl').predict(f[:,t])>0
  s=np.full(n,10,np.int16)
  for t in range(9):s[(s==10)&wait[:,t]&unique[:,t]]=t+1
  add(f'CALIMERA alpha={a}',s)
  for g in (1,10,100):
   for v in (1,2,3,4,5):
    run=np.zeros(n,np.int16);last=np.full(n,-1,np.int16);s=np.full(n,10,np.int16)
    for t in range(10):
     active=unique[:,t]&(s==10);ok=active&rel[g][:,t];cls=pred[:,t];run=np.where(ok,np.where(cls==last,run+1,1),np.where(active,0,run));last=np.where(ok,cls,np.where(active,-1,last));s[(s==10)&ok&(run>=v)&wait[:,t]]=t+1
    add(f'COMBINED gamma={g}, v={v}, alpha={a}',s)
 path=NEW/'all_candidates.csv'; rows=list(csv.DictReader(path.open()))
 missing=set(r['name'] for r in rows)-set(dist); extra=set(dist)-set(r['name'] for r in rows)
 assert not missing and not extra,(missing,extra)
 for r in rows:r['stopping_timestep_counts']=json.dumps(dist[r['name']])
 fields=list(dict.fromkeys(k for r in rows for k in r));tmp=path.with_suffix('.tmp')
 with tmp.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 os.replace(tmp,path);tmp=NEW/'stopping_distributions.json.tmp';tmp.write_text(json.dumps(dist,indent=2));os.replace(tmp,NEW/'stopping_distributions.json')
 print('all candidate stopping distributions saved:',len(dist))
if __name__=='__main__':main()
