#!/usr/bin/env python3
"""Resume from frozen validation cache and fitted models; no CNN fitting/cache writes."""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
import joblib
from combined_policy import combined_step

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'output'; CACHE=OUT/'cache'; MODELS=OUT/'models'
NEW=ROOT/'output_followup'; NEW.mkdir(exist_ok=True)
GAMMAS=(1,10,100); VS=(1,2,3,4,5); ALPHAS=(0,.01,.03,.1,.3,1)
MACS=148056064
def atomic(path,obj):
 p=Path(path); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,ensure_ascii=False)); os.replace(t,p)
def load():
 z={k:[] for k in ('ids','logits','labels','prefix','probabilities')}
 for p in sorted(CACHE.glob('*.npz')):
  with np.load(p) as a:
   for k in z:z[k].append(a[k])
 return {k:np.concatenate(v) for k,v in z.items()}
def calc_metrics(name,steps,pred,y,prefix,extra=None):
 n=len(steps); acc=float(np.mean(pred[np.arange(n),steps-1]==y)); ear=float(np.mean(steps)/10); calls=float(np.mean([len(set(row[:s])) for row,s in zip(prefix,steps)])); hm=2*acc*(1-ear)/(acc+1-ear)
 dist=np.bincount(steps,minlength=11)[1:11].tolist()
 d={'name':name,'Stopping Accuracy':acc,'Mean Earliness':ear,'Mean CNN forward count':calls,'CNN cumulative MACs':calls*MACS,'Accuracy x (1-Earliness) harmonic mean':hm,'stopping_timestep_counts':dist}
 if extra:d.update(extra)
 return d
def fixed_steps(conf,threshold):
 n=conf.shape[0]; hit=conf>=threshold; anyhit=hit.any(1); return np.where(anyhit,hit.argmax(1)+1,10).astype(np.int16)
def matched_fixed(conf,pred,y,prefix,target):
 # Sweep every confidence breakpoint. Maintain first crossing policy incrementally.
 n=len(y); steps=np.full(n,10,np.int16); corr=int(np.sum(pred[:,9]==y)); sm=10*n; calls=int(sum(len(set(r)) for r in prefix)); cb=np.zeros_like(prefix,dtype=np.int8)
 for i in range(n):
  for t in range(10): cb[i,t]=len(set(prefix[i,:t+1]))
 flat=conf.ravel(); order=np.argsort(-flat,kind='stable'); best=None; pos=0
 while pos<len(order):
  end=pos+1; val=flat[order[pos]]
  while end<len(order) and flat[order[end]]==val:end+=1
  for ix in order[pos:end]:
   r,t=divmod(int(ix),10); cand=t+1
   if cand<steps[r]:
    corr+=int(pred[r,t]==y[r])-int(pred[r,steps[r]-1]==y[r]); sm+=cand-int(steps[r]); calls+=int(cb[r,t])-int(cb[r,steps[r]-1]); steps[r]=cand
  acc=corr/n; ear=sm/(10*n)
  if acc+1e-12>=target and (best is None or ear<best['Mean Earliness']-1e-12):
   best={'threshold':float(val),'Stopping Accuracy':float(acc),'Mean Earliness':float(ear),'Mean CNN forward count':calls/n,'CNN cumulative MACs':calls/n*MACS,'Accuracy x (1-Earliness) harmonic mean':float(2*acc*(1-ear)/(acc+1-ear))}
  pos=end
 return best
def main():
 start=time.time(); cache=load(); ids=np.load(OUT/'split_ids.npz'); C=ids['C']; lookup={int(v):i for i,v in enumerate(cache['ids'])}; ix=np.asarray([lookup[int(c)*2500+int(local)] for c,local in C]); probs=cache['probabilities'][ix]; prefix=cache['prefix'][ix]; y=cache['labels'][ix]; pred=probs.argmax(2); conf=probs.max(2)
 base=json.loads((OUT/'comparison.json').read_text()); cfixed=json.loads((OUT/'fixed_threshold_tuning.json').read_text())['selected']; target=base['baseline_accuracy']; results=[]
 results.append(calc_metrics('fixed_0.90',fixed_steps(conf,.9),pred,y,prefix))
 results.append(calc_metrics('fixed_C_tuned',fixed_steps(conf,cfixed['threshold']),pred,y,prefix,{'threshold':cfixed['threshold']}))
 # Batch all SVM predictions once per (gamma,t), then vectorized counter simulation.
 rel={}
 feat=np.concatenate([probs,pred[...,None]/19.,(np.partition(probs,-1,axis=2)[:,:,-1]-np.partition(probs,-2,axis=2)[:,:,-2])[...,None]],axis=2)
 # Repeated prefixes do not update TEASER state.
 unique=np.ones_like(prefix,dtype=bool); unique[:,1:]=prefix[:,1:]!=prefix[:,:-1]
 for g in GAMMAS:
  rel[g]=np.zeros((len(y),10),bool)
  for t in range(10):
   m=joblib.load(MODELS/f'svm_g{g}_t{t}.pkl'); rel[g][:,t]=m.predict(feat[:,t,:])==1
 for alpha in ALPHAS:
  models=[joblib.load(MODELS/f'kr_alpha_{alpha}_t{t}.pkl') for t in range(9)]
  wait=np.zeros((len(y),10),bool)
  for t,m in enumerate(models): wait[:,t]=m.predict(feat[:,t,:])>0
  calsteps=np.full(len(y),10,np.int16)
  for t in range(9):
   take=(calsteps==10)&wait[:,t]&unique[:,t]
   calsteps[take]=t+1
  results.append(calc_metrics(f'CALIMERA alpha={alpha}',calsteps,pred,y,prefix,{'alpha':alpha}))
  for g in GAMMAS:
   for v in VS:
    run=np.zeros(len(y),np.int8); last=np.full(len(y),-1,np.int16); st=np.full(len(y),10,np.int16); comb=np.full(len(y),10,np.int16)
    run_c=np.zeros(len(y),np.int16); last_c=np.full(len(y),-1,np.int16)
    for t in range(10):
     active=unique[:,t]&(st==10); ok=active&rel[g][:,t]; cls=pred[:,t]
     run=np.where(ok,np.where(cls==last,run+1,1),np.where(active,0,run)); last=np.where(ok,cls,np.where(active,-1,last)); st[(st==10)&ok&(run>=v)]=t+1
     run_c,last_c,stop=combined_step(rel[g][:,t],cls,unique[:,t],wait[:,t],run_c,last_c,v,force_stop=(t==9),active=(comb==10))
     comb[stop]=t+1
    results.append(calc_metrics(f'TEASER gamma={g}, v={v}',st,pred,y,prefix,{'gamma':g,'v':v}))
    results.append(calc_metrics(f'COMBINED gamma={g}, v={v}, alpha={alpha}',comb,pred,y,prefix,{'gamma':g,'v':v,'alpha':alpha,'experimental_policy':True}))
   # all (g,v,alpha) output above; CALIMERA result only once alpha.
 # Existing comparison includes all legacy rows and C tuned fixed.
 candidates=results[2:]; selections={}
 for method in ('TEASER','CALIMERA','COMBINED'):
  group=[r for r in candidates if r['name'].startswith(method)]
  eligible=[r for r in group if r['Stopping Accuracy']+1e-12>=target]
  selections[method]={'criterion':f'accuracy >= fixed_0.90 C accuracy {target}; minimum earliness; ties broken by higher accuracy then lexicographic name','selected':sorted(eligible,key=lambda r:(r['Mean Earliness'],-r['Stopping Accuracy'],r['name']))[0] if eligible else None,'best_harmonic_mean':max(group,key=lambda r:(r['Accuracy x (1-Earliness) harmonic mean'],-r['Mean Earliness'],r['name']))}
 # matched threshold controls for each selected policy
 for method,v in selections.items():
  if v['selected']:
   v['matched_accuracy_fixed_threshold']=matched_fixed(conf,pred,y,prefix,v['selected']['Stopping Accuracy'])
  else:v['matched_accuracy_fixed_threshold']=None
 # include baseline/fixed rows and all generated candidates
 allrows=base['results'] + [r for r in results if r['name'].startswith(('TEASER','CALIMERA','COMBINED'))]
 # ensure all policy candidate rows persisted atomically (including partial per-candidate checkpoint)
 allrows_dict={r['name']:r for r in allrows}; atomic(NEW/'candidate_results.json',allrows_dict)
 fields=list(dict.fromkeys(k for row in allrows for k in row))
 with (NEW/'all_candidates.csv.tmp').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(allrows)
 os.replace(NEW/'all_candidates.csv.tmp',NEW/'all_candidates.csv')
 atomic(NEW/'selections.json',{'validation_only':True,'test_opened':False,'baseline_accuracy_target':target,'selections':selections,'tie_breaking':'minimum earliness, then higher accuracy, then lexicographic candidate name','method_note':'TEASER+CALIMERA is an experimental same-timestep AND policy, not an official paper combination. C is used for tuning, not final generalization.'})
 atomic(NEW/'run_info.json',{'elapsed_seconds':time.time()-start,'sample_count':len(y),'cache_shards_read':len(list(CACHE.glob('*.npz'))),'checkpoint_retrained':False,'cache_rebuilt':False,'test_opened':False})
 print(json.dumps({'count':len(allrows),'selections':selections,'elapsed':time.time()-start},indent=2))
if __name__=='__main__':main()
