#!/usr/bin/env python3
"""Validation-only frozen-backbone TEASER/CALIMERA experiment with restartable shards."""
import argparse, hashlib, json, os, random, time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch, torchvision, PIL
import sklearn, platform
from sklearn.svm import OneClassSVM
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
import joblib
from data import CLASSES, SketchStore, prefix_count, render_prefix, RENDER_VERSION
from run import build_model, forward_macs

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'output'; CACHE=OUT/'cache'; MODELS=OUT/'models'
CKPT=Path('runs/resnet18_64_seed0_30ep/last.pt'); FRACS=range(1,11); SHARD=100
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def atomic_json(p,v):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(v,indent=2)); os.replace(t,p)
def atomic_joblib(obj,p):
 import joblib
 p=Path(p); t=p.with_suffix(p.suffix+'.tmp'); joblib.dump(obj,t); os.replace(t,p)
def state_load():
 p=OUT/'state.json'; cfg={'checkpoint_sha256':digest(CKPT),'manifest_sha256':digest('data/manifest.json'),'seed':0,'classes':CLASSES,'render':RENDER_VERSION,'size':64,'splits':[20000,10000,20000],'shard_size':SHARD,'versions':{'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'numpy':np.__version__,'pillow':PIL.__version__,'scikit_learn':sklearn.__version__}}
 if p.exists():
  s=json.loads(p.read_text())
  if s['config']!=cfg:
   if s.get('completed'):
    raise RuntimeError('resume identity/config mismatch')
   s={'config':cfg,'completed':{},'started_epoch':time.time(),'prior_smoke_config_replaced':True}
 else: s={'config':cfg,'completed':{},'started_epoch':time.time()}
 atomic_json(p,s); return s
def split_ids():
 rng=np.random.default_rng(0); out={k:[] for k in 'ABC'}
 for c in range(20):
  ix=rng.permutation(2500); out['A'] += [(c,int(i)) for i in ix[:1000]]; out['B'] += [(c,int(i)) for i in ix[1000:1500]]; out['C'] += [(c,int(i)) for i in ix[1500:]]
 for k in out: out[k]=np.asarray(out[k],np.int32); out[k]=out[k][rng.permutation(len(out[k]))]
 assert [len(out[k]) for k in 'ABC']==[20000,10000,20000] and len(set(map(tuple,np.concatenate(list(out.values())))))==50000
 return out
def load_net():
 torch.set_num_threads(2); torch.manual_seed(0); random.seed(0); np.random.seed(0); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 ck=torch.load(CKPT,map_location='cpu',weights_only=False); assert ck['epoch']==30 and ck['config']['size']==64 and ck['config']['classes']==CLASSES
 net=build_model().cuda().eval(); net.load_state_dict(ck['model']); [p.requires_grad_(False) for p in net.parameters()]; return net
def make_cache(net,store,state,ids):
 ids0=sorted(c*2500+i for k in 'ABC' for c,i in ids[k]); total=len(ids0)
 for sh,start in enumerate(range(0,total,SHARD)):
  path=CACHE/f'{sh:04d}.npz'; meta=path.with_suffix('.json'); end=min(start+SHARD,total)
  if path.exists() and meta.exists():
   try:
    if json.loads(meta.read_text())['sha256']==digest(path) and json.loads(meta.read_text())['range']==[start,end]: continue
   except Exception: pass
  sub=ids0[start:end]; logits=np.empty((len(sub),10,20),np.float32); labels=[]; points=[]; pref=[]
  for j,gid in enumerate(sub):
   c,local=divmod(gid,2500); gi=(int(store.ends[c-1]) if c else 0)+local; seq,y=store[gi]; labels.append(y); points.append(len(seq)); counts=[prefix_count(len(seq),t) for t in FRACS]; pref.append(counts); previous=-1
   for t,n in enumerate(counts):
    if n==previous: logits[j,t]=logits[j,t-1]
    else:
     image=render_prefix(seq,n,64); x=torch.from_numpy(image).float().div(127.5).sub(1)[None,None].repeat(1,3,1,1).cuda()
     with torch.inference_mode(): logits[j,t]=net(x).float().cpu().numpy()[0]
     previous=n
  tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,ids=np.asarray(sub,np.int32),logits=logits,labels=np.asarray(labels,np.int16),points=np.asarray(points,np.int16),prefix=np.asarray(pref,np.int16)); os.replace(tmp,path)
  atomic_json(meta,{'sha256':digest(path),'range':[start,end]}); state['completed'][f'cache_shard_{sh}']='done'; atomic_json(OUT/'state.json',state)
  if sh==0:
   # Independent batch=1 replay check of a representative cache value.
   c,l=divmod(int(sub[0]),2500); seq,_=store[(int(store.ends[c-1]) if c else 0)+l]; x=torch.from_numpy(render_prefix(seq,prefix_count(len(seq),1),64)).float().div(127.5).sub(1)[None,None].repeat(1,3,1,1).cuda()
   with torch.inference_mode(): ref=net(x).cpu().numpy()[0]
   assert np.max(np.abs(ref-logits[0,0]))<1e-5
   # Batched-vs-batch-1 numerical parity on eight independent cached sketches.
   ims=[]
   for gid in sub[:min(8,len(sub))]:
    c,l=divmod(int(gid),2500); seq,_=store[(int(store.ends[c-1]) if c else 0)+l]; a=render_prefix(seq,prefix_count(len(seq),1),64); ims.append(torch.from_numpy(a).float().div(127.5).sub(1)[None].repeat(3,1,1))
   batch=torch.stack(ims).cuda()
   with torch.inference_mode(): bout=net(batch).cpu().numpy()
   assert np.max(np.abs(bout-logits[:len(ims),0]))<1e-4
   state['batch1_max_abs_diff']='<1e-4 (eight sketches, first prefix)'; atomic_json(OUT/'state.json',state)
 state['completed']['cache']='done'; atomic_json(OUT/'state.json',state)
def read_cache():
 z={k:[] for k in ['ids','logits','labels','points','prefix']}
 for p in sorted(CACHE.glob('*.npz')):
  assert digest(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
  with np.load(p) as a:
   for k in z:z[k].append(a[k])
 return {k:np.concatenate(v) for k,v in z.items()}
def features(logits):
 p=torch.softmax(torch.from_numpy(logits),-1).numpy(); pred=p.argmax(-1); part=np.partition(p,-2,axis=-1); margin=part[:,:,-1]-part[:,:,-2]
 # Predicted class encoded as scalar integer / 19; alongside 20 probabilities and top-two margin.
 return p,pred,margin,np.concatenate([p,pred[...,None]/19.,margin[...,None]],axis=-1)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args(); OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
 s=state_load(); ids=split_ids(); np.savez(OUT/'split_ids.npz',**ids)
 if a.smoke:
  x=OUT/'resume_smoke'; t=x.with_suffix('.tmp'); t.write_text('complete'); os.replace(t,x); assert x.read_text()=='complete'; x.unlink(); atomic_json(OUT/'smoke.json',{'counts':[len(ids[k]) for k in 'ABC'],'disjoint':True,'atomic_write_resume':'passed'}); return
 if s['completed'].get('comparison') and (OUT/'comparison.json').exists():
  print('All runner stages already complete; skipping cache, calibration, SVM, KernelRidge and C comparison.')
  return
 net=load_net(); store=SketchStore('data','valid'); assert len(store)==50000; make_cache(net,store,s,ids); z=read_cache(); lookup={int(v):i for i,v in enumerate(z['ids'])}; ix={k:np.array([lookup[int(c)*2500+int(i)] for c,i in ids[k]]) for k in 'ABC'}; A,B,C=(ix[k] for k in 'ABC'); y=z['labels']; L=z['logits']; p,pred,margin,F=features(L)
 # A-only multiclass one-vs-rest Platt sigmoid calibration at each time; normalize OVR probabilities.
 calpath=MODELS/'calibration.npz'
 if s['completed'].get('calibration') and calpath.exists(): cal=np.load(calpath)['probs']
 else:
  cal=np.empty_like(p,dtype=np.float32)
  for t in range(10):
   q=[]
   for c in range(20):
    lr=LogisticRegression(C=1000,solver='lbfgs',max_iter=200,random_state=0).fit(L[A,t],(y[A]==c).astype(int)); q.append(lr.predict_proba(L[:,t])[:,1])
   q=np.stack(q,1); cal[:,t]=q/np.maximum(q.sum(1,keepdims=True),1e-12)
  tmp=calpath.with_suffix('.tmp.npz'); np.savez_compressed(tmp,probs=cal); os.replace(tmp,calpath); s['completed']['calibration']='done'; atomic_json(OUT/'state.json',s)
 import joblib
 svm={}
 for gamma in (1,10,100):
  for t in range(10):
   key=f'svm_g{gamma}_t{t}'; path=MODELS/(key+'.pkl')
   if not (s['completed'].get(key) and path.exists()):
    correct=A[pred[A,t]==y[A]]; rng=np.random.default_rng(t); samp=[]
    for c in range(20):
     cc=correct[y[correct]==c]; samp.extend(rng.choice(cc,min(100,len(cc)),replace=False).tolist())
    samp=np.asarray(samp[:2000],int); model=OneClassSVM(kernel='rbf',nu=.05,gamma=gamma).fit(F[samp,t]) if len(samp)>=2 else None
    if model is not None: atomic_joblib(model,path)
    s['completed'][key]={'count':len(samp),'path':str(path) if model is not None else None,'fallback':'untrusted' if model is None else None}; atomic_json(OUT/'state.json',s)
   svm[gamma,t]=joblib.load(path) if s['completed'][key]['path'] else None
 # fixed stratified B sample (100 per class), shared by all alpha values.
 rng=np.random.default_rng(0); b=[]
 for c in range(20): b.extend(rng.choice(B[y[B]==c],100,replace=False).tolist())
 b=np.asarray(b); kr={}
 for alpha in (0,.01,.03,.1,.3,1):
  key=f'kr_alpha_{alpha}'; cb=cal[b]; calibrated_at_resnet_class=cb[np.arange(len(b))[:,None],np.arange(10)[None,:],pred[b]]; cost=1-calibrated_at_resnet_class+alpha*np.arange(1,11)[None,:]/10; models=[None]*9
  for t in range(8,-1,-1):
   fitkey=f'{key}_t{t}'; path=MODELS/(fitkey+'.pkl')
   if s['completed'].get(fitkey) and path.exists(): m=joblib.load(path)
   else:
    m=KernelRidge(kernel='rbf',alpha=1.0).fit(F[b,t],cost[:,t+1]-cost[:,t]); atomic_joblib(m,path); s['completed'][fitkey]={'path':str(path),'sample_count':len(b)}; atomic_json(OUT/'state.json',s)
   models[t]=m; dh=m.predict(F[b,t]); cost[dh<0,t]=cost[dh<0,t+1]
  s['completed'][key]={'timesteps':9,'sample_count':len(b)}; atomic_json(OUT/'state.json',s); kr[alpha]=models
 # Conv2d + Linear MAC count for this 64x64 ResNet18, 1 MAC=1 FLOP.
 macs=forward_macs(net,64,torch.device('cuda'))
 def metrics(name,steps):
  steps=np.asarray(steps); acc=float(np.mean(pred[C,steps-1]==y[C])); ear=float(np.mean(steps/10)); calls=float(np.mean([len(np.unique(z['prefix'][r,:q])) for r,q in zip(C,steps)])); hm=2*acc*(1-ear)/(acc+1-ear)
  return {'name':name,'Stopping Accuracy':acc,'Mean Earliness':ear,'Mean CNN forward count':calls,'CNN cumulative MACs':calls*macs,'Accuracy x (1-Earliness) harmonic mean':hm}
 results=[]; base=np.array([next((t+1 for t in range(10) if p[r,t].max()>=.9),10) for r in C]); results.append(metrics('baseline maxprob >= 0.90',base))
 for th in (.5,.6,.7,.8,.85,.9,.92,.94,.96,.98,.99): results.append(metrics(f'fixed threshold {th}',[next((t+1 for t in range(10) if p[r,t].max()>=th),10) for r in C]))
 for g in (1,10,100):
  for v in (1,2,3,4,5):
   ss=[]
   for r in C:
    run=0; prev=-1; previous_count=-1; stop=10
    for t in range(10):
     count=int(z['prefix'][r,t])
     if count==previous_count: continue
     previous_count=count
     m=svm[g,t]; reliable=m is not None and m.predict(F[r:r+1,t])[0]==1; c=int(pred[r,t]); run=run+1 if reliable and c==prev else (1 if reliable else 0); prev=c if reliable else -1
     if run>=v: stop=t+1; break
    ss.append(stop)
   results.append(metrics(f'TEASER gamma={g}, v={v}',ss))
 for al,models in kr.items():
  ss=[]
  for r in C:
   stop=10
   for t,m in enumerate(models):
    if m.predict(F[r:r+1,t])[0]>0: stop=t+1; break
   ss.append(stop)
  results.append(metrics(f'CALIMERA alpha={al}',ss))
 target=results[0]['Stopping Accuracy']; eligible=[r for r in results[1:] if r['Stopping Accuracy']>=target]; primary=min(eligible,key=lambda r:r['Mean Earliness']) if eligible else '조건 만족 후보 없음'; best=max(results,key=lambda r:r['Accuracy x (1-Earliness) harmonic mean'])
 atomic_json(OUT/'comparison.json',{'baseline_accuracy':target,'primary_selection':primary,'best_harmonic_mean':best,'results':results,'calibration':'A only, timestep-specific one-vs-rest Platt logistic on frozen logits, normalized','feature':'probability vector, class id/19 scalar, top1-top2 margin','class_encoding':'predicted integer label divided by 19','CALIMERA_difference':'Frozen ResNet argmax is retained; error cost uses 1-calibrated_probability[that argmax]. CALIMERA reference trains its own weak classifier.','KernelRidge':'RBF kernel, sklearn gamma default (1 / n_features), alpha regularization 1.0; reverse delta and negative-wait-cost propagation.'}); s['completed']['comparison']='done'; atomic_json(OUT/'state.json',s)
if __name__=='__main__': main()
