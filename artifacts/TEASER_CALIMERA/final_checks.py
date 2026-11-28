"""Artifact integrity plus small true-sequential-vs-cache validation (valid/C only)."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np, torch, joblib
BASE=Path(__file__).resolve().parent; OUT=BASE/'output'; ROOT=BASE.parents[1]; sys.path.insert(0,str(ROOT))
from data import SketchStore,prefix_count,render_prefix,CLASSES
from run import build_model
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def feat_one(logit):
 p=torch.softmax(torch.as_tensor(logit,dtype=torch.float32),-1).numpy(); pred=int(p.argmax()); part=np.partition(p,-2); return p,pred,float(part[-1]-part[-2]),np.r_[p,pred/19.,part[-1]-part[-2]][None,:]
def decide_cache(policy,seq,logits,gamma=None,v=None,svms=None,krr=None,threshold=.90):
 previous=-1; run=0; previous_class=-1
 for t in range(10):
  cnt=prefix_count(len(seq),t+1)
  if policy=='teaser' and cnt==previous: continue
  previous=cnt; p,c,margin,F=feat_one(logits[t])
  if policy=='fixed' and (p.max()>=threshold or t==9): return t+1
  if policy=='teaser':
   m=svms[t]; ok=m is not None and m.predict(F)[0]==1
   run=run+1 if ok and c==previous_class else (1 if ok else 0); previous_class=c if ok else -1
   if run>=v or t==9:return t+1
  if policy=='calimera':
   m=krr[t] if t<9 else None
   if t==9 or m.predict(F)[0]>0:return t+1
 raise AssertionError
def main():
 torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False; torch.set_num_threads(2)
 st=json.loads((OUT/'state.json').read_text()); cfg=st['config']; assert cfg['checkpoint_sha256']==sha(ROOT/'runs/resnet18_64_seed0_30ep/last.pt')
 splits=np.load(OUT/'split_ids.npz'); arrays={k:splits[k] for k in 'ABC'}; flat=[tuple(x) for k in 'ABC' for x in arrays[k]]
 assert [len(arrays[k]) for k in 'ABC']==[20000,10000,20000] and len(set(flat))==50000
 for c in range(20):assert [int(np.sum(a[:,0]==c)) for a in arrays.values()]==[1000,500,1000]
 files=sorted((OUT/'cache').glob('*.npz')); assert len(files)==500; cached={k:[] for k in ['ids','logits','labels','points','prefix','probabilities']}
 for f in files:
  m=json.loads(f.with_suffix('.json').read_text()); assert m['sha256']==sha(f)
  with np.load(f) as a:
   for k in cached: cached[k].append(a[k])
 z={k:np.concatenate(v) for k,v in cached.items()}; assert len(z['ids'])==50000 and np.isfinite(z['logits']).all() and np.max(np.abs(z['probabilities'].sum(-1)-1))<1e-5
 assert np.array_equal(z['labels'],z['ids']//2500)
 # Raw fixed backbone argmax agrees with cached probability argmax at every timestep.
 assert np.array_equal(z['logits'].argmax(-1),z['probabilities'].argmax(-1))
 lookup={int(v):i for i,v in enumerate(z['ids'])}; C=np.array([lookup[int(c)*2500+int(i)] for c,i in arrays['C']]); comp=json.loads((OUT/'comparison.json').read_text()); assert comp['primary_selection']!='조건 만족 후보 없음'
 chosen=comp['primary_selection']; threshold=chosen['threshold']
 # 64 deterministic C sketches: replay each distinct prefix through the real frozen network,
 # make decisions from only the output just produced, and compare each stop with cache simulation.
 rng=np.random.default_rng(41); sample=rng.choice(C,64,replace=False); ck=torch.load(ROOT/'runs/resnet18_64_seed0_30ep/last.pt',map_location='cpu',weights_only=False); net=build_model().cuda().eval(); net.load_state_dict(ck['model']); [q.requires_grad_(False) for q in net.parameters()]; assert not net.training and all(not q.requires_grad for q in net.parameters())
 store=SketchStore(ROOT/'data','valid'); idvals=z['ids']; diff=0.; start=time.perf_counter()
 svms=[joblib.load(OUT/f'models/svm_g100_t{t}.pkl') for t in range(10)]; krr=joblib.load(OUT/'models/kr_alpha_0.3_t8.pkl')
 kr=[joblib.load(OUT/f'models/kr_alpha_0.3_t{t}.pkl') for t in range(9)]
 # Explicit batch=8 vs batch=1 FP32 comparison on the first eight cached sketches.
 imgs=[]
 for gid in z['ids'][:8]:
  c,l=divmod(int(gid),2500); seq,_=store[(int(store.ends[c-1]) if c else 0)+l]; im=render_prefix(seq,prefix_count(len(seq),1),64); imgs.append(torch.from_numpy(im).float().div(127.5).sub(1)[None].repeat(3,1,1))
 batch=torch.stack(imgs).cuda()
 with torch.inference_mode(): batch_out=net(batch).cpu().numpy(); single_out=np.stack([net(x[None].cuda()).cpu().numpy()[0] for x in imgs])
 batch_diff=float(np.max(np.abs(batch_out-single_out))); assert batch_diff<1e-4
 verified=0
 for row in sample:
  gid=int(z['ids'][row]); c,local=divmod(gid,2500); seq,_=store[(int(store.ends[c-1]) if c else 0)+local]; out=np.empty((10,20),np.float32); prev=-1
  for t in range(10):
   count=prefix_count(len(seq),t+1)
   if count==prev:out[t]=out[t-1];continue
   prev=count; im=render_prefix(seq,count,64); x=torch.from_numpy(im).float().div(127.5).sub(1)[None,None].repeat(1,3,1,1).cuda()
   with torch.inference_mode(): out[t]=net(x).float().cpu().numpy()[0]
   diff=max(diff,float(np.max(np.abs(out[t]-z['logits'][row,t]))))
  assert diff<1e-4
  for policy,args in [('fixed',{'threshold':threshold}),('teaser',{'v':2,'svms':svms}),('calimera',{'krr':kr})]:
   cache_step=decide_cache(policy,seq,z['logits'][row],**args); online_step=decide_cache(policy,seq,out,**args); assert cache_step==online_step,(policy,cache_step,online_step)
  verified+=1
 result={'split_disjoint':True,'A_B_C_counts':[len(arrays[k]) for k in 'ABC'],'test_split_opened':False,'cache_shards_valid':len(files),'probability_rows_normalized':True,'raw_argmax_equals_probability_argmax':True,'backbone_eval_and_frozen':True,'batch_vs_single_max_abs_difference':batch_diff,'sequential_policy_replay_sketches':verified,'sequential_vs_cache_max_logit_abs_difference':diff,'sequential_policies':['selected fixed threshold','TEASER gamma=100 v=2','CALIMERA alpha=0.3'],'replay_seconds':time.perf_counter()-start,'checkpoint_sha256':cfg['checkpoint_sha256'],'test_read_check':'runner opens SketchStore(data, valid) only'}
 (OUT/'final_checks.json').write_text(json.dumps(result,indent=2)); st['completed']['final_checks']='done'; tmp=OUT/'state.json.tmp'; tmp.write_text(json.dumps(st,indent=2)); tmp.replace(OUT/'state.json'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
