"""Explicit-stage, resumable B0-B4 study runner. Test is never opened before 'test'."""
from __future__ import annotations
import argparse, hashlib, json, os, random, signal, sys, time
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]; ART=ROOT/'artifacts/STOP_SCORE_B0_B4'
VENDOR=ROOT/'vendor/quickdraw-early-classification-main'; sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(VENDOR))
# PyYAML is only needed by the vendor CLI. The reused primitives have no YAML dependency.
try:
 import yaml  # noqa
except ModuleNotFoundError:
 sys.modules['yaml']=SimpleNamespace(safe_load=None)
from qd import agc
from qd.stop_scores import build_features, targets, ScoreHead, paired_bootstrap
from qd.policies import stopping_metrics

CFG=json.loads((ART/'study_config.json').read_text())
CKPT=ROOT/'runs/resnet18_64_seed0_30ep/last.pt'
PARTS=VENDOR/'data_splits/validation_partitions.npz'
@lru_cache(maxsize=20000)
def _sha_cached(name,mtime_ns,size):
 h=hashlib.sha256()
 with open(name,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def sha(path):
 p=Path(path); st=p.stat(); return _sha_cached(str(p.resolve()),st.st_mtime_ns,st.st_size)
def atomic_json(path,obj):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n'); os.replace(tmp,path)
def atomic_torch(path,obj):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+'.tmp'); torch.save(obj,tmp); os.replace(tmp,path)
def cache_base(): return ART/'cache'/'full'/sha(CKPT)[:16]
def config_digest():
 return hashlib.sha256(json.dumps({'study':CFG,'checkpoint_sha256':sha(CKPT),'partitions_sha256':sha(PARTS)},sort_keys=True).encode()).hexdigest()
def render_digest():
 from data import CLASSES,RENDER_VERSION
 return hashlib.sha256(json.dumps({'size':64,'render':RENDER_VERSION,'norm':'uint8/127.5-1','fractions':CFG['fractions'],'classes':CLASSES},sort_keys=True).encode()).hexdigest()
def stage_path(name): return ART/'stages'/name

def read_group(split,group):
 """Read only the requested split/group, validating every shard's manifest and ID mapping."""
 d=cache_base()/split/group
 paths=sorted(d.glob('*.npz'))
 if not paths: raise FileNotFoundError(f'No completed cache shards: {d}')
 logits=[]; labels=[]; ids=[]; nobs=[]
 for p in paths:
  with np.load(p,allow_pickle=False) as z:
   meta=json.loads(str(z['metadata'].item()))
   if meta.get('checkpoint_sha256')!=sha(CKPT) or meta.get('render_config_sha256')!=render_digest() or meta.get('schema')!='raw_logits_v1' or meta.get('split')!=split or meta.get('group')!=group: raise ValueError(f'Cache metadata mismatch: {p}')
   x=z['logits']; y=z['labels']; ix=z['indices']; no=z['n_obs']
   if x.shape!=(len(ix),10,20) or y.shape!=(len(ix),) or no.shape!=(len(ix),10): raise ValueError(f'Cache shape mismatch: {p}')
   logits.append(x.copy()); labels.append(y.copy()); ids.append(ix.copy()); nobs.append(no.copy())
 arr=np.concatenate(logits); lab=np.concatenate(labels); ix=np.concatenate(ids); obs=np.concatenate(nobs)
 if len(np.unique(ix))!=len(ix): raise ValueError(f'Duplicate original IDs in {split}/{group}')
 expected_count={'train':1400000,'valid':{'model_selection':10000,'screening':20000,'calibration':20000},'test':50000}
 want=expected_count[split] if split=='train' or split=='test' else expected_count['valid'][group]
 if len(ix)!=want: raise ValueError(f'Incomplete cache {split}/{group}: {len(ix)} != {want}')
 per_class=70000 if split=='train' else 2500
 if split in ('train','test') and not np.array_equal(np.sort(ix),np.arange(want,dtype=np.int64)): raise ValueError(f'Original row ID coverage failure in {split}/{group}')
 if not np.array_equal(lab,ix//per_class): raise ValueError(f'Class/label/original-ID mismatch in {split}/{group}')
 if (obs<1).any() or (obs[:,1:]<obs[:,:-1]).any(): raise ValueError(f'Invalid observed-point counts in {split}/{group}')
 if split=='valid':
  with np.load(PARTS) as z: expected=z[group]
  if set(map(int,ix))!=set(map(int,expected)): raise ValueError(f'Original-ID partition mismatch for {group}')
 return {'logits':arr,'labels':lab,'indices':ix,'n_obs':obs}

def validate_partitions():
 with np.load(PARTS) as z: parts={k:z[k].astype(np.int64) for k in ('model_selection','screening','calibration')}
 allids=np.concatenate(list(parts.values()))
 if [len(parts[k]) for k in parts] != [10000,20000,20000] or len(np.unique(allids))!=50000 or allids.min()!=0 or allids.max()!=49999: raise ValueError('Partition contract failed')
 return parts

# Feature cache: one 63-wide tensor; current-only is its exact first-52 slice.
def feature_dir(split,group): return ART/'cache'/'features'/sha(CKPT)[:16]/split/group
def prepare_features(split,group):
 rawdir=cache_base()/split/group; paths=sorted(rawdir.glob('*.npz'))
 if not paths: raise FileNotFoundError(rawdir)
 dest=feature_dir(split,group); dest.mkdir(parents=True,exist_ok=True)
 started=time.perf_counter()
 for pi,p in enumerate(paths,1):
  out=dest/(p.stem+'.x.npy'); side=dest/(p.stem+'.targets.npz')
  good=False
  if out.exists() and side.exists():
   try:
    st=p.stat()
    with np.load(side,allow_pickle=False) as z: good=int(z['source_size'])==st.st_size and int(z['source_mtime_ns'])==st.st_mtime_ns and np.load(out,mmap_mode='r').shape==(int(z['rows']),10,63)
   except Exception: pass
  if good: continue
  with np.load(p,allow_pickle=False) as z:
   meta=json.loads(str(z['metadata'].item())); logits=z['logits']; labels=z['labels']; ids=z['indices']
  # Small extraction shard only; uses the team's exact feature/target functions.
  x=build_features(torch.from_numpy(logits),history=True).cpu().numpy().astype(np.float32)
  zc,zh=targets(logits,labels)
  tmp=out.with_suffix('.npy.tmp')
  with open(tmp,'wb') as f: np.save(f,x,allow_pickle=False)
  os.replace(tmp,out)
  tmp=side.with_suffix('.npz.tmp')
  st=p.stat()
  with open(tmp,'wb') as f: np.savez(f,correct=zc.astype(np.uint8),harmful=zh.astype(np.uint8),indices=ids,source_sha=np.asarray(sha(p)),source_size=st.st_size,source_mtime_ns=st.st_mtime_ns,rows=len(ids))
  os.replace(tmp,side)
  if pi%25==0 or pi==len(paths): print(json.dumps({'stage':'feature_cache','split':split,'group':group,'completed_shards':pi,'total_shards':len(paths),'elapsed_s':round(time.perf_counter()-started,1)}),flush=True)
 return sorted(dest.glob('*.x.npy'))

class FeatureShards:
 def __init__(self,split,group,history,target=None):
  self.paths=prepare_features(split,group); self.arrays=[]; self.targets=[]; self.ends=[0]
  for p in self.paths:
   x=np.load(p,mmap_mode='r',allow_pickle=False); self.arrays.append(x)
   side=p.with_name(p.name.replace('.x.npy','.targets.npz'))
   with np.load(side,allow_pickle=False) as z: self.targets.append(z['correct' if target=='correctness' else 'harmful'].copy() if target else None)
   self.ends.append(self.ends[-1]+x.shape[0])
  self.history=history; self.d=63 if history else 52; self.n=self.ends[-1]; self.k=10
 def gather(self,flat_ids):
  a=np.asarray(flat_ids,dtype=np.int64); row=a//10; t=a%10
  out=np.empty((len(a),self.d),np.float32)
  shard=np.searchsorted(self.ends[1:],row,side='right')
  for si in np.unique(shard):
   pos=np.flatnonzero(shard==si); rr=row[pos]-self.ends[si]
   xx=self.arrays[si][rr,t[pos],:self.d]; out[pos]=xx
  return torch.from_numpy(out)
 def gather_targets(self,flat_ids,target):
  a=np.asarray(flat_ids,dtype=np.int64); row=a//10; t=a%10
  out=np.empty(len(a),np.float32); shard=np.searchsorted(self.ends[1:],row,side='right')
  for si in np.unique(shard):
   pos=np.flatnonzero(shard==si); rr=row[pos]-self.ends[si]
   out[pos]=self.targets[si][rr,t[pos]]
  return torch.from_numpy(out)
 def full_xy(self,target,device):
  x=np.concatenate([np.asarray(a[:,:,:self.d]) for a in self.arrays],axis=0)
  y=[]
  y=[z.copy() for z in self.targets]
  return torch.from_numpy(x.copy()).to(device),torch.from_numpy(np.concatenate(y).astype(np.float32)).to(device)

def _save_train_state(path,head,opt,sched,step,best,best_state,history,generator,seed,device,total):
 atomic_torch(path,{'head':head.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':step,'best_select_bce':best,'best_head':best_state,'history':history,'generator_state':generator.get_state().cpu(),'torch_cpu_rng':torch.get_rng_state().cpu(),'torch_cuda_rng':[s.cpu() for s in torch.cuda.get_rng_state_all()] if device.type=='cuda' else None,'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'seed':seed,'total_steps':total,'config_digest':config_digest()})

def train_one(cond,seed,device,total_override=None,stop_after=None):
 target,history={'B1':('correctness',False),'B2':('correctness',True),'B3':('harmful',False),'B4':('harmful',True)}[cond]
 train=FeatureShards('train','train',history,target)
 select=FeatureShards('valid','model_selection',history,target)
 xsel,zsel=select.full_xy(target,device)
 hp=CFG['heads']; total=int(hp['epochs']*train.n*10/hp['batch_size'])
 if total_override is not None: total=total_override
 d=select.d; folder=ART/'checkpoints'/cond/f'seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
 latest=folder/'latest.pt'; bestfile=folder/'best.pt'; donefile=folder/'complete.json'
 if donefile.exists():
  complete=json.loads(donefile.read_text())
  if complete.get('config_digest')!=config_digest(): raise ValueError(f'Completed head config mismatch: {donefile}')
  return complete
 torch.manual_seed(seed)
 if device.type=='cuda': torch.cuda.manual_seed_all(seed)
 head=ScoreHead(d,hp['hidden']).to(device); opt=torch.optim.AdamW(head.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay'])
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total)
 generator=torch.Generator(device=device).manual_seed(seed)
 step=0; best=float('inf'); best_state=None; hist=[]
 if latest.exists():
  ck=torch.load(latest,map_location=device,weights_only=False)
  if ck.get('config_digest')!=config_digest() or ck.get('seed')!=seed or ck.get('total_steps')!=total: raise ValueError('Cannot resume: checkpoint settings differ')
  head.load_state_dict(ck['head']); opt.load_state_dict(ck['optimizer']); sched.load_state_dict(ck['scheduler']); step=ck['step']; best=ck['best_select_bce']; best_state=ck['best_head']; hist=ck['history']; generator.set_state(ck['generator_state'].cpu())
  torch.set_rng_state(ck['torch_cpu_rng'].cpu())
  if device.type=='cuda': torch.cuda.set_rng_state_all([s.cpu() for s in ck['torch_cuda_rng']])
  random.setstate(ck['python_rng']); np.random.set_state(ck['numpy_rng'])
 elif step==0:
  pass
 requested={'stop':False}
 def on_signal(signum,frame): requested['stop']=True
 old_int=signal.signal(signal.SIGINT,on_signal); old_term=signal.signal(signal.SIGTERM,on_signal)
 t0=time.perf_counter(); eval_seconds=0.; updates=0
 try:
  head.train()
  while step<total:
   idx=torch.randint(0,train.n*10,(hp['batch_size'],),device=device,generator=generator)
   xi=train.gather(idx.detach().cpu().numpy()).to(device,non_blocking=False)
   zi=train.gather_targets(idx.detach().cpu().numpy(),target).to(device)
   loss=F.binary_cross_entropy_with_logits(head(xi),zi)
   opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step+=1; updates+=1
   if step%hp['eval_every']==0 or step==total:
    tv=time.perf_counter()
    head.eval()
    with torch.no_grad(): score=F.binary_cross_entropy_with_logits(head(xsel),zsel).item()
    head.train(); eval_seconds+=time.perf_counter()-tv
    hist.append({'step':step,'select_bce':score})
    if score<best:
     best=score; best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
     atomic_torch(bestfile,{'head':best_state,'step':step,'best_select_bce':best,'condition':cond,'seed':seed,'config_digest':config_digest()})
    _save_train_state(latest,head,opt,sched,step,best,best_state,hist,generator,seed,device,total)
    print(json.dumps({'stage':'head','condition':cond,'seed':seed,'step':step,'total':total,'select_bce':score,'best':best,'elapsed_s':round(time.perf_counter()-t0,1)}),flush=True)
   if requested['stop'] or (stop_after is not None and updates>=stop_after):
    _save_train_state(latest,head,opt,sched,step,best,best_state,hist,generator,seed,device,total)
    return {'status':'paused','condition':cond,'seed':seed,'step':step,'total':total,'elapsed_s':time.perf_counter()-t0,'eval_seconds':eval_seconds}
 except BaseException:
  _save_train_state(latest,head,opt,sched,step,best,best_state,hist,generator,seed,device,total)
  raise
 finally:
  signal.signal(signal.SIGINT,old_int); signal.signal(signal.SIGTERM,old_term)
 if best_state is None: raise RuntimeError('No best checkpoint was selected')
 out={'status':'complete','condition':cond,'seed':seed,'step':step,'total':total,'best_select_bce':best,'history':hist,'elapsed_s':time.perf_counter()-t0,'eval_seconds':eval_seconds,'config_digest':config_digest()}
 atomic_json(donefile,out); return out

def stage_extract(args):
 from extract_logits import run_split
 r=run_split(args.split,args.shard_size,args.batch_size)
 atomic_json(ART/'logs'/f'extract_{args.split}_last.json',r)

def stage_heads(args):
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 validate_partitions()
 # Train stage opens only train cache and valid/model_selection; no screening/calibration/test access.
 for cond in ('B1','B2','B3','B4'):
  for seed in CFG['heads']['seeds']:
   r=train_one(cond,seed,device); print(json.dumps(r),flush=True)
   if r['status']=='paused': return
 atomic_json(stage_path('heads_complete.json'),{'status':'complete','config_digest':config_digest(),'completed':[f'{c}/seed{s}' for c in ('B1','B2','B3','B4') for s in CFG['heads']['seeds']]})

def load_head(cond,seed,device):
 p=ART/'checkpoints'/cond/f'seed{seed}'/'best.pt'
 if not p.exists(): raise FileNotFoundError(p)
 obj=torch.load(p,map_location=device,weights_only=False)
 if obj.get('config_digest')!=config_digest(): raise ValueError('Head checkpoint config mismatch')
 dims={'B1':52,'B2':63,'B3':52,'B4':63}; head=ScoreHead(dims[cond],CFG['heads']['hidden']).to(device); head.load_state_dict(obj['head']); head.eval(); return head,sha(p)

def scores_for(group,cond,seed=None):
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); data=read_group('valid',group); logits=torch.from_numpy(data['logits']).to(device)
 if cond=='B0': return data,torch.softmax(logits.float(),-1).max(-1).values.cpu().numpy()
 target,history={'B1':('correctness',False),'B2':('correctness',True),'B3':('harmful',False),'B4':('harmful',True)}[cond]
 head,_=load_head(cond,seed,device); out=[]
 with torch.inference_mode():
  for i in range(0,len(logits),512):
   x=build_features(logits[i:i+512],history); p=torch.sigmoid(head(x)); out.append(p.cpu().numpy())
 risk=np.concatenate(out); return data, (risk if target=='correctness' else 1.-risk)

def stage_screen(_):
 marker=stage_path('heads_complete.json')
 if not marker.exists() or json.loads(marker.read_text()).get('config_digest')!=config_digest(): raise RuntimeError('All 12 configured heads must finish before screening')
 validate_partitions(); out={}
 for cond in ('B0','B1','B2','B3','B4'):
  seeds=[None] if cond=='B0' else CFG['heads']['seeds']
  for seed in seeds:
   data,score=scores_for('screening',cond,seed)
   cand=agc.candidate_screening(score,data['logits'].argmax(-1),data['labels'],CFG['agc']['alpha'],CFG['agc']['grid_step'])
   key=f'{cond}' if seed is None else f'{cond}/seed{seed}'
   out[key]={'candidate_thresholds':agc.serialize_thresholds(cand),'screening_n':len(data['labels']),'original_id_sha256':hashlib.sha256(data['indices'].tobytes()).hexdigest(),'head_sha256':None if seed is None else sha(ART/'checkpoints'/cond/f'seed{seed}'/'best.pt')}
   print(json.dumps({'stage':'screen','condition':cond,'seed':seed,'screening_n':len(data['labels']),'accepted_early_points':sum(v is not None for v in out[key]['candidate_thresholds'][:-1])}),flush=True)
  atomic_json(stage_path(f'screening_{cond}.json'),{k:v for k,v in out.items() if k==cond or k.startswith(cond+'/')})
 atomic_json(stage_path('screening_complete.json'),{'status':'complete','keys':list(out),'config_digest':config_digest()})

def stage_calibrate(_):
 screenfile=stage_path('screening_complete.json')
 if not screenfile.exists() or json.loads(screenfile.read_text()).get('config_digest')!=config_digest(): raise RuntimeError('screening stage incomplete or config mismatch')
 out={}
 for cond in ('B0','B1','B2','B3','B4'):
  seeds=[None] if cond=='B0' else CFG['heads']['seeds']
  sf=json.loads((stage_path(f'screening_{cond}.json')).read_text())
  for seed in seeds:
   key=cond if seed is None else f'{cond}/seed{seed}'
   cand=agc.deserialize_thresholds(sf[key]['candidate_thresholds'])
   data,score=scores_for('calibration',cond,seed)
   preds=data['logits'].argmax(-1)
   chosen,audit=agc.fixed_sequence_test(score,preds,data['labels'],cand,CFG['agc']['alpha'],CFG['agc']['delta'])
   out[key]={'thresholds':agc.serialize_thresholds(chosen),'candidate_thresholds':sf[key]['candidate_thresholds'],'alpha':CFG['agc']['alpha'],'delta':CFG['agc']['delta'],'grid_step':CFG['agc']['grid_step'],'screening_n':sf[key]['screening_n'],'calibration_n':len(data['labels']),'calibration_audit':audit,'original_id_sha256':hashlib.sha256(data['indices'].tobytes()).hexdigest(),'head_sha256':sf[key]['head_sha256']}
   print(json.dumps({'stage':'calibrate','condition':cond,'seed':seed,'calibration_n':len(data['labels']),'allowed_early_points':sum(v is not None for v in out[key]['thresholds'][:-1]),'reveal_results':len(audit)}),flush=True)
  atomic_json(stage_path(f'calibration_{cond}.json'),{k:v for k,v in out.items() if k==cond or k.startswith(cond+'/')})
 atomic_json(stage_path('calibration_complete.json'),{'status':'complete','keys':list(out),'config_digest':config_digest(),'note':'Per condition and seed calibration. No seed/condition selection is performed; delta is not asserted as joint coverage across all runs.'})

def stage_freeze(_):
 p=stage_path('calibration_complete.json')
 if not p.exists() or json.loads(p.read_text()).get('config_digest')!=config_digest(): raise RuntimeError('calibration incomplete or config mismatch')
 settings={}
 for cond in ('B0','B1','B2','B3','B4'):
  settings.update(json.loads((stage_path(f'calibration_{cond}.json')).read_text()))
 body={'config':CFG,'config_digest':config_digest(),'checkpoint_sha256':sha(CKPT),'partitions_sha256':sha(PARTS),'settings':settings,'selection_rule':'all configured seeds retained; no screen/calibration/test-based seed selection'}
 body['settings_sha256']=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
 atomic_json(stage_path('frozen_settings.json'),body)

def stage_test(_):
 frozen=stage_path('frozen_settings.json')
 if not frozen.exists(): raise RuntimeError('Settings are not frozen; test remains closed')
 lock=json.loads(frozen.read_text()); expected=hashlib.sha256(json.dumps({k:v for k,v in lock.items() if k!='settings_sha256'},sort_keys=True).encode()).hexdigest()
 if lock['settings_sha256']!=expected or lock['config_digest']!=config_digest(): raise ValueError('Frozen settings integrity/config check failed')
 test=read_group('test','test'); logits=test['logits']; labels=test['labels']; fractions=np.asarray(CFG['fractions'])
 preds=logits.argmax(-1); out={}
 b0stops=agc.stop_indices(scores_for_test_b0(logits),agc.deserialize_thresholds(lock['settings']['B0']['thresholds']))
 for cond in ('B0','B1','B2','B3','B4'):
  seeds=[None] if cond=='B0' else CFG['heads']['seeds']; rows=[]
  for seed in seeds:
   key=cond if seed is None else f'{cond}/seed{seed}'
   if seed is not None and sha(ART/'checkpoints'/cond/f'seed{seed}'/'best.pt')!=lock['settings'][key]['head_sha256']: raise ValueError(f'Head checkpoint differs from frozen selection: {key}')
   if cond=='B0': score=scores_for_test_b0(logits)
   else:
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); head,_=load_head(cond,seed,device); history=cond in ('B2','B4'); risk=cond in ('B3','B4'); pieces=[]
    with torch.inference_mode():
     for i in range(0,len(logits),512):
      x=build_features(torch.from_numpy(logits[i:i+512]).to(device),history); pieces.append(torch.sigmoid(head(x)).cpu().numpy())
    val=np.concatenate(pieces); score=1.-val if risk else val
   stops=agc.stop_indices(score,agc.deserialize_thresholds(lock['settings'][key]['thresholds']))
   metrics=stopping_metrics(stops,preds,labels,fractions)
   rows.append({'key':key,'thresholds':lock['settings'][key]['thresholds'],'test':metrics,'vs_B0':None if key=='B0' else paired_bootstrap(stops,b0stops,{'logits':logits,'labels':labels,'fractions':fractions},CFG['bootstrap']['repeats'],CFG['bootstrap']['seed'])})
  out[cond]=rows
 atomic_json(stage_path('test_results.json'),{'frozen_settings_sha256':lock['settings_sha256'],'test_n':len(labels),'results':out})

def checkpoint_equal(a,b):
 if isinstance(a,torch.Tensor): return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
 if isinstance(a,dict): return isinstance(b,dict) and a.keys()==b.keys() and all(checkpoint_equal(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)): return isinstance(b,(list,tuple)) and len(a)==len(b) and all(checkpoint_equal(x,y) for x,y in zip(a,b))
 if isinstance(a,np.ndarray): return isinstance(b,np.ndarray) and np.array_equal(a,b)
 try: return bool(a==b)
 except Exception: return False

def resume_self_check():
 """Exercise the real train_one checkpoint path on tiny synthetic pair arrays."""
 global ART, CFG, FeatureShards
 old_art,old_cfg,old_fs=ART,CFG,FeatureShards
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 gen=torch.Generator().manual_seed(714)
 xs=torch.randn((48,10,63),generator=gen); yc=(torch.rand((48,10),generator=gen)>.5).float(); yh=(torch.rand((48,10),generator=gen)>.8).float()
 xv=torch.randn((16,10,63),generator=gen); ycv=(torch.rand((16,10),generator=gen)>.5).float(); yhv=(torch.rand((16,10),generator=gen)>.8).float()
 class Fake:
  def __init__(self,split,group,history,target): self.x=xs if split=='train' else xv; self.y=(yc if split=='train' else ycv) if target=='correctness' else (yh if split=='train' else yhv); self.d=63 if history else 52; self.n=len(self.x)
  def gather(self,idx): a=torch.as_tensor(idx,dtype=torch.long); return self.x[a//10,a%10,:self.d].clone()
  def gather_targets(self,idx,target): a=torch.as_tensor(idx,dtype=torch.long); return self.y[a//10,a%10].clone()
  def full_xy(self,target,device): return self.x[:,:,:self.d].to(device),self.y.to(device)
 try:
  with tempfile.TemporaryDirectory(prefix='b0b4_resume_check_') as td:
   ART=Path(td); CFG=json.loads(json.dumps(old_cfg)); CFG['heads'].update({'batch_size':32,'eval_every':3,'epochs':1,'seeds':[0]}); FeatureShards=Fake
   cpath=ART/'checkpoints'/'B1'/'seed0'; a1=ART/'continuous'; a2=ART/'interrupted'
   # All other ART-relative outputs are scoped to the temporary test directory.
   ART=a1; continuous=train_one('B1',0,dev,total_override=8)
   ART=a2; paused=train_one('B1',0,dev,total_override=8,stop_after=3)
   resumed=train_one('B1',0,dev,total_override=8)
   ca=torch.load(a1/'checkpoints/B1/seed0/latest.pt',map_location='cpu',weights_only=False)
   cb=torch.load(a2/'checkpoints/B1/seed0/latest.pt',map_location='cpu',weights_only=False)
   ba=torch.load(a1/'checkpoints/B1/seed0/best.pt',map_location='cpu',weights_only=False)
   bb=torch.load(a2/'checkpoints/B1/seed0/best.pt',map_location='cpu',weights_only=False)
   fields=['head','optimizer','scheduler','step','best_select_bce','best_head','history','generator_state','torch_cpu_rng','torch_cuda_rng','python_rng','numpy_rng']
   result={'passed':all(checkpoint_equal(ca[k],cb[k]) for k in fields) and all(checkpoint_equal(ba[k],bb[k]) for k in ba),'device':str(dev),'continuous_steps':continuous['step'],'pause_steps':paused['step'],'resumed_steps':resumed['step'],'compared_state_fields':fields,'best_checkpoint_identical':all(checkpoint_equal(ba[k],bb[k]) for k in ba)}
   print(json.dumps(result,indent=2),flush=True)
   if not result['passed']: raise AssertionError('Continuous and resumed head training differ')
 finally: ART,CFG,FeatureShards=old_art,old_cfg,old_fs

def scores_for_test_b0(logits):
 return torch.softmax(torch.from_numpy(logits).float(),-1).max(-1).values.numpy()

def main():
 torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
 p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='stage',required=True)
 e=sub.add_parser('extract');e.add_argument('split',choices=['train','valid','test']);e.add_argument('--shard-size',type=int,default=2048);e.add_argument('--batch-size',type=int,default=64)
 h=sub.add_parser('train-heads')
 for name in ('screen','calibrate','freeze','test','self-check'): sub.add_parser(name)
 a=p.parse_args()
 if a.stage=='extract': stage_extract(a)
 elif a.stage=='train-heads': stage_heads(a)
 elif a.stage=='screen': stage_screen(a)
 elif a.stage=='calibrate': stage_calibrate(a)
 elif a.stage=='freeze': stage_freeze(a)
 elif a.stage=='test': stage_test(a)
 elif a.stage=='self-check': resume_self_check()
if __name__=='__main__':main()
