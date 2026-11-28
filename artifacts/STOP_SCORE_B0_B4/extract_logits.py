"""Atomic, manifest-checked frozen-ResNet logits extraction."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from data import CLASSES, SketchStore, prefix_count, render_prefix, RENDER_VERSION
from run import build_model
BASE=ROOT/'artifacts/STOP_SCORE_B0_B4'; CKPT=ROOT/'runs/resnet18_64_seed0_30ep/last.pt'
PARTS=ROOT/'vendor/quickdraw-early-classification-main/data_splits/validation_partitions.npz'

@lru_cache(maxsize=1024)
def _sha_cached(name,mtime_ns,size):
 h=hashlib.sha256()
 with open(name,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def sha(path):
 p=Path(path); st=p.stat(); return _sha_cached(str(p.resolve()),st.st_mtime_ns,st.st_size)
def cfg_hash():
 return hashlib.sha256(json.dumps({'size':64,'render':RENDER_VERSION,'norm':'uint8/127.5-1','fractions':[i/10 for i in range(1,11)],'classes':CLASSES},sort_keys=True).encode()).hexdigest()
def cache_root(split,group):
 return BASE/'cache'/'full'/sha(CKPT)[:16]/split/group

def run_split(split,shard_size,batch_size,limit=0,benchmark=False):
 if split=='test' and not (BASE/'stages'/'frozen_settings.json').exists() and not benchmark and not limit:
  raise RuntimeError('Test logits extraction is gated until settings are explicitly frozen')
 torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(CKPT,map_location='cpu',weights_only=False)
 if ck.get('epoch')!=30 or ck['config'].get('size')!=64 or ck['config'].get('classes')!=CLASSES: raise ValueError('Unexpected ResNet checkpoint metadata')
 model=build_model().to(dev); model.load_state_dict(ck['model']); model.eval()
 for p in model.parameters(): p.requires_grad_(False)
 store=SketchStore(ROOT/'data',split); allids=np.arange(len(store),dtype=np.int64); groups={}
 if split=='valid':
  with np.load(PARTS) as z: parts={k:z[k].astype(np.int64) for k in ('model_selection','screening','calibration')}
  joined=np.concatenate(list(parts.values()))
  if len(joined)!=len(store) or len(np.unique(joined))!=len(store) or joined.min()!=0 or joined.max()!=len(store)-1: raise ValueError('Validation partition IDs are not an exact cover of original valid rows')
  for name,ids in parts.items(): groups[name]=ids
 else: groups[split]=allids
 if limit:
  ids=np.concatenate(list(groups.values())); groups={'smoke':ids[:limit]}
 if benchmark:
  if split=='valid':
   chosen=[]
   for c in range(len(CLASSES)):
    lo=int(store.ends[c-1]) if c else 0; hi=int(store.ends[c]); class_ids=[int(i) for i in parts['model_selection'] if lo<=i<hi]
    chosen.extend(np.asarray(class_ids)[np.linspace(0,len(class_ids)-1,min(12,len(class_ids)),dtype=int)].tolist())
   ids=chosen
  else:
   ids=[]
   for c in range(len(CLASSES)):
    lo=int(store.ends[c-1]) if c else 0; hi=int(store.ends[c]); ids.extend(np.linspace(lo,hi-1,min(12,hi-lo),dtype=np.int64).tolist())
  groups={'benchmark':np.asarray(ids,dtype=np.int64)}
 total_start=time.perf_counter(); n_done=0; bytes_out=0
 w=[]
 for i in range(min(8,len(next(iter(groups.values()))))):
  seq,_=store[int(next(iter(groups.values()))[i])]
  w.append(torch.from_numpy(render_prefix(seq,prefix_count(len(seq),10),64)).float().div(127.5).sub(1).repeat(3,1,1))
 if w:
  with torch.inference_mode(): model(torch.stack(w).to(dev))
  if dev.type=='cuda': torch.cuda.synchronize()
 t0=time.perf_counter()
 for group,ids in groups.items():
  for s in range(0,len(ids),shard_size):
   chunk=ids[s:s+shard_size]
   if benchmark or limit: outdir=BASE/'cache'/'smoke'/split/group
   else: outdir=cache_root(split,group)
   outdir.mkdir(parents=True,exist_ok=True); path=outdir/f'{s:09d}_{s+len(chunk):09d}.npz'
   expected={'checkpoint_sha256':sha(CKPT),'render_config_sha256':cfg_hash(),'split':split,'group':group,'row_start':int(s),'row_end':int(s+len(chunk)),'classes':CLASSES,'fractions':[i/10 for i in range(1,11)],'schema':'raw_logits_v1'}
   if path.exists():
    try:
     with np.load(path,allow_pickle=False) as z:
      meta=json.loads(str(z['metadata'].item())); valid=meta==expected and z['indices'].tolist()==chunk.tolist() and z['logits'].shape==(len(chunk),10,len(CLASSES))
     if valid: n_done+=len(chunk); bytes_out+=path.stat().st_size; continue
    except Exception: pass
   rows=[store[int(i)] for i in chunk]; logits_by_t=[]; counts=np.empty((len(chunk),10),np.int32)
   for t in range(1,11):
    images=[]
    for j,(seq,_) in enumerate(rows):
     c=prefix_count(len(seq),t); counts[j,t-1]=c
     arr=render_prefix(seq,c,64); images.append(torch.from_numpy(arr).float().div(127.5).sub(1).repeat(3,1,1))
    batches=[]
    with torch.inference_mode():
     for j in range(0,len(images),batch_size): batches.append(model(torch.stack(images[j:j+batch_size]).to(dev)).float().cpu().numpy())
    logits_by_t.append(np.concatenate(batches,axis=0))
   arr=np.stack(logits_by_t,axis=1).astype(np.float32); labels=np.asarray([y for _,y in rows],np.int64)
   if any(labels[i] != np.searchsorted(store.ends,int(chunk[i]),side='right') for i in range(len(chunk))): raise ValueError('Label/original ID mismatch')
   tmp=path.with_suffix('.npz.tmp')
   with open(tmp,'wb') as f: np.savez(f,logits=arr,labels=labels,indices=chunk,n_obs=counts,metadata=np.asarray(json.dumps(expected,sort_keys=True)))
   os.replace(tmp,path); n_done+=len(chunk); bytes_out+=path.stat().st_size
   print(json.dumps({'split':split,'group':group,'done':n_done,'group_total':len(ids),'elapsed_s':round(time.perf_counter()-t0,2),'sketch_s':round(n_done/max(time.perf_counter()-t0,1e-9),2),'written_bytes':bytes_out}),flush=True)
 return {'split':split,'rows':n_done,'elapsed_s':time.perf_counter()-t0,'including_warmup_s':time.perf_counter()-total_start,'bytes':bytes_out,'groups':list(groups)}

def main():
 p=argparse.ArgumentParser();p.add_argument('--split',choices=['train','valid','test'],required=True);p.add_argument('--shard-size',type=int,default=2048);p.add_argument('--batch-size',type=int,default=64);p.add_argument('--limit',type=int,default=0,help='smoke only; writes outside full cache');p.add_argument('--benchmark',action='store_true',help='stratified short benchmark in smoke namespace');a=p.parse_args();print(json.dumps(run_split(a.split,a.shard_size,a.batch_size,a.limit,a.benchmark),indent=2),flush=True)
if __name__=='__main__':main()
