"""One short stratified real-data extraction and small head/model-selection timing."""
from __future__ import annotations
import json,sys,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'vendor/quickdraw-early-classification-main'))
try: import yaml
except ModuleNotFoundError: sys.modules['yaml']=SimpleNamespace(safe_load=None)
from extract_logits import run_split
from qd.stop_scores import build_features,targets,ScoreHead
from data import SketchStore,CLASSES

def read(split):
 p=HERE/'cache'/'smoke'/split/'benchmark'/'000000000_000000240.npz'
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in ('logits','labels','indices','n_obs')}
def main():
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 runs=[]
 previous=HERE/'throughput_benchmark.json'
 if previous.exists(): runs=json.loads(previous.read_text())['extraction']
 else:
  for split in ('train','valid'):
   r=run_split(split,240,64,benchmark=True); data=read(split); store=SketchStore(ROOT/'data',split)
   lengths=np.asarray([len(store[int(i)][0]) for i in data['indices']])
   classes=np.asarray([data['labels'][i] for i in range(len(data['labels']))])
   runs.append({'split':split,'elapsed_s_including_save':r['elapsed_s'],'sample_n':len(lengths),'unique_classes':np.unique(classes).tolist(),'length_min_median_max':[int(lengths.min()),float(np.median(lengths)),int(lengths.max())],'mean_length':float(lengths.mean()),'observed_points_min_max':[int(data['n_obs'].min()),int(data['n_obs'].max())],'logit_bytes':(HERE/'cache/smoke'/split/'benchmark/000000000_000000240.npz').stat().st_size})
 tr=read('train');va=read('valid');xtr_cpu=build_features(torch.from_numpy(tr['logits']),True).cpu().numpy();xva_cpu=build_features(torch.from_numpy(va['logits']),True).cpu().numpy();xtr=torch.from_numpy(xtr_cpu).to(dev);xva=torch.from_numpy(xva_cpu).to(dev);zc,zh=targets(tr['logits'],tr['labels']);y=torch.from_numpy(zc.astype(np.float32)).to(dev);yv,_=targets(va['logits'],va['labels']);yv=torch.from_numpy(yv.astype(np.float32)).to(dev)
 hp={'hidden':128,'batch_size':16384,'lr':1e-3,'weight_decay':1e-4,'eval_every':200,'epochs':3}
 times={}
 for dim,hist in ((52,False),(63,True)):
  head=ScoreHead(dim,128).to(dev);opt=torch.optim.AdamW(head.parameters(),lr=hp['lr'],weight_decay=hp['weight_decay']);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2563);gen=torch.Generator(device=dev).manual_seed(883)
  x=xtr[:,:,:dim].reshape(-1,dim); z=y.reshape(-1);xsel=xva[:,:,:dim]
  # Warmup; then five measured full-size replacement-sampled updates.
  def one_update():
   ids=torch.randint(0,len(z),(hp['batch_size'],),device=dev,generator=gen);cpuids=ids.cpu().numpy();rows=cpuids//10;steps=cpuids%10
   xb=torch.from_numpy(xtr_cpu[rows,steps,:dim].copy()).to(dev);yb=torch.from_numpy(zc[rows,steps].astype(np.float32)).to(dev)
   loss=torch.nn.functional.binary_cross_entropy_with_logits(head(xb),yb);opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
  for _ in range(2): one_update()
  if dev.type=='cuda':torch.cuda.synchronize()
  update_times=[]
  for _ in range(5):
   t0=time.perf_counter();one_update()
   if dev.type=='cuda':torch.cuda.synchronize()
   update_times.append(time.perf_counter()-t0)
  head.eval()
  for _ in range(2):
   with torch.no_grad(): head(xsel)
  if dev.type=='cuda':torch.cuda.synchronize()
  t1=time.perf_counter()
  with torch.no_grad():sel= torch.nn.functional.binary_cross_entropy_with_logits(head(xsel),yv).item()
  if dev.type=='cuda':torch.cuda.synchronize()
  ev=time.perf_counter()-t1
  times[str(dim)]={'five_updates_including_replacement_sampling_and_host_gather_s':update_times,'median_update_s':float(np.median(update_times)),'model_selection_240_sketch_10step_s':ev,'model_selection_10000_sketch_linear_estimate_s':ev*10000/240,'select_bce_smoke':sel}
 out={'device':torch.cuda.get_device_name(dev) if dev.type=='cuda' else 'CPU','extraction':runs,'head_benchmark':times,'full_update_count_per_head':int(3*1400000*10/16384),'heads':12,'gpu_peak_bytes':int(torch.cuda.max_memory_allocated()) if dev.type=='cuda' else None,'purpose':'smoke timing only; no trained head or checkpoint retained'}
 (HERE/'throughput_benchmark.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
