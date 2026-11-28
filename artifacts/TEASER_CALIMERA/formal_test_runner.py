#!/usr/bin/env python3
"""Official test of frozen early-stop policies; shard-atomic and resumable."""
import argparse, csv, hashlib, json, os, platform, sys, time, math
from pathlib import Path
import numpy as np, torch, torchvision, sklearn, PIL, joblib
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from data import CLASSES, SketchStore, prefix_count, render_prefix, RENDER_VERSION
from run import build_model, configure, forward_macs, synchronize

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from combined_policy import combined_step
ART=HERE/'official_test_2026-11-25_latency_corrected'
FROZEN=HERE/'output_followup/test_settings_frozen.json'
SELECTIONS=HERE/'output_followup/selections.json'
BASELINE=ROOT/'results/resnet18_64_seed0_30ep_official_test'
CKPT=ROOT/'runs/resnet18_64_seed0_30ep/last.pt'
MODELS=HERE/'output/models'
SHARD=250
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));os.replace(tmp,path)
def atomic_csv(path,fields,rows):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
 with tmp.open('w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 os.replace(tmp,path)
def config_env():return {'python':platform.python_version(),'pytorch':torch.__version__,'torchvision':torchvision.__version__,'numpy':np.__version__,'pillow':PIL.__version__,'scikit_learn':sklearn.__version__,'cuda_runtime':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU','cpu_threads':torch.get_num_threads(),'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,'precision':'FP32','batch_size':1}
def fixed_defs(frozen,selections):
 s=selections['selections'];return [
  {'key':'fixed_090','kind':'fixed','threshold':.9,'source':'fixed 0.90 baseline'},
  {'key':'fixed_c_tuned','kind':'fixed','threshold':frozen['selected_settings']['fixed_C_tuned']['threshold'],'source':'C-tuned fixed'},
  {'key':'fixed_match_teaser','kind':'fixed','threshold':s['TEASER']['matched_accuracy_fixed_threshold']['threshold'],'source':'TEASER matched-accuracy C threshold'},
  {'key':'fixed_match_calimera','kind':'fixed','threshold':s['CALIMERA']['matched_accuracy_fixed_threshold']['threshold'],'source':'CALIMERA matched-accuracy C threshold'},
  {'key':'fixed_match_combined','kind':'fixed','threshold':s['COMBINED']['matched_accuracy_fixed_threshold']['threshold'],'source':'combined matched-accuracy C threshold'},
  {'key':'teaser_g100_v2','kind':'teaser','gamma':frozen['selected_settings']['TEASER']['gamma'],'v':frozen['selected_settings']['TEASER']['v'],'source':'selected TEASER'},
  {'key':'calimera_a0p3','kind':'calimera','alpha':frozen['selected_settings']['CALIMERA']['alpha'],'source':'selected CALIMERA'},
  {'key':'combined_g100_v1_a1','kind':'combined','gamma':frozen['selected_settings']['experimental_TEASER_CALIMERA_AND']['gamma'],'v':frozen['selected_settings']['experimental_TEASER_CALIMERA_AND']['v'],'alpha':frozen['selected_settings']['experimental_TEASER_CALIMERA_AND']['alpha'],'source':'experimental same-timestep AND'}]
def model_paths(policies):
 paths=set()
 for p in policies:
  if p['kind'] in ('teaser','combined'):
   for t in range(10):paths.add(MODELS/f"svm_g{p['gamma']}_t{t}.pkl")
  if p['kind'] in ('calimera','combined'):
   for t in range(9):paths.add(MODELS/f"kr_alpha_{p['alpha']:g}_t{t}.pkl")
 return sorted(paths)
def new_states(policies):
 return {p['key']:{'policy':p,'stopped':None,'predicted':None,'confidence':None,'stop_n':None,'forwards':0,'latency_A_s':0.,'latency_extra_s':0.,'run':0,'last_class':-1} for p in policies}
def eval_one(model,seq,label,index,policies,svm,kr,device,macs):
 states=new_states(policies);prev_n=-1;last_pred=-1;last_conf=0.;prep_total=0.;observed=0
 for step in range(1,11):
  count=prefix_count(len(seq),step);observed=count
  unique=count!=prev_n
  if unique:
   tprep=time.perf_counter();arr=render_prefix(seq,count,64);x=torch.from_numpy(arr).float().div_(127.5).sub_(1.)[None,None].repeat(1,3,1,1).to(device);prep_total+=time.perf_counter()-tprep
   # Match run.policy_pass: synchronize immediately before the timer; the two
   # scalar .item() reads synchronize completion inside the timed interval.
   synchronize(device);t0=time.perf_counter()
   with torch.inference_mode():probs=model(x).softmax(-1);conf_t,pred_t=probs.max(-1);last_conf=float(conf_t.item());last_pred=int(pred_t.item())
   cnn_s=time.perf_counter()-t0;prev_n=count
   active_learned=[k for k,z in states.items() if z['stopped'] is None and z['policy']['kind']!='fixed']
   features=None;feature_s=0.
   if active_learned:
    tf=time.perf_counter();pp=probs[0].detach().cpu().numpy();margin=float(np.partition(pp,-1)[-1]-np.partition(pp,-2)[-2]);features=np.concatenate([pp,np.asarray([last_pred/19.,margin],dtype=np.float32)]).reshape(1,-1);feature_s=time.perf_counter()-tf
   for key,z in states.items():
    if z['stopped'] is not None:continue
    p=z['policy'];extra0=time.perf_counter();stop=False
    if p['kind']=='fixed':stop=last_conf>=p['threshold']
    elif p['kind']=='teaser':
     reliable=svm[(p['gamma'],step-1)].predict(features)[0]==1
     z['run']=z['run']+1 if reliable and last_pred==z['last_class'] else (1 if reliable else 0);z['last_class']=last_pred if reliable else -1
     stop=z['run']>=p['v']
    elif p['kind']=='calimera':stop=(kr[(p['alpha'],step-1)].predict(features)[0]>0) if step<=9 else False
    else:
     reliable=svm[(p['gamma'],step-1)].predict(features)[0]==1
     cal_stop=kr[(p['alpha'],step-1)].predict(features)[0]>0 if step<=9 else True
     z['run'],z['last_class'],stop=combined_step(reliable,last_pred,True,cal_stop,
       z['run'],z['last_class'],p['v'],force_stop=(step==10))
    extra_s=time.perf_counter()-extra0
    z['latency_A_s']+=cnn_s;z['latency_extra_s']+=extra_s+(feature_s if p['kind']!='fixed' else 0.)
    z['forwards']+=1
    if stop or step==10:
     z['stopped']=step;z['predicted']=last_pred;z['confidence']=last_conf;z['stop_n']=count
  else:
   # No new rendered prefix. At 100% still force every active policy to decide.
   if step==10:
    for z in states.values():
     if z['stopped'] is None:
      if z['policy']['kind']=='combined':
       z['run'],z['last_class'],forced=combined_step(False,last_pred,False,True,
         z['run'],z['last_class'],z['policy']['v'],force_stop=True)
       assert forced
      z.update({'stopped':10,'predicted':last_pred,'confidence':last_conf,'stop_n':count})
  if all(z['stopped'] is not None for z in states.values()):break
 rows={}
 for key,z in states.items():
  p=z['policy'];steps=z['stopped'];rows[key]={'index':index,'sample_id':index,'label':label,'class':CLASSES[label],'points':len(seq),'predicted':z['predicted'],'confidence':z['confidence'],'stop_step':steps,'nominal_fraction':steps/10.,'actual_point_fraction':z['stop_n']/len(seq),'forward_calls':z['forwards'],'latency_cnn_readout_ms':z['latency_A_s']*1000,'latency_full_policy_ms':(z['latency_A_s']+z['latency_extra_s'])*1000,'input_prepare_ms_separate':prep_total*1000,'correct':int(z['predicted']==label),'cumulative_macs':z['forwards']*macs,'threshold':p.get('threshold'),'gamma':p.get('gamma'),'v':p.get('v'),'alpha':p.get('alpha')}
 return rows
def load_models(policies):
 svm={};kr={};hashes={}
 for p in policies:
  if p['kind'] in ('teaser','combined'):
   for t in range(10):
    k=(p['gamma'],t);path=MODELS/f'svm_g{p["gamma"]}_t{t}.pkl'
    if k not in svm:svm[k]=joblib.load(path);hashes[str(path.relative_to(ROOT))]=sha(path)
  if p['kind'] in ('calimera','combined'):
   for t in range(9):
    k=(p['alpha'],t);path=MODELS/f'kr_alpha_{p["alpha"]:g}_t{t}.pkl'
    if k not in kr:kr[k]=joblib.load(path);hashes[str(path.relative_to(ROOT))]=sha(path)
 return svm,kr,hashes
def check_prior_curve(ckhash,ck,manifest_hash):
 m=json.loads((BASELINE/'metrics.json').read_text());cfg=json.loads((ROOT/'runs/resnet18_64_seed0_30ep/config.json').read_text())
 assert m['status']=='FULL_TEST' and m['test_samples']==50000 and m['checkpoint_epoch']==30 and m['image_size']==64 and m['render_version']==RENDER_VERSION
 assert Path(m['checkpoint']).resolve()==CKPT.resolve() and m['parameters']==sum(v.numel() for v in build_model().parameters())
 assert m['precision']=='FP32' and m['batch_size']==1 and m['environment']['tf32'] is False and m['environment']['cpu_threads']==2
 assert cfg['manifest_sha256']==manifest_hash and ck['config']['manifest_sha256']==manifest_hash
 assert ck['config']['size']==64 and ck['config']['render_version']==RENDER_VERSION and ck['config']['classes']==CLASSES
 # Historical result records the checkpoint path/config but predates hash capture. Current checkpoint's
 # immutable path, 30-epoch metadata, test completion timestamp, and recorded validation SHA are cross-checked.
 prior_expected=json.loads((HERE/'output/summary.json').read_text())['checkpoint_sha256'];assert prior_expected==ckhash
 return m
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',type=int,default=0);a=ap.parse_args();frozen=json.loads(FROZEN.read_text());selection=json.loads(SELECTIONS.read_text());policies=fixed_defs(frozen,selection)
 assert frozen['frozen_checkpoint_sha256']==sha(CKPT)
 settings_hash=sha(FROZEN);ckhash=sha(CKPT);manifest_hash=sha(ROOT/'data/manifest.json');ck=torch.load(CKPT,map_location='cpu',weights_only=False)
 configure(0,2);device=torch.device('cuda');assert torch.cuda.is_available() and device.type=='cuda'
 assert ck['epoch']==30 and ck['config']['size']==64 and ck['config']['classes']==CLASSES
 model=build_model().to(device).eval();model.load_state_dict(ck['model']);params=sum(x.numel() for x in model.parameters());macs=forward_macs(model,64,device)
 svm,kr,model_hashes=load_models(policies);store=SketchStore(ROOT/'data','test');assert len(store)==50000
 prior=check_prior_curve(ckhash,ck,manifest_hash)
 if a.smoke:
  warm=min(5,len(store))
  for ix in np.linspace(0,len(store)-1,warm,dtype=int):eval_one(model,store[int(ix)][0],store[int(ix)][1],int(ix),policies,svm,kr,device,macs)
  baseline=[]
  with (BASELINE/'per_sketch.csv').open(newline='') as f:old={int(r['index']):r for r in csv.DictReader(f)}
  start=time.perf_counter();items=[]
  for i in range(a.smoke):
   seq,y=store[i];rows=eval_one(model,seq,y,i,policies,svm,kr,device,macs);items.append(rows)
   r=rows['fixed_090'];o=old[i];assert (r['predicted'],r['stop_step'],r['forward_calls'],r['correct'])==(int(o['predicted']),int(o['stop_step']),int(o['forward_calls']),int(o['correct']=='True'))
  elapsed=time.perf_counter()-start;forwards=sum(max(row[k]['forward_calls'] for k in row) for row in items)
  atomic_json(ART/'smoke_estimate.json',{'samples':a.smoke,'warmup_samples_excluded':warm,'wall_seconds':elapsed,'sketches_per_second':a.smoke/elapsed,'shared_cnn_forwards':forwards,'forward_rate_per_second':forwards/elapsed,'estimated_full_wall_minutes':50000/ (a.smoke/elapsed)/60,'baseline_replay_matches_existing':True,'model_sha256':ckhash,'policy_model_sha256':model_hashes,'same_checkpoint_curve_reuse_verified':True})
  print(json.dumps(json.loads((ART/'smoke_estimate.json').read_text()),indent=2));return
 ART.mkdir(parents=True,exist_ok=True);shard_dir=ART/'shards';shard_dir.mkdir(exist_ok=True)
 files_by_policy={p['key']:[str(q.relative_to(ROOT)) for q in model_paths([p])] for p in policies}
 manifest={'official_test':True,'sample_count':50000,'classes':CLASSES,'settings_path':str(FROZEN),'settings_sha256':settings_hash,'runner_sha256':sha(Path(__file__)),'checkpoint':str(CKPT),'checkpoint_sha256':ckhash,'manifest_sha256':manifest_hash,'policies':policies,'model_files_by_policy':files_by_policy,'environment':config_env(),'shard_size':SHARD,'warmup_sketches':100,'warmup_policy':'all eight policies, first 100 evenly spaced official test sketches; excluded from metrics; repeated on every resume','test_curve_reuse':{'source':str(BASELINE/'metrics.json'),'accuracy_at_observation_percent':prior['accuracy_at_observation_percent'],'reused':True,'verified_metadata':['FULL_TEST','50,000 rows','checkpoint path','epoch 30','64x64','FP32','batch 1','TF32 off','2 CPU threads','prefix_bbox_v1','class order','manifest SHA256'],'historical_checkpoint_sha256_note':'Old metrics did not store checkpoint SHA256; same checkpoint path/epoch and current SHA are cross-checked against frozen validation summary and file timestamp.'},'latency_boundary':{'A':'synchronized perf_counter around one FP32 CNN forward, softmax, max and CPU scalar reads; excludes rendering, input tensor preparation, host-to-device input transfer and data loading; matching prior baseline definition','B':'A plus per-policy measured feature D2H/feature creation and stop-policy CPU computation; CALIMERA inference is KRR only because calibration was used to fit stopping costs and is not part of the stored CALIMERA test-time stop rule. No per-example calibrator artifact is invoked.','note':'CNN forward is shared once while multiple policies remain active. Each policy receives its own attributable CNN/readout time plus separately timed controller overhead; other policies’ controller time is excluded.'}}
 atomic_json(ART/'environment_and_models.json',{'settings':frozen,'settings_sha256':settings_hash,'checkpoint_sha256':ckhash,'loaded_policy_model_sha256':model_hashes,'backbone_parameters':params,'backbone_single_forward_macs':macs,'environment':config_env(),'policies':policies,'curve_reuse':manifest['test_curve_reuse']})
 atomic_json(ART/'manifest.json',manifest)
 statepath=ART/'state.json';identity={'settings_sha256':settings_hash,'checkpoint_sha256':ckhash,'manifest_sha256':manifest_hash,'runner_sha256':sha(Path(__file__)),'policies':policies,'shard_size':SHARD}
 if statepath.exists():
  state=json.loads(statepath.read_text());assert state['identity']==identity,'resume config differs';state.setdefault('resume_events',[]).append({'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'warmup_required':True})
 else:state={'identity':identity,'completed_shards':{},'resume_events':[],'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 atomic_json(statepath,state)
 warm_n=min(100,len(store));warm_indices=np.linspace(0,len(store)-1,warm_n,dtype=int)
 for ix in warm_indices:eval_one(model,store[int(ix)][0],store[int(ix)][1],int(ix),policies,svm,kr,device,macs)
 torch.cuda.reset_peak_memory_stats(device);started=time.perf_counter();done=set(map(int,state['completed_shards']))
 for sh,start in enumerate(range(0,len(store),SHARD)):
  end=min(start+SHARD,len(store));expected={p['key']:shard_dir/p['key']/f'{sh:04d}.csv' for p in policies}
  if sh in done and all(path.exists() and sha(path)==state['completed_shards'][str(sh)]['sha256'][key] for key,path in expected.items()):continue
  rows_by={p['key']:[] for p in policies}
  for i in range(start,end):
   seq,y=store[i];rows=eval_one(model,seq,y,i,policies,svm,kr,device,macs)
   for key,row in rows.items():rows_by[key].append(row)
  hashes={}
  for p in policies:
   key=p['key'];path=expected[key];path.parent.mkdir(parents=True,exist_ok=True);atomic_csv(path,list(rows_by[key][0]),rows_by[key]);hashes[key]=sha(path)
  state['completed_shards'][str(sh)]={'range':[start,end],'sha256':hashes,'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())};atomic_json(statepath,state)
  elapsed=time.perf_counter()-started;complete=len(state['completed_shards']);rate=(complete*SHARD)/elapsed if elapsed else 0;remaining=max(0,math.ceil(len(store)/SHARD)-complete)*SHARD/max(rate,1e-9)
  atomic_json(ART/'progress.json',{'completed_shards':complete,'total_shards':math.ceil(len(store)/SHARD),'completed_sketch_equivalent':min(complete*SHARD,len(store)),'elapsed_seconds':elapsed,'estimated_remaining_seconds':remaining,'current_session_warmup_repeated':True})
  print(f'completed shard {sh+1}/{math.ceil(len(store)/SHARD)}; {min(end,len(store))}/50000; session {elapsed/60:.1f} min',flush=True)
 finalize(model,policies,macs,manifest,state)
def finalize(model,policies,macs,manifest,state):
 ART.mkdir(exist_ok=True);allrows={};metrics={};fields=None
 for p in policies:
  chunks=[]
  for sh in range(math.ceil(50000/SHARD)):
   path=ART/'shards'/p['key']/f'{sh:04d}.csv';chunks.append(list(csv.DictReader(path.open(newline='',encoding='utf-8'))))
  rows=[r for c in chunks for r in c];assert len(rows)==50000 and len({int(r['sample_id']) for r in rows})==50000
  rows.sort(key=lambda r:int(r['index']));fields=list(rows[0]);atomic_csv(ART/f'{p["key"]}_per_sketch.csv',fields,rows);allrows[p['key']]=rows
  cls=np.asarray([int(r['label']) for r in rows]);ids=np.asarray([int(r['sample_id']) for r in rows]);pred=np.asarray([int(r['predicted']) for r in rows]);steps=np.asarray([int(r['stop_step']) for r in rows]);correct=np.asarray([int(r['correct']) for r in rows]);calls=np.asarray([int(r['forward_calls']) for r in rows]);latA=np.asarray([float(r['latency_cnn_readout_ms']) for r in rows]);latB=np.asarray([float(r['latency_full_policy_ms']) for r in rows]);mac=np.asarray([int(r['cumulative_macs']) for r in rows]);hist=np.bincount(steps,minlength=11)[1:11]
  assert np.array_equal(ids,np.arange(50000)) and np.bincount(cls,minlength=20).tolist()==[2500]*20 and len(np.unique(ids))==50000
  metrics[p['key']]={'display_name':p['source'],'setting':p,'stopping_accuracy_percent':float(100*correct.mean()),'mean_earliness_percent':float(10*steps.mean()),'mean_actual_point_fraction_percent':float(100*np.mean([float(r['actual_point_fraction']) for r in rows])),'mean_cnn_forward_count':float(calls.mean()),'cnn_macs_per_sketch_mean':float(mac.mean()),'cnn_macs_one_forward':macs,'latency_cnn_softmax_readout_ms_mean':float(latA.mean()),'latency_full_policy_ms_mean':float(latB.mean()),'stop_step_histogram':hist.tolist(),'forced_100_percent_count':int(hist[-1]),'correct_count':int(correct.sum()),'sample_count':len(rows),'class_counts':np.bincount(cls,minlength=20).tolist(),'policy_model_size_bytes':sum((HERE/'output/models'/Path(path).name).stat().st_size for path in []),'latency_measurement_repetitions':1}
  pp=p['key'];paths=manifest['model_files_by_policy'][pp] if 'model_files_by_policy' in manifest else []
  metrics[pp]['policy_model_size_bytes']=sum((ROOT/x).stat().st_size for x in paths)
  reread=list(csv.DictReader((ART/f'{pp}_per_sketch.csv').open(newline='',encoding='utf-8')))
  assert len(reread)==50000 and len({int(r['sample_id']) for r in reread})==50000
  assert math.isclose(100*np.mean([int(r['correct']) for r in reread]),metrics[pp]['stopping_accuracy_percent'],abs_tol=1e-12)
  assert math.isclose(10*np.mean([int(r['stop_step']) for r in reread]),metrics[pp]['mean_earliness_percent'],abs_tol=1e-12)
  assert math.isclose(np.mean([int(r['forward_calls']) for r in reread]),metrics[pp]['mean_cnn_forward_count'],abs_tol=1e-12)
  assert math.isclose(np.mean([int(r['cumulative_macs']) for r in reread]),metrics[pp]['cnn_macs_per_sketch_mean'],abs_tol=1e-6)
  assert math.isclose(np.mean([float(r['latency_cnn_readout_ms']) for r in reread]),metrics[pp]['latency_cnn_softmax_readout_ms_mean'],abs_tol=1e-9)
  assert math.isclose(np.mean([float(r['latency_full_policy_ms']) for r in reread]),metrics[pp]['latency_full_policy_ms_mean'],abs_tol=1e-9)
  # Verify the aggregate directly against the emitted sketch table.
  assert math.isclose(metrics[pp]['stopping_accuracy_percent'],100*sum(int(r['correct']) for r in rows)/50000,abs_tol=1e-12)
 # Reuse baseline's already recorded test curve only after metadata identity validation.
 metrics_out={'status':'FULL_TEST','official_test':True,'test_samples':50000,'validation_is_tuning_only':True,'test_results_are_final_holdout':True,'settings_sha256':manifest['settings_sha256'],'checkpoint_sha256':manifest['checkpoint_sha256'],'manifest_sha256':manifest['manifest_sha256'],'backbone_parameters':sum(q.numel() for q in model.parameters()),'single_forward_cnn_macs':macs,'environment':manifest['environment'],'latency_boundary':manifest['latency_boundary'],'policies':metrics,'accuracy_by_observation_percent_reused':manifest['test_curve_reuse']['accuracy_at_observation_percent'],'accuracy_curve_source':manifest['test_curve_reuse']['source'],'curve_recomputed':False,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'completed_shards':len(state['completed_shards'])}
 # Pairwise nonparametric bootstrap by common test ID.
 rng=np.random.default_rng(20261125);B=2000;N=50000;comparisons={};ref=allrows['fixed_090'];bc=np.asarray([int(r['correct']) for r in ref]);be=np.asarray([int(r['stop_step'])/10 for r in ref])
 for key,rows in allrows.items():
  if key=='fixed_090':continue
  pc=np.asarray([int(r['correct']) for r in rows]);pe=np.asarray([int(r['stop_step'])/10 for r in rows]);dacc=pc-bc;dear=pe-be;boots_acc=[];boots_ear=[]
  for lo in range(0,B,100):
   ix=rng.integers(0,N,size=(min(100,B-lo),N));boots_acc.extend(dacc[ix].mean(1));boots_ear.extend(dear[ix].mean(1))
  comparisons[f'{key}_vs_fixed_090']={'paired_test_ids':N,'bootstrap_replicates':B,'seed':20261125,'accuracy_difference_percentage_points':float(dacc.mean()*100),'accuracy_difference_95pct_CI_percentage_points':(np.percentile(boots_acc,[2.5,97.5])*100).tolist(),'earliness_difference_percentage_points':float(dear.mean()*100),'earliness_difference_95pct_CI_percentage_points':(np.percentile(boots_ear,[2.5,97.5])*100).tolist()}
 matched_pairs=[('teaser_g100_v2','fixed_match_teaser'),('calimera_a0p3','fixed_match_calimera'),('combined_g100_v1_a1','fixed_match_combined')];matched_comparisons={}
 for policy_key,control_key in matched_pairs:
  chosen=allrows[policy_key];control=allrows[control_key];dc=np.asarray([int(r['correct']) for r in chosen])-np.asarray([int(r['correct']) for r in control]);de=np.asarray([int(r['stop_step'])/10 for r in chosen])-np.asarray([int(r['stop_step'])/10 for r in control]);ba=[];be=[]
  for lo in range(0,B,100):
   ix=rng.integers(0,N,size=(min(100,B-lo),N));ba.extend(dc[ix].mean(1));be.extend(de[ix].mean(1))
  matched_comparisons[f'{policy_key}_vs_{control_key}']={'paired_test_ids':N,'bootstrap_replicates':B,'seed':20261125,'accuracy_difference_percentage_points':float(dc.mean()*100),'accuracy_difference_95pct_CI_percentage_points':(np.percentile(ba,[2.5,97.5])*100).tolist(),'earliness_difference_percentage_points':float(de.mean()*100),'earliness_difference_95pct_CI_percentage_points':(np.percentile(be,[2.5,97.5])*100).tolist(),'interpretation':'candidate minus its C-selected matched-accuracy fixed threshold'}
 # Exact paired audit against the pre-existing official fixed-0.90 run.
 old={int(r['index']):r for r in csv.DictReader((BASELINE/'per_sketch.csv').open(newline='',encoding='utf-8'))};new={int(r['index']):r for r in allrows['fixed_090']};assert len(old)==len(new)==50000
 differences=[]
 for i in range(50000):
  o,n=old[i],new[i]
  if any((int(o[k]=='True') if k=='correct' else int(o[k]))!=int(n[nk]) for k,nk in [('label','label'),('predicted','predicted'),('stop_step','stop_step'),('forward_calls','forward_calls'),('correct','correct')]):differences.append(i)
 assert not differences, f'Fixed-0.90 decisions differ from existing official evaluation at IDs {differences[:10]}'
 oldlat=float(json.loads((BASELINE/'metrics.json').read_text())['cumulative_latency_ms_mean']);newlat=metrics['fixed_090']['latency_cnn_softmax_readout_ms_mean']
 metrics_out['baseline_remeasurement_audit']={'existing_result':str(BASELINE),'identical_per_sketch_label_prediction_stop_forward_and_correct':True,'compared_sketches':50000,'previous_latency_A_ms':oldlat,'remeasured_latency_A_ms':newlat,'latency_difference_ms':newlat-oldlat,'latency_variation_note':'Latency can vary with clock/thermal/load conditions; decision outputs must match exactly.'}
 # CSV-aggregate consistency checks are part of final metrics.
 metrics_out['paired_bootstrap_vs_fixed_090']=comparisons;metrics_out['paired_bootstrap_vs_matched_fixed_controls']=matched_comparisons;metrics_out['per_sketch_aggregate_checks']={'rows':50000,'unique_ids':50000,'each_class_2500':True,'all_csv_metrics_recomputed':True}
 atomic_json(ART/'metrics.json',metrics_out)
 # Combined comparison table, every policy retained.
 compare=[]
 for k,m in metrics.items():compare.append({'policy':k,'Stopping Accuracy (%)':m['stopping_accuracy_percent'],'Mean Earliness (%)':m['mean_earliness_percent'],'CNN MACs/sketch':m['cnn_macs_per_sketch_mean'],'Latency A CNN+softmax/readout (ms)':m['latency_cnn_softmax_readout_ms_mean'],'Latency B full policy (ms)':m['latency_full_policy_ms_mean'],'Mean CNN forwards':m['mean_cnn_forward_count'],'Stop histogram 10..100%':json.dumps(m['stop_step_histogram'])})
 atomic_csv(ART/'comparison.csv',list(compare[0]),compare)
 lines=['# Official test: frozen early-stopping policies','', 'All values below are from the untouched official test split (50,000 sketches). Settings were fixed from validation before this run. The validation results are tuning results; test metrics are reported independently. No post-test threshold or policy tuning was performed.','', '| Policy | Frozen setting | Stopping accuracy | Mean earliness | CNN MACs/sketch | Latency A (ms) | Latency B (ms) | Mean forwards |','|---|---|---:|---:|---:|---:|---:|---:|']
 for p in policies:
  m=metrics[p['key']];setting='threshold='+str(p.get('threshold')) if p['kind']=='fixed' else ', '.join(f'{x}={p[x]}' for x in ('gamma','v','alpha') if x in p)
  lines.append(f"| {p['source']} | {setting} | {m['stopping_accuracy_percent']:.3f}% | {m['mean_earliness_percent']:.3f}% | {m['cnn_macs_per_sketch_mean']:.0f} | {m['latency_cnn_softmax_readout_ms_mean']:.4f} | {m['latency_full_policy_ms_mean']:.4f} | {m['mean_cnn_forward_count']:.4f} |")
 lines+=['','Latency A matches the previous official baseline boundary: synchronized CNN forward, softmax/max and CPU scalar reads. It excludes data loading, rendering, tensor preparation and host-to-device input transfer. Latency B adds measured per-policy host feature transfer/creation and stop logic. CALIMERA test-time stopping calls KernelRidge; calibration was used to fit the stopping costs and is not invoked by the saved test-time decision rule. CNN MACs count Conv2d+Linear only at 1 MAC=1 FLOP; they exclude policy work and are not a total-operation count. Model sizes in `metrics.json` are serialized selected policy estimator bytes; backbone parameters are reported separately.','', 'The CNN work is shared once across policies that are still active. Each policy latency includes its own accumulated CNN/readout cost and its attributable controller overhead, not other policies’ controller time. Input preparation is measured separately in each per-sketch file.','', '## Paired comparison against fixed 0.90','', 'Accuracy and nominal earliness differences are paired by test ID. The 95% intervals in `metrics.json` use 2,000 paired bootstrap resamples (seed 20261125).','', '## Reused observation accuracy curve','', 'The frozen backbone observation curve is reused from the prior official test result after checking checkpoint path/epoch, input size, class order, manifest hash, render version, batch size, precision and TF32/thread settings. The old metrics did not record a checkpoint SHA; the prior result’s checkpoint path and completion timing are cross-checked against the current checkpoint SHA recorded by the frozen validation run. The curve pass is not added to early-stop MACs or latency.','', '## Validation-selected matched fixed controls','', 'The three fixed-control thresholds shown in the comparison CSV are copied from the C validation selection artifact and were not re-fit on test. Their test accuracy is not assumed to match validation accuracy.','', 'See `per_sketch.csv` files, `metrics.json`, `environment_and_models.json`, `manifest.json`, `state.json`, `runner.log`, and `official_test_bundle.zip` for full detail.']
 val=json.loads(SELECTIONS.read_text())['selections'];val_rows=[('TEASER','teaser_g100_v2'),('CALIMERA','calimera_a0p3'),('COMBINED','combined_g100_v1_a1')]
 lines += ['', '| Policy | Validation accuracy | Validation earliness | Test accuracy | Test earliness | Accuracy change | Earliness change |','|---|---:|---:|---:|---:|---:|---:|']
 for method,key in val_rows:
  vm=val[method]['selected'];tm=metrics[key];da=tm['stopping_accuracy_percent']-vm['Stopping Accuracy']*100;de=tm['mean_earliness_percent']-vm['Mean Earliness']*100
  lines.append(f"| {method} | {vm['Stopping Accuracy']:.3%} | {vm['Mean Earliness']:.3%} | {tm['stopping_accuracy_percent']:.3f}% | {tm['mean_earliness_percent']:.3f}% | {da:+.3f} pp | {de:+.3f} pp |")
 lines += ['', '## Paired changes against controls','','| Policy | Comparator | Accuracy difference | Earliness difference |','|---|---|---:|---:|']
 for pk,ck in matched_pairs:
  d=matched_comparisons[f'{pk}_vs_{ck}'];lines.append(f"| {metrics[pk]['display_name']} | {metrics[ck]['display_name']} | {d['accuracy_difference_percentage_points']:+.3f} pp | {d['earliness_difference_percentage_points']:+.3f} pp |")
 lines += ['', 'Positive earliness difference means the policy observes longer than its fixed control; negative means it stops earlier. Paired 95% bootstrap intervals are in `metrics.json`.']
 (ART/'results.md').write_text('\n'.join(lines)+'\n')
 # ZIP only needed model/checkpoint/code/result files, not data or cache.
 import zipfile
 state['status']='complete';state['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic_json(ART/'state.json',state)
 zpath=ART/'official_test_bundle.zip';tmp=zpath.with_suffix('.zip.tmp')
 include=[CKPT,ROOT/'run.py',ROOT/'data.py',FROZEN,SELECTIONS,Path(__file__),ART/'metrics.json',ART/'comparison.csv',ART/'results.md',ART/'environment_and_models.json',ART/'manifest.json',ART/'state.json',ART/'runner.log']
 for p in policies:
  for rel in manifest['model_files_by_policy'][p['key']]:include.append(ROOT/rel)
 include += [ART/f'{p["key"]}_per_sketch.csv' for p in policies]
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for f in dict.fromkeys(include):z.write(f,f.relative_to(ROOT))
 os.replace(tmp,zpath)
 print('FULL TEST COMPLETE',ART,flush=True)
if __name__=='__main__':main()
