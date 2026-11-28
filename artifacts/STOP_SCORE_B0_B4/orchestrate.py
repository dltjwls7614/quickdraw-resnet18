"""Sequential tmux pipeline through frozen AGC settings; deliberately excludes test."""
from __future__ import annotations
import datetime,hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/'artifacts/STOP_SCORE_B0_B4'; RUNNER=ART/'runner.py'
VENDOR=ROOT/'vendor/quickdraw-early-classification-main'
PARTS=VENDOR/'data_splits/validation_partitions.npz'
CKPT=ROOT/'runs/resnet18_64_seed0_30ep/last.pt'
STATUS=ART/'run_status.json'
PY=ROOT/'.venv/bin/python'
INTERRUPTED=False; CHILD=None

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def atomic_status(value):
 tmp=STATUS.with_suffix('.json.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,STATUS)
def read_status():
 try:return json.loads(STATUS.read_text())
 except Exception:return {}
def cache_base(): return ART/'cache'/'full'/sha(CKPT)[:16]
def render_sha():
 sys.path.insert(0,str(ROOT));from data import CLASSES,RENDER_VERSION
 cfg=json.loads((ART/'study_config.json').read_text())
 return hashlib.sha256(json.dumps({'size':64,'render':RENDER_VERSION,'norm':'uint8/127.5-1','fractions':cfg['fractions'],'classes':CLASSES},sort_keys=True).encode()).hexdigest()
def expected_parts():
 with np.load(PARTS) as z:return {k:z[k].astype(np.int64) for k in ('model_selection','screening','calibration')}
def verify_extract(split):
 base=cache_base()
 if split=='valid': groups=expected_parts()
 else: groups={split:np.arange(1400000 if split=='train' else 50000,dtype=np.int64)}
 cksha=sha(CKPT); rsha=render_sha(); total=0; all_valid=[]
 for group,expected in groups.items():
  paths=sorted((base/split/group).glob('*.npz'))
  if not paths:return None
  ids=[];grows=0
  for p in paths:
   with np.load(p,allow_pickle=False) as z:
    meta=json.loads(str(z['metadata'].item()))
    if meta.get('checkpoint_sha256')!=cksha or meta.get('render_config_sha256')!=rsha or meta.get('split')!=split or meta.get('group')!=group or meta.get('schema')!='raw_logits_v1':return None
    if meta.get('row_start')!=int(p.stem.split('_')[0]) or meta.get('row_end')!=int(p.stem.split('_')[1]):return None
    ix=z['indices']; y=z['labels']; nobs=z['n_obs']
    if len(ix)!=len(y) or nobs.shape!=(len(ix),10) or (nobs<1).any() or (nobs[:,1:]<nobs[:,:-1]).any():return None
    per=70000 if split=='train' else 2500
    if not np.array_equal(y,ix//per):return None
    ids.append(ix.copy());grows+=len(ix)
  got=np.concatenate(ids)
  if len(got)!=len(expected) or len(np.unique(got))!=len(got) or not np.array_equal(np.sort(got),np.sort(expected)):return None
  total+=grows
  if split=='valid':all_valid.append(got)
 if split=='valid':
  allids=np.concatenate(all_valid)
  if len(np.unique(allids))!=50000:return None
 return {'rows':total,'groups':{k:len(v) for k,v in groups.items()},'checkpoint_sha256':cksha,'render_config_sha256':rsha}

def config_digest():
 cfg=json.loads((ART/'study_config.json').read_text())
 return hashlib.sha256(json.dumps({'study':cfg,'checkpoint_sha256':sha(CKPT),'partitions_sha256':sha(PARTS)},sort_keys=True).encode()).hexdigest()
def verify_stage(name):
 if name=='extract_train':return verify_extract('train')
 if name=='extract_valid':return verify_extract('valid')
 if name=='train_heads':
  m=ART/'stages/heads_complete.json'
  if not m.exists():return None
  obj=json.loads(m.read_text()); expected={f'{c}/seed{s}' for c in ('B1','B2','B3','B4') for s in (0,1,2)}
  if obj.get('config_digest')!=config_digest() or set(obj.get('completed',[]))!=expected:return None
  heads=[]
  for key in expected:
   c,s=key.split('/');p=ART/'checkpoints'/c/s/'complete.json'
   if not p.exists():return None
   z=json.loads(p.read_text())
   if z.get('status')!='complete' or z.get('config_digest')!=config_digest():return None
   heads.append({'key':key,'steps':z['step'],'best_select_bce':z['best_select_bce']})
  return {'head_count':len(heads),'total_updates':sum(x['steps'] for x in heads),'heads':heads}
 if name in ('screen','calibrate'):
  fname='screening_complete.json' if name=='screen' else 'calibration_complete.json'; p=ART/'stages'/fname
  if not p.exists():return None
  obj=json.loads(p.read_text());expected={'B0'}|{f'{c}/seed{s}' for c in ('B1','B2','B3','B4') for s in (0,1,2)}
  if obj.get('config_digest')!=config_digest() or set(obj.get('keys',[]))!=expected:return None
  for c in ('B0','B1','B2','B3','B4'):
   q=ART/'stages'/f'{"screening" if name=="screen" else "calibration"}_{c}.json'
   if not q.exists():return None
   pack=json.loads(q.read_text())
   keys={k for k in expected if k==c or k.startswith(c+'/')}
   if set(pack)!=keys:return None
  return {'policies':13,'seeded_heads':12,'status':'complete'}
 if name=='freeze':
  p=ART/'stages/frozen_settings.json'
  if not p.exists():return None
  obj=json.loads(p.read_text());expected=hashlib.sha256(json.dumps({k:v for k,v in obj.items() if k!='settings_sha256'},sort_keys=True).encode()).hexdigest()
  if expected!=obj.get('settings_sha256') or obj.get('config_digest')!=config_digest() or len(obj.get('settings',{}))!=13:return None
  return {'settings':len(obj['settings']),'settings_sha256':obj['settings_sha256']}
 return None

STAGES=[
 ('extract_train',['extract','train']),
 ('extract_valid',['extract','valid']),
 ('train_heads',['train-heads']),
 ('screen',['screen']),
 ('calibrate',['calibrate']),
 ('freeze',['freeze']),
]
EXPECTED={'extract_train':1400000,'extract_valid':50000,'train_heads':30756,'screen':13,'calibrate':13,'freeze':13}
def on_signal(signum,frame):
 global INTERRUPTED,CHILD
 INTERRUPTED=True
 if CHILD is not None and CHILD.poll() is None:
  try:os.killpg(CHILD.pid,signal.SIGINT)
  except ProcessLookupError:pass
def run_stage(name,args,overall_start,accum):
 global CHILD
 log=ART/'logs'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
 now=time.time()
 state=read_status(); state.update({'pipeline':'resnet18_B0_B4_to_freeze','overall_status':'running','stage':name,'stage_status':'running','stage_started_utc':utc(),'stage_started_epoch':now,'stage_elapsed_seconds':0,'overall_started_epoch':overall_start,'active_seconds_before_stage':accum,'updated_utc':utc(),'log':str(log.relative_to(ROOT)),'error':None})
 atomic_status(state)
 with open(log,'a',buffering=1) as f:
  f.write(f'\n[{utc()}] START stage={name} command={PY} {RUNNER} {" ".join(args)}\n')
  f.flush()
  try: CHILD=subprocess.Popen([str(PY),str(RUNNER),*args],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
  except Exception as e:
   state=read_status();state.update({'overall_status':'failed','stage_status':'failed','updated_utc':utc(),'error':f'could not start stage process: {e}'})
   atomic_status(state);return False,0,accum
  while CHILD.poll() is None:
   elapsed=time.time()-now
   state=read_status();state.update({'stage_elapsed_seconds':elapsed,'active_seconds_before_stage':accum,'updated_utc':utc()});atomic_status(state)
   time.sleep(5)
  rc=CHILD.wait();CHILD=None
  elapsed=time.time()-now
  f.write(f'[{utc()}] PROCESS_EXIT stage={name} rc={rc} elapsed_seconds={elapsed:.1f}\n')
 if INTERRUPTED:
  state=read_status();state.update({'overall_status':'paused','stage_status':'paused','stage_elapsed_seconds':elapsed,'updated_utc':utc(),'error':'SIGINT/SIGTERM; safe stop requested'})
  atomic_status(state);return False,elapsed,accum
 if rc!=0:
  state=read_status();state.update({'overall_status':'failed','stage_status':'failed','stage_elapsed_seconds':elapsed,'updated_utc':utc(),'exit_code':rc,'error':f'process exit code {rc}'})
  atomic_status(state);return False,elapsed,accum
 try: result=verify_stage(name)
 except Exception as e: result=None; verify_error=repr(e)
 else: verify_error=''
 if result is None:
  state=read_status();state.update({'overall_status':'failed','stage_status':'failed','stage_elapsed_seconds':elapsed,'updated_utc':utc(),'exit_code':0,'error':'completion/ID/config verification failed '+verify_error})
  atomic_status(state);return False,elapsed,accum
 state=read_status();completed=state.get('completed_stages',[])
 if name not in completed:completed.append(name)
 state.update({'overall_status':'running','stage_status':'complete','stage_elapsed_seconds':elapsed,'updated_utc':utc(),'completed_stages':completed,'stage_result':result,'error':None})
 atomic_status(state)
 return True,elapsed,accum+elapsed

def main():
 global INTERRUPTED
 signal.signal(signal.SIGINT,on_signal);signal.signal(signal.SIGTERM,on_signal)
 ART.mkdir(parents=True,exist_ok=True)
 state=read_status()
 if state.get('overall_status')=='complete' and verify_stage('freeze') is not None:
  print('Pipeline already complete through freeze. Test was not run.');return
 overall_start=state.get('overall_started_epoch') or time.time()
 accum=float(state.get('active_seconds_total',0.0))
 failures=state.get('failure_history',[])
 if state.get('overall_status')=='failed':
  failures=failures+[{'stage':state.get('stage'),'error':state.get('error'),'log':state.get('log'),'failed_utc':state.get('updated_utc')}]
 state.update({'pipeline':'resnet18_B0_B4_to_freeze','overall_status':'running','overall_started_epoch':overall_start,'active_seconds_total':accum,'completed_stages':state.get('completed_stages',[]),'failure_history':failures,'error':None,'updated_utc':utc()});atomic_status(state)
 for name,args in STAGES:
  existing=verify_stage(name)
  if existing is not None:
   state=read_status();done=state.get('completed_stages',[])
   if name not in done:done.append(name)
   state.update({'completed_stages':done,'last_verified_stage':name,'stage_result':existing,'updated_utc':utc()});atomic_status(state);continue
  ok,elapsed,accum=run_stage(name,args,overall_start,accum)
  state=read_status();state['active_seconds_total']=accum;atomic_status(state)
  if not ok:return
 state=read_status();state.update({'overall_status':'complete','stage':'freeze','stage_status':'complete','active_seconds_total':accum,'overall_elapsed_seconds':accum,'updated_utc':utc(),'test_started':False,'exit_code':0,'last_verified_stage':'freeze','stage_result':verify_stage('freeze')})
 atomic_status(state)
 print('All requested stages completed through frozen settings; test was not started.')
if __name__=='__main__':main()
