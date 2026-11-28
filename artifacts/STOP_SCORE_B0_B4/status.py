from __future__ import annotations
import json,re,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];ART=Path(__file__).resolve().parent;STATE=ART/'run_status.json'
def read_json(p):
 try:return json.loads(Path(p).read_text())
 except Exception:return None
def shard_rows(split):
 base=ART/'cache/full'
 total=0
 if not base.exists():return 0
 for ck in base.iterdir():
  for p in (ck/split).glob('*/*.npz') if (ck/split).exists() else []:
   m=re.match(r'(\d+)_(\d+)\.npz$',p.name)
   if m:total+=int(m.group(2))-int(m.group(1))
 return total
def log_records(path):
 rows=[]
 try:
  for line in Path(path).read_text(errors='replace').splitlines():
   if not line.startswith('{'):continue
   try:rows.append(json.loads(line))
   except Exception:pass
 except Exception:pass
 return rows
def main():
 s=read_json(STATE) or {'overall_status':'not_started','stage':'','completed_stages':[]}
 stage=s.get('stage');done=expected=None;rate=None;eta=None;detail=''
 log=ROOT/s['log'] if s.get('log') else None
 rows=log_records(log) if log and log.exists() else []
 if stage=='extract_train':done=shard_rows('train');expected=1400000
 elif stage=='extract_valid':done=shard_rows('valid');expected=50000
 elif stage=='train_heads':
  expected=30756;done=0
  for p in (ART/'checkpoints').glob('B?/seed*/complete.json'):
   z=read_json(p)
   if z and z.get('status')=='complete':done+=int(z.get('step',0))
  for r in reversed(rows):
   if r.get('stage')=='head':
    p=ART/'checkpoints'/r['condition']/f"seed{r['seed']}"/'complete.json'
    if not p.exists():done+=int(r.get('step',0))
    break
  recent=[]
  hr=[r for r in rows if r.get('stage')=='head']
  for a,b in zip(hr,hr[1:]):
   if (a.get('condition'),a.get('seed'))==(b.get('condition'),b.get('seed')) and b.get('step',0)>a.get('step',0) and b.get('elapsed_s',0)>a.get('elapsed_s',0):
    recent.append((b['elapsed_s']-a['elapsed_s'])/(b['step']-a['step']))
  rate=1/(__import__('statistics').median(recent)) if recent else None
  detail='optimizer updates'
 elif stage in ('screen','calibrate'):
  expected=13; done=sum(1 for r in rows if r.get('stage')==stage)
  detail='policies'
 elif stage=='freeze':expected=13;done=0
 if s.get('overall_status')=='complete' and stage=='freeze':done=13
 if expected is not None:
  if rate is None and stage in ('extract_train','extract_valid'):
   r=next((x.get('sketch_s') for x in reversed(rows) if x.get('stage') is None and 'sketch_s' in x),None)
   if r:rate=float(r)
  if rate is None and stage=='train_heads' and s.get('stage_elapsed_seconds',0)>60 and done:
   rate=done/max(s['stage_elapsed_seconds'],1)
  if stage=='train_heads' and rate is None:
   rate=1/0.009
   s['eta_note']='short batch benchmark extrapolation until full-cache gather rate is observed'
  if stage=='screen' and done==0:
   rate=13/150
   s['eta_note']='rough synthetic AGC timing until first condition completes'
  if stage=='calibrate' and done==0:
   rate=13/10
   s['eta_note']='rough synthetic AGC timing until first condition completes'
  if stage=='freeze' and done==0:
   rate=13/5
  if rate and rate>0:eta=max(0,(expected-done)/rate)
  s['progress']={'completed':done,'total':expected,'unit':detail or ('sketches' if 'extract' in stage else 'items'),'rate_per_second':rate,'eta_seconds':eta}
 if stage=='train_heads':
  feature=[r for r in rows if r.get('stage')=='feature_cache']
  head=[r for r in rows if r.get('stage')=='head']
  s['head_detail']={'latest_feature_cache':feature[-1] if feature else None,'latest_head':head[-1] if head else None}
 sessions=''
 try:
  q=subprocess.run(['tmux','ls'],capture_output=True,text=True,timeout=2)
  sessions='\n'.join(x for x in q.stdout.splitlines() if x.startswith('b0b4_')) or '(none)'
 except Exception:sessions='(tmux unavailable)'
 s['tmux_sessions']=sessions
 print(json.dumps(s,indent=2,ensure_ascii=False))
 if log and log.exists():
  print('\n--- latest log lines ---')
  print('\n'.join(Path(log).read_text(errors='replace').splitlines()[-8:]))
if __name__=='__main__':main()
