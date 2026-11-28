"""Exhaustive C-only fixed-confidence threshold tuning over observed breakpoints."""
import json
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent/'output'; CACHE=BASE/'cache'
def main():
 ids=np.load(BASE/'split_ids.npz'); C=ids['C']; lookup={}
 zs={k:[] for k in ['ids','logits','labels','prefix','probabilities']}
 for p in sorted(CACHE.glob('*.npz')):
  with np.load(p) as a:
   for k in zs: zs[k].append(a[k])
 z={k:np.concatenate(v) for k,v in zs.items()}; lookup={int(x):i for i,x in enumerate(z['ids'])}; rows=np.array([lookup[int(c)*2500+int(i)] for c,i in C])
 probs=z['probabilities'][rows]; labels=z['labels'][rows]; pred=probs.argmax(-1); conf=probs.max(-1); n=len(rows)
 base=json.loads((BASE/'comparison.json').read_text()); target=base['baseline_accuracy']; steps=np.full(n,10,np.int16); sum_correct=int(np.sum(pred[:,9]==labels)); sum_steps=int(steps.sum());
 distinct=np.ones_like(z['prefix'][rows],dtype=np.int8); distinct[:,1:]=(z['prefix'][rows,1:]!=z['prefix'][rows,:-1]); calls_by_step=np.cumsum(distinct,axis=1); sum_calls=int(calls_by_step[:,-1].sum()); best=None
 flat=conf.ravel(); order=np.argsort(-flat,kind='stable'); ev_rows=order//10; ev_steps=order%10+1; vals=flat[order]
 start=0
 while start<len(vals):
  end=start+1
  while end<len(vals) and vals[end]==vals[start]: end+=1
  # A confidence tie may expose multiple time points of one sketch at once.
  for pos in range(start,end):
   row=int(ev_rows[pos]); candidate=int(ev_steps[pos]); old=int(steps[row])
   if candidate<old:
    sum_correct += int(pred[row,candidate-1]==labels[row])-int(pred[row,old-1]==labels[row])
    sum_steps += candidate-old; sum_calls += int(calls_by_step[row,candidate-1])-int(calls_by_step[row,old-1]); steps[row]=candidate
  acc=sum_correct/n; ear=sum_steps/(10*n)
  if acc+1e-12>=target and (best is None or ear<best['Mean Earliness']-1e-12):
   calls=sum_calls/n; hm=2*acc*(1-ear)/(acc+1-ear)
   best={'name':f'fixed threshold exhaustive {float(vals[start]):.9g}','threshold':float(vals[start]),'Stopping Accuracy':float(acc),'Mean Earliness':float(ear),'Mean CNN forward count':calls,'CNN cumulative MACs':calls*148056064,'Accuracy x (1-Earliness) harmonic mean':float(hm)}
  start=end
 assert best is not None
 base['results']=[r for r in base['results'] if not r['name'].startswith('fixed threshold exhaustive ')] + [best]
 eligible=[r for r in base['results'] if r['Stopping Accuracy']>=base['baseline_accuracy']]
 base['primary_selection']=min(eligible,key=lambda r:r['Mean Earliness']) if eligible else '조건 만족 후보 없음'
 base['best_harmonic_mean']=max(base['results'],key=lambda r:r['Accuracy x (1-Earliness) harmonic mean'])
 base['fixed_threshold_tuning']={'search':'all distinct max-softmax confidence values observed at all 10 nominal steps on C; include ties together; first qualifying prefix; force 100% fallback','sample_count':n,'selected_threshold':best['threshold']}
 tmp=BASE/'comparison.json.tmp'; tmp.write_text(json.dumps(base,indent=2,ensure_ascii=False)); tmp.replace(BASE/'comparison.json')
 (BASE/'fixed_threshold_tuning.json').write_text(json.dumps({'selected':best,'baseline_accuracy_constraint':target,'breakpoint_count':len(np.unique(vals))},indent=2,ensure_ascii=False))
 state_path=BASE/'state.json'; state=json.loads(state_path.read_text()); state['completed']['fixed_threshold_tuning']='done'; state_tmp=BASE/'state.json.tmp'; state_tmp.write_text(json.dumps(state,indent=2)); state_tmp.replace(state_path)
 print(json.dumps({'primary_selection':base['primary_selection'],'best_harmonic_mean':base['best_harmonic_mean'],'fixed_threshold':best},indent=2,ensure_ascii=False))
if __name__=='__main__': main()
