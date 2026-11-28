#!/usr/bin/env python3
"""Replay frozen combination logic on C cache; no training or test access."""
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np,joblib
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
OUT=HERE/'output';NEW=HERE/'output_followup';TEST=HERE/'official_test_2026-11-25_latency_corrected'
MODELS=OUT/'models'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ids=np.load(OUT/'split_ids.npz');C=ids['C'];Cids=np.asarray([int(c)*2500+int(i) for c,i in C]);
 z={k:[] for k in ('ids','probabilities','labels','prefix')}
 for path in sorted((OUT/'cache').glob('*.npz')):
  with np.load(path) as a:
   for k in z:z[k].append(a[k])
 z={k:np.concatenate(v) for k,v in z.items()};lookup={int(v):i for i,v in enumerate(z['ids'])};ix=np.asarray([lookup[int(v)] for v in Cids]);p=z['probabilities'][ix];y=z['labels'][ix];prefix=z['prefix'][ix];pred=p.argmax(2)
 # This is the original validation runner's exact NumPy concatenation/dtype behavior.
 f_val=np.concatenate([p,pred[...,None]/19.,(np.partition(p,-1,axis=2)[:,:,-1]-np.partition(p,-2,axis=2)[:,:,-2])[...,None]],axis=2)
 # This matches final_test_runner.eval_one(): one step's probabilities and float32 feature tail.
 f_test=np.empty(f_val.shape,dtype=np.float32);f_test[:,:,:20]=p;f_test[:,:,20]=pred.astype(np.float32)/np.float32(19.);f_test[:,:,21]=np.partition(p,-1,axis=2)[:,:,-1]-np.partition(p,-2,axis=2)[:,:,-2]
 unique=np.ones(prefix.shape,dtype=bool);unique[:,1:]=prefix[:,1:]!=prefix[:,:-1]
 def simulate(features):
  reli={t:joblib.load(MODELS/f'svm_g100_t{t}.pkl').predict(features[:,t])==1 for t in range(10)}
  stops=np.full(len(y),10,np.int16);run=np.zeros(len(y),np.int16);last=np.full(len(y),-1,np.int16)
  for t in range(10):
   active=unique[:,t]&(stops==10);ok=active&reli[t];cls=pred[:,t]
   run=np.where(ok,np.where(cls==last,run+1,1),np.where(active,0,run));last=np.where(ok,cls,np.where(active,-1,last))
   cal=joblib.load(MODELS/f'kr_alpha_1_t{t}.pkl').predict(features[:,t])>0 if t<9 else np.zeros(len(y),bool)
   stops[(stops==10)&ok&(run>=1)&cal]=t+1
  return stops
 sv=simulate(f_val);st=simulate(f_test)
 # Recreate the old validation implementation exactly. Its active mask is based
 # on standalone TEASER's stop vector, which freezes the counter when TEASER
 # first recommends stopping even if CALIMERA says wait.
 rel_val={t:joblib.load(MODELS/f'svm_g100_t{t}.pkl').predict(f_val[:,t])==1 for t in range(10)}
 wait_val={t:joblib.load(MODELS/f'kr_alpha_1_t{t}.pkl').predict(f_val[:,t])>0 for t in range(9)}
 legacy=np.full(len(y),10,np.int16);teaser_stop=np.full(len(y),10,np.int16);run=np.zeros(len(y),np.int16);last=np.full(len(y),-1,np.int16)
 for t in range(10):
  active=unique[:,t]&(teaser_stop==10);ok=active&rel_val[t];cls=pred[:,t]
  run=np.where(ok,np.where(cls==last,run+1,1),np.where(active,0,run));last=np.where(ok,cls,np.where(active,-1,last))
  teaser_stop[(teaser_stop==10)&ok&(run>=1)]=t+1
  if t<9:legacy[(legacy==10)&ok&(run>=1)&wait_val[t]]=t+1
 prior=json.loads((NEW/'selections.json').read_text())['selections']['COMBINED']['selected'];expected=np.asarray(prior['stopping_timestep_counts']);hist=np.bincount(sv,minlength=11)[1:11]
 val_acc=float(np.mean(pred[np.arange(len(y)),sv-1]==y));val_ear=float(np.mean(sv)/10);test_feat_acc=float(np.mean(pred[np.arange(len(y)),st-1]==y));test_feat_ear=float(np.mean(st)/10);legacy_acc=float(np.mean(pred[np.arange(len(y)),legacy-1]==y));legacy_ear=float(np.mean(legacy)/10)
 # C-only fixed control search for corrected replay accuracy. This is an audit
 # reference, not a test-based change to the frozen test settings.
 def matched_fixed(conf,target):
  n=len(y);steps=np.full(n,10,np.int16);corr=int(np.sum(pred[:,9]==y));sm=10*n;flat=conf.ravel();order=np.argsort(-flat,kind='stable');best=None;pos=0
  while pos<len(order):
   end=pos+1;val=float(flat[order[pos]])
   while end<len(order) and flat[order[end]]==val:end+=1
   for event in order[pos:end]:
    row,t=divmod(int(event),10);candidate=t+1
    if candidate<steps[row]:corr+=int(pred[row,t]==y[row])-int(pred[row,steps[row]-1]==y[row]);sm+=candidate-int(steps[row]);steps[row]=candidate
   acc=corr/n;ear=sm/(10*n)
   if acc+1e-12>=target and (best is None or ear<best['Mean Earliness']-1e-12):best={'threshold':val,'Stopping Accuracy':float(acc),'Mean Earliness':float(ear)}
   pos=end
  return best
 corrected_match=matched_fixed(p.max(2),val_acc)
 files=[MODELS/f'svm_g100_t{t}.pkl' for t in range(10)]+[MODELS/f'kr_alpha_1_t{t}.pkl' for t in range(9)]
 model_hashes={str(q.relative_to(ROOT)):sha(q) for q in files}
 test_hashes=json.loads((TEST/'environment_and_models.json').read_text())['loaded_policy_model_sha256'];assert all(test_hashes[k]==v for k,v in model_hashes.items())
 fit_state=json.loads((OUT/'state.json').read_text())['completed'];required_keys=['svm_g100_t0','svm_g100_t9']+[f'kr_alpha_1_t{t}' for t in range(9)];assert all(k in fit_state for k in required_keys)
 report={'split':'validation C cache only','samples':len(y),'settings':{'gamma':100,'v':1,'alpha':1.0},'model_identity':{'validation_and_test_use_same_model_file_paths':True,'validation_fit_state_confirms_artifacts_completed':True,'test_loaded_model_hashes_match_current_selected_files':all(test_hashes[k]==v for k,v in model_hashes.items()),'historical_validation_model_sha256_was_persisted':False,'historical_validation_vs_test_hash_equality_independently_verifiable':False,'current_model_file_sha256':model_hashes},'feature_preprocessing':{'probability':'cached torch.softmax FP32, 20 classes','predicted_class_scalar':'class/19','top2_margin':'max probability minus second highest','validation_feature_dtype':str(f_val.dtype),'test_evaluator_feature_dtype':str(f_test.dtype),'feature_values_equal_after_FP32_cast':bool(np.array_equal(f_val.astype(np.float32),f_test))},'policy_logic_comparison':{'TEASER':'SVM decision == +1; unreliable resets run and previous class; reliable same argmax increments else run=1; duplicate prefix does not update; v=1 here','CALIMERA':'KernelRidge output > 0 means stop; forced at t=10','intended_combined':'same-step AND; keep updating TEASER counter through later distinct prefixes if current CALIMERA says wait; do not latch either side; force at t=10','final_test_replay_vs_corrected_C_vector_identical':bool(np.array_equal(sv,st)),'different_stops_due_feature_representation':int(np.sum(sv!=st))},'original_validation_bug_reproduction':{'source_behavior':'combined counter updates were gated by standalone TEASER stop vector; once TEASER first reached v, later TEASER updates ceased when CALIMERA waited, so combined could only stop on that first TEASER recommendation or fall through to forced 100%.','reconstructed_histogram':np.bincount(legacy,minlength=11)[1:11].tolist(),'stored_old_validation_histogram':expected.tolist(),'matches_stored_old_histogram':bool(np.array_equal(np.bincount(legacy,minlength=11)[1:11],expected)),'reconstructed_accuracy':legacy_acc,'stored_old_accuracy':prior['Stopping Accuracy'],'reconstructed_earliness':legacy_ear,'stored_old_earliness':prior['Mean Earliness']},'corrected_validation_replay':{'histogram':hist.tolist(),'accuracy':val_acc,'earliness':val_ear,'matches_test_evaluator_per_sketch':bool(np.array_equal(sv,st)),'matched_accuracy_fixed_control_C_only':corrected_match,'matched_control_is_audit_only_not_tested':True},'test_data_opened':False,'retraining_or_test_retuning':False}
 outcsv=TEST/'combined_C_replay_per_sketch.csv';fields=['sample_id','label','class','legacy_validation_stop_step','corrected_test_evaluator_stop_step','predicted_at_corrected_stop','legacy_correct','corrected_correct']
 with outcsv.with_suffix('.tmp').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for i in range(len(y)):w.writerow({'sample_id':int(Cids[i]),'label':int(y[i]),'class':int(y[i]),'legacy_validation_stop_step':int(legacy[i]),'corrected_test_evaluator_stop_step':int(st[i]),'predicted_at_corrected_stop':int(pred[i,st[i]-1]),'legacy_correct':int(pred[i,legacy[i]-1]==y[i]),'corrected_correct':int(pred[i,st[i]-1]==y[i])})
 outcsv.with_suffix('.tmp').replace(outcsv)
 dest=TEST/'validation_combination_replay.json';dest.write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ('settings','feature_preprocessing','policy_logic_comparison','original_validation_bug_reproduction','corrected_validation_replay')},indent=2))
if __name__=='__main__':main()
