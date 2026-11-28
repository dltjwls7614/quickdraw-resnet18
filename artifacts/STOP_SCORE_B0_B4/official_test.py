"""Frozen, resumable official-test pipeline for the B0-B4 study.

Stages: extract (through the existing atomic-shard extractor), evaluate,
verify, and package. The test split is never used to select or modify models.
"""
from __future__ import annotations
import csv, hashlib, json, os, platform, shutil, subprocess, sys, time, zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / 'artifacts/STOP_SCORE_B0_B4'
OUT = ART / 'official_test_2026-11-28'
STAGE = OUT / 'stages'
LOG = OUT / 'logs'
EXPECTED_FREEZE = 'b2bee8867b1adb995a11ab51eadcc064f8f4f34de494cfd880d948c49c2dbbfe'
FREEZE = ART / 'stages/frozen_settings.json'
CHECKPOINT = ROOT / 'runs/resnet18_64_seed0_30ep/last.pt'
VENDOR = ROOT / 'vendor/quickdraw-early-classification-main'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(VENDOR))
from data import CLASSES, SketchStore, prefix_count
from run import build_model, forward_macs
try:
    import yaml  # noqa: F401
except ModuleNotFoundError:
    from types import SimpleNamespace
    sys.modules['yaml'] = SimpleNamespace(safe_load=None)
from qd.stop_scores import build_features, targets, auroc, paired_bootstrap
from qd import agc
from runner import read_group, sha, CFG, load_head

def atomic_json(path, obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); os.replace(t,p)

def freeze_check():
    lock=json.loads(FREEZE.read_text())
    digest=hashlib.sha256(json.dumps({k:v for k,v in lock.items() if k!='settings_sha256'},sort_keys=True).encode()).hexdigest()
    if digest != EXPECTED_FREEZE or lock.get('settings_sha256') != EXPECTED_FREEZE: raise ValueError(f'frozen settings digest mismatch: {digest}')
    if lock.get('checkpoint_sha256') != sha(CHECKPOINT): raise ValueError('Frozen backbone checkpoint SHA mismatch')
    if lock.get('config') != CFG: raise ValueError('Frozen study config differs from current study config')
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    if ck.get('epoch')!=30 or ck.get('config',{}).get('size')!=64 or ck.get('config',{}).get('classes')!=CLASSES: raise ValueError('Backbone checkpoint epoch, size, or class order mismatch')
    if len(lock.get('settings',{})) != 13: raise ValueError('Expected exactly B0 plus twelve frozen heads')
    for c in ('B1','B2','B3','B4'):
        for s in (0,1,2):
            key=f'{c}/seed{s}'; p=ART/'checkpoints'/c/f'seed{s}'/'best.pt'
            if not p.exists() or sha(p) != lock['settings'][key]['head_sha256']: raise ValueError(f'Frozen head mismatch: {key}')
    return lock

def check_test_cache():
    lock=freeze_check()
    data=read_group('test','test')
    ids=data['indices']; y=data['labels']; nobs=data['n_obs']; logits=data['logits']
    if len(ids)!=50000 or not np.array_equal(np.sort(ids),np.arange(50000)): raise ValueError('test ID coverage is not exact')
    if not np.array_equal(y,ids//2500): raise ValueError('test labels and class-major IDs disagree')
    counts=np.bincount(y,minlength=20)
    if not np.all(counts==2500): raise ValueError('not exactly 2500 test examples per class')
    if logits.shape!=(50000,10,20) or nobs.shape!=(50000,10): raise ValueError('test logits/observation shape mismatch')
    if np.any(nobs<1) or np.any(nobs[:,1:]<nobs[:,:-1]): raise ValueError('invalid observation point counts')
    if not np.isfinite(logits).all(): raise ValueError('nonfinite test logits')
    store=SketchStore(ROOT/'data','test')
    for row,original_id in enumerate(ids):
        seq,label=store[int(original_id)]
        if int(label)!=int(y[row]): raise ValueError(f'test source label mismatch for ID {original_id}')
        expected=np.asarray([prefix_count(len(seq),t) for t in range(1,11)],dtype=nobs.dtype)
        if not np.array_equal(nobs[row],expected): raise ValueError(f'test observation counts mismatch for ID {original_id}')
    return lock,data

def policy_scores(data, cond, seed):
    z=data['logits']
    if cond in ('B0','fixed_090'):
        p=torch.from_numpy(z).float().softmax(-1).numpy()
        return p.max(-1), p.max(-1)
    target,history={'B1':('correctness',False),'B2':('correctness',True),'B3':('harmful',False),'B4':('harmful',True)}[cond]
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    head,_=load_head(cond,seed,dev); out=[]
    with torch.inference_mode():
        for i in range(0,len(z),256):
            zz=torch.from_numpy(z[i:i+256]).to(dev)
            x=build_features(zz,history)
            out.append(torch.sigmoid(head(x)).cpu().numpy())
    prob=np.concatenate(out)
    return (1-prob if target=='harmful' else prob), prob

def forward_cost():
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=build_model().to(dev); model.load_state_dict(ck['model']); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    return forward_macs(model,64,dev)

def policy_eval(key, cond, seed, lock, data, cnn_macs):
    n=len(data['labels']); k=10; z=data['logits']; labels=data['labels']; ids=data['indices']; obs=data['n_obs']
    score,raw=policy_scores(data,cond,seed)
    thresholds=lock['settings'][key]['thresholds'] if cond!='fixed_090' else [0.9]*10
    stops=agc.stop_indices(score,agc.deserialize_thresholds(thresholds))
    pred=z.argmax(-1); row=np.arange(n); chosen=pred[row,stops]
    correct=chosen==labels; full_correct=pred[:,-1]==labels; harmful=full_correct & ~correct
    newly=np.ones_like(obs,dtype=bool); newly[:,1:]=obs[:,1:]!=obs[:,:-1]
    forward=((np.arange(k)[None,:]<=stops[:,None]) & newly).sum(1)
    head_calls=stops+1 if cond not in ('B0','fixed_090') else np.zeros(n,dtype=np.int64)
    fraction=np.asarray(CFG['fractions'],dtype=float)
    cum=[]
    for t in range(k):
        group=stops<=t; m=int(group.sum())
        cum.append({'nominal_fraction':float(fraction[t]),'n_stopped':m,'harmful_n':int((group&harmful).sum()),'conditional_harmful_gap':float(harmful[group].mean()) if m else None})
    unique,counts=np.unique(stops,return_counts=True)
    dist=[{'index':int(i),'nominal_fraction':float(fraction[i]),'count':int(counts[list(unique).index(i)]) if i in unique else 0,'share':float(np.mean(stops==i))} for i in range(k)]
    # AUROCs are computed at each nominal observation time from that time's logits only.
    correct_target, harmful_target=targets(z,labels)
    auc=[]
    for t in range(k):
        auc.append({'nominal_fraction':float(fraction[t]),'correctness_auroc':auroc(score[:,t],correct_target[:,t]),'not_harmful_auroc':auroc(score[:,t],~harmful_target[:,t])})
    dim={'B1':52,'B2':63,'B3':52,'B4':63}.get(cond,0)
    head_obj=None; params=0; linear_macs_per=0
    if dim:
        dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); head_obj,_=load_head(cond,seed,dev)
        params=sum(p.numel() for p in head_obj.parameters())
        linear_macs_per=dim*128+128*128+128
    metrics={'policy':key,'n':n,'stopping_accuracy':float(correct.mean()),'mean_earliness_nominal':float(fraction[stops].mean()),
      'harmful_gap_over_all_test':float(harmful.mean()),'harmful_n':int(harmful.sum()),'stop_distribution':dist,
      'mean_cnn_forward_calls':float(forward.mean()),'cnn_forward_calls_total':int(forward.sum()),
      'mean_head_calls':float(head_calls.mean()),'head_calls_total':int(head_calls.sum()),
      'cumulative_conditional_harmful_gap':cum,'max_cumulative_conditional_harmful_gap':max(x['conditional_harmful_gap'] for x in cum if x['conditional_harmful_gap'] is not None),
      'auroc_by_nominal_fraction':auc,'head_parameters':params,'cnn_macs_per_64x64_forward':cnn_macs,
      'cnn_cumulative_macs':int(forward.sum())*cnn_macs,'head_linear_macs_per_call':linear_macs_per,
      'head_cumulative_linear_macs':int(head_calls.sum())*linear_macs_per,
      'cost_exclusions':['rasterization and normalization','softmax, sorting, entropy and history-feature operations','ReLU, bias, residual adds, pooling, batch norm','AGC comparisons, I/O, transfers'],
      'online_batch1_latency':'not measured'}
    per=OUT/'per_sketch'/f'{key.replace("/","_")}.csv'; per.parent.mkdir(parents=True,exist_ok=True)
    with per.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['original_id','class_id','class_name','label','observed_points_at_stop','stop_index','nominal_fraction','predicted_class','correct','full_correct','harmful','cnn_forward_calls','head_calls','policy_score','threshold'])
        for i in range(n): w.writerow([int(ids[i]),int(labels[i]),CLASSES[int(labels[i])],int(labels[i]),int(obs[i,stops[i]]),int(stops[i]),float(fraction[stops[i]]),int(chosen[i]),int(correct[i]),int(full_correct[i]),int(harmful[i]),int(forward[i]),int(head_calls[i]),float(score[i,stops[i]]),'' if thresholds[stops[i]] is None else thresholds[stops[i]]])
    # Cache vectors for comparisons; only labels/prediction outcomes and decisions are retained.
    return metrics,stops,correct,fraction[stops],per

def evaluate():
    lock,data=check_test_cache(); cnn_macs=forward_cost(); records={}; perpaths={}
    for cond in ('B0','B1','B2','B3','B4'):
        for seed in ([None] if cond=='B0' else [0,1,2]):
            key=cond if seed is None else f'{cond}/seed{seed}'
            records[key]=policy_eval(key,cond,seed,lock,data,cnn_macs)
            perpaths[key]=str(records[key][4].relative_to(OUT))
            print(json.dumps({'stage':'policy_evaluated','policy':key,**{k:records[key][0][k] for k in ('stopping_accuracy','mean_earliness_nominal','harmful_gap_over_all_test')}}),flush=True)
    records['fixed_090']=policy_eval('fixed_090','fixed_090',None,lock,data,cnn_macs)
    # The original fixed-0.90 baseline is a reference-only consistency check.
    baseline=ROOT/'artifacts/TEASER_CALIMERA/official_test_2026-11-25_latency_corrected/fixed_090_per_sketch.csv'
    baseline_check={'path':str(baseline.relative_to(ROOT)),'matched':False}
    if baseline.exists():
        with baseline.open() as f: old=list(csv.DictReader(f))
        new={}
        with Path(records['fixed_090'][4]).open() as f:
            for r in csv.DictReader(f): new[int(r['original_id'])]=r
        if len(old)==50000 and len(new)==50000:
            mismatch=[]
            for r in old:
                i=int(r['sample_id']); nr=new.get(i)
                # Legacy CSV stores step numbers one-based; this runner stores zero-based index.
                if nr is None or int(r['stop_step'])-1!=int(nr['stop_index']) or int(r['predicted'])!=int(nr['predicted_class']) or int(r['forward_calls'])!=int(nr['cnn_forward_calls']): mismatch.append(i)
            baseline_check.update({'rows':len(old),'mismatch_count':len(mismatch),'first_mismatch_ids':mismatch[:20],'matched':not mismatch})
        else: baseline_check.update({'rows':len(old),'matched':False,'reason':'row count differs'})
    else: baseline_check['reason']='prior fixed-0.90 CSV unavailable'
    # Pairwise differences use the team's 2,000-resample paired bootstrap on identical test rows.
    comparisons=[]
    def compare(a,b,contrast):
        ma,sa,ca,ea,_=records[a]; mb,sb,cb,eb,_=records[b]
        boot=paired_bootstrap(sa,sb,{'logits':data['logits'],'labels':data['labels'],'fractions':np.asarray(CFG['fractions'])},2000,20261123)
        comparisons.append({'contrast':contrast,'policy_a':a,'policy_b':b,'accuracy_diff_a_minus_b':ma['stopping_accuracy']-mb['stopping_accuracy'],'earliness_diff_a_minus_b':ma['mean_earliness_nominal']-mb['mean_earliness_nominal'],**boot})
    for cond in ('B1','B2','B3','B4'):
        for s in (0,1,2): compare(f'{cond}/seed{s}','B0',f'{cond} seed{s} vs B0')
    for s in (0,1,2):
        compare(f'B2/seed{s}',f'B1/seed{s}',f'history correctness seed{s}: B2 vs B1')
        compare(f'B4/seed{s}',f'B3/seed{s}',f'history harmful seed{s}: B4 vs B3')
        compare(f'B3/seed{s}',f'B1/seed{s}',f'harmful vs correctness current seed{s}: B3 vs B1')
        compare(f'B4/seed{s}',f'B2/seed{s}',f'harmful vs correctness history seed{s}: B4 vs B2')
    compare('B0','fixed_090','B0 AGC vs fixed 0.90')
    # Summary mean / sample SD are descriptive over the three fitted seeds only.
    stats={}
    for cond in ('B1','B2','B3','B4'):
        keys=[f'{cond}/seed{s}' for s in (0,1,2)]
        stats[cond]={}
        for metric in ('stopping_accuracy','mean_earliness_nominal','harmful_gap_over_all_test','mean_cnn_forward_calls'):
            v=np.asarray([records[k][0][metric] for k in keys],float)
            stats[cond][metric]={'mean':float(v.mean()),'sd_sample':float(v.std(ddof=1))}
    audit=[]
    for key,obj in lock['settings'].items():
        agcfile=ART/'stages'/f'calibration_{key.split("/")[0]}.json'
        if key.startswith('B1/') or key.startswith('B2/') or key.startswith('B3/') or key.startswith('B4/'):
            agcfile=ART/'stages'/f'calibration_{key.split("/")[0]}.json'
        audit.append({'policy':key,'thresholds_frozen':obj['thresholds'],'alpha':obj['alpha'],'delta':obj['delta'],'calibration_n':obj['calibration_n'],'calibration_audit':obj['calibration_audit'],'test_harmful_gap':records[key][0]['harmful_gap_over_all_test'],'test_max_cumulative_conditional_harmful_gap':records[key][0]['max_cumulative_conditional_harmful_gap'],'test_empirical_risk_is_not_calibration_guarantee':True})
    # Fixed baseline should be retained as an ordinary non-AGC reference.
    allmetrics={k:v[0] for k,v in records.items()}
    atomic_json(OUT/'metrics.json',{'frozen_settings_sha256':EXPECTED_FREEZE,'test_n':50000,'class_counts':{CLASSES[i]:2500 for i in range(20)},'policies':allmetrics,'seed_descriptive_summary':stats,'fixed_090_baseline_check':baseline_check,'exploratory_test_limit':'This official test split had prior TEASER/CALIMERA analysis; results are exploratory and do not provide a pristine confirmatory test. No test result was used to fit/select a model, seed, or threshold.','paired_bootstrap':{'repeats':2000,'seed':20261123,'same_test_IDs':True,'scope':'within-test sampling uncertainty only; excludes head-training seed variability.'},'latency':'Batch-1 online latency was not measured.'})
    with (OUT/'comparisons_bootstrap.csv').open('w',newline='') as f:
        fields=['contrast','policy_a','policy_b','accuracy_diff_a_minus_b','accuracy_ci95','earliness_diff_a_minus_b','earliness_ci95']; w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows([{k:(json.dumps(r[k]) if isinstance(r[k],list) else r[k]) for k in fields} for r in comparisons])
    atomic_json(OUT/'agc_audit.json',{'calibration_and_test_are_separate':True,'policies':audit,'test_empirical_values_may_exceed_delta':True})
    smoke=json.loads((ART/'smoke_measurement.json').read_text())
    env={'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU','cpu_threads':torch.get_num_threads(),'tf32':False,'backbone_checkpoint_sha256':sha(CHECKPOINT),'render':'prefix_bbox_v1, size=64, uint8/127.5-1, 3 repeated channels','classes':CLASSES,'runner':'existing extract_logits.py + official_test.py','official_test_cache_rows':len(data['indices']),'batch_vs_single_logit_evidence':{'comparison_n':smoke.get('batch1_comparison_n'),'max_abs_logit_diff':smoke.get('batch1_max_abs_logit_diff'),'mean_abs_logit_diff':smoke.get('batch1_mean_abs_logit_diff'),'source':'preparation smoke_measurement.json; online latency not measured'}}
    atomic_json(OUT/'environment.json',env)
    # Reproduction and immutable model files, excluding data and all caches.
    for src,dst in [(ART/'official_test.py',OUT/'reproduction/official_test.py'),(ART/'extract_logits.py',OUT/'reproduction/extract_logits.py'),(ART/'runner.py',OUT/'reproduction/runner.py'),(ART/'study_config.json',OUT/'reproduction/study_config.json'),(FREEZE,OUT/'frozen_settings.json'),(CHECKPOINT,OUT/'models/resnet18_last.pt')]:
        dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
    for c in ('B1','B2','B3','B4'):
        for s in (0,1,2):
            src=ART/'checkpoints'/c/f'seed{s}'/'best.pt'; dst=OUT/'models'/c/f'seed{s}_best.pt'; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(src,dst)
    # Preserve complete head-selection training histories.
    histories={}
    for c in ('B1','B2','B3','B4'):
        for s in (0,1,2): histories[f'{c}/seed{s}']=json.loads((ART/'checkpoints'/c/f'seed{s}'/'complete.json').read_text())
    atomic_json(OUT/'head_selection_history.json',histories)
    write_summary(allmetrics,stats,baseline_check,comparisons)
    return {'policies':len(allmetrics),'comparisons':len(comparisons),'baseline_check':baseline_check}

def write_summary(metrics,stats,baseline,comparisons):
    p=OUT/'results_summary.md'; lines=['# Frozen ResNet-18 B0–B4 official test evaluation','',f'- Frozen settings SHA256: `{EXPECTED_FREEZE}`','- 50,000 official test sketches; 2,500 per class.','- Exploratory limitation: this test set was previously examined in TEASER/CALIMERA analysis.','- Batch-1 online latency: not measured.','- Test results did not change any model, seed, or threshold.','', '## Policy results','', '| Policy | Accuracy | Mean earliness | Harmful gap | Mean CNN forwards | CNN MACs | Head Linear MACs |','|---|---:|---:|---:|---:|---:|---:|']
    for key,m in metrics.items(): lines.append(f"| {key} | {m['stopping_accuracy']:.4f} | {m['mean_earliness_nominal']:.4f} | {m['harmful_gap_over_all_test']:.4f} | {m['mean_cnn_forward_calls']:.3f} | {m['cnn_cumulative_macs']} | {m['head_cumulative_linear_macs']} |")
    lines += ['', 'B1–B4 mean and sample SD across the three head seeds are in `metrics.json`. Paired bootstrap intervals sample the same test IDs and do not include training-seed variability. Calibration audits and test empirical risk are stored separately in `agc_audit.json`. Fixed-0.90 baseline comparison: '+json.dumps(baseline,ensure_ascii=False)+'.', '', 'CNN MACs count Conv2d and Linear multiply-accumulates for a 64×64 forward, one MAC reported as one FLOP. Prefix CNN outputs are reused when observed point counts repeat; feature construction and head decisions occur at every nominal step. Head MACs count Linear multiply-accumulates at each nominal head call. Rasterization, normalization, softmax, sorting, entropy, history feature construction, activations, biases, residual additions, pooling, BN, AGC comparisons, transfers and I/O are excluded.']
    p.write_text('\n'.join(lines)+'\n')

def verify_and_bundle():
    # Policy CSV and metrics aggregate consistency, coverage and fixed baseline audit.
    m=json.loads((OUT/'metrics.json').read_text())
    for key,metric in m['policies'].items():
        path=OUT/'per_sketch'/f'{key.replace("/","_")}.csv'
        with path.open() as f: rows=list(csv.DictReader(f))
        ids=[int(r['original_id']) for r in rows]
        if len(rows)!=50000 or len(set(ids))!=50000: raise ValueError(f'per-sketch coverage failure: {key}')
        if abs(np.mean([int(r['correct']) for r in rows])-metric['stopping_accuracy'])>1e-10: raise ValueError(f'CSV accuracy mismatch: {key}')
        if abs(np.mean([float(r['nominal_fraction']) for r in rows])-metric['mean_earliness_nominal'])>1e-10: raise ValueError(f'CSV earliness mismatch: {key}')
        if abs(np.mean([int(r['harmful']) for r in rows])-metric['harmful_gap_over_all_test'])>1e-10: raise ValueError(f'CSV harmful mismatch: {key}')
    # Future-information guard: perturb all future logits; the team feature builder must keep earlier features equal.
    from qd.stop_scores import build_features
    rng=np.random.default_rng(44); a=torch.tensor(rng.normal(size=(3,10,20)),dtype=torch.float32); b=a.clone(); b[:,6:]+=100
    for hist in (False,True):
        xa=build_features(a,hist); xb=build_features(b,hist)
        if not torch.equal(xa[:,:6],xb[:,:6]): raise ValueError('Future logits leak into earlier features')
    # Audit bundle file list before zip; do not include caches, data, or temporary work.
    files=[x for x in OUT.rglob('*') if x.is_file() and x.name not in ('SHA256SUMS.txt','official_test_bundle.zip','verify_complete.json')]
    with (OUT/'SHA256SUMS.txt').open('w') as f:
        for p in sorted(files): f.write(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n')
    zpath=OUT/'official_test_bundle.zip'
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted([*files,OUT/'SHA256SUMS.txt']): z.write(p,p.relative_to(OUT))
    with zipfile.ZipFile(zpath) as z:
        bad=z.testzip()
        if bad: raise ValueError(f'ZIP integrity failure: {bad}')
    atomic_json(STAGE/'verify_complete.json',{'status':'complete','policies':len(m['policies']),'test_rows_per_policy':50000,'future_information_check':'passed','csv_metrics_aggregate_check':'passed','zip':zpath.name,'zip_sha256':hashlib.sha256(zpath.read_bytes()).hexdigest(),'zip_testzip':'passed'})

def state(stage,status,**kw):
    p=STAGE/'pipeline_status.json'; old=json.loads(p.read_text()) if p.exists() else {'pipeline':'official_test_frozen_B0_B4','history':[]}
    now=time.time(); old.update({'stage':stage,'stage_status':status,'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now)),**kw})
    if status != 'failed': old.pop('error',None)
    if status == 'complete': old['exit_code']=0
    old['history'].append({'stage':stage,'status':status,'time_epoch':now,**kw}); atomic_json(p,old)

def run_pipeline():
    OUT.mkdir(parents=True,exist_ok=True); STAGE.mkdir(parents=True,exist_ok=True); LOG.mkdir(parents=True,exist_ok=True)
    lock=freeze_check()
    start=time.time(); marker=STAGE/'extract_complete.json'
    if not marker.exists():
        state('test_logits_extract','running',started_epoch=start,log='logs/extract_test.log')
        try:
            with (LOG/'extract_test.log').open('a') as log:
                p=subprocess.run([sys.executable,str(ART/'runner.py'),'extract','test','--shard-size','2048','--batch-size','64'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        except KeyboardInterrupt:
            state('test_logits_extract','interrupted',log='logs/extract_test.log',resume='test_resume.sh'); raise SystemExit(130)
        if p.returncode: state('test_logits_extract','failed',exit_code=p.returncode,error='extractor exited nonzero',log='logs/extract_test.log'); raise SystemExit(p.returncode)
        _,data=check_test_cache(); atomic_json(marker,{'status':'complete','rows':len(data['indices']),'unique_ids':len(np.unique(data['indices'])),'elapsed_s':time.time()-start,'checkpoint_sha256':lock['checkpoint_sha256'],'frozen_settings_sha256':EXPECTED_FREEZE})
    state('test_evaluation','running',log='logs/evaluate.log')
    if not (STAGE/'evaluation_complete.json').exists():
        try:
            with (LOG/'evaluate.log').open('a') as log:
                p=subprocess.run([sys.executable,str(ART/'official_test.py'),'evaluate'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        except KeyboardInterrupt:
            state('test_evaluation','interrupted',log='logs/evaluate.log',resume='test_resume.sh'); raise SystemExit(130)
        if p.returncode: state('test_evaluation','failed',exit_code=p.returncode,error='evaluation failed',log='logs/evaluate.log'); raise SystemExit(p.returncode)
        atomic_json(STAGE/'evaluation_complete.json',{'status':'complete','test_rows_per_policy':50000,'policies':13,'ended_epoch':time.time()})
    state('verify_and_package','running',log='logs/verify.log')
    verify_and_bundle()
    state('complete','complete',exit_code=0,ended_epoch=time.time(),test_started=True,zip='official_test_bundle.zip')
    print('OFFICIAL_TEST_PIPELINE_COMPLETE',flush=True)

def main():
    import argparse
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['run','evaluate','verify']); a=p.parse_args()
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.benchmark=False
    if a.command=='run': run_pipeline()
    elif a.command=='evaluate': evaluate()
    else: verify_and_bundle()
if __name__=='__main__': main()
