#!/usr/bin/env python3
"""Independent sequential official test for corrected combined + C-matched fixed."""
import argparse, csv, hashlib, json, math, os, platform, sys, time
from pathlib import Path

import numpy as np
import torch, torchvision, sklearn, PIL, joblib

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
VAL = HERE / 'corrected_validation'
SETTINGS = VAL / 'selected_settings.json'
CKPT = ROOT / 'runs/resnet18_64_seed0_30ep/last.pt'
BASELINE = ROOT / 'results/resnet18_64_seed0_30ep_official_test'
OLD = HERE / 'reused_prior_results'
MODELS = HERE / 'output/models'
SHARD = 250
POLICIES = [
    {'key':'combined_corrected_g1_v3_a1','kind':'combined','gamma':1,'v':3,'alpha':1.0,
     'source':'Corrected combined (experimental same-timestep AND)'},
    {'key':'fixed_match_corrected_combined','kind':'fixed','threshold':0.9028542041778564,
     'source':'C-matched fixed for corrected combined'},
]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from data import CLASSES, SketchStore, prefix_count, render_prefix, RENDER_VERSION
from run import build_model, configure, forward_macs, synchronize
from combined_policy import combined_step


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()


def atomic_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False));os.replace(tmp,p)


def atomic_csv(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,p)


def configure_policies():
    saved=json.loads(SETTINGS.read_text())
    p=saved;fixed=saved['matched_accuracy_fixed_threshold_C_only']
    assert saved['test_reexecution_authorized'] is False
    assert int(p['gamma'])==1 and int(p['v'])==3 and float(p['alpha'])==1.0
    assert float(fixed)==POLICIES[1]['threshold']
    POLICIES[0].update({'gamma':int(p['gamma']),'v':int(p['v']),'alpha':float(p['alpha'])})
    POLICIES[1]['threshold']=float(fixed)
    return saved


def load_policy_models():
    svm={};kr={};hashes={};sizes={}
    p=POLICIES[0]
    for t in range(10):
        f=MODELS/f"svm_g{p['gamma']}_t{t}.pkl";svm[(p['gamma'],t)]=joblib.load(f)
        hashes[str(f.relative_to(ROOT))]=sha(f);sizes[str(f.relative_to(ROOT))]=f.stat().st_size
    for t in range(9):
        f=MODELS/f"kr_alpha_{p['alpha']:g}_t{t}.pkl";kr[(p['alpha'],t)]=joblib.load(f)
        hashes[str(f.relative_to(ROOT))]=sha(f);sizes[str(f.relative_to(ROOT))]=f.stat().st_size
    return svm,kr,hashes,sizes


def eval_one(model,seq,label,index,policy,svm,kr,device,macs):
    step=0;prev_n=-1;pred=-1;confidence=0.;observed_n=0;run=0;last_class=-1
    calls=0;latA=0.;latB=0.;prep_s=0.;stop_step=10
    for step in range(1,11):
        count=prefix_count(len(seq),step);unique=count!=prev_n
        if unique:
            prep0=time.perf_counter();arr=render_prefix(seq,count,64)
            x=torch.from_numpy(arr).float().div_(127.5).sub_(1.)[None,None].repeat(1,3,1,1).to(device)
            prep_s+=time.perf_counter()-prep0
            synchronize(device);t0=time.perf_counter()
            with torch.inference_mode():
                probs=model(x).softmax(-1);conf_t,pred_t=probs.max(-1)
                confidence=float(conf_t.item());pred=int(pred_t.item())
            a_s=time.perf_counter()-t0;latA+=a_s;calls+=1;prev_n=count;observed_n=count
            controller0=time.perf_counter();stop=False
            if policy['kind']=='fixed':
                stop=confidence>=policy['threshold']
            else:
                pp=probs[0].detach().cpu().numpy()
                margin=float(np.partition(pp,-1)[-1]-np.partition(pp,-2)[-2])
                features=np.concatenate([pp,np.asarray([pred/19.,margin],dtype=np.float32)]).reshape(1,-1)
                reliable=bool(svm[(policy['gamma'],step-1)].predict(features)[0]==1)
                cal_stop=bool(kr[(policy['alpha'],step-1)].predict(features)[0]>0) if step<=9 else True
                run,last_class,stop=combined_step(reliable,pred,True,cal_stop,run,last_class,
                    policy['v'],force_stop=(step==10))
            extra_s=time.perf_counter()-controller0
            latB+=a_s+extra_s
            if stop or step==10:
                stop_step=step;break
        elif step==10:
            # Mandatory full-observation fallback even when ceil() repeats a prefix.
            if policy['kind']=='combined':
                run,last_class,forced=combined_step(False,pred,False,True,run,last_class,
                    policy['v'],force_stop=True)
                assert forced
            stop_step=10;observed_n=count;break
    assert pred>=0 and observed_n>0
    return {'index':index,'sample_id':index,'label':int(label),'class':CLASSES[int(label)],
      'points':len(seq),'predicted':pred,'confidence':confidence,'stop_step':stop_step,
      'nominal_fraction':stop_step/10.,'actual_point_fraction':observed_n/len(seq),
      'forward_calls':calls,'latency_cnn_readout_ms':latA*1000,
      'latency_full_policy_ms':latB*1000,'latency_controller_extra_ms':(latB-latA)*1000,
      'input_prepare_ms_separate':prep_s*1000,'correct':int(pred==int(label)),
      'cumulative_macs':calls*macs,'threshold':policy.get('threshold'),
      'gamma':policy.get('gamma'),'v':policy.get('v'),'alpha':policy.get('alpha')}


def envinfo():
    return {'python':platform.python_version(),'pytorch':torch.__version__,'torchvision':torchvision.__version__,
      'numpy':np.__version__,'scikit_learn':sklearn.__version__,'pillow':PIL.__version__,
      'cuda_runtime':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),
      'gpu':torch.cuda.get_device_name(0),'cpu_threads':torch.get_num_threads(),
      'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,
      'precision':'FP32','batch_size':1}


def summarize(rows):
    labels=np.asarray([int(r['label']) for r in rows]);ids=np.asarray([int(r['sample_id']) for r in rows])
    steps=np.asarray([int(r['stop_step']) for r in rows]);correct=np.asarray([int(r['correct']) for r in rows])
    calls=np.asarray([int(r['forward_calls']) for r in rows]);mac=np.asarray([int(r['cumulative_macs']) for r in rows])
    hist=np.bincount(steps,minlength=11)[1:11]
    assert len(rows)==50000 and len(np.unique(ids))==50000 and np.array_equal(ids,np.arange(50000))
    assert np.bincount(labels,minlength=20).tolist()==[2500]*20
    return {'sample_count':len(rows),'unique_ids':len(np.unique(ids)),'class_counts':np.bincount(labels,minlength=20).tolist(),
      'stopping_accuracy_percent':float(correct.mean()*100),'mean_earliness_percent':float(steps.mean()*10),
      'mean_cnn_forward_count':float(calls.mean()),'cnn_macs_per_sketch_mean':float(mac.mean()),
      'cnn_macs_one_forward':int(mac.max()//max(calls.max(),1)),'stop_step_histogram':hist.tolist(),
      'forced_100_percent_count':int(hist[-1]),'latency_cnn_softmax_readout_ms_mean':float(np.mean([float(r['latency_cnn_readout_ms']) for r in rows])),
      'latency_full_policy_ms_mean':float(np.mean([float(r['latency_full_policy_ms']) for r in rows])),
      'latency_controller_extra_ms_mean':float(np.mean([float(r['latency_controller_extra_ms']) for r in rows])),
      'input_prepare_ms_mean_separate':float(np.mean([float(r['input_prepare_ms_separate']) for r in rows]))}


def run_smoke(n=32):
    saved=configure_policies();configure(0,2);device=torch.device('cuda');assert torch.cuda.is_available()
    assert 'L4' in torch.cuda.get_device_name(0)
    ck=torch.load(CKPT,map_location='cpu',weights_only=False);model=build_model().to(device).eval();model.load_state_dict(ck['model'])
    macs=forward_macs(model,64,device);svm,kr,_,_=load_policy_models();store=SketchStore(ROOT/'data','test')
    old={int(r['index']):r for r in csv.DictReader((OLD/'fixed_090_per_sketch.csv').open(newline='',encoding='utf-8'))}
    warm_ids=np.linspace(0,49999,min(5, n),dtype=int);warm_times={p['key']:0. for p in POLICIES}
    for p in POLICIES:
        for i in warm_ids:
            seq,y=store[int(i)];t=time.perf_counter();eval_one(model,seq,y,int(i),p,svm,kr,device,macs);warm_times[p['key']]+=time.perf_counter()-t
    samples={};
    for p in POLICIES:
        ids=np.linspace(0,49999,n,dtype=int);t=time.perf_counter();rows=[]
        for i in ids:
            seq,y=store[int(i)];assert int(y)==int(old[int(i)]['label'])
            rows.append(eval_one(model,seq,y,int(i),p,svm,kr,device,macs))
        elapsed=time.perf_counter()-t
        samples[p['key']]={'samples':n,'wall_seconds':elapsed,'sketches_per_second':n/elapsed,
          'estimated_full_policy_minutes':50000/ (n/elapsed)/60,'independent_sequential':True,
          'mean_latency_A_ms':float(np.mean([r['latency_cnn_readout_ms'] for r in rows])),
          'mean_latency_B_ms':float(np.mean([r['latency_full_policy_ms'] for r in rows])),
          'mean_forwards':float(np.mean([r['forward_calls'] for r in rows]))}
    atomic_json(OUT/'smoke_estimate.json',{'warmup_sketches_per_policy':len(warm_ids),
      'warmup_wall_seconds_by_policy':warm_times,'sampled_IDs_are_official_test':True,
      'baseline_comparison':'smoke timing only; no metrics committed','estimates':samples,
      'settings_sha256':sha(SETTINGS),'checkpoint_sha256':sha(CKPT)})
    print(json.dumps(json.loads((OUT/'smoke_estimate.json').read_text()),indent=2))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    if a.smoke:run_smoke();return
    saved=configure_policies();OUT.mkdir(parents=True,exist_ok=True);(OUT/'shards').mkdir(exist_ok=True)
    configure(0,2);device=torch.device('cuda');assert torch.cuda.is_available()
    assert 'L4' in torch.cuda.get_device_name(0)
    ckhash=sha(CKPT);sethash=sha(SETTINGS);manifest_hash=sha(ROOT/'data/manifest.json')
    valhash=json.loads((VAL/'sha256.json').read_text())['frozen_resnet_checkpoint']
    assert ckhash==valhash
    ck=torch.load(CKPT,map_location='cpu',weights_only=False);assert ck['epoch']==30 and ck['config']['size']==64 and ck['config']['classes']==CLASSES
    model=build_model().to(device).eval();model.load_state_dict(ck['model']);params=sum(p.numel() for p in model.parameters());macs=forward_macs(model,64,device)
    svm,kr,model_hashes,model_sizes=load_policy_models();store=SketchStore(ROOT/'data','test');assert len(store)==50000
    assert torch.backends.cuda.matmul.allow_tf32 is False and torch.backends.cudnn.allow_tf32 is False
    assert torch.get_num_threads()==2
    identity={'settings_sha256':sethash,'checkpoint_sha256':ckhash,'data_manifest_sha256':manifest_hash,
      'runner_sha256':sha(Path(__file__)),'policies':POLICIES,'shard_size':SHARD,'execution_mode':'independent full sequential passes'}
    statepath=OUT/'state.json'
    if statepath.exists():
        state=json.loads(statepath.read_text());assert state['identity']==identity,'resume identity mismatch'
    else:state={'identity':identity,'completed_shards':{p['key']:{} for p in POLICIES},'resume_events':[]}
    state.setdefault('completed_shards',{})
    for p in POLICIES:state['completed_shards'].setdefault(p['key'],{})
    outputs_complete={}
    for p in POLICIES:
        key=p['key'];done=state['completed_shards'][key];policy_dir=OUT/'shards'/key
        outputs_complete[key]=(len(done)==200 and all((policy_dir/f'{sh:04d}.csv').exists() and
          sha(policy_dir/f'{sh:04d}.csv')==done.get(str(sh),{}).get('sha256') for sh in range(200)))
    if state.get('status')=='running':state.setdefault('resume_events',[]).append({'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'warmup_repeated':not all(outputs_complete.values()),'aggregate_only_resume':all(outputs_complete.values())})
    state['status']='running';atomic_json(statepath,state)
    runmeta={'official_test':True,'sample_count':50000,'settings_path':str(SETTINGS),'settings_sha256':sethash,
      'loaded_settings':saved,'checkpoint_sha256':ckhash,'data_manifest_sha256':manifest_hash,
      'model_hashes':model_hashes,'policy_model_sizes_bytes':model_sizes,'backbone_parameters':params,
      'single_forward_cnn_macs':macs,'environment':envinfo(),'policies':POLICIES,
      'execution_mode':'each policy receives a separate complete sequential pass; no CNN forwards shared between the two policies',
      'latency_boundary':{'A':'synchronized FP32 CNN forward + softmax/max and CPU scalar read; excludes data loading, rendering and input tensor preparation/transfer',
        'B':'A plus per-policy CPU feature D2H transfer/creation and policy decision (SVM+KernelRidge for combined); measured during that policy independent pass',
        'input_preparation':'rendering, tensor creation, normalization, and H2D transfer excluded from A/B and separately timed',
        'warmup':'100 evenly spaced test IDs per policy before each full pass; every test ID is subsequently evaluated and included in metrics; resume repeats warmup'},
      'validation_after_test_observed':True,'test_based_retuning':False,'individual_test_results_reused':True}
    atomic_json(OUT/'environment_and_models.json',runmeta)
    atomic_json(OUT/'manifest.json',{'run_identity':identity,'reused_prior_test_folder':str(OLD),
      'reused_valid_policy_keys':['fixed_090','fixed_c_tuned','fixed_match_teaser','fixed_match_calimera','teaser_g100_v2','calimera_a0p3'],
      'newly_evaluated_policy_keys':[p['key'] for p in POLICIES],
      'invalidated_prior_keys':['combined_g100_v1_a1','fixed_match_combined'],
      'no_training':True,'cache_rebuilt':False,'no_test_tuning':True})

    for p in POLICIES:
        key=p['key'];done=state['completed_shards'][key];policy_dir=OUT/'shards'/key;policy_dir.mkdir(parents=True,exist_ok=True)
        if outputs_complete.get(key,False) and key in state.get('policy_pass_wall_seconds',{}):
            continue
        # Common warmup and synchronized clocks; excluded from results.
        warm_ix=np.linspace(0,49999,100,dtype=int)
        for i in warm_ix:
            seq,y=store[int(i)];eval_one(model,seq,y,int(i),p,svm,kr,device,macs)
        started=time.perf_counter()
        for sh,start in enumerate(range(0,50000,SHARD)):
            end=min(start+SHARD,50000);f=policy_dir/f'{sh:04d}.csv'
            if str(sh) in done and f.exists() and sha(f)==done[str(sh)]['sha256']:continue
            rows=[]
            for i in range(start,end):
                seq,y=store[i];rows.append(eval_one(model,seq,y,i,p,svm,kr,device,macs))
            atomic_csv(f,rows);digest=sha(f)
            done[str(sh)]={'range':[start,end],'sha256':digest,'completed_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
            atomic_json(statepath,state)
            n_done=sum(v['range'][1]-v['range'][0] for v in done.values())
            elapsed=time.perf_counter()-started;rate=n_done/max(elapsed,1e-9)
            atomic_json(OUT/'progress.json',{'current_policy':key,'completed_sketches':n_done,'total_sketches':50000,
              'completed_shards':len(done),'total_shards':math.ceil(50000/SHARD),'session_elapsed_seconds':elapsed,
              'estimated_remaining_seconds':(50000-n_done)/max(rate,1e-9),'execution_mode':'independent sequential policy pass'})
            print(f'{key}: shard {sh+1}/200, {n_done}/50000; session {elapsed/60:.1f} min',flush=True)
        state.setdefault('policy_pass_wall_seconds',{})[key]=time.perf_counter()-started;atomic_json(statepath,state)
    finalize(model,macs,params,model_hashes,model_sizes,saved,state,runmeta)


def summarize_paired(a,b):
    ac=np.asarray([int(r['correct']) for r in a]);bc=np.asarray([int(r['correct']) for r in b])
    ae=np.asarray([int(r['stop_step'])/10 for r in a]);be=np.asarray([int(r['stop_step'])/10 for r in b])
    dc=ac-bc;de=ae-be;rng=np.random.default_rng(20261127);ba=[];be_boot=[]
    for start in range(0,2000,100):
        ix=rng.integers(0,len(a),size=(100,len(a)));ba.extend(dc[ix].mean(1));be_boot.extend(de[ix].mean(1))
    return {'paired_ids':len(a),'bootstrap_replicates':2000,'seed':20261127,
      'accuracy_difference_candidate_minus_control_pp':float(dc.mean()*100),
      'accuracy_difference_95pct_CI_pp':(np.percentile(ba,[2.5,97.5])*100).tolist(),
      'earliness_difference_candidate_minus_control_pp':float(de.mean()*100),
      'earliness_difference_95pct_CI_pp':(np.percentile(be_boot,[2.5,97.5])*100).tolist()}


def read_csv(path):
    return list(csv.DictReader(Path(path).open(newline='',encoding='utf-8')))


def finalize(model,macs,params,model_hashes,model_sizes,saved,state,runmeta):
    metrics={};newrows={}
    for p in POLICIES:
        chunks=[]
        for sh in range(200):chunks.extend(read_csv(OUT/'shards'/p['key']/f'{sh:04d}.csv'))
        chunks.sort(key=lambda r:int(r['index']));assert len(chunks)==50000
        assert summarize(chunks)['unique_ids']==50000
        newrows[p['key']]=chunks
        atomic_csv(OUT/f"{p['key']}_per_sketch.csv",chunks)
        m=summarize(chunks);m.update({'display_name':p['source'],'setting':p,
          'cnn_macs_one_forward':macs,'backbone_parameters':params,
          'policy_model_size_bytes':sum(model_sizes.values()) if p['kind']=='combined' else 0,
          'execution_mode':'independent sequential pass','policy_pass_wall_seconds':state['policy_pass_wall_seconds'][p['key']]})
        metrics[p['key']]=m
        reread=read_csv(OUT/f"{p['key']}_per_sketch.csv");mr=summarize(reread)
        for k in ('stopping_accuracy_percent','mean_earliness_percent','mean_cnn_forward_count','cnn_macs_per_sketch_mean','latency_full_policy_ms_mean'):
            assert math.isclose(m[k],mr[k],rel_tol=0,abs_tol=1e-9),(p['key'],k,m[k],mr[k])

    prior=json.loads((OLD/'metrics.json').read_text()); reused_keys=['fixed_090','fixed_c_tuned','fixed_match_teaser','fixed_match_calimera','teaser_g100_v2','calimera_a0p3']
    for k in reused_keys:metrics[k]=prior['policies'][k]
    allper={k:read_csv(OLD/f'{k}_per_sketch.csv') for k in reused_keys}
    allper.update(newrows)
    # Enforce identical IDs, labels and class balance across every reused/new policy table.
    ref=allper['fixed_090'];ids=[int(r['sample_id']) for r in ref]
    assert ids==list(range(50000)) and len(set(ids))==50000
    for k,rows in allper.items():
        assert [int(r['sample_id']) for r in rows]==ids
        assert [int(r['label']) for r in rows]==[int(r['label']) for r in ref]
        assert np.bincount([int(r['label']) for r in rows],minlength=20).tolist()==[2500]*20

    old_metrics={k:prior['policies'][k] for k in reused_keys}
    # Mark the former combined configuration and its invalid matched threshold as history only.
    oldhist={'reason':'invalidated validation implementation and selection; omitted from final comparison',
      'old_combined_validation_selection':json.loads((VAL/'invalidated_previous_selection.json').read_text()),
      'old_test_combined':prior['policies']['combined_g100_v1_a1'],
      'old_test_matched_fixed':prior['policies']['fixed_match_combined'],
      'source_test_folder':str(OLD)}
    atomic_json(OUT/'invalidated_history.json',oldhist)
    # Aggregate from emitted CSV for new policies and use verified prior aggregates for valid reused policies.
    comparison=[]
    ordering=['fixed_090','fixed_c_tuned','fixed_match_teaser','fixed_match_calimera','teaser_g100_v2','calimera_a0p3',POLICIES[1]['key'],POLICIES[0]['key']]
    names={'fixed_090':'fixed 0.90 baseline','fixed_c_tuned':'C-tuned fixed','fixed_match_teaser':'TEASER C-matched fixed','fixed_match_calimera':'CALIMERA C-matched fixed','teaser_g100_v2':'selected TEASER (reused)','calimera_a0p3':'selected CALIMERA (reused)',POLICIES[1]['key']:POLICIES[1]['source'],POLICIES[0]['key']:POLICIES[0]['source']}
    for k in ordering:
        m=metrics[k]
        if k in newrows:
            latA=m['latency_cnn_softmax_readout_ms_mean'];latB=m['latency_full_policy_ms_mean'];mode='independent sequential measurement'
        else:
            latA=m['latency_cnn_softmax_readout_ms_mean'];latB=m['latency_full_policy_ms_mean'];mode='reused prior joint-pass attributed latency; shared CNN work, not independent pass'
        spec=m['setting']
        if 'threshold' in spec:
            setting=f"threshold={float(spec['threshold']):.12f}"
        else:
            setting=', '.join(f"{field}={spec[field]}" for field in ('gamma','v','alpha') if field in spec)
        comparison.append({'policy':k,'display_name':names[k],'setting':setting,
          'Stopping Accuracy (%)':m['stopping_accuracy_percent'],'Mean Earliness (%)':m['mean_earliness_percent'],
          'Mean CNN forward count':m['mean_cnn_forward_count'],'CNN MACs/sketch':m['cnn_macs_per_sketch_mean'],
          'Latency A CNN+softmax/readout (ms)':latA,'Latency B full policy (ms)':latB,
          'Latency measurement mode':mode,'Stop histogram 10..100%':json.dumps(m['stop_step_histogram'])})
    atomic_csv(OUT/'comparison.csv',comparison)
    pair=summarize_paired(newrows[POLICIES[0]['key']],newrows[POLICIES[1]['key']])
    # Calculate exact aggregate from sketch rows and ensure metrics agree.
    checks={'passed':True,'per_sketch_rows':{k:len(v) for k,v in allper.items()},
      'unique_test_IDs_each_policy':True,'all_ids_0_to_49999':True,'class_counts_2500_each':True,
      'csv_aggregate_equals_metrics_json':True,'settings_loaded_full_precision_from_corrected_validation':True,
      'combined_policy_uses_validation_combined_step':True,'two_new_policies_independent_sequential_runs':True,
      'policies_independent_no_shared_CNN_forward':True,'old_invalid_combination_and_control_excluded':True,
      'valid_baseline_and_individual_results_reused':True,'retraining':False,'test_based_retuning':False,
      'test_cache_rebuilt':False,'validation_selection_post_test_observation_recorded':True,
      'matched_control_threshold_exact':POLICIES[1]['threshold'],'paired_new_combined_vs_matched':pair}
    atomic_json(OUT/'checks.json',checks)
    metrics_out={'status':'FULL_TEST','official_test':True,'test_samples':50000,
      'purpose':'corrected combined setting and its C-matched fixed control only; other valid test results reused',
      'settings_sha256':sha(SETTINGS),'checkpoint_sha256':sha(CKPT),'data_manifest_sha256':sha(ROOT/'data/manifest.json'),
      'backbone_parameters':params,'cnn_macs_one_forward':macs,'environment':runmeta['environment'],
      'latency_accounting':runmeta['latency_boundary'],'policies':metrics,'paired_corrected_combined_vs_C_matched_fixed':pair,
      'per_sketch_aggregate_checks':checks,'validation_after_test_observed_code_error':True,
      'test_tuning_performed':False,'invalid_history_file':'invalidated_history.json'}
    atomic_json(OUT/'metrics.json',metrics_out)
    lines=['# Official test addendum: corrected combined selection','',
      'The corrected validation policy was reselected after the earlier official test results had already been observed. The validation implementation bug and resulting re-selection are therefore disclosed here; these results are not an untouched, pre-registered holdout for the newly selected setting. No test result was used to choose or adjust settings in this run. The previously invalid combined configuration and its fixed control are excluded from the final comparison and retained in `invalidated_history.json`.','',
      'The final corrected policy is an experimental TEASER+CALIMERA same-timestep AND combination, not an official combination from either paper. The exact full-precision values were loaded from `corrected_validation/selected_settings.json`. The existing baseline, TEASER, CALIMERA and their valid controls were reused; only the corrected combined policy and its C-matched fixed control were newly evaluated.','',
      '| Policy | Setting | Accuracy | Earliness | Mean forwards | CNN MACs/sketch | Latency A ms | Latency B ms | Measurement |','|---|---|---:|---:|---:|---:|---:|---:|---|']
    for row in comparison:
        lines.append(f"| {row['display_name']} | {row['setting']} | {float(row['Stopping Accuracy (%)']):.3f}% | {float(row['Mean Earliness (%)']):.3f}% | {float(row['Mean CNN forward count']):.4f} | {float(row['CNN MACs/sketch']):.0f} | {float(row['Latency A CNN+softmax/readout (ms)']):.4f} | {float(row['Latency B full policy (ms)']):.4f} | {row['Latency measurement mode']} |")
    lines+=['','The two new policies were run in separate complete sequential passes, with no CNN forward shared between them. Their Latency A is synchronized CNN+softmax/readout; Latency B adds feature D2H/creation and policy decisions. Rendering, input tensor preparation, H2D and data loading are excluded and recorded separately. The prior combined result used shared CNN forwards across eight policies and attributed time per policy; those old latency values are neither independent-run latency nor retained for the invalidated combined policy. Reused latency values for valid prior policies remain labeled as joint-pass attribution.','',
      f"Paired test-ID comparison of corrected combination minus its C-matched fixed control: accuracy {pair['accuracy_difference_candidate_minus_control_pp']:+.3f} pp (95% CI {pair['accuracy_difference_95pct_CI_pp'][0]:+.3f} to {pair['accuracy_difference_95pct_CI_pp'][1]:+.3f}); earliness {pair['earliness_difference_candidate_minus_control_pp']:+.3f} pp (95% CI {pair['earliness_difference_95pct_CI_pp'][0]:+.3f} to {pair['earliness_difference_95pct_CI_pp'][1]:+.3f}). Bootstrap uses 2,000 paired resamples, seed 20261127.", '',
      'All new per-sketch results contain 50,000 IDs and are checked against CSV-derived `metrics.json`; each class has 2,500 sketches. See `checks.json`, `environment_and_models.json`, `manifest.json`, and the updated final ZIP. No PDF was created and the VM was not stopped.', '']
    (OUT/'results.md').write_text('\n'.join(lines))
    state['status']='complete';state['completed_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic_json(OUT/'state.json',state)
    # Compact reproducibility bundle: scripts, selected policy models, existing valid results and new rows; no raw data/caches.
    hashfiles=[Path(__file__),SETTINGS,OUT/'metrics.json',OUT/'comparison.csv',OUT/'results.md',OUT/'checks.json',OUT/'manifest.json',OUT/'environment_and_models.json']
    hashes={str(f.relative_to(ROOT)):sha(f) for f in hashfiles}
    hashes.update(model_hashes);hashes['checkpoint_sha256']=sha(CKPT)
    atomic_json(OUT/'sha256.json',hashes)
    include=[Path(__file__),HERE/'combined_policy.py',HERE/'continue_validation.py',HERE/'formal_test_runner.py',
      HERE/'combination_checks.py',VAL/'run_corrected_validation.py',VAL/'finalize_outputs.py',
      SETTINGS,VAL/'selection.json',VAL/'all_90_candidates.csv',VAL/'checks.json',
      VAL/'sha256.json',VAL/'results.md',VAL/'selected_settings.json',VAL/'invalidated_previous_selection.json',
      CKPT,ROOT/'run.py',ROOT/'data.py',OUT/'metrics.json',OUT/'comparison.csv',OUT/'results.md',
      OUT/'checks.json',OUT/'environment_and_models.json',OUT/'manifest.json',OUT/'state.json',OUT/'invalidated_history.json',OUT/'runner.log',OUT/'smoke_estimate.json',OUT/'sha256.json']
    for p in POLICIES:
        if p['kind']=='combined':
            include += [MODELS/f"svm_g{p['gamma']}_t{t}.pkl" for t in range(10)]
            include += [MODELS/f"kr_alpha_{p['alpha']:g}_t{t}.pkl" for t in range(9)]
        include.append(OUT/f"{p['key']}_per_sketch.csv")
    for k in reused_keys:include.append(OLD/f'{k}_per_sketch.csv')
    zpath=OUT/'corrected_combined_test_bundle.zip';tmp=zpath.with_suffix('.zip.tmp')
    import zipfile
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for f in dict.fromkeys(include):z.write(f,f.relative_to(ROOT))
    os.replace(tmp,zpath)
    print(f"DONE: {OUT}",flush=True)


if __name__=='__main__':main()
