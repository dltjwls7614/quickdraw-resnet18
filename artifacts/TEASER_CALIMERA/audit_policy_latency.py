#!/usr/bin/env python3
"""Compare attributed shared-pass latencies with short independent policy passes."""
import csv,json,time,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import formal_test_runner as runner
from data import SketchStore
def main():
 frozen=json.loads(runner.FROZEN.read_text());selection=json.loads(runner.SELECTIONS.read_text());policies=runner.fixed_defs(frozen,selection)
 runner.configure(0,2);device=torch.device('cuda');ck=torch.load(runner.CKPT,map_location='cpu',weights_only=False);net=runner.build_model().to(device).eval();net.load_state_dict(ck['model']);mac=runner.forward_macs(net,64,device);svm,kr,hashes=runner.load_models(policies);store=SketchStore(ROOT/'data','test')
 shared={p['key']:{int(r['index']):r for r in csv.DictReader((runner.ART/f"{p['key']}_per_sketch.csv").open(newline=''))} for p in policies}
 picks=np.linspace(0,49999,32,dtype=int);per={};wall_start=time.perf_counter()
 for p in policies:
  # Common 5-sketch warm-up per standalone policy; excluded from the sample statistics.
  for i in picks[:5]:seq,y=store[int(i)];runner.eval_one(net,seq,y,int(i),[p],svm,kr,device,mac)
  independent=[]
  for i in picks:
   seq,y=store[int(i)];row=runner.eval_one(net,seq,y,int(i),[p],svm,kr,device,mac)[p['key']]
   ref=shared[p['key']][int(i)]
   assert (int(row['predicted']),int(row['stop_step']),int(row['forward_calls']),int(row['correct']))==(int(ref['predicted']),int(ref['stop_step']),int(ref['forward_calls']),int(ref['correct']))
   independent.append(row)
  ia=float(np.mean([r['latency_cnn_readout_ms'] for r in independent]));ib=float(np.mean([r['latency_full_policy_ms'] for r in independent]));sa=float(np.mean([float(shared[p['key']][int(i)]['latency_cnn_readout_ms']) for i in picks]));sb=float(np.mean([float(shared[p['key']][int(i)]['latency_full_policy_ms']) for i in picks]))
  per[p['key']]={'sample_count':len(picks),'decisions_exactly_match_joint_full_test_rows':True,'independent_mean_A_ms':ia,'joint_attributed_mean_A_ms_same_ids':sa,'independent_mean_B_ms':ib,'joint_attributed_mean_B_ms_same_ids':sb,'B_relative_difference_percent':100*(ib/sb-1),'independent_B_sum_ms':sum(float(r['latency_full_policy_ms']) for r in independent)}
 elapsed=time.perf_counter()-wall_start
 metrics=json.loads((runner.ART/'metrics.json').read_text());sum_meanB=sum(v['latency_full_policy_ms_mean'] for v in metrics['policies'].values());progress=json.loads((runner.ART/'progress.json').read_text())
 result={'test_samples_used_for_audit':len(picks),'per_policy_warmup_samples':5,'all_eight_methods_executed_independently_one_method_at_a_time':True,'joint_full_run_CNN_forward_sharing':'one CNN forward per distinct prefix while any policy remains active; policy stop states are evaluated after that shared forward','latency_B_definition':'attributed per-policy sum: that policy’s CNN/readout steps plus its separately timed controller decisions; shared feature-transfer/creation time is charged to each active learned policy. This is not eight independent full-test wall times.','joint_run_wall_minutes_from_progress':progress['elapsed_seconds']/60,'sum_of_eight_full_test_mean_B_ms_per_sketch':sum_meanB,'sum_of_eight_mean_B_x_50000_minutes':sum_meanB*50000/60000,'independent_smoke_all_policies_wall_seconds_including_render_prepare':elapsed,'independent_smoke_sum_B_ms':sum(v['independent_B_sum_ms'] for v in per.values()),'per_policy':per,'no_full_test_repeated':True,'no_policy_settings_changed':True}
 (runner.ART/'latency_execution_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
