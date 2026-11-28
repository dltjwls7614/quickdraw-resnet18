"""One synthetic timing probe of the unchanged team AGC implementation."""
from pathlib import Path
import json,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'vendor/quickdraw-early-classification-main'))
from qd import agc
rng=np.random.default_rng(913);n=1000;k=10;c=20
base=rng.normal(size=(n,1,c)); logits=(base+rng.normal(size=(n,k,c))*np.linspace(2.0,.4,k)[None,:,None]).astype(np.float32)
labels=logits[:,-1].argmax(-1);pred=logits.argmax(-1);score=np.exp(logits-logits.max(-1,keepdims=True));score=(score/score.sum(-1,keepdims=True)).max(-1)
t=time.perf_counter();candidate=agc.candidate_screening(score,pred,labels,.03,.001);screen_s=time.perf_counter()-t
t=time.perf_counter();chosen,audit=agc.fixed_sequence_test(score,pred,labels,candidate,.03,.01);cal_s=time.perf_counter()-t
out={'n':n,'candidate_screening_s':screen_s,'fixed_sequence_calibration_s':cal_s,'candidate':agc.serialize_thresholds(candidate),'chosen':agc.serialize_thresholds(chosen),'note':'Synthetic algorithm-cost probe only; not a B0-B4 result or seed/condition selection.'}
p=Path(__file__).resolve().parent/'agc_smoke_timing.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
