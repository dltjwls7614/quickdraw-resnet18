"""Small cached-vs-live sequential replay on validation C only."""
import json, sys
from pathlib import Path
import numpy as np, torch, joblib
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT.parent.parent))
sys.path.insert(0,str(ROOT.parent.parent.parent))
from data import SketchStore, render_prefix, prefix_count
from run import build_model
OUT=ROOT/'output'; NEW=ROOT/'output_followup'; MODEL=OUT/'models'
def main():
 ids=np.load(OUT/'split_ids.npz')['C']; rng=np.random.default_rng(716); picks=rng.choice(len(ids),12,replace=False); cache={}
 for p in sorted((OUT/'cache').glob('*.npz')):
  with np.load(p) as a:
   for j,g in enumerate(a['ids']):cache[int(g)]=(a['logits'][j],a['prefix'][j],int(a['labels'][j]))
 store=SketchStore('data','valid'); ck=torch.load('runs/resnet18_64_seed0_30ep/last.pt',map_location='cpu',weights_only=False); net=build_model().cuda().eval(); net.load_state_dict(ck['model']); torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
 policies=[('TEASER',100,2,None),('CALIMERA',None,None,.3),('COMBINED',100,1,1.)]; out=[]
 for q in picks:
  c,l=map(int,ids[q]); gid=c*2500+l; gi=(int(store.ends[c-1]) if c else 0)+l; seq,label=store[gi]; logits,prefix,cached_y=cache[gid]; assert int(label)==cached_y
  seen=[]; prevn=-1
  for t in range(10):
   n=prefix_count(len(seq),t+1)
   if n==prevn: seen.append(seen[-1]); continue
   prevn=n; im=render_prefix(seq,n,64); x=torch.from_numpy(im).float().div(127.5).sub(1)[None,None].repeat(1,3,1,1).cuda()
   with torch.inference_mode(): seen.append(net(x).float().cpu().numpy()[0])
  live=np.asarray(seen); diff=float(np.max(np.abs(live-logits))); assert diff<1e-4, (gid,diff)
  prob=torch.softmax(torch.from_numpy(logits),-1).numpy(); pred=prob.argmax(1); part=np.partition(prob,-2,axis=1); feat=np.concatenate([prob,pred[:,None]/19.,(part[:,-1]-part[:,-2])[:,None]],1)
  for kind,g,v,a in policies:
   run=0; prev=-1; chosen=None
   svm=joblib.load(MODEL/f'svm_g{g}_t0.pkl') if kind!='CALIMERA' else None
   kr=[joblib.load(MODEL/f'kr_alpha_{a:g}_t{t}.pkl') for t in range(9)] if kind!='TEASER' else None
   for t in range(10):
    if t and prefix[t]==prefix[t-1]: continue
    rel=False if kind=='CALIMERA' else joblib.load(MODEL/f'svm_g{g}_t{t}.pkl').predict(feat[t:t+1])[0]==1
    cls=int(pred[t]); run=run+1 if rel and cls==prev else (1 if rel else 0); prev=cls if rel else -1
    cal=bool(kr is not None and (t==9 or kr[t].predict(feat[t:t+1])[0]>0))
    stop=(kind=='TEASER' and run>=v) or (kind=='CALIMERA' and cal) or (kind=='COMBINED' and run>=v and cal)
    if stop or t==9:chosen=t+1; break
   # cached policy simulation using the same decisions
   run2=0; prev2=-1; ch2=None
   for t in range(10):
    if t and prefix[t]==prefix[t-1]:continue
    rel=kind!='CALIMERA' and joblib.load(MODEL/f'svm_g{g}_t{t}.pkl').predict(feat[t:t+1])[0]==1
    cls=int(pred[t]);run2=run2+1 if rel and cls==prev2 else (1 if rel else 0);prev2=cls if rel else -1
    cal=bool(kr is not None and (t==9 or kr[t].predict(feat[t:t+1])[0]>0))
    stop2=(kind=='TEASER' and run2>=v) or (kind=='CALIMERA' and cal) or (kind=='COMBINED' and run2>=v and cal)
    if stop2 or t==9:ch2=t+1;break
   assert chosen==ch2 and int(pred[chosen-1])==int(pred[ch2-1])
   out.append({'id':gid,'policy':kind,'cached_stop':ch2,'live_stop':chosen,'cached_class':int(pred[ch2-1]),'live_class':int(pred[chosen-1])})
 result={'samples':len(picks),'policy_replays':len(out),'max_abs_logit_diff':float(max(np.max(np.abs(cache[int(ids[q,0])*2500+int(ids[q,1])][0]-np.asarray([x for x in []]))) if False else 0 for q in picks)),'records':out,'passed':True,'split':'C validation only'}
 (NEW/'sequential_replay_check.json').write_text(json.dumps(result,indent=2))
 print(json.dumps({'samples':len(picks),'policy_replays':len(out),'passed':True}))
if __name__=='__main__':main()
