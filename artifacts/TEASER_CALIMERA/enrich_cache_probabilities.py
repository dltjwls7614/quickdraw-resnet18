"""After the main runner exits, atomically add per-prefix softmax outputs to shards."""
import hashlib, json, os
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent/'output'; CACHE=BASE/'cache'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def main():
 state=json.loads((BASE/'state.json').read_text()); assert state['completed'].get('cache')=='done'
 for p in sorted(CACHE.glob('*.npz')):
  meta=p.with_suffix('.json'); m=json.loads(meta.read_text()); assert m['sha256']==sha(p)
  with np.load(p) as old: data={k:old[k] for k in old.files}
  if 'probabilities' in data: continue
  x=data['logits'].astype(np.float32); x-=x.max(axis=-1,keepdims=True); e=np.exp(x); data['probabilities']=e/e.sum(axis=-1,keepdims=True)
  tmp=p.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**data); os.replace(tmp,p)
  m['sha256']=sha(p); meta_tmp=meta.with_suffix('.json.tmp'); meta_tmp.write_text(json.dumps(m,indent=2)); os.replace(meta_tmp,meta)
 state['completed']['cache_probabilities']='done'; t=BASE/'state.json.tmp'; t.write_text(json.dumps(state,indent=2)); os.replace(t,BASE/'state.json')
 print(f'probabilities saved for {len(list(CACHE.glob("*.npz")))} shards')
if __name__=='__main__': main()
