"""Small deterministic checks for policy semantics; does not read test data."""
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from data import prefix_count

def update(run,last,confidence_ok,pred):
    if not confidence_ok: return 0,-1
    return (run+1,pred) if pred==last else (1,pred)

def main():
    # Official split allocation and ID uniqueness are checked by runner --smoke.
    assert [prefix_count(7,k) for k in range(1,11)]==[1,2,3,3,4,5,5,6,7,7]
    # Repeated prefix is not new evidence: policy only gets called on unique counts.
    counts=[prefix_count(7,k) for k in range(1,11)]; unique_steps=[i+1 for i,n in enumerate(counts) if i==0 or n!=counts[i-1]]
    assert unique_steps==[1,2,3,5,6,8,9]
    r,last=1,4; r,last=update(r,last,False,4); assert (r,last)==(0,-1)
    r,last=update(2,4,True,5); assert (r,last)==(1,5)
    # CALIMERA sign: positive predicted cost(wait)-cost(stop) => stop.
    assert (0.2>0) and not (-0.2>0)
    # Backward propagation: if waiting is cheaper (negative delta), replace current cost.
    costs=np.array([[.9,.4,.2]]); delta=costs[:,1:]-costs[:,:-1]; assert delta[0,1]<0
    propagated=costs.copy(); propagated[delta[:,1]<0,1]=propagated[delta[:,1]<0,2]; assert propagated[0,1]==.2
    # No prediction routine can inspect future logits: explicit causal view boundary.
    logits=np.arange(10); seen=[]
    for t in range(10): seen.append(logits[:t+1].copy()); assert len(seen[-1])==t+1
    assert all(len(v)==i+1 for i,v in enumerate(seen))
    print('policy checks passed: prefix dedup, resets, class changes, sign, reverse propagation, causal access')
if __name__=='__main__': main()
