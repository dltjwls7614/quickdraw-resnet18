"""Fast ID/label/observation-point contract audit; renders no full split."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'vendor/quickdraw-early-classification-main'))
from data import SketchStore,prefix_count,CLASSES
p=ROOT/'vendor/quickdraw-early-classification-main/data_splits/validation_partitions.npz'
z=np.load(p); ids=np.concatenate([z[k] for k in ('model_selection','screening','calibration')])
assert len(ids)==50000 and len(np.unique(ids))==50000 and ids.min()==0 and ids.max()==49999
store=SketchStore(ROOT/'data','valid')
for original_id in ids:
 seq,label=store[int(original_id)]
 assert label==int(original_id)//2500
 counts=[prefix_count(len(seq),t) for t in range(1,11)]
 assert counts[0]>=1 and counts[-1]==len(seq) and all(a<=b for a,b in zip(counts,counts[1:]))
out={'partition_ids_exact_cover':True,'partition_counts':{k:len(z[k]) for k in z.files},'resnet_cache_row_mapping':'original_id == class-major packed-store row','all_50000_id_labels_and_point_counts_valid':True,'class_order':CLASSES}
dst=ROOT/'artifacts/STOP_SCORE_B0_B4/data_mapping_check.json';dst.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
