"""Train actual labeled local video windows. Writes a separate candidate, never replaces demo."""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight
from train import LABELS,DIM,featurize
import onnx
from onnx import helper,numpy_helper,TensorProto

def train(path,dest):
    rows=[]
    with path.open(encoding='utf-8') as source:
        for line in source:
            if line.strip():rows.append(json.loads(line))
            if len(rows)>20000:raise ValueError('CPU pilot capped at 20,000 windows; use a stratified video-level subset or an explicit larger training plan')
    group_split={};uploader_split={}
    sets={s:[] for s in ('train','val','test')}
    for row in rows:
        split=row['split'];key=row['bvid']
        if row['label'] not in LABELS or split not in sets:raise ValueError('invalid label or split')
        if not row.get('source'):raise ValueError('missing source')
        if group_split.setdefault(key,split)!=split:raise ValueError('BVID cross-split leakage')
        if row.get('group_key') and uploader_split.setdefault(row['group_key'],split)!=split:raise ValueError('uploader cross-split leakage')
        sets[split].append(row)
    for split,v in sets.items():
        if len({r['bvid'] for r in v})<2 or set(r['label'] for r in v)!=set(LABELS):
            raise ValueError(f'{split}: need >=2 distinct BVIDs and all classes for a meaningful pilot')
    def xy(rows):return np.stack([featurize(r['text']) for r in rows]),np.array([LABELS.index(r['label']) for r in rows])
    x,y=xy(sets['train'])
    # Avoid giving one long video disproportionate sample weight.
    group=lambda r:r.get('group_key') or r['bvid']
    group_counts=Counter(group(r) for r in sets['train'])
    weights=np.array([1/group_counts[group(r)] for r in sets['train']])*compute_sample_weight('balanced',y)
    weights*=len(weights)/weights.sum()
    m=LogisticRegression(C=20,max_iter=300,random_state=1).fit(x,y,sample_weight=weights)
    w=np.ascontiguousarray(m.coef_.T,dtype='float32');b=m.intercept_.astype('float32')
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'linear.bin').write_bytes(np.concatenate([w.ravel(),b]).astype('<f4').tobytes())
    graph=helper.make_graph([helper.make_node('MatMul',['features','weights'],['weighted']),helper.make_node('Add',['weighted','bias'],['logits']),helper.make_node('Softmax',['logits'],['probabilities'],axis=1)],'local-corpus-ngram',
        [helper.make_tensor_value_info('features',TensorProto.FLOAT,['batch',DIM])],[helper.make_tensor_value_info('probabilities',TensorProto.FLOAT,['batch',3])],[numpy_helper.from_array(w,name='weights'),numpy_helper.from_array(b,name='bias')])
    artifact=helper.make_model(graph,producer_name='bili-sponsor-ai',opset_imports=[helper.make_opsetid('',17)],ir_version=9);onnx.checker.check_model(artifact);onnx.save(artifact,dest/'linear.onnx')
    report={}
    for split,v in sets.items():
        X,Y=xy(v);P=m.predict(X)
        group_sizes=Counter(r['bvid'] for r in v)
        report[split]={'bvids':len(group_sizes),'windows':len(v),'window_metrics':classification_report(Y,P,labels=range(3),target_names=LABELS,output_dict=True,zero_division=0),
                       'video_balanced_window_accuracy':float(np.average(Y==P,weights=[1/group_sizes[r['bvid']] for r in v]))}
    report['note']='Segment-level test and independent calibration are required before promoting this candidate. No raw text is exported.'
    (dest/'window-metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('destination',type=Path);a=p.parse_args()
    train(a.dataset,a.destination)
