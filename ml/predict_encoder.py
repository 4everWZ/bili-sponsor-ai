"""Freeze a trained encoder, predict complete selected videos with local ONNX only."""
import argparse
import json
import hashlib
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort
from encoder_corpus import LABELS,load_manifest,supervised_windows,window_report
from build_dataset import windows

INPUTS=('input_ids','attention_mask','token_type_ids')


def infer(session,tokenizer,texts):
    encoded=tokenizer.encode_batch(texts)
    feed={name:np.asarray([getattr(e,attr) for e in encoded],dtype=np.int64)
          for name,attr in zip(INPUTS,('ids','attention_mask','type_ids'))}
    logits=session.run(['logits'],feed)[0].astype(np.float32)
    if logits.shape!=(len(texts),3) or not np.isfinite(logits).all():
        raise ValueError('Invalid encoder logits')
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    return (p/p.sum(axis=1,keepdims=True)).tolist()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path);p.add_argument('candidate',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--precision',default='int8',choices=('fp32','fp16','int8'))
    p.add_argument('--split',default='val',choices=('val','test'))
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--fixture',action='store_true')
    a=p.parse_args()
    meta=json.loads((a.candidate/'candidate.json').read_text(encoding='utf-8'))
    if meta['kind']!=('synthetic-fixture' if a.fixture else 'real-training-candidate') or meta['labels']!=list(LABELS):
        p.error('A matching trained candidate is required; resource-only candidates are not detectors')
    if hashlib.sha256(a.manifest.read_bytes()).hexdigest()!=meta['manifest_sha256']:
        p.error('Use the frozen source manifest of this candidate; independent evaluation is a separate protocol')
    if a.batch_size<1 or a.threads<1: p.error('invalid inference configuration')
    records=load_manifest(a.manifest,fixture=a.fixture)
    known=supervised_windows(records)[a.split]
    key=lambda r:(r['bvid'],str(r['cid']),r['start'],r['end'])
    known_by_key={key(r):r for r in known}
    selected=[]
    opts=ort.SessionOptions();opts.intra_op_num_threads=a.threads;opts.inter_op_num_threads=1
    t=time.perf_counter()
    tokenizer=Tokenizer.from_file(str(a.candidate/'tokenizer.json'))
    session=ort.InferenceSession(str(a.candidate/f'encoder-{a.precision}.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    init=time.perf_counter()-t
    a.output.parent.mkdir(parents=True,exist_ok=True)
    classified_rows=[];classified_probs=[]
    with a.output.open('x',encoding='utf-8') as out:
        for record in records:
            if record['split']!=a.split:continue
            rows=list(windows(record,include_unknown=True))
            probabilities=[]
            for start in range(0,len(rows),a.batch_size):
                probabilities+=infer(session,tokenizer,[r['text'] for r in rows[start:start+a.batch_size]])
            for row,pred in zip(rows,probabilities):
                match=known_by_key.get(key(row))
                if match:classified_rows.append(match);classified_probs.append(pred)
            # Local per-video probabilities only: no transcripts in this file.
            out.write(json.dumps({'bvid':record['bvid'],'cid':str(record['cid']),
                'split':a.split,'windows':[{'start':r['start'],'end':r['end'],'probabilities':q} for r,q in zip(rows,probabilities)]})+'\n')
            selected.append(len(rows))
    if len(classified_rows)!=len(known):raise ValueError('Supervised and complete-window timelines differ')
    print(json.dumps({'kind':meta['kind'],'precision':a.precision,'split':a.split,
        'initialization_seconds':init,'inference_and_io_seconds':time.perf_counter()-t-init,
        'video_parts':len(selected),'full_windows':sum(selected),
        'reviewed_window_metrics':window_report(classified_rows,classified_probs)},indent=2))


if __name__=='__main__':
    main()
