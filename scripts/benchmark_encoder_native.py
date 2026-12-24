"""Measure the actual pretrained encoder's resource/compute path only."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'ml'))
from build_dataset import windows

def summary(times):
    a=np.array(times)*1000
    return {'first_ms':float(a[0]),'p50_ms':float(np.quantile(a,.5)),
            'p95_ms':float(np.quantile(a,.95)),'total_ms':float(a.sum())}

def main():
    p=argparse.ArgumentParser();p.add_argument('candidate',type=Path);p.add_argument('--base',type=Path)
    p.add_argument('--cuda',action='store_true');p.add_argument('--threads',type=int,default=4);a=p.parse_args()
    meta=json.loads((a.candidate/'candidate.json').read_text())
    if meta['kind']!='pretrained-resource-only':p.error('No trained weights in this resource benchmark')
    fixture=json.loads((ROOT/'public/fixtures/demo.json').read_text(encoding='utf-8'))
    r={'bvid':'resource-fixture','cid':'1','duration':600,'provenance':{'source':'original fixture','permission':'original fixture'},
       'labels':[],'cues':[{'start':c['from'],'end':c['to'],'text':c['content']} for c in fixture['body']]}
    texts=[row['text'] for row in windows(r,include_unknown=True)]
    # Exports the original synthetic workload only for cross-runtime tokenizer parity.
    tok=Tokenizer.from_file(str(a.candidate/'tokenizer.json'))
    t=time.perf_counter();enc=tok.encode_batch(texts);tokenize_s=time.perf_counter()-t
    names=('input_ids','attention_mask','token_type_ids')
    inputs={n:np.array([getattr(e,k) for e in enc],dtype=np.int64) for n,k in zip(names,('ids','attention_mask','type_ids'))}
    (a.candidate/'benchmark-inputs.json').write_text(json.dumps({'texts':texts,'ids':inputs['input_ids'].tolist(),'masks':inputs['attention_mask'].tolist()},ensure_ascii=False),encoding='utf-8')
    result={'kind':'resource-only, artificial text for shape/runtime feasibility; no accuracy claim',
            'windows':len(texts),'fixed_sequence_length':meta['max_length'],'tokenization_ms':tokenize_s*1000,
            'native_cpu_threads':a.threads,'onnxruntime':ort.__version__,'cpu':{}}
    options=ort.SessionOptions();options.intra_op_num_threads=a.threads;options.inter_op_num_threads=1
    reference={}
    for precision in ('fp32','int8','fp16'):
        path=a.candidate/f'encoder-{precision}.onnx'
        if not path.exists():continue
        try:
            t=time.perf_counter()
            model=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
            init=(time.perf_counter()-t)*1000
            for batch in (1,16):
                times=[];values=[]
                for i in range(0,len(texts),batch):
                    start=time.perf_counter()
                    y=model.run(['logits'],{k:v[i:i+batch] for k,v in inputs.items()})[0]
                    times.append(time.perf_counter()-start);values.append(y.astype(np.float32))
                joined=np.concatenate(values)
                if precision=='fp32':reference[batch]=joined
                ref=reference.get(batch)
                result['cpu'][f'{precision}-batch{batch}']={'init_ms':init,**summary(times),
                    'batches':len(times),'logit_mae_vs_fp32':float(np.abs(joined-ref).mean()) if ref is not None else None}
            del model
        except Exception as e:
            result['cpu'][precision]={'error':str(e).splitlines()[0]}
    if a.cuda:
        if not a.base:p.error('--cuda requires --base')
        import torch
        from train_encoder import pinned_model
        torch.manual_seed(meta['seed'])
        gpu=torch.device('cuda:0')
        model,_=pinned_model(a.base,meta['max_length'])
        result['gpu']={'device':torch.cuda.get_device_name(gpu),'torch':torch.__version__}
        for dtype in (torch.float32,torch.float16):
            model.to(device=gpu,dtype=dtype).eval();torch.cuda.reset_peak_memory_stats(gpu)
            for batch in (1,16):
                times=[];values=[]
                with torch.inference_mode():
                    for i in range(0,len(texts),batch):
                        start=time.perf_counter()
                        t={k:torch.as_tensor(v[i:i+batch],device=gpu) for k,v in inputs.items()}
                        y=model(**t).float().cpu().numpy()
                        torch.cuda.synchronize()
                        times.append(time.perf_counter()-start);values.append(y)
                joined=np.concatenate(values)
                result['gpu'][f'{dtype}-batch{batch}']={**summary(times),'batches':len(times),
                    'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(gpu),
                    'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved(gpu),
                    'logit_mae_vs_native_fp32':float(np.abs(joined-reference[batch]).mean())}
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()
