"""Train/export a small, pinned Chinese text encoder without importing private data into Git."""
import argparse
import copy
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import BertConfig, BertModel
from tokenizers import BertWordPieceTokenizer
from safetensors.torch import save_file
from encoder_corpus import LABELS, load_manifest, supervised_windows, window_report

SOURCE = 'alibaba-pai/pai-bert-tiny-zh'
REVISION = '4acdb9757ebe593f0e65f829339a8818a90094e1'
SOURCE_FILES = {
    'config.json':'e023bfa0af60bae52f028df762dcd8a98a6e612f1725b74396ae10e0cd5b5e5c',
    'vocab.txt':'45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c',
    'pytorch_model.bin':'a9cc82c11a53d1cea3a016b7a37d124b39e1d775dfbcda505730be8cc7ca8dc9'
}
INPUTS = ('input_ids', 'attention_mask', 'token_type_ids')


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(.1)
        self.head = nn.Linear(config.hidden_size, len(LABELS))

    def forward(self, input_ids, attention_mask, token_type_ids):
        pooled = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids, return_dict=False)[1]
        return self.head(self.dropout(pooled))


def pinned_model(path, max_length):
    for name, digest in SOURCE_FILES.items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Pinned model resource mismatch: '+name)
    config = BertConfig.from_json_file(str(path/'config.json'))
    config._attn_implementation = 'eager'
    model = Encoder(config)
    # The source is an older .bin. Verify the pinned digest and load tensors only.
    raw = torch.load(path/'pytorch_model.bin', map_location='cpu', weights_only=True)
    state = {k.removeprefix('bert.'): v for k,v in raw.items() if k.startswith('bert.')}
    state.pop('embeddings.position_ids', None)
    model.bert.load_state_dict(state, strict=True)
    tokenizer = BertWordPieceTokenizer(str(path/'vocab.txt'), lowercase=True, strip_accents=True)
    tokenizer.enable_truncation(max_length=max_length)
    tokenizer.enable_padding(length=max_length, pad_id=tokenizer.token_to_id('[PAD]'), pad_token='[PAD]')
    return model, tokenizer


def tokenize(tokenizer, texts):
    enc = tokenizer.encode_batch(list(texts))
    return {n: np.asarray([getattr(e,k) for e in enc], dtype=np.int64)
            for n,k in zip(INPUTS, ('ids','attention_mask','type_ids'))}


def torch_inputs(tokenizer, texts, device):
    return {k:torch.as_tensor(v,device=device) for k,v in tokenize(tokenizer,texts).items()}


@torch.inference_mode()
def predict(model, tokenizer, rows, device, batch_size):
    model.eval()
    return [p for start in range(0,len(rows),batch_size)
            for p in model(**torch_inputs(tokenizer,[r['text'] for r in rows[start:start+batch_size]],device))
                         .float().softmax(-1).cpu().tolist()]


def fit(model, tokenizer, sets, device, *, epochs, batch_size, lr, seed):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    rows = sets['train']
    groups = Counter(r['group_key'] for r in rows)
    classes = Counter(r['label'] for r in rows)
    # Weight by uploader and class prevalence. Normalize once, train with shuffled minibatches.
    weights = np.array([1/(groups[r['group_key']]*classes[r['label']]) for r in rows],dtype=np.float32)
    weights /= weights.mean()
    rng = random.Random(seed)
    best, best_state, history = -1., None, []
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        ids = list(range(len(rows))); rng.shuffle(ids)
        loss_sum = 0.
        for start in range(0,len(ids),batch_size):
            batch=ids[start:start+batch_size]
            data=torch_inputs(tokenizer,[rows[i]['text'] for i in batch],device)
            y=torch.tensor([LABELS.index(rows[i]['label']) for i in batch],device=device)
            w=torch.as_tensor(weights[batch],device=device)
            optimizer.zero_grad(set_to_none=True)
            loss=(nn.functional.cross_entropy(model(**data),y,reduction='none')*w).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            loss_sum+=loss.item()*len(batch)
        validation=window_report(sets['val'],predict(model,tokenizer,sets['val'],device,batch_size))
        score=validation['macro_f1']
        history.append({'epoch':epoch+1,'train_weighted_loss':loss_sum/len(rows),'val_macro_f1':score})
        if score>best:
            best=score
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state,strict=True)
    model.eval()
    return {'seconds':time.perf_counter()-started,'epochs':history,
            'selected_epoch':max(history,key=lambda h:h['val_macro_f1'])['epoch'],
            'validation':window_report(sets['val'],predict(model,tokenizer,sets['val'],device,batch_size)),
            'test':window_report(sets['test'],predict(model,tokenizer,sets['test'],device,batch_size))}


def export(model, tokenizer, dest, *, device, max_length):
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    model.eval().cpu()
    # Dynamic batch, explicitly bounded fixed sequence length; logits preserve class order.
    def emit(engine, filename, target):
        samples=torch_inputs(tokenizer,['研究用途文本'],target)
        torch.onnx.export(engine,tuple(samples[k] for k in INPUTS),str(dest/filename),
                          opset_version=17,dynamo=False,external_data=False,
                          input_names=list(INPUTS),output_names=['logits'],
                          dynamic_axes={k:{0:'batch'} for k in (*INPUTS,'logits')})
        onnx.checker.check_model(str(dest/filename))
    with torch.inference_mode():
        emit(model,'encoder-fp32.onnx','cpu')
        # Weight-only (embedding included if supported) dynamic QInt8.
        quantize_dynamic(str(dest/'encoder-fp32.onnx'),str(dest/'encoder-int8.onnx'),
                         op_types_to_quantize=['MatMul','Gather'],weight_type=QuantType.QInt8,per_channel=True)
        onnx.checker.check_model(str(dest/'encoder-int8.onnx'))
        # The float16 graph is intended for compatible providers, not presumed WASM compatible.
        if device.startswith('cuda'):
            fp16=copy.deepcopy(model).to(device,dtype=torch.float16)
            emit(fp16,'encoder-fp16.onnx',device)
            del fp16
    tokenizer.save(str(dest/'tokenizer.json'))
    (dest/'tokenizer_config.json').write_text(json.dumps({
        'model_max_length':max_length,'do_lower_case':True,'tokenizer_class':'BertTokenizer',
        'unk_token':'[UNK]','sep_token':'[SEP]','cls_token':'[CLS]','pad_token':'[PAD]','mask_token':'[MASK]'}),encoding='utf-8')
    sizes={p.name:p.stat().st_size for p in dest.glob('encoder-*.onnx')}
    tokenizer_bytes=sum((dest/n).stat().st_size for n in ('tokenizer.json','tokenizer_config.json'))
    return {'onnx_bytes':sizes,'tokenizer_bytes':tokenizer_bytes,
            'model_plus_tokenizer_bytes':{k:v+tokenizer_bytes for k,v in sizes.items()}}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('base',type=Path);p.add_argument('destination',type=Path)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--manifest',type=Path);mode.add_argument('--resource-only',action='store_true')
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--device',default='cpu')
    p.add_argument('--max-length',type=int,default=128,choices=(64,128,256))
    p.add_argument('--epochs',type=int,default=5);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--lr',type=float,default=3e-5);p.add_argument('--seed',type=int,default=41)
    a=p.parse_args()
    if a.fixture and not a.manifest: p.error('--fixture requires manifest')
    if a.epochs<1 or a.batch_size<1 or a.lr<=0: p.error('invalid training arguments')
    if a.destination.exists():p.error('destination must be a new directory; no overwrite of an existing model')
    # Keep all candidate files separate from the extension/site asset roots.
    if a.destination.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        if not any(a.destination.resolve().is_relative_to(Path(__file__).resolve().parents[1]/k)
                   for k in ('artifacts','data')):
            p.error('Within this repository candidate output belongs in ignored artifacts/ or data/')
    sets = None
    if a.manifest: sets=supervised_windows(load_manifest(a.manifest,fixture=a.fixture))
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    model,tokenizer=pinned_model(a.base,a.max_length)
    report={'base':SOURCE,'revision':REVISION,'base_license':'Apache-2.0',
            'kind':'pretrained-resource-only' if a.resource_only else 'synthetic-fixture' if a.fixture else 'real-training-candidate',
            'labels':LABELS,'max_length':a.max_length,'parameters':sum(p.numel() for p in model.parameters()),
            'seed':a.seed,'train_device':a.device,
            'thresholds':{'start':.90,'sustain':.60},'training':None,
            'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest() if a.manifest else None,
            'note':'No publication or automatic skip is authorized by this experiment.'}
    if sets is not None:
        report['corpus']={s:{'windows':len(rows),'bvids':len({r['bvid'] for r in rows}),
                            'uploaders':len({r['group_key'] for r in rows}),'labels':dict(Counter(r['label'] for r in rows))} for s,rows in sets.items()}
        report['training']=fit(model,tokenizer,sets,a.device,epochs=a.epochs,batch_size=a.batch_size,lr=a.lr,seed=a.seed)
    a.destination.mkdir(parents=True,exist_ok=False)
    if sets is not None:
        save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(a.destination/'encoder.safetensors'))
    report['export']=export(model,tokenizer,a.destination,device=a.device,max_length=a.max_length)
    (a.destination/'candidate.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
