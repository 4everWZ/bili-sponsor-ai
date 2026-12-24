"""Create local training/evaluation windows from explicitly authorized, annotated video records.

Input JSONL is kept outside Git. Required per part:
    bvid,cid,duration,cues:[{start,end,text}],labels:[{start,end,label}]
    provenance:{source,permission}, reviewed_full_video:bool
Labels include positively reviewed organic ranges and sponsor/selfpromo. Gaps are unknown.
"""
import argparse, hashlib, json, math
from pathlib import Path
from collections import Counter

LABELS={'sponsor','selfpromo','organic'}

def partition(bvid,seed='bili-sponsor-v1'):
    n=int.from_bytes(hashlib.sha256((seed+'\0'+bvid).encode()).digest()[:8],'big')%100
    return 'train' if n<70 else 'val' if n<85 else 'test'

def overlap(a,b,c,d):
    return max(0.,min(b,d)-max(a,c))

def checked(record):
    bvid=record.get('bvid');cid=record.get('cid');duration=record.get('duration')
    if not isinstance(bvid,str) or not bvid or not isinstance(cid,(str,int)) or isinstance(duration,bool) or not isinstance(duration,(int,float)) or not math.isfinite(duration) or not 0<duration<=86400:
        raise ValueError('Invalid BVID/CID/duration')
    provenance=record.get('provenance')
    if not isinstance(provenance,dict) or not all(isinstance(provenance.get(k),str) and provenance[k].strip() for k in ('source','permission')):
        raise ValueError(f'{bvid}: record source and actual use permission before preparing training data')
    cues=record.get('cues');labels=record.get('labels')
    if not isinstance(cues,list) or not isinstance(labels,list):raise ValueError('Invalid cues/labels')
    for v in cues+labels:
        if not isinstance(v,dict) or any(not isinstance(v.get(k),(float,int)) or not math.isfinite(v[k]) for k in ('start','end')) or not 0<=v['start']<v['end']<=duration:
            raise ValueError(f'{bvid}: invalid interval')
    for v in cues:
        if not isinstance(v.get('text'),str) or not v['text'].strip():raise ValueError(f'{bvid}: missing cue text')
    for v in labels:
        if v.get('label') not in LABELS:raise ValueError(f'{bvid}: unsupported label')
    labels=sorted(labels,key=lambda x:x['start'])
    for left,right in zip(labels,labels[1:]):
        if left['end']>right['start']:raise ValueError(f'{bvid}: overlapping reference intervals; resolve label conflicts before training')
    return sorted(cues,key=lambda x:(x['start'],x['end'])),labels

def clipped(text,units):
    # JS slice limits are UTF-16 code units; replace a cut surrogate at the boundary.
    return text.encode('utf-16-le')[:2*units].decode('utf-16-le',errors='replace')

def windows(record,*,window_seconds=10.,stride_seconds=2.5,purity=.8,seed='bili-sponsor-v1',include_unknown=False,strict_cues=False):
    cues,labels=checked(record)
    duration=record['duration'];i=0;j=0;start=0.
    split=record.get('split') or partition(record.get('group_key',record['bvid']),seed)
    if split not in ('train','val','test'):raise ValueError('invalid manifest split')
    while start<duration:
        end=min(duration,start+window_seconds)
        # Use the same time windows as the browser. Exclude ambiguous and unlabeled windows.
        while i<len(cues) and cues[i]['end']<=start:i+=1
        while j<len(labels) and labels[j]['end']<=start:j+=1
        texts=[];used=[];k=i
        while k<len(cues) and cues[k]['start']<end:
            if cues[k]['end']>start:
                texts.append(clipped(cues[k]['text'].strip(),500));used.append(cues[k])
            k+=1
        text=clipped(' '.join(texts),1000)
        if text:
            durations=Counter()
            l=j
            while l<len(labels) and labels[l]['start']<end:
                v=labels[l];durations[v['label']]+=overlap(start,end,v['start'],v['end']);l+=1
            label=None
            if durations:
                proposed,covered=durations.most_common(1)[0]
                if covered/(end-start)>=purity and sum(v for k,v in durations.items() if k!=proposed)==0:
                    label=proposed
                    if strict_cues and any(sum(overlap(c['start'],c['end'],v['start'],v['end']) for v in labels if v['label']==label)<c['end']-c['start']-1e-9 for c in used):
                        label=None
            if label is not None or include_unknown:
                yield {'bvid':record['bvid'],'cid':str(record['cid']),'start':start,'end':end,'text':text,'label':label,'split':split,'source':record['provenance']['source']}
        start+=stride_seconds

def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('output',type=Path);p.add_argument('--seed',default='bili-sponsor-v1');a=p.parse_args()
    if a.manifest.resolve()==a.output.resolve():raise ValueError('output must not overwrite corpus manifest')
    a.output.parent.mkdir(parents=True,exist_ok=True);counts=Counter();groups={s:set() for s in ('train','val','test')};seen=set();declared_split={}
    with a.manifest.open(encoding='utf-8') as inp,a.output.open('x',encoding='utf-8') as out:
        for line in inp:
            if not line.strip():continue
            record=json.loads(line);key=(record['bvid'],str(record['cid']))
            if key in seen:raise ValueError('duplicated video part')
            seen.add(key)
            split=record.get('split') or partition(record.get('group_key',record['bvid']),a.seed)
            if declared_split.setdefault(record['bvid'],split)!=split:raise ValueError('BVID split leakage across parts')
            if record.get('group_key') and declared_split.setdefault('group:'+record['group_key'],split)!=split:raise ValueError('uploader group split leakage')
            for w in windows(record,seed=a.seed):
                out.write(json.dumps(w,ensure_ascii=False)+'\n')
                counts[(w['split'],w['label'])]+=1;groups[w['split']].add(w['bvid'])
    print(json.dumps({'windows':{f'{s}/{l}':n for (s,l),n in counts.items()},'bvid_counts':{s:len(g) for s,g in groups.items()},'note':'Private local windows; only aggregate counts printed.'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
