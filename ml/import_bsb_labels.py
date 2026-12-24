"""Join the published labels-only Bilibili dataset with *local* authorized caption exports.

No network. Keeps original author split. No inferred clean negative labels unless user requests
the dataset's clean-label tier explicitly; third-party sponsor positives contain no selfpromo labels.
"""
import argparse,gzip,json
from pathlib import Path

REVISION='3fef23114ffb402027ee8318eef116e248bbe23f'
SOURCE=f'https://huggingface.co/datasets/wrinkle1146/BSB-Subtitle-Sponsor-Detector/tree/{REVISION}'

def identity(record,prior=False):
    return str(record['videoID' if prior else 'bvid']),str(record['cid'])

def join(label,caption,*,allow_clean_negatives=False,max_drift_seconds=.5):
    if identity(label,True)!=identity(caption):raise ValueError('BVID/CID mismatch')
    if label.get('source')!='bili_cc':raise ValueError('ASR label record is not a subtitle track')
    if caption.get('sub_lan')!=label.get('sub_lan'):raise ValueError('subtitle track language mismatch')
    if abs(float(caption['duration'])-float(label['duration']))>1:raise ValueError('video duration changed')
    raw=caption['cues'];reference=label['cues']
    if len(raw)!=len(reference) or not raw:raise ValueError('cue count changed; requires manual re-alignment')
    drift=max(max(abs(float(c['start'])-float(r['from'])),abs(float(c['end'])-float(r['to']))) for c,r in zip(raw,reference))
    if drift>max_drift_seconds:raise ValueError('subtitle timing changed; requires manual re-alignment')
    provenance=caption.get('provenance') or {}
    if not provenance.get('source') or not provenance.get('permission'):raise ValueError('missing caption authorization')
    labels=[{'start':float(p['start']),'end':min(float(p['end']),float(caption['duration'])),'label':'sponsor'} for p in label['positives'] if p.get('category')=='sponsor']
    if allow_clean_negatives and not labels and str(label.get('label_tier')).startswith('clean_'):
        labels=[{'start':0.,'end':min(float(caption['duration']),float(label['duration'])),'label':'organic'}]
    # Preserve explicit authorization and uploader identity for the strict encoder intake.
    # General caption permission does not imply permission to train on text or labels.
    declared={k:provenance[k] for k in ('kind','usage','caption_training_permission','annotation_training_permission') if k in provenance}
    return {'bvid':str(caption['bvid']),'cid':str(caption['cid']),'duration':float(caption['duration']),'cues':raw,'labels':labels,'split':label['split'],
            'group_key':caption.get('group_key'),'reviewed_full_video':False,'label_tier':label.get('label_tier'),'cue_drift_max_seconds':drift,
            'provenance':{**declared,'source':provenance['source']+' | BSB labels '+SOURCE,'permission':provenance['permission']+' | label annotations CC BY-NC-SA 4.0, noncommercial research only',
                          'label_license':'CC-BY-NC-SA-4.0','label_attribution':'SponsorBlock & BilibiliSponsorBlock via wrinkle1146/BSB-Subtitle-Sponsor-Detector'}}

def main():
    p=argparse.ArgumentParser();p.add_argument('labels',type=Path);p.add_argument('captions',type=Path);p.add_argument('output',type=Path);p.add_argument('--allow-clean-negatives',action='store_true');a=p.parse_args()
    with a.captions.open(encoding='utf-8') as f:
        inputs={}
        for line in f:
            if line.strip():
                c=json.loads(line);key=identity(c)
                if key in inputs:raise ValueError('duplicated caption identity')
                inputs[key]=c
    matched=0;rejected=0;seen=set()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.labels,'rt',encoding='utf-8') as data,a.output.open('x',encoding='utf-8') as out:
        for line in data:
            row=json.loads(line);key=identity(row,True)
            if key not in inputs:continue
            if key in seen:raise ValueError('duplicated prior record')
            seen.add(key)
            try:item=join(row,inputs[key],allow_clean_negatives=a.allow_clean_negatives)
            except ValueError:
                rejected+=1;continue
            out.write(json.dumps(item,ensure_ascii=False)+'\n');matched+=1
    print(json.dumps({'requested_caption_parts':len(inputs),'matched_parts':matched,'rejected_alignment_or_permissions':rejected,'unmatched_parts':len(inputs)-len(seen),'note':'Local paired records only, no transcripts or labels printed/redistributed.'},indent=2))
if __name__=='__main__':main()
