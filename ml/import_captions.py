"""Ingest local creator-authorized SRT, SBV, WebVTT or Bilibili JSON captions.

The input JSONL contains the normal video record but caption_file instead of cues.
No network, ASR, machine-generated annotations or inferred clean labels.
"""
import argparse
import html
import json
import re
from pathlib import Path
from build_dataset import checked

TIME=r'(?:\d{1,2}:)?\d{1,2}:\d{2}[.,]\d{3}'
ARROW=re.compile(r'^\s*('+TIME+r')\s*-->\s*('+TIME+r')(?:\s+.*)?$')
SBV=re.compile(r'^\s*('+TIME+r')\s*,\s*('+TIME+r')\s*$')


def timestamp(raw):
    terms=raw.replace(',','.').split(':')
    if len(terms)==2:terms=['0',*terms]
    h,m,s=int(terms[0]),int(terms[1]),float(terms[2])
    if m>=60 or s>=60:raise ValueError('Invalid subtitle timestamp')
    return h*3600+m*60+s


def clean(text):
    return html.unescape(re.sub(r'<[^>]*>','',text)).strip()


def load_caption(path):
    raw=path.read_text(encoding='utf-8-sig')
    kind=path.suffix.lower()
    if kind=='.json':
        rows=json.loads(raw)
        if not isinstance(rows,dict) or not isinstance(rows.get('body'),list):
            raise ValueError('Expected Bilibili subtitle JSON body')
        result=[{'start':x['from'],'end':x['to'],'text':clean(x['content'])} for x in rows['body']]
    elif kind in {'.srt','.vtt','.sbv'}:
        result=[]
        for block in re.split(r'\r?\n\s*\r?\n',raw.strip()):
            lines=block.splitlines()
            if not lines or lines[0].startswith(('WEBVTT','NOTE','STYLE','REGION')):continue
            idx=next((i for i,line in enumerate(lines[:2]) if (SBV if kind=='.sbv' else ARROW).match(line)),None)
            if idx is None:raise ValueError('Subtitle block has no time range')
            match=(SBV if kind=='.sbv' else ARROW).match(lines[idx])
            result.append({'start':timestamp(match[1]),'end':timestamp(match[2]),'text':clean(' '.join(lines[idx+1:]))})
    else:
        raise ValueError('Only actual timing-bearing SRT, SBV, VTT and Bilibili JSON are accepted')
    result=[x for x in result if x['text']]
    if not result:raise ValueError('No usable subtitle cues')
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('manifest',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    records=[]
    for line in a.manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip():continue
        record=json.loads(line)
        path=a.manifest.parent/record.pop('caption_file')
        if 'cues' in record:raise ValueError('Use cues or caption_file, not both')
        record['cues']=load_caption(path)
        checked(record);records.append(record)
    if not records:raise ValueError('Empty intake manifest')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as out:
        for r in records:out.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps({'parts':len(records),'cues':sum(len(r['cues']) for r in records)}))


if __name__=='__main__':
    main()
