"""Non-commercial, frozen positive-origin control; never trains, emits text or updates assets.
Input is the published AdsTrace transcripts.zip. AdsTrace is CC BY-NC 4.0.
All source videos are advertisements, not necessarily each caption; no sponsor boundaries.
"""
import argparse
import hashlib
import json
import math
import subprocess
import zipfile
from pathlib import Path

NODE = r'''
import {readFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {DIM,features,predictJS,ruleBaseline} from './src/features.mjs';
import {parseTranscript,createWindows} from './src/transcript.mjs';
import {detectSegments} from './src/segments.mjs';
import {covered} from './scripts/evaluation_metrics.mjs';
const raw=readFileSync('./public/model/linear.bin');
if(raw.length!==4*(DIM*3+3))throw new Error('unexpected actual model');
const model={weights: Float32Array.from({length:DIM*3},(_,i)=>raw.readFloatLE(i*4)),bias:Float32Array.from({length:3},(_,i)=>raw.readFloatLE((DIM*3+i)*4))};
const samples=JSON.parse(readFileSync(0,'utf8'));
const methods={learned:t=>predictJS(features(t),model),rules:ruleBaseline};
const stats=Object.fromEntries(Object.keys(methods).map(name=>[name,{docsAnyDominantAd:0,docsAnyHighAd:0,dominantAdWindows:0,highAdWindows:0,docsMarked:0,marks:0,captionSecondsMarked:0,predictMs:0}]));
let windowsN=0,cuesN=0,captionSeconds=0;
for(const rows of samples){
  // Only the observed caption timeline is known; do not invent video durations.
  const extent=Math.max(...rows.map(c=>c.end));
  const cues=parseTranscript({body:rows.map(c=>({from:c.start,to:c.end,content:c.text}))},extent,'adstrace');
  const windows=createWindows(cues,extent);
  windowsN+=windows.length;cuesN+=cues.length;captionSeconds+=covered(cues,cues);
  for(const [name,predict] of Object.entries(methods)){
    const d=stats[name],t=performance.now();
    const p=windows.map(w=>predict(w.text));d.predictMs+=performance.now()-t;
    const dominant=p.filter(row=>Math.max(row[0],row[1])>row[2]);
    const high=dominant.filter(row=>Math.max(row[0],row[1])>=.90);
    d.docsAnyDominantAd+=Number(dominant.length>0);d.docsAnyHighAd+=Number(high.length>0);
    d.dominantAdWindows+=dominant.length;d.highAdWindows+=high.length;
    const marks=detectSegments(cues,windows,p);d.docsMarked+=Number(marks.length>0);
    d.marks+=marks.length;d.captionSecondsMarked+=covered(marks,cues);
  }
}
for(const d of Object.values(stats))d.captionSecondsMarkedFraction=d.captionSecondsMarked/captionSeconds;
console.log(JSON.stringify({videoDocuments:samples.length,cueCount:cuesN,windows:windowsN,captionSeconds,methods:stats}));
'''


def inspect_archive(path):
    docs, empty = {}, 0
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            if Path(member.filename).suffix != '.json' or member.file_size > 200_000:
                raise ValueError('unexpected transcript member')
            row = json.loads(archive.read(member))
            vid = row['video_id']
            if vid in docs:
                raise ValueError('duplicate video identity')
            segments = row['segments']
            for cue in segments:
                start, end, text = cue['start'], cue['end'], cue['text']
                if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in (start, end)) or not 0 <= start < end or not isinstance(text, str) or not text.strip():
                    raise ValueError('invalid original cue')
            docs[vid] = segments
            empty += not bool(segments)
    return docs, empty


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transcripts_zip', type=Path)
    parser.add_argument('--sample-n', type=int, default=256)
    args = parser.parse_args()
    docs, empty = inspect_archive(args.transcripts_zip)
    if not 0 < args.sample_n <= len(docs)-empty:
        raise ValueError('invalid sample size')
    seed = 'adstrace-positive-origin-control-2026-12-26'
    order = sorted((key for key in docs if docs[key]), key=lambda k: hashlib.sha256((seed+'\0'+k).encode()).digest())
    selected = [docs[k] for k in order[:args.sample_n]]
    raw = subprocess.run(['node','--input-type=module','-e',NODE], input=json.dumps(selected, ensure_ascii=True),text=True,encoding='utf8',capture_output=True,check=True,cwd=Path(__file__).resolve().parents[1])
    report = dict(source='Xiuze/AdsTrace, CC BY-NC 4.0; local research positive-origin diagnostic only', archiveDocuments=len(docs),emptyCaptionDocuments=empty,sourceCues=sum(len(d) for d in docs.values()),seed=seed,requestedSample=args.sample_n,results=json.loads(raw.stdout),interpretation='Advert-origin caption emissions and marking on observed subtitle extent, not sponsor localization, precision, recall or video-level false positives. No timing or labels invented; no fitting.')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
