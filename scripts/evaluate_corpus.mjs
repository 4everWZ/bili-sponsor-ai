import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {features,predictJS,DIM,ruleBaseline} from '../src/features.mjs';
import {createWindows} from '../src/transcript.mjs';
import {detectSegments} from '../src/segments.mjs';
const [manifest,windowsFile,modelPath,split='test',thresholdText='.9',seed='bili-sponsor-v1']=process.argv.slice(2),threshold=Number(thresholdText);
if(!manifest||!windowsFile||!modelPath||!['val','test'].includes(split)||!(threshold>=.6&&threshold<=1))throw new Error('usage: node scripts/evaluate_corpus.mjs manifest.jsonl windows.jsonl linear.bin [val|test] [threshold] [seed]');
const parse=raw=>raw.split(/\r?\n/).filter(s=>s.trim()).map(s=>JSON.parse(s));
const partition=bvid=>{const n=Number(createHash('sha256').update(seed+'\0'+bvid).digest().readBigUInt64BE(0)%100n);return n<70?'train':n<85?'val':'test';};
const windows=parse(await readFile(windowsFile,'utf8'));const mapping=new Map();
for(const w of windows){if(mapping.has(w.bvid)&&mapping.get(w.bvid)!==w.split)throw new Error('split leakage');mapping.set(w.bvid,w.split);}
const raw=await readFile(modelPath);if(raw.length!==4*(DIM*3+3))throw new Error('invalid weights');
const weights=Float32Array.from({length:DIM*3},(_,i)=>raw.readFloatLE(i*4));
const bias=Float32Array.from({length:3},(_,i)=>raw.readFloatLE((weights.length+i)*4));
const overlap=(x,y)=>Math.max(0,Math.min(x.end,y.end)-Math.max(x.start,y.start));
function score(pred,truth,duration){
  const matches=[],pSeen=new Set(),tSeen=new Set();
  for(let i=0;i<pred.length;i++)for(let j=0;j<truth.length;j++){
    if(pred[i].label!==truth[j].label)continue;
    const inter=overlap(pred[i],truth[j]);const iou=inter/(pred[i].end-pred[i].start+truth[j].end-truth[j].start-inter);
    if(iou>=.5)matches.push({i,j,iou});
  }
  let boundaryErrorSum=0;
  for(const {i,j} of matches.sort((a,b)=>b.iou-a.iou))if(!pSeen.has(i)&&!tSeen.has(j)){
    pSeen.add(i);tSeen.add(j);boundaryErrorSum+=(Math.abs(pred[i].start-truth[j].start)+Math.abs(pred[i].end-truth[j].end))/2;
  }
  return {predicted:pred.length,truth:truth.length,matched:pSeen.size,boundaryErrorSum,duration,
    falseSkipSeconds:pred.reduce((sum,p)=>sum+Math.max(0,p.end-p.start-truth.reduce((s,t)=>s+overlap(p,t),0)),0),
    falseOrWrongLabelSeconds:pred.reduce((sum,p)=>sum+Math.max(0,p.end-p.start-truth.filter(t=>t.label===p.label).reduce((s,t)=>s+overlap(p,t),0)),0)};
}
const sponsorOnly=process.env.SPONSOR_ONLY==='1';
const priorFile=process.env.PRIOR_PREDICTIONS;
const priorRows=priorFile?parse(await readFile(priorFile,'utf8')):[];
const prior=new Map();
for(const row of priorRows){const key=JSON.stringify([row.bvid,String(row.cid)]);if(prior.has(key)||!Array.isArray(row.segments))throw new Error('invalid/duplicated prior prediction');prior.set(key,row.segments);}
const totals={},groups=new Set();let parts=0;
for(const record of parse(await readFile(manifest,'utf8'))){
  const recordSplit=record.split||partition(record.group_key||record.bvid);
  if(mapping.has(record.bvid)&&mapping.get(record.bvid)!==recordSplit)throw new Error('split provenance or seed mismatch');
  if(recordSplit!==split||record.reviewed_full_video!==true)continue;
  if(!record.provenance?.source||!record.provenance?.permission)throw new Error('missing data permission record');
  groups.add(record.bvid);parts++;
  const relevant=l=>l.label==='sponsor'||(!sponsorOnly&&l.label==='selfpromo');
  const truth=record.labels.filter(relevant);
  const cues=[...record.cues].sort((a,b)=>a.start-b.start);
  const w=createWindows(cues,record.duration);
  const predictions=[['learned',detectSegments(cues,w,w.map(x=>predictJS(features(x.text),{weights,bias})),{start:threshold})],['rules',detectSegments(cues,w,w.map(x=>ruleBaseline(x.text)),{start:threshold})]];
  if(priorFile){const previous=prior.get(JSON.stringify([record.bvid,String(record.cid)]));if(!previous)throw new Error('missing prior prediction for an evaluated part');predictions.push(['prior',previous]);}
  for(const [name,all] of predictions){
    const pred=all.filter(relevant);
    if(pred.some(s=>!Number.isFinite(s.start)||!Number.isFinite(s.end)||s.start<0||s.end<=s.start||s.end>record.duration+1))throw new Error('invalid prediction interval');
    const s=score(pred,truth,record.duration);totals[name]??={};
    for(const [key,value]of Object.entries(s))totals[name][key]=(totals[name][key]??0)+value;
  }
}
if(!parts)throw new Error('no fully reviewed reference parts within requested held-out split');
for(const t of Object.values(totals)){
  t.precision=t.predicted?t.matched/t.predicted:null;t.recall=t.truth?t.matched/t.truth:null;
  t.f1=t.precision!==null&&t.recall!==null&&t.precision+t.recall>0?2*t.precision*t.recall/(t.precision+t.recall):0;
  t.meanBoundaryErrorSeconds=t.matched?t.boundaryErrorSum/t.matched:null;
  t.falseSkipSecondsPerHour=t.falseSkipSeconds/(t.duration/3600);
}
console.log(JSON.stringify({split,threshold,task:sponsorOnly?'binary sponsor':'sponsor / selfpromo / organic',bvids:groups.size,videoParts:parts,segmentMatch:'IoU >= .5, same label, one-to-one',totals},null,2));
