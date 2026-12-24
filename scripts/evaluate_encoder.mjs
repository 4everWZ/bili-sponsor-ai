import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {pathToFileURL} from 'node:url';
import {createWindows} from '../src/transcript.mjs';
import {features,predictJS,DIM,ruleBaseline} from '../src/features.mjs';
import {detectSegments} from '../src/segments.mjs';
import {score} from './evaluation_metrics.mjs';

const labels=['sponsor','selfpromo'];
const parse=raw=>raw.split(/\r?\n/).filter(s=>s.trim()).map(s=>JSON.parse(s));
const key=r=>JSON.stringify([r.bvid,String(r.cid)]);
const partition=group=>{const n=Number(createHash('sha256').update('bili-sponsor-v1\0'+group).digest().readBigUInt64BE(0)%100n);return n<70?'train':n<85?'val':'test';};
export function scoreClasses(pred,record) {
  const keep=record.labels.filter(l=>l.label==='organic');
  const truth=record.labels.filter(l=>labels.includes(l.label));
  const results={allSponsorLike:score(pred,truth,keep,record.cues)};
  for(const label of labels) {
    results[label]=score(pred.filter(p=>p.label===label),truth.filter(t=>t.label===label),
      [...keep,...truth.filter(t=>t.label!==label)],record.cues);
  }
  return results;
}
export function checkedProbabilities(rows,windows){
  if(!Array.isArray(rows)||rows.length!==windows.length)throw new Error('Predicted window count differs from playback pipeline');
  return rows.map((p,i)=>{
    if(p.start!==windows[i].start||p.end!==windows[i].end)throw new Error('Predicted window timeline differs from playback pipeline');
    const v=p.probabilities;
    if(!Array.isArray(v)||v.length!==3||v.some(x=>!Number.isFinite(x)||x<0||x>1)||Math.abs(v.reduce((a,b)=>a+b,0)-1)>1e-4)
      throw new Error('Invalid class probabilities');
    return v;
  });
}
function sum(dest,source){
  for(const [key,value] of Object.entries(source)) dest[key]=(dest[key]??0)+value;
}
function summarize(s) {
  return {...s,
    precisionIoU05:s.predicted?s.matchedIoU05/s.predicted:null,
    recallIoU05:s.referenceSkipSegments?s.matchedIoU05/s.referenceSkipSegments:null,
    recallEndpoint5s:s.referenceSkipSegments?s.matchedEndpoint5s/s.referenceSkipSegments:null,
    meanBoundaryAbsErrorSeconds:s.matchedIoU05?s.boundaryAbsErrorSum/s.matchedIoU05:null,
    reviewedKeepSpeechFraction:s.reviewedKeepSpeechSeconds?s.coveredKeepSpeechSeconds/s.reviewedKeepSpeechSeconds:null,
    reviewedSkipSpeechFraction:s.reviewedSkipSpeechSeconds?s.coveredSkipSpeechSeconds/s.reviewedSkipSpeechSeconds:null};
}
function macro(groups,field){
  const vals=Object.values(groups).map(s=>summarize(s)[field]).filter(x=>x!==null);
  return {mean:vals.length?vals.reduce((a,b)=>a+b,0)/vals.length:null,groups:vals.length};
}
async function main(){
  const [manifestPath,predPath,linearPath,split='val']=process.argv.slice(2);
  if(!manifestPath||!predPath||!linearPath||!['val','test'].includes(split))throw new Error('Usage: node scripts/evaluate_encoder.mjs manifest.jsonl predictions.jsonl linear.bin [val|test]');
  const records=parse(await readFile(manifestPath,'utf8')), preds=new Map(), bvids=new Map(), uploaders=new Map(), seen=new Set();
  const expectedKind=process.env.ENCODER_FIXTURE==='1'?'synthetic-fixture':'real';
  for(const r of records){
    const s=r.split||partition(r.group_key);
    const p=r.provenance;
    if(!r.group_key||p?.usage!=='training-and-evaluation'||p?.kind!==expectedKind||!p.caption_training_permission||!p.annotation_training_permission)
      throw new Error('Corpus permission/group contract failed');
    if(!['train','val','test'].includes(s)||seen.has(key(r)))throw new Error('Duplicate video part or invalid split');
    seen.add(key(r));
    if(bvids.has(r.bvid)&&bvids.get(r.bvid)!==JSON.stringify([r.group_key,s]))throw new Error('Video leakage');
    if(uploaders.has(r.group_key)&&uploaders.get(r.group_key)!==s)throw new Error('Uploader leakage');
    bvids.set(r.bvid,JSON.stringify([r.group_key,s]));uploaders.set(r.group_key,s);r.split=s;
  }
  for(const row of parse(await readFile(predPath,'utf8'))){
    if(row.split!==split||preds.has(key(row)))throw new Error('Prediction split mismatch or duplicate');
    preds.set(key(row),row);
  }
  const raw=await readFile(linearPath);
  if(raw.length!==4*(DIM*3+3))throw new Error('Invalid linear weights');
  const weights=Float32Array.from({length:DIM*3},(_,i)=>raw.readFloatLE(i*4));
  const bias=Float32Array.from({length:3},(_,i)=>raw.readFloatLE((weights.length+i)*4));
  const totals={},groups={},counts={parts:0,fullyReviewedParts:0,windows:0},videos=new Set(),creators=new Set();
  for(const record of records.filter(r=>r.split===split)){
    const row=preds.get(key(record));if(!row)throw new Error('Missing video prediction');
    preds.delete(key(record));
    counts.parts++;counts.fullyReviewedParts+=Number(record.reviewed_full_video===true);
    videos.add(record.bvid);creators.add(record.group_key);
    const cues=record.cues.map(c=>({...c,text:c.text.trim().slice(0,500)})).sort((a,b)=>a.start-b.start||a.end-b.end);
    const windows=createWindows(cues,record.duration);counts.windows+=windows.length;
    const methods={encoder:checkedProbabilities(row.windows,windows),
      linear:windows.map(w=>predictJS(features(w.text),{weights,bias})),
      rules:windows.map(w=>ruleBaseline(w.text))};
    for(const [name,probabilities] of Object.entries(methods)){
      const parts=scoreClasses(detectSegments(cues,windows,probabilities),record);
      totals[name]??={};groups[name]??={};
      for(const [label,result] of Object.entries(parts)){
        totals[name][label]??={};sum(totals[name][label],result);
        groups[name][label]??=Object.create(null);groups[name][label][record.group_key]??={};
        sum(groups[name][label][record.group_key],result);
      }
    }
  }
  if(preds.size||!counts.parts)throw new Error('Unmatched predictions or no selected video');
  for(const [name,classes] of Object.entries(totals))for(const [label,result] of Object.entries(classes)){
    const group=groups[name][label];
    classes[label]={...summarize(result),uploaderMacro:{
      precisionIoU05:macro(group,'precisionIoU05'),recallIoU05:macro(group,'recallIoU05'),
      reviewedKeepSpeechFraction:macro(group,'reviewedKeepSpeechFraction')}};
  }
  console.log(JSON.stringify({kind:expectedKind,split,thresholds:{start:.9,sustain:.6},...counts,
    videos:videos.size,uploaders:creators.size,totals,
    note:'Unknown time is not keep truth; category-specific keep includes other reviewed classes. Linear weights identified by supplied file; demo weights are synthetic.'},null,2));
}
if(process.argv[1]&&import.meta.url===pathToFileURL(process.argv[1]).href)await main();
