// Score the frozen 413-program evaluation-only development cohort. No training.
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {features,predictJS,DIM,ruleBaseline} from '../src/features.mjs';
import {parseTranscript,createWindows} from '../src/transcript.mjs';
import {detectSegments} from '../src/segments.mjs';
import {score} from './evaluation_metrics.mjs';

const [input,predictionsPath]=process.argv.slice(2);
if(!input||!predictionsPath)throw Error('usage: node scripts/score_expanded_development.mjs data/expanded-development.jsonl data/expanded-fp16-predictions.jsonl');
const rows=async path=>(await readFile(path,'utf8')).split(/\r?\n/).filter(Boolean).map(JSON.parse);
const hash=data=>createHash('sha256').update(data).digest('hex');
const data=await rows(input),pred=await rows(predictionsPath);
const key=r=>JSON.stringify([r.bvid,String(r.cid)]);
assert.equal(data.length,413);assert.equal(pred.length,413);
const external=new Map(pred.map(x=>[key(x),x.segments]));assert.equal(external.size,413);
assert.equal(new Set(data.map(key)).size,413);
const groups=new Set(data.map(x=>x.creatorGroup));assert.equal(groups.size,219);
const representatives=data.filter(x=>x.creatorRepresentative);assert.equal(representatives.length,219);assert.equal(new Set(representatives.map(x=>x.creatorGroup)).size,219);
assert.ok(data.every(x=>x.scope==='public evaluation only; never train'));
const w=await readFile(new URL('../public/model/linear.bin',import.meta.url));
assert.equal(w.length,4*(DIM*3+3));
const model={weights:Float32Array.from({length:DIM*3},(_,i)=>w.readFloatLE(i*4)),bias:Float32Array.from({length:3},(_,i)=>w.readFloatLE((DIM*3+i)*4))};
const names=['learned','rules','mmbertFp16'];
const aggregate=Object.fromEntries(['all','creatorRepresentatives','humanReferenceOverlap','nonHumanReferenceOverlap','old351','extra300'].map(k=>[k,{videos:0,referenceSkipSegments:0,engines:Object.fromEntries(names.map(n=>[n,{}]))}]));
const cluster=new Map();
function accumulate(to,from){for(const [k,v] of Object.entries(from))to[k]=(to[k]??0)+v;}
function summarize(t){
 const div=(x,y)=>y?x/y:null;
 return {...t,endpointAgreementRecall:div(t.matchedEndpoint5s,t.referenceSkipSegments),iou05AgreementRecall:div(t.matchedIoU05,t.referenceSkipSegments),
 endpointAgreementPerMark:div(t.matchedEndpoint5s,t.predicted),iou05AgreementPerMark:div(t.matchedIoU05,t.predicted),
 reviewedSkipSpeechCoverage:div(t.coveredSkipSpeechSeconds,t.reviewedSkipSpeechSeconds),reviewedKeepSpeechMarkedFraction:div(t.coveredKeepSpeechSeconds,t.reviewedKeepSpeechSeconds),
 meanBoundaryAbsErrorSeconds:div(t.boundaryAbsErrorSum,t.matchedIoU05)};
}
let totalCues=0,totalWindows=0,totalDuration=0,withReference=0,uncertain=0;
for(const r of data){
 const cues=parseTranscript({body:r.subtitles},r.duration,'benchmark');assert.ok(cues.length);
 const windows=createWindows(cues,r.duration);
 totalCues+=cues.length;totalWindows+=windows.length;totalDuration+=r.duration;withReference+=r.skip.length?1:0;uncertain+=r.uncertainSegments;
 const baselines={learned:detectSegments(cues,windows,windows.map(x=>predictJS(features(x.text),model))),
 rules:detectSegments(cues,windows,windows.map(x=>ruleBaseline(x.text))),mmbertFp16:external.get(key(r))};
 assert.ok(Array.isArray(baselines.mmbertFp16)&&baselines.mmbertFp16.every(x=>Number.isFinite(x.start)&&Number.isFinite(x.end)&&x.start>=0&&x.end>x.start&&x.end<=r.duration+1&&x.label==='sponsor'));
 const subsets=['all',r.cohort,r.humanOverlap?'humanReferenceOverlap':'nonHumanReferenceOverlap',...(r.creatorRepresentative?['creatorRepresentatives']:[])];
 for(const subset of subsets){aggregate[subset].videos++;aggregate[subset].referenceSkipSegments+=r.skip.length;}
 if(!cluster.has(r.creatorGroup))cluster.set(r.creatorGroup,Object.fromEntries(names.map(n=>[n,{}])));
 for(const n of names){const s=score(baselines[n],r.skip,r.keep,cues);for(const subset of subsets)accumulate(aggregate[subset].engines[n],s);accumulate(cluster.get(r.creatorGroup)[n],s);}
}
for(const s of Object.values(aggregate))for(const n of names)s.engines[n]=summarize(s.engines[n]);
const avg=values=>values.length?values.reduce((s,x)=>s+x,0)/values.length:null;
const creatorMacro={};
for(const n of names){
 const group=[...cluster.values()].map(x=>summarize(x[n]));
 const summarizeMetric=name=>{const vals=group.map(x=>x[name]).filter(x=>x!==null);return {mean:avg(vals),creatorCount:vals.length};};
 creatorMacro[n]={iou05AgreementRecall:summarizeMetric('iou05AgreementRecall'),iou05AgreementPerMark:summarizeMetric('iou05AgreementPerMark'),
 endpointAgreementRecall:summarizeMetric('endpointAgreementRecall'),reviewedSkipSpeechCoverage:summarizeMetric('reviewedSkipSpeechCoverage'),
 reviewedKeepSpeechMarkedFraction:summarizeMetric('reviewedKeepSpeechMarkedFraction')};
}
console.log(JSON.stringify({scope:'frozen 413 development videos, 219 creators, 25 validation videos excluded; evaluation only; no fitted weights',
 sourceRevision:'2d9bc2d0aab40b140617f98a53c8b195c49bd843',modelRevision:'18597e002f6ff5044cd7a03badc36d1db215e258',
 representativeSeed:'bili-sponsor-ai-creator-representative-2026-12-25',syntheticModelSha256:hash(w),
 videos:data.length,creators:groups.size,videosWithReviewedSkip:withReference,uncertainSegments:uncertain,totalCues,totalWindows,totalDuration,
 metrics:'Same high-confidence partial-review scoring used in prior development/validation; raw subtitle gaps remain unknown; both local ad classes combined',
 aggregate,creatorMacro},null,2));
