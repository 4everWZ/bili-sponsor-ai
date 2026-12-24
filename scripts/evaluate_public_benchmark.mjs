// Frozen, source-author-declared evaluation archive. Reads local files only;
// never downloads captions, fits weights, emits per-video IDs/text, or writes assets.
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {resolve,sep} from 'node:path';
import {execFileSync} from 'node:child_process';
import assert from 'node:assert/strict';
import {features,predictJS,DIM,ruleBaseline} from '../src/features.mjs';
import {parseTranscript,createWindows} from '../src/transcript.mjs';
import {detectSegments} from '../src/segments.mjs';
import {covered,score} from './evaluation_metrics.mjs';

const root=resolve(process.argv[2]??'data/bilismartskip-eval');
const revision='2d9bc2d0aab40b140617f98a53c8b195c49bd843';
const manifestName='eval/benchmarks/content-438-v1/manifest.json';
const manifestDigest='9293860c178d883a8a809e21829a24c366b013cd89a4a88b01ca1dd1a27b074a';
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const read=async(name,digest)=>{
  const path=resolve(root,name);assert.ok(path.startsWith(root+sep),'invalid source path');
  const bytes=await readFile(path);if(digest)assert.equal(hash(bytes),digest,'frozen evaluation source changed');
  return JSON.parse(bytes);
};
assert.equal(execFileSync('git',['-C',root,'rev-parse','HEAD'],{encoding:'utf8'}).trim(),revision,'unexpected benchmark revision');
const manifest=await read(manifestName,manifestDigest);
const mode=process.argv[3]??'validation';
assert.ok(['validation','development-diagnostic'].includes(mode),'choose validation or development-diagnostic');
const diagnostic=mode==='development-diagnostic',seed='bili-sponsor-ai-development-diagnostic:2026-12-24';
const development=manifest.records.filter(x=>x.split==='development'),validation=manifest.records.filter(x=>x.split==='validation');
const rank=item=>hash(Buffer.from(seed+'\0'+item.bvid));
const data=diagnostic?development.filter(x=>x.cohort==='extra300').sort((a,b)=>rank(a).localeCompare(rank(b))).slice(0,30):validation;
assert.equal(data.length,diagnostic?30:25);
const authors=new Set(data.map(r=>r.author)),otherAuthors=new Set((diagnostic?validation:development).map(r=>r.author));
assert.ok([...authors].every(a=>!otherAuthors.has(a)),'creator split leakage');
const human=await read('eval/labels/human/review-2026-10-04-v3.json',manifest.inputs[2].humanSourceSha256);
const corrections=await read('eval/benchmarks/content-438-v1/user-decision-overrides.json',manifest.inputs[2].correctionsSha256);
assert.ok(!data.some(r=>corrections.decisions.some(x=>x.bvid===r.bvid)),'source corrections require explicit application');
const raw=await readFile(new URL('../public/model/linear.bin',import.meta.url));
assert.equal(raw.length,4*(DIM*3+3));
const model={weights:Float32Array.from({length:DIM*3},(_,i)=>raw.readFloatLE(i*4)),bias:Float32Array.from({length:3},(_,i)=>raw.readFloatLE((DIM*3+i)*4))};
// Development diagnostics discriminate emission failure from temporal gates.
// Never use these measurements for fitting or threshold adjustment on the holdout.
function emissionDiagnostics(cues,windows,probabilities,truth,keep){
  const counts={},support=cues.map(()=>({p:[0,0],n:0,support:[0,0],high:false}));
  for(const [i,w] of windows.entries()){
    const p=probabilities[i],k=p[0]>p[1]?0:1,q=p[k],dominant=q>p[2]&&q>p[1-k];
    const duration=w.end-w.start,category=covered([w],truth)>=.8*duration?'reviewedSkipWindow':covered([w],keep)>=.8*duration?'reviewedKeepWindow':'mixedOrUnknownWindow';
    const c=counts[category]??={windows:0,adDominant:0,sustainDominant:0,startDominant:0,adScoreSum:0,maxAdScore:0};
    c.windows++;c.adScoreSum+=q;c.maxAdScore=Math.max(c.maxAdScore,q);
    c.adDominant+=dominant?1:0;c.sustainDominant+=dominant&&q>=.6?1:0;c.startDominant+=dominant&&q>=.9?1:0;
    for(const ci of w.indices){
      const e=support[ci];e.n++;
      for(let label=0;label<2;label++){
        e.p[label]+=p[label];
        if(p[label]>=.6&&p[label]>p[2]&&p[label]>p[1-label])e.support[label]++;
      }
      e.high||=dominant&&q>=.9;
    }
  }
  const cueCounts={totalCues:cues.length,cuesTouchedByStartWindow:0,cuesWithTwoSustainWindows:0,cuesPassingStartAndSupport:0};
  for(const e of support){
    const p=e.p.map(v=>e.n?v/e.n:0),best=p[0]>p[1]?0:p[1]>p[0]?1:-1;
    cueCounts.cuesTouchedByStartWindow+=e.high?1:0;
    if(best>=0&&e.support[best]>=2&&p[best]>=.6){
      cueCounts.cuesWithTwoSustainWindows++;
      if(p[best]>=.9)cueCounts.cuesPassingStartAndSupport++;
    }
  }
  return {...counts,cueCounts};
}
function addDiagnostics(target,d){
  for(const [group,values] of Object.entries(d)){
    const totals=target[group]??={};
    for(const [key,value] of Object.entries(values))totals[key]=key==='maxAdScore'?Math.max(totals[key]??0,value):(totals[key]??0)+value;
  }
}
const diagnostics={learned:{},rules:{}};
const totals={learned:{},rules:{}};
const priorFile=process.env.PRIOR_PREDICTIONS;
const prior=new Map();
if(priorFile){
  assert.ok(diagnostic,'external prior is only evaluated on development in this run');
  for(const record of (await readFile(priorFile,'utf8')).split(/\r?\n/).filter(Boolean).map(JSON.parse)){
    const key=JSON.stringify([record.bvid,String(record.cid)]);
    assert.ok(!prior.has(key)&&Array.isArray(record.segments),'invalid external prediction row');
    prior.set(key,record.segments);
  }
  assert.equal(prior.size,data.length);
  totals.mmbertPrior={};
}
let totalCues=0,totalWindows=0,totalDuration=0,positive=0,uncertain=0,sampledFrameReview=0,humanCount=0;
const reviewModalities={};
for(const item of data){
  const wrapper=await read(item.recordFile,item.recordSha256),tr=await read(item.transcriptFile,item.transcriptSha256),review=wrapper.record;
  for(const x of [review,tr]){
    assert.equal(x.bvid,item.bvid);assert.equal(String(x.cid),String(item.cid));assert.equal(x.duration,item.duration);
  }
  assert.equal(review.reviewStatus,'reviewed');assert.ok(review.fullTranscriptRead);
  assert.equal(wrapper.algorithmPredictionsSeen,false);
  assert.equal(wrapper.communityAdLabelsSeen,false);
  assert.equal(wrapper.danmakuJumpTimesSeen,false);
  assert.equal(review.readCoverage.subtitleRows,tr.subtitles.length);
  assert.ok(review.readCoverage.allRowsRead);
  const cues=parseTranscript({body:tr.subtitles},item.duration,'benchmark');
  assert.ok(cues.length>0);
  const windows=createWindows(cues,item.duration);
  const truth=review.segments.filter(s=>s.confidence==='high'&&s.skipDecision==='skip');
  const keep=[...review.normalSpeechRanges,...review.segments.filter(s=>s.confidence==='high'&&s.skipDecision==='keep')];
  assert.ok(covered(truth,keep)<1e-8,'conflicting reference ranges');
  totalDuration+=item.duration;totalCues+=cues.length;totalWindows+=windows.length;positive+=truth.length?1:0;uncertain+=item.uncertainSegments;
  reviewModalities[wrapper.modality]=(reviewModalities[wrapper.modality]??0)+1;
  sampledFrameReview+=wrapper.modality.includes('frames')?1:0;
  humanCount+=human.records.some(h=>h.bvid===item.bvid&&String(h.cid)===String(item.cid))?1:0;
  const learned=windows.map(w=>predictJS(features(w.text),model)),rules=windows.map(w=>ruleBaseline(w.text));
  const predictions=[];
  for(const [name,prediction] of Object.entries({learned,rules})){
    // The archived reference indicates skip/keep, not paid versus self-promotion.
    // Count both candidate classes as a positive, with the frozen default thresholds.
    if(diagnostic)addDiagnostics(diagnostics[name],emissionDiagnostics(cues,windows,prediction,truth,keep));
    predictions.push([name,detectSegments(cues,windows,prediction)]);
  }
  if(priorFile){
    const segments=prior.get(JSON.stringify([item.bvid,String(item.cid)]));
    assert.ok(segments&&segments.every(x=>Number.isFinite(x.start)&&Number.isFinite(x.end)&&x.start>=0&&x.end>x.start&&x.end<=item.duration&&x.label==='sponsor'),'missing or invalid external predictions');
    predictions.push(['mmbertPrior',segments]);
  }
  for(const [name,segments] of predictions){
    const s=score(segments,truth,keep,cues);
    for(const [k,v] of Object.entries(s))totals[name][k]=(totals[name][k]??0)+v;
  }
}
for(const v of Object.values(totals)){
  v.endpointAgreementRecall=v.referenceSkipSegments?v.matchedEndpoint5s/v.referenceSkipSegments:null;
  v.iou05AgreementRecall=v.referenceSkipSegments?v.matchedIoU05/v.referenceSkipSegments:null;
  v.endpointAgreementPerMark=v.predicted?v.matchedEndpoint5s/v.predicted:null;
  v.iou05AgreementPerMark=v.predicted?v.matchedIoU05/v.predicted:null;
  v.reviewedSkipSpeechCoverage=v.reviewedSkipSpeechSeconds?v.coveredSkipSpeechSeconds/v.reviewedSkipSpeechSeconds:null;
  v.meanBoundaryAbsErrorSeconds=v.matchedIoU05?v.boundaryAbsErrorSum/v.matchedIoU05:null;
}
console.log(JSON.stringify({source:'https://github.com/wzy403/BiliSmartSkip/tree/2d9bc2d0aab40b140617f98a53c8b195c49bd843/eval/benchmarks/content-438-v1',
  sourceUse:'Public evaluation archive; evaluation only, no training or source redistribution',revision,manifestDigest,model:'demo-v1',modelSha256:hash(raw),
  split:diagnostic?'preselected 30-video extra300 development diagnostic':'frozen uploader-disjoint validation',...(diagnostic?{diagnosticSelectionSeed:seed,diagnosticPolicy:'Raw window interval >=80% high-confidence skip/keep; unchanged production thresholds; observations only',diagnostics}:{}),videos:data.length,uniqueCreators:authors.size,videosWithReviewedSkip:positive,
  humanReviewedVideos:humanCount,videosWithDeclaredSampledFrameReview:sampledFrameReview,reviewModalities,uncertainSegments:uncertain,totalDuration,totalCues,totalWindows,
  thresholds:{start:.9,sustain:.6,confirmation:2,minSeconds:3,maxGap:1},
  reference:'High-confidence skip/keep decisions from subtitle reviews, unknown subtitle gaps not counted as negative; candidate classes combined',totals},null,2));
