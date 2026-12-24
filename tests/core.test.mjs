import test from 'node:test';
import assert from 'node:assert/strict';
import {parseTranscript,createWindows,selectChineseTrack,cacheKey} from '../src/transcript.mjs';
import {detectSegments} from '../src/segments.mjs';
import {selectCandidates,runtimeSegments,isServerReportable} from '../src/upstream-adapter.mjs';
import {BilibiliSubtitleProvider} from '../src/provider.mjs';
import {DetectionController} from '../src/controller.mjs';
import {features,DIM,ruleBaseline} from '../src/features.mjs';

test('parse validates and sorts cues without losing timestamps',()=>{
  const cues=parseTranscript({body:[null,{from:4,to:5,content:' 字幕 '},{from:0,to:1,content:'首句'},{from:-1,to:1,content:'坏'},{from:3,to:4,content:' '},{from:7,to:8,content:'超时'},{from:5,to:5,content:'零时长'}]},7);
  assert.deepEqual(cues,[{start:0,end:1,text:'首句',source:'subtitle'},{start:4,end:5,text:'字幕',source:'subtitle'}]);
  assert.throws(()=>parseTranscript({body:[]},0));
});
test('no non-Chinese fallback, prefer native Mandarin track',()=>{
  assert.equal(selectChineseTrack([{lan:'en-US',subtitle_url:'x'}]),null);
  assert.equal(selectChineseTrack([{lan:'ai-zh',subtitle_url:'x'},{lan:'zh-Hans',subtitle_url:'y'}]).subtitle_url,'y');
});
test('cache separates parts, tracks, model and settings',()=>{
  const base={bvid:'BV',cid:'1',track:'t',version:'v1'};
  for(const change of [{cid:'2'},{bvid:'BV2'},{track:'other'},{version:'v2'}])assert.notEqual(cacheKey(base),cacheKey({...base,...change}));
});
test('window builder retains original cue indexes and times',()=>{
  const cues=parseTranscript({body:[{from:0,to:2,content:'甲'},{from:7,to:9,content:'乙'},{from:11,to:12,content:'丙'}]},15);
  const windows=createWindows(cues,15);
  assert.deepEqual(windows[0],{start:0,end:10,indices:[0,1],text:'甲 乙'});
  assert.ok(windows.every(w=>w.end<=15));
});
test('temporal detector closes when cue support disappears, no window-length inflation',()=>{
  const cues=[{start:1,end:3},{start:3,end:5},{start:6,end:8}];
  const windows=[{indices:[0,1]},{indices:[0,1]},{indices:[2]},{indices:[2]}];
  const pred=[[.98,.01,.01],[.99,.005,.005],[.02,.02,.96],[.01,.01,.98]];
  const s=detectSegments(cues,windows,pred);
  assert.equal(s.length,1);assert.deepEqual([s[0].start,s[0].end,s[0].label],[1,5,'sponsor']);
});
test('a lone high score or uncertain windows cannot start a segment',()=>{
  const cues=[{start:0,end:10}];assert.deepEqual(detectSegments(cues,[{indices:[0]}],[[.99,0,.01]]),[]);
  assert.deepEqual(detectSegments(cues,[{indices:[0]},{indices:[0]}],[[.7,0,.3],[.72,0,.28]]),[]);
});
test('AI candidates respect opt-in, existing community coverage, and source isolation',()=>{
  const segments=[{start:2,end:8,label:'sponsor'},{start:15,end:25,label:'selfpromo'}],existing=[{segment:[0,3],source:undefined}];
  assert.deepEqual(selectCandidates(segments,existing),[]);
  const c=selectCandidates(segments,existing,{enabled:true,autoSkipSponsor:true});
  assert.equal(c.length,1);assert.equal(c[0].label,'selfpromo');assert.equal(c[0].eligibleForSkip,false);
  assert.deepEqual(runtimeSegments(c,{cid:'1',duration:30,aiSource:4,skipAction:'skip'}),[]);
  const [s]=runtimeSegments([{...c[0],action:'skip',eligibleForSkip:true}],{cid:'1',duration:30,aiSource:4,skipAction:'skip'});
  assert.equal(s.source,4);assert.equal(isServerReportable(s,4),false);assert.equal(isServerReportable({source:undefined,UUID:'server'},4),true);
});
test('model feature normalization and independent rules',()=>{
  const v=features('本期视频由某品牌赞助播出');assert.equal(v.length,DIM);
  assert.ok(Math.abs(v.reduce((s,n)=>s+n*n,0)-1)<1e-5);
  assert.deepEqual(features('ＡＢＣ'),features('abc'));
  assert.deepEqual(ruleBaseline('感谢青树商城赞助我们'),[.97,.01,.02]);
  assert.deepEqual(ruleBaseline('感谢讨论赞助，我是自费购买'),[.05,.05,.9]);
});
test('provider receives only current video identity, explicit hosts; no login bypass',async()=>{
  let called=0;const p=new BilibiliSubtitleProvider(async(_url,options)=>{called++;assert.equal(options.credentials,'omit');return {body:[{from:1,to:2,content:'字幕'}]};});
  const video={bvid:'BV1',cid:'3',duration:10};
  assert.equal((await p.load(video,{bvid:'BV1',cid:'4'})).status,'identity-mismatch');
  assert.equal((await p.load(video,{...video,subtitles:[],need_login_subtitle:true})).status,'login-required');
  assert.equal((await p.load(video,{...video,subtitles:[{lan:'zh-Hans',subtitle_url:'https://evil.com/x'}]})).status,'unapproved-origin');
  assert.equal(called,0);
  const r=await p.load(video,{...video,subtitles:[{lan:'zh-Hans',id:7,subtitle_url:'//aisubtitle.hdslb.com/s.json'}]});
  assert.equal(r.status,'ready');assert.equal(r.track,'7');assert.equal(called,1);
});
test('controller cancels stale worker on CID switch even if old result arrives',async()=>{
  const workers=[];const cache={read:async()=>null,write:async()=>{}};
  const c=new DetectionController(()=>{const w={postMessage(){},terminate(){this.killed=true;}};workers.push(w);return w;},cache);
  const cues=[{start:0,end:10,text:'赞助'}],video={bvid:'BV1',cid:'1',duration:10};
  const first=c.detect(video,cues,'x','rules',{benchmark:true});
  const second=c.detect({...video,cid:'2'},cues,'x','rules',{benchmark:true});
  assert.equal((await first).status,'cancelled');assert.equal(workers[0].killed,true);
  workers[0].onmessage({data:{probabilities:Array(4).fill([1,0,0]),metrics:{}}});
  workers[1].onmessage({data:{probabilities:Array(4).fill([0,0,1]),metrics:{}}});
  assert.deepEqual((await second).segments,[]);
});
