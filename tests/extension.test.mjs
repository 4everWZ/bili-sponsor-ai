import test from 'node:test';
import assert from 'node:assert/strict';
import {cp,mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {tmpdir} from 'node:os';
import {join,sep} from 'node:path';
import {pathToFileURL} from 'node:url';
import {md5Hex,extractWbiKeyFromUrl,buildWbiSignedQuery} from '../extension/wbi.mjs';
import {pageSnapshot,pageMetadata} from '../extension/page-bridge.mjs';
import {createExtensionAnalyzer,chromiumBridge} from '../extension/analyze.mjs';
import {BilibiliSubtitleProvider} from '../src/provider.mjs';
import {DetectionController} from '../src/controller.mjs';
import {DIM,features,predictJS} from '../src/features.mjs';
import {writeInferenceIdentity} from '../scripts/inference_identity.mjs';

const BVID='BV1Unit2Test';
const VIDEO={bvid:BVID,cid:'444',part:2,duration:600};
const METADATA={bvid:BVID,cid:'444',subtitles:[{lan:'ai-zh',id:'track-1',subtitle_url:'https://aisubtitle.hdslb.com/fixture.json'}]};
const KEYS={imgUrl:'https://i0.hdslb.com/bfs/wbi/0123456789abcdef0123456789abcdef.png',subUrl:'https://i0.hdslb.com/bfs/wbi/fedcba9876543210fedcba9876543210.png'};
const fixtureLocation=()=>new URL('https://www.bilibili.com/video/'+BVID+'/?p=2');

test('GPL WBI helpers produce the RFC digest and deterministic correctly bound query',()=>{
  for(const s of ['', 'abc', '中文字幕🙂']){
    assert.equal(md5Hex(s),createHash('md5').update(s).digest('hex'));
  }
  const imgKey=extractWbiKeyFromUrl(KEYS.imgUrl),subKey=extractWbiKeyFromUrl(KEYS.subUrl);
  const query=buildWbiSignedQuery({bvid:BVID,cid:'444'},imgKey,subKey,1700000000);
  assert.equal(query,'bvid='+BVID+'&cid=444&wts=1700000000&w_rid='+createHash('md5').update('bvid='+BVID+'&cid=444&wts=1700000000'+[46,47,18,2,53,8,23,32,15,50,10,31,58,3,45,35,27,43,5,49,33,9,42,19,29,28,14,39,12,38,41,13].map(i=>(imgKey+subKey)[i]).join('')).digest('hex'));
});
test('page bridge requires current ordinary video and exact part identity',()=>{
  const old={window:globalThis.window,location:globalThis.location,document:globalThis.document};
  try{
    globalThis.location=fixtureLocation();
    globalThis.window={player:{getManifest:()=>({bvid:BVID,cid:'444',p:2})},__INITIAL_STATE__:{videoData:{bvid:BVID,pages:[{page:1,cid:333,duration:90},{page:2,cid:444,duration:600}]}}};
    globalThis.document={querySelector:()=>({duration:600})};
    assert.deepEqual(pageSnapshot().video,VIDEO);
    window.player.getManifest=()=>({bvid:BVID,cid:'333',p:1});
    assert.equal(pageSnapshot().status,'identity-mismatch');
    window.player.getManifest=()=>({bvid:'BV1OtherTest',cid:'444',p:2});
    assert.equal(pageSnapshot().status,'identity-mismatch');
    globalThis.location=new URL('https://example.com/video/'+BVID);
    assert.equal(pageSnapshot().status,'unsupported-page');
  }finally{for(const [k,v]of Object.entries(old))if(v===undefined)delete globalThis[k];else globalThis[k]=v;}
});
test('page metadata strips unrelated account fields and stops on 412',async()=>{
  const previousLocation=globalThis.location,previousFetch=globalThis.fetch;
  globalThis.location=fixtureLocation();let calls=0;
  try{
    globalThis.fetch=async(url,options)=>{
      calls++;assert.equal(options.credentials,'include');assert.equal(options.redirect,'error');
      assert.equal(url,'https://api.bilibili.com/x/web-interface/nav');
      return new Response(JSON.stringify({code:0,data:{wbi_img:{img_url:KEYS.imgUrl,sub_url:KEYS.subUrl},sensitive:'NOT_EXPOSED'}}));
    };
    assert.deepEqual(await pageMetadata('nav',VIDEO),{status:'ready',...KEYS});
    globalThis.fetch=async()=>{calls++;return new Response('',{status:412});};
    const query=buildWbiSignedQuery({bvid:BVID,cid:VIDEO.cid},extractWbiKeyFromUrl(KEYS.imgUrl),extractWbiKeyFromUrl(KEYS.subUrl));
    assert.deepEqual(await pageMetadata('player',VIDEO,query),{status:'access-unavailable',http:412});
    assert.equal(calls,2);
    assert.equal((await pageMetadata('player',VIDEO,'bvid='+BVID+'&cid=666&wts=1700000000&w_rid='+'a'.repeat(32))).status,'request-error');
    assert.equal(calls,2);
  }finally{globalThis.fetch=previousFetch;if(previousLocation===undefined)delete globalThis.location;else globalThis.location=previousLocation;}
});
test('same-video result cache avoids subtitle re-download after authorized track validation',async()=>{
  const calls=[];const provider=new BilibiliSubtitleProvider(async()=>{calls.push('cdn');return {body:[]};});
  const bridge={snapshot:async()=>({status:'ready',video:VIDEO,metadata:METADATA}),metadata:async()=>{throw new Error('unexpected API request');},paint:async(_id,_video,result)=>{calls.push('paint');assert.equal(result.segments[0].action,'mark');return {status:'rendered',candidateCount:1};}};
  const controller={cancel(){},async cached(_v,track,engine){assert.equal(track,'track-1');assert.equal(engine,'js');return {status:'cached',segments:[{start:5,end:10,label:'sponsor',confidence:.97}],metrics:{}};},async detect(){throw new Error('cached job must not run');}};
  const a=createExtensionAnalyzer({bridge,provider,controller});
  assert.equal((await a.analyze(7)).status,'cached');assert.deepEqual(calls,['paint']);
});
test('actual analyzer cache follows shipped artifact A → different B → unchanged B',async()=>{
  const temporary=await mkdtemp(join(tmpdir(),'bili-cache-identity-'));
  const root=pathToFileURL(temporary+sep);
  try{
    await cp(new URL('../src/',import.meta.url),new URL('src/',root),{recursive:true});
    await cp(new URL('../extension/',import.meta.url),new URL('extension/',root),{recursive:true});
    await mkdir(new URL('public/model/',root),{recursive:true});
    const modelPath=new URL('public/model/linear.bin',root);
    const modelA=await readFile(new URL('../public/model/linear.bin',import.meta.url));
    await writeFile(modelPath,modelA);
    const identityA=await writeInferenceIdentity(root,'extension');
    const fixture=JSON.parse(await readFile(new URL('../public/fixtures/demo.json',import.meta.url),'utf8'));
    const cacheData=new Map(),cache={read:async key=>cacheData.get(key),write:async(key,value)=>cacheData.set(key,value)};
    const calls={cdn:0,A:0,B:0};
    const provider=new BilibiliSubtitleProvider(async()=>{calls.cdn++;return {body:fixture.body};});
    const bridge={snapshot:async()=>({status:'ready',video:VIDEO,metadata:METADATA}),
      paint:async(_id,_video,result)=>{assert.ok(result.segments.every(s=>s.action==='mark'&&!s.eligibleForSkip));return {status:'rendered',candidateCount:result.segments.length};}};
    function analyzer(raw,identity,name){
      // The same direct-JS feature/classifier functions as the shipped worker;
      // only its message transport is controlled by the test.
      const model={weights:Float32Array.from({length:DIM*3},(_,i)=>raw.readFloatLE(i*4)),
        bias:Float32Array.from({length:3},(_,i)=>raw.readFloatLE((DIM*3+i)*4))};
      const controller=new DetectionController(()=>({
        postMessage({engine,texts}){assert.equal(engine,'js');calls[name]++;
          const probabilities=texts.map(text=>predictJS(features(text),model));
          queueMicrotask(()=>this.onmessage({data:{probabilities,metrics:{}}}));},
        terminate(){},
      }),cache,()=>identity);
      return createExtensionAnalyzer({bridge,provider,controller});
    }
    const first=await analyzer(modelA,identityA,'A').analyze(7);
    assert.equal(first.status,'ready');assert.equal(first.rendered,3);
    assert.equal((await analyzer(modelA,identityA,'A').analyze(7)).status,'cached');
    assert.deepEqual(calls,{cdn:1,A:1,B:0});

    // An all-organic classifier of identical shape, in a disposable artifact only.
    const modelB=Buffer.alloc(modelA.length);
    modelB.writeFloatLE(12,(DIM*3+2)*4);
    await writeFile(modelPath,modelB);
    const identityB=await writeInferenceIdentity(root,'extension');
    assert.notEqual(identityB,identityA);
    assert.equal(await writeInferenceIdentity(root,'extension'),identityB);
    const replaced=await analyzer(modelB,identityB,'B').analyze(7);
    assert.equal(replaced.status,'ready');assert.equal(replaced.rendered,0);
    const warm=await analyzer(modelB,identityB,'B').analyze(7);
    assert.equal(warm.status,'cached');assert.equal(warm.rendered,0);
    assert.deepEqual(calls,{cdn:2,A:1,B:1});assert.equal(cacheData.size,2);

    // A missing identity cannot hit an unrelated old result or write an ambiguous key.
    assert.equal((await analyzer(modelB,null,'B').analyze(7)).status,'ready');
    assert.deepEqual(calls,{cdn:3,A:1,B:2});assert.equal(cacheData.size,2);
  }finally{await rm(temporary,{recursive:true,force:true});}
});
test('signed player fallback → subtitle-only local JS worker → mark-only paint',async()=>{
  const calls=[];
  const bridge={snapshot:async()=>({status:'ready',video:VIDEO,metadata:{...METADATA,subtitles:[]}}),
    metadata:async(_id,kind,video,query)=>{calls.push(kind);assert.deepEqual(video,VIDEO);if(kind==='nav')return {status:'ready',...KEYS};assert.match(query,/cid=444/);assert.match(query,/w_rid=[a-f0-9]{32}/);return {status:'ready',metadata:METADATA};},
    paint:async(_id,_video,result)=>{calls.push('paint');assert.equal(result.segments[0].eligibleForSkip,false);assert.equal(result.segments[0].action,'mark');assert.equal(result.cues,undefined);return {status:'rendered',candidateCount:1};}};
  const provider=new BilibiliSubtitleProvider(async(url,options)=>{calls.push('cdn');assert.equal(options.credentials,'omit');assert.equal(url,METADATA.subtitles[0].subtitle_url);return {body:[{from:0,to:4,content:'赞助'}]};});
  const controller={cancel(){},async cached(){return null;},async detect(video,cues,track,engine){calls.push('worker');assert.equal(engine,'js');assert.equal(track,'track-1');assert.equal(cues.length,1);return {status:'ready',engine:'js',segments:[{start:0,end:4,label:'sponsor',confidence:.95}],metrics:{}};}};
  const a=createExtensionAnalyzer({bridge,provider,controller});
  const out=await a.analyze(7);assert.equal(out.rendered,1);assert.deepEqual(calls,['nav','player','cdn','worker','paint']);
});
test('access-controlled or stale subtitles cannot start worker or paint mismatched video',async()=>{
  let n=0;const bridge={snapshot:async()=>({status:'ready',video:VIDEO,metadata:{...METADATA,subtitles:[]}}),metadata:async()=>({status:'access-unavailable'}),paint:async(_id,_video,result)=>{n++;assert.equal(result.status,'access-unavailable');return {status:'rendered',candidateCount:0};}};
  const badProvider={load(){throw new Error('must not fetch')},inspect(){throw new Error('must not inspect')}};
  const badController={cancel(){},detect(){throw new Error('must not infer')}};
  const a=createExtensionAnalyzer({bridge,provider:badProvider,controller:badController});
  assert.equal((await a.analyze(7)).status,'access-unavailable');assert.equal(n,1);
  let snapshotCount=0;
  const staleBridge={...bridge,snapshot:async()=>({status:'ready',video:{...VIDEO,cid:++snapshotCount===1?'444':'555'},metadata:{...METADATA,subtitles:[]}})};
  const b=createExtensionAnalyzer({bridge:staleBridge,provider:badProvider,controller:badController});
  assert.equal((await b.analyze(7)).status,'identity-mismatch');assert.equal(n,1);
});
test('Chrome scripting bridge uses exact requested active tab and correct worlds',async()=>{
  const calls=[];const b=chromiumBridge({async executeScript(request){calls.push(request);return [{result:{status:'ready'}}];}});
  await b.snapshot(7);await b.metadata(7,'nav',VIDEO);await b.paint(7,VIDEO,{segments:[]});
  assert.deepEqual(calls.map(x=>[x.target.tabId,x.world]),[[7,'MAIN'],[7,'MAIN'],[7,'ISOLATED']]);
});
test('production manifest limits activation and hosts; no credentials/persistent injection/remote model',async()=>{
  const m=JSON.parse(await readFile(new URL('../extension/manifest.json',import.meta.url),'utf8'));
  assert.deepEqual(m.permissions,['activeTab','scripting']);
  assert.equal(m.content_scripts,undefined);assert.equal(m.background,undefined);assert.equal(m.web_accessible_resources,undefined);
  assert.ok(m.host_permissions.every(x=>/^https:\/\/(aisubtitle|i[012]|s1)\.hdslb\.com\/\*$/.test(x)));
  assert.equal(m.action.default_popup,'extension/popup.html');assert.match(m.content_security_policy.extension_pages,/script-src 'self'/);
});
