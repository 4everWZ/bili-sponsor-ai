// Actual MV3 extension integration test using Chromium's official browser-level
// DevTools install API and a disposable profile. All HTTP(S) requests from the
// fixture and extension pages are intercepted; no request reaches live Bilibili.
import assert from 'node:assert/strict';
import {cp,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve,sep} from 'node:path';
import {pathToFileURL} from 'node:url';
import puppeteer from 'puppeteer-core';
import {inferenceIdentity} from './inference_identity.mjs';

const EXT=resolve('dist/extension');
const BVID='BV1Unit2Test',CID='444';
const URL='https://www.bilibili.com/video/'+BVID+'/';
const CDN='https://aisubtitle.hdslb.com/fixture.json';
const KEYS={img_url:'https://i0.hdslb.com/bfs/wbi/0123456789abcdef0123456789abcdef.png',sub_url:'https://i0.hdslb.com/bfs/wbi/fedcba9876543210fedcba9876543210.png'};
const HTML=`<!doctype html><meta charset="utf-8"><title>Isolated fixture, not a live video</title>
<div id="bilibili-player" style="width:640px;height:160px;background:#d7dfe5"><video></video></div>
<script>
window.player={getManifest:()=>({bvid:'${BVID}',cid:'${CID}',p:1})};
window.__INITIAL_STATE__={videoData:{bvid:'${BVID}',pages:[{page:1,cid:${CID},duration:600}]}};
window.__seekWrites=0;
Object.defineProperty(document.querySelector('video'),'currentTime',{get:()=>0,set:()=>window.__seekWrites++});
</script>`;
const fixture=JSON.parse(await readFile('public/fixtures/demo.json','utf8'));
const production=JSON.parse(await readFile(join(EXT,'manifest.json'),'utf8'));
const artifact=JSON.parse(await readFile(join(EXT,'public/model/inference-identity.json'),'utf8'));
assert.equal(artifact.identity,await inferenceIdentity(pathToFileURL(EXT+sep),'extension'));
assert.deepEqual(production.permissions,['activeTab','scripting']);
assert.ok(!production.host_permissions.some(host=>host.includes('www.bilibili.com')));
const state={mode:'ready',nav:0,player:0,cdn:0},errors=[];
const tmp=await mkdtemp(join(tmpdir(),'bili-extension-browser-'));
const extension=join(tmp,'extension');
let browser;
try {
  await cp(EXT,extension,{recursive:true});
  // This test copy alone allows automated direct popup analysis; the package
  // uses activeTab and requires a human toolbar gesture.
  await writeFile(join(extension,'manifest.json'),JSON.stringify({...production,host_permissions:[...production.host_permissions,'https://www.bilibili.com/*']}));
  assert.ok(process.env.CHROME_BIN,'Set CHROME_BIN to the installed Chrome for Testing binary.');
  browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN,headless:process.env.EXTENSION_TEST_HEADED!=='1',userDataDir:join(tmp,'profile'),pipe:true,enableExtensions:true,args:['--enable-unsafe-extension-debugging','--no-sandbox']});
  // https://pptr.dev/guides/chrome-extensions
  const installed=await browser.installExtension(extension);
  const id=typeof installed==='string'?installed:installed.id;
  assert.match(id,/^[a-p]{32}$/);
  console.log('Installed real extension:',id,'browser:',await browser.version());
  async function attachRoutes(page){
    page.on('pageerror',error=>errors.push(String(error)));
    await page.setRequestInterception(true);
    page.on('request',async req=>{
      try {
        const u=new globalThis.URL(req.url()),cors={'access-control-allow-origin':'https://www.bilibili.com','access-control-allow-credentials':'true'};
        const respond=(json,headers=cors)=>req.respond({status:200,contentType:'application/json',headers,body:JSON.stringify(json)});
        if(req.url().startsWith(URL))return await req.respond({status:200,contentType:'text/html',body:HTML});
        if(u.origin==='https://api.bilibili.com'&&u.pathname==='/x/web-interface/nav'){
          state.nav++;
          if(state.mode==='blocked')return await req.respond({status:412,headers:cors,body:'blocked'});
          return await respond({code:0,data:{wbi_img:KEYS}});
        }
        if(u.origin==='https://api.bilibili.com'&&u.pathname==='/x/player/wbi/v2'){
          state.player++;
          assert.equal(u.searchParams.get('bvid'),BVID);assert.equal(u.searchParams.get('cid'),CID);
          assert.equal(u.searchParams.get('w_rid').length,32);
          const tracks=state.mode==='login'?[]:[{lan:'ai-zh',id_str:'fixture-track',subtitle_url:CDN}];
          return await respond({code:0,data:{bvid:BVID,cid:CID,need_login_subtitle:state.mode==='login',subtitle:{subtitles:tracks}}});
        }
        if(req.url()===CDN){
          state.cdn++;
          return await respond({body:fixture.body},{'access-control-allow-origin':'*'});
        }
        if(['https:','http:'].includes(u.protocol))return await req.abort();
        return await req.continue();
      }catch(error){errors.push(String(error));if(!req.isInterceptResolutionHandled())await req.abort();}
    });
  }
  const page=await browser.newPage();
  await attachRoutes(page);await page.goto(URL,{waitUntil:'load'});
  const pop=await browser.newPage();
  await attachRoutes(pop);await pop.goto('chrome-extension://'+id+'/extension/popup.html',{waitUntil:'load'});
  assert.equal(await pop.$eval('#analyze',el=>el.textContent.trim()),'分析当前 B 站视频');
  assert.equal(await pop.evaluate(()=>chrome.runtime.id),id);
  const run=()=>pop.evaluate(async url=>{
    const tabs=await chrome.tabs.query({url:url+'*'});
    if(tabs.length!==1)throw Error('fixture tab ambiguous');
    const m=await import(chrome.runtime.getURL('extension/analyze.mjs'));
    return await m.createExtensionAnalyzer().analyze(tabs[0].id);
  },URL);
  const panelStatus=status=>page.waitForFunction(s=>document.querySelector('#bili-sponsor-ai-marker-panel')?.dataset.status===s,{timeout:5000},status);
  const result=await run();
  console.log('First analysis result:',JSON.stringify({status:result.status,rendered:result.rendered,requests:state,errors}));
  assert.equal(result.status,'ready',JSON.stringify(result));assert.equal(result.rendered,3);
  assert.deepEqual(result.segments.map(x=>[x.label,x.start,x.end]),[['sponsor',102.5,130],['selfpromo',302.5,325],['sponsor',480,510]]);
  await panelStatus('ready');
  assert.equal(await page.evaluate(()=>document.querySelector('#bili-sponsor-ai-marker-panel').shadowRoot.querySelectorAll('.segment').length),3);
  assert.equal(await page.evaluate(()=>window.__seekWrites),0);assert.equal(state.cdn,1);
  const recorded=await pop.evaluate(async video=>{
    const {loadInferenceIdentity}=await import(chrome.runtime.getURL('src/inference-identity.mjs'));
    const {DetectionController}=await import(chrome.runtime.getURL('src/controller.mjs'));
    const {readCache}=await import(chrome.runtime.getURL('src/cache.mjs'));
    const controller=new DetectionController(()=>{throw Error('inspection must not infer');});
    const key=await controller.key(video,'fixture-track','js');
    return {identity:await loadInferenceIdentity(),key,record:key?await readCache(key):null};
  },{bvid:BVID,cid:CID,duration:600});
  assert.equal(recorded.identity,artifact.identity,JSON.stringify(recorded));
  assert.equal(JSON.parse(JSON.parse(recorded.key)[3])[0],artifact.identity);
  assert.equal(recorded.record.segments.length,3);
  const hit=await run();assert.equal(hit.status,'cached',JSON.stringify(hit));assert.equal(state.cdn,1);await panelStatus('cached');
  state.mode='login';const login=await run();assert.equal(login.status,'login-required');assert.equal(state.cdn,1);await panelStatus('login-required');
  state.mode='blocked';const before=[state.nav,state.player,state.cdn];const blocked=await run();
  assert.equal(blocked.status,'access-unavailable');assert.deepEqual([state.nav,state.player,state.cdn],[before[0]+1,before[1],before[2]]);await panelStatus('access-unavailable');
  // The user changes parts on the visible player, not the background tab
  // left behind by opening the popup as a fixture tab. Use timer polling;
  // the default rAF-based polling can stall on a background page.
  await page.bringToFront();
  await page.evaluate(()=>history.replaceState({},'',location.pathname+'?p=2'));
  assert.equal(await page.evaluate(()=>new URL(location.href).searchParams.get('p')),'2');
  await page.waitForFunction(()=>!document.querySelector('#bili-sponsor-ai-marker-panel'),{timeout:8000,polling:100});
  assert.equal(await page.evaluate(()=>window.__seekWrites),0);
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({browserVersion:await browser.version(),fixtureOnly:true,extensionLoaded:true,segments:result.segments,workerMetrics:result.metrics,inferenceIdentity:artifact.identity,checks:['signed page metadata','actual worker predictions','shadow DOM markers','no seek','authorized track result cache','packaged inference identity','login gate','412 stops','part change clears panel']},null,2));
} finally {
  await browser?.close();
  await rm(tmp,{recursive:true,force:true});
}
