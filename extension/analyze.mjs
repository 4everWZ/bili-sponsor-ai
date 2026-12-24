import {BilibiliSubtitleProvider} from '../src/provider.mjs';
import {DetectionController} from '../src/controller.mjs';
import {readCache,writeCache} from '../src/cache.mjs';
import {selectChineseTrack} from '../src/transcript.mjs';
import {selectCandidates} from '../src/upstream-adapter.mjs';
import {pageSnapshot,pageMetadata} from './page-bridge.mjs';
import {renderMarkerPanel} from './page-overlay.mjs';
import {extractWbiKeyFromUrl,buildWbiSignedQuery} from './wbi.mjs';

export function chromiumBridge(scripting){
  const execute=async(tabId,world,func,args=[])=>{
    const result=await scripting.executeScript({target:{tabId},world,func,args});
    return result[0]?.result??{status:'request-error'};
  };
  return {
    snapshot:tabId=>execute(tabId,'MAIN',pageSnapshot),
    metadata:(tabId,kind,video,query='')=>execute(tabId,'MAIN',pageMetadata,[kind,video,query]),
    paint:(tabId,video,result)=>execute(tabId,'ISOLATED',renderMarkerPanel,[video,result])
  };
}
export async function subtitleJSON(url,{signal}={}){
  // Called only after the provider validates one of the exact manifest CDN host permissions.
  const controller=new AbortController();
  const stop=()=>controller.abort();if(signal?.aborted)controller.abort();else signal?.addEventListener('abort',stop,{once:true});
  const timer=setTimeout(stop,12000);
  try{
    const response=await fetch(url,{credentials:'omit',redirect:'error',signal:controller.signal,headers:{Accept:'application/json'}});
    if(!response.ok)throw new Error('subtitle request failed');
    if(Number(response.headers.get('content-length')??0)>8*1024*1024)throw new Error('subtitle exceeds limit');
    const reader=response.body?.getReader();if(!reader)throw new Error('missing subtitle body');
    let size=0,raw='';const decoder=new TextDecoder();
    try{for(;;){const {value,done}=await reader.read();if(done)break;size+=value.byteLength;if(size>8*1024*1024){await reader.cancel();throw new Error('subtitle exceeds limit');}raw+=decoder.decode(value,{stream:true});}raw+=decoder.decode();}
    finally{reader.releaseLock();}
    return JSON.parse(raw);
  }finally{clearTimeout(timer);signal?.removeEventListener('abort',stop);}
}
const sameVideo=(a,b)=>a&&b&&a.bvid===b.bvid&&a.cid===b.cid&&a.part===b.part&&Math.abs(a.duration-b.duration)<=3;
function validKeys(img,sub){
  const imgKey=extractWbiKeyFromUrl(img),subKey=extractWbiKeyFromUrl(sub);
  return /^[a-f0-9]{32}$/i.test(imgKey)&&/^[a-f0-9]{32}$/i.test(subKey)?{imgKey,subKey}:null;
}
export function createExtensionAnalyzer({
  bridge=chromiumBridge(chrome.scripting),
  provider=new BilibiliSubtitleProvider(subtitleJSON),
  controller=new DetectionController(()=>new Worker(new URL('../src/classifier.worker.mjs',import.meta.url),{type:'module'}),{read:readCache,write:writeCache})
}={}){
  let sequence=0,active=null;
  function cancel(){sequence++;active?.abort();active=null;controller.cancel();}
  async function analyze(tabId,onStatus=()=>{}){
    cancel();const id=sequence,abort=new AbortController();active=abort;
    const cancelled=()=>id!==sequence||abort.signal.aborted;
    const stop=()=>({status:'cancelled',segments:[]});
    let video;
    async function finish(result){
      if(cancelled())return stop();
      if(!video)return result;
      const present=await bridge.snapshot(tabId);
      if(cancelled())return stop();
      if(present.status!=='ready'||!sameVideo(video,present.video))return {status:'identity-mismatch',segments:[]};
      const painted=await bridge.paint(tabId,video,{status:result.status,segments:result.segments??[]});
      if(cancelled())return stop();
      if(painted.status!=='rendered')return {status:painted.status,segments:[]};
      return {...result,video,rendered:painted.candidateCount};
    }
    try{
      onStatus('reading-player');
      const snapshot=await bridge.snapshot(tabId);
      if(cancelled())return stop();
      if(snapshot.status!=='ready')return {status:snapshot.status,segments:[]};
      video=snapshot.video;
      let metadata=snapshot.metadata;
      // Prefer page-owned authorized subtitle metadata. Otherwise use its normal signed player request.
      if(!selectChineseTrack(metadata?.subtitles)){
        onStatus('reading-subtitles');
        const nav=await bridge.metadata(tabId,'nav',video);
        if(cancelled())return stop();
        if(nav.status!=='ready')return await finish({status:nav.status,segments:[]});
        const keys=validKeys(nav.imgUrl,nav.subUrl);
        if(!keys)return await finish({status:'request-error',segments:[]});
        const query=buildWbiSignedQuery({bvid:video.bvid,cid:video.cid},keys.imgKey,keys.subKey);
        const current=await bridge.metadata(tabId,'player',video,query);
        if(cancelled())return stop();
        if(current.status!=='ready')return await finish({status:current.status,segments:[]});
        metadata=current.metadata;
      }
      // Reuse a result only for the same currently authorized, validated subtitle track.
      const inspected=provider.inspect?.(video,metadata);
      if(inspected&&inspected.status!=='ready')return await finish({status:inspected.status,segments:[]});
      if(inspected?.status==='ready'&&typeof controller.cached==='function'){
        const hit=await controller.cached(video,inspected.track,'js');
        if(cancelled())return stop();
        if(hit)return await finish({...hit,segments:selectCandidates(hit.segments??[],[],{enabled:true})});
      }
      const loaded=await provider.load(video,metadata,abort.signal);
      if(cancelled())return stop();
      if(loaded.status!=='ready')return await finish({status:loaded.status,segments:[]});
      onStatus('analyzing');
      const detected=await controller.detect(video,loaded.cues,loaded.track,'js');
      if(cancelled())return stop();
      // Companion cannot see another extension's community segments, and never participates in auto-skip.
      const candidates=selectCandidates(detected.segments??[],[],{enabled:true});
      return await finish({status:detected.status,segments:candidates,metrics:detected.metrics,engine:detected.engine});
    }catch(error){
      if(cancelled())return stop();
      try{return await finish({status:'request-error',segments:[]});}
      catch{return {status:'request-error',segments:[]};}
    }finally{if(active===abort)active=null;}
  }
  return {analyze,cancel};
}
