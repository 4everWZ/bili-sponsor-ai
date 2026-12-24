import {parseTranscript} from './transcript.mjs';
import {DetectionController} from './controller.mjs';
import {readCache,writeCache} from './cache.mjs';
const $=id=>document.getElementById(id);
const controller=new DetectionController(()=>new Worker(new URL('./classifier.worker.mjs',import.meta.url),{type:'module'}),{read:readCache,write:writeCache});
const fixture=await (await fetch('./public/fixtures/demo.json')).json();
let sequence=0;
let pageLongTasks=[];
const observerSupported=PerformanceObserver.supportedEntryTypes.includes('longtask');
if(observerSupported)new PerformanceObserver(list=>pageLongTasks.push(...list.getEntries().map(e=>({duration:e.duration,startTime:e.startTime})))).observe({entryTypes:['longtask']});
const format=n=>n.toFixed(2);
const bytes=n=>!n?'—':n<1024*1024?(n/1024).toFixed(1)+' KiB':(n/(1024*1024)).toFixed(1)+' MiB';
function mark(s,duration,truth=false){
  const bar=document.createElement('button');bar.className='bar '+(truth?'truth ': '')+s.label;
  bar.style.left=(100*s.start/duration)+'%';bar.style.width=(100*(s.end-s.start)/duration)+'%';bar.title=s.label+' '+format(s.start)+'–'+format(s.end);
  bar.setAttribute('aria-label',bar.title);$('timeline').append(bar);
}
async function loadInput(){
  if($('source').value==='demo')return {video:fixture.identity,cues:parseTranscript(fixture,fixture.identity.duration),truth:fixture.truth,track:'demo-v1'};
  const file=$('file').files[0];if(!file||file.size>8*1024*1024)throw new Error('请选择不超过 8 MB 的 JSON 字幕');
  const content=await file.text(),raw=JSON.parse(content),duration=Number($('duration').value);
  const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(content));
  return {video:{bvid:'local-file',cid:'1',duration},cues:parseTranscript(raw,duration),truth:[],track:[...new Uint8Array(digest)].map(x=>x.toString(16).padStart(2,'0')).join('')};
}
function show(result,video,truth=[]){
  $('timeline').replaceChildren();$('timescale').replaceChildren();$('segments').replaceChildren();
  truth.forEach(s=>mark(s,video.duration,true));result.segments.forEach(s=>mark(s,video.duration));
  for(let i=0;i<=5;i++){const el=document.createElement('span');el.textContent=Math.round(video.duration*i/5)+'s';$('timescale').append(el);}
  $('segment-count').textContent=result.segments.length+' 个广告候选';
  for(const s of result.segments){const el=document.createElement('div');el.textContent=[format(s.start)+'–'+format(s.end)+' 秒',s.label,format(s.confidence)].join(' | ');$('segments').append(el);}
  const m=result.metrics;if(!m)return;
  const row=document.createElement('tr');
  [result.engine+(result.status==='cached'?' (cached)':''),format(m.initMs),format(m.warmupMs),format(m.p50WindowMs),format(m.p95WindowMs),format(m.inferenceMs),format(m.totalMs),bytes(m.modelBytes),bytes(m.runtimeBytes),String(m.windowCount)].forEach(v=>{const td=document.createElement('td');td.textContent=v;row.append(td);});
  document.querySelector('#metrics tbody').append(row);
}
function busy(value){$('run').disabled=value;$('compare').disabled=value;$('source').disabled=value;}
async function run(engines,benchmark=false){
  const id=++sequence;const started=performance.now();busy(true);document.querySelector('#metrics tbody').replaceChildren();$('status').textContent='读取字幕…';
  try{
    const {video,cues,truth,track}=await loadInput();const outcomes=[];
    for(const engine of engines){
      if(id!==sequence)return;
      $('status').textContent='分析：'+engine;
      const result=await controller.detect(video,cues,track,engine,{benchmark});
      if(id!==sequence||result.status==='cancelled')return;
      show(result,video,truth);outcomes.push(result);
    }
    $('status').textContent='完成 · '+cues.length+' cues';window.lastResults=outcomes;
    await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    const tasks=pageLongTasks.filter(e=>e.startTime>=started);window.lastBenchmarkContext={browser:navigator.userAgent,hardwareConcurrency:navigator.hardwareConcurrency,deviceMemoryGiB:navigator.deviceMemory,crossOriginIsolated:crossOriginIsolated,mainThreadLongTasksMs:tasks.map(e=>e.duration),longTaskObserverSupported:observerSupported};
    $('main-thread').textContent=observerSupported?'主线程长任务 ≥50ms：'+tasks.length+' 次':'当前浏览器不提供 longtask 观察器';
  }catch(error){$('status').textContent='失败：'+error.message;window.lastError=error.message;}
  finally{if(id===sequence)busy(false);}
}
$('source').addEventListener('change',()=>{const custom=$('source').value==='file';$('file-label').hidden=!custom;$('duration-label').hidden=!custom;});
$('run').addEventListener('click',()=>run([$('engine').value]));
$('compare').addEventListener('click',()=>run(['onnx','js','rules'],true));
$('cancel').addEventListener('click',()=>{sequence++;controller.cancel();busy(false);$('status').textContent='已取消';});
