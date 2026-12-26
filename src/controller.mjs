import {createWindows,cacheKey} from './transcript.mjs';
import {detectSegments} from './segments.mjs';
import {loadInferenceIdentity,validInferenceIdentity} from './inference-identity.mjs';
export class DetectionController{
  constructor(workerFactory,cache=null,identity=loadInferenceIdentity){this.workerFactory=workerFactory;this.cache=cache;this.identity=identity;this.generation=0;this.worker=null;this.cancelPending=null;}
  cancel(){this.generation++;this.cancelPending?.();this.cancelPending=null;this.worker?.terminate();this.worker=null;}
  async key(video,track,engine,options={}){
    let artifact;
    try{artifact=await this.identity();}catch{return null;}
    if(!validInferenceIdentity(artifact))return null;
    return cacheKey({bvid:String(video.bvid),cid:String(video.cid),track,version:JSON.stringify([artifact,engine,video.duration,options.thresholds??{}])});
  }
  async read(key){
    const result=key&&await this.cache.read(key).catch(()=>null);
    return result?{...result,status:'cached'}:null;
  }
  async cached(video,track,engine='onnx',options={}){
    if(!this.cache||options.benchmark)return null;
    return this.read(await this.key(video,track,engine,options));
  }
  async detect(video,cues,track,engine='onnx',options={}){
    this.cancel();const generation=this.generation;
    const key=this.cache&&!options.benchmark?await this.key(video,track,engine,options):null;
    if(generation!==this.generation)return {status:'cancelled',segments:[]};
    if(key){
      const cached=await this.read(key);
      if(generation!==this.generation) return {status:'cancelled',segments:[]};
      if(cached) return {...cached,status:'cached'};
    }
    const t=performance.now();const windows=createWindows(cues,video.duration);
    if(!windows.length) return {status:'unavailable',segments:[]};
    const worker=this.workerFactory();this.worker=worker;
    try {
      const result=await new Promise((resolve,reject)=>{
        this.cancelPending=()=>resolve(null);
        worker.onmessage=({data})=>{if(data.error)reject(new Error(data.error));else resolve(data);};
        worker.onerror=e=>reject(new Error(e.message));
        worker.postMessage({engine,texts:windows.map(w=>w.text)});
      });
      if(!result||generation!==this.generation) return {status:'cancelled',segments:[]};
      const segments=detectSegments(cues,windows,result.probabilities,options.thresholds);
      const output={status:'ready',segments,engine,metrics:{...result.metrics,windowCount:windows.length,totalMs:performance.now()-t}};
      if(key&&generation===this.generation) await this.cache.write(key,output).catch(()=>{});
      return generation===this.generation?output:{status:'cancelled',segments:[]};
    } finally {worker.terminate();if(this.worker===worker){this.worker=null;this.cancelPending=null;}}
  }
}
