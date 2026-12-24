import {createWindows,cacheKey} from './transcript.mjs';
import {detectSegments,DETECTOR_VERSION} from './segments.mjs';
export class DetectionController{
  constructor(workerFactory,cache=null){this.workerFactory=workerFactory;this.cache=cache;this.generation=0;this.worker=null;this.cancelPending=null;}
  cancel(){this.generation++;this.cancelPending?.();this.cancelPending=null;this.worker?.terminate();this.worker=null;}
  key(video,track,engine,options={}){return cacheKey({bvid:String(video.bvid),cid:String(video.cid),track,version:DETECTOR_VERSION+':'+engine+':'+video.duration+':'+JSON.stringify(options.thresholds??{})});}
  async cached(video,track,engine='onnx',options={}){
    if(!this.cache||options.benchmark)return null;
    const result=await this.cache.read(this.key(video,track,engine,options)).catch(()=>null);
    return result?{...result,status:'cached'}:null;
  }
  async detect(video,cues,track,engine='onnx',options={}){
    this.cancel();const generation=this.generation;
    const key=this.key(video,track,engine,options);
    if(this.cache&&!options.benchmark){
      const cached=await this.cached(video,track,engine,options);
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
      if(this.cache&&!options.benchmark&&generation===this.generation) await this.cache.write(key,output).catch(()=>{});
      return generation===this.generation?output:{status:'cancelled',segments:[]};
    } finally {worker.terminate();if(this.worker===worker){this.worker=null;this.cancelPending=null;}}
  }
}
