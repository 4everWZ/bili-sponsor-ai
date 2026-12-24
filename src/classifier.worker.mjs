import {features,predictJS,ruleBaseline,DIM,LABELS,VERSION} from './features.mjs';
const asset=new URL('../public/model/',import.meta.url);
const vendor=new URL('../public/vendor/',import.meta.url);
const pct=(v,q)=>v.length?[...v].sort((a,b)=>a-b)[Math.min(v.length-1,Math.ceil(q*v.length)-1)]:0;
async function classifier(engine) {
  if(engine==='rules')return {predict:async text=>ruleBaseline(text),modelBytes:0,runtimeBytes:0};
  if(engine==='js'){
    const response=await fetch(new URL('linear.bin',asset));
    if(!response.ok)throw new Error('JS weights unavailable');
    const raw=await response.arrayBuffer();
    const view=new DataView(raw);
    if(raw.byteLength!==(DIM*LABELS.length+LABELS.length)*4)throw new Error('model shape mismatch');
    const weights=Float32Array.from({length:DIM*LABELS.length},(_,i)=>view.getFloat32(i*4,true));
    const bias=Float32Array.from({length:LABELS.length},(_,i)=>view.getFloat32((weights.length+i)*4,true));
    return {predict:async text=>predictJS(features(text),{weights,bias}),modelBytes:raw.byteLength,runtimeBytes:0};
  }
  if(engine!=='onnx')throw new Error('unknown classifier');
  const ort=await import(new URL('ort.wasm.min.mjs',vendor).href);
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=vendor.href;
  const response=await fetch(new URL('linear.onnx',asset));
  if(!response.ok)throw new Error('ONNX model unavailable');
  const model=await response.arrayBuffer();
  const session=await ort.InferenceSession.create(model,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
  return {predict:async text=>{
      const results=await session.run({features:new ort.Tensor('float32',features(text),[1,DIM])});
      return Array.from(results.probabilities.data);
    },modelBytes:model.byteLength,
    runtimeBytes:performance.getEntriesByType('resource').filter(e=>e.name.startsWith(vendor.href)).reduce((sum,e)=>sum+(e.decodedBodySize||0),0),
    dispose:()=>session.release()
  };
}
self.onmessage=async({data})=>{
  let runtime;
  try{
    if(!Array.isArray(data.texts)||data.texts.length>35000||data.texts.some(t=>typeof t!=='string'||t.length>1000))throw new Error('invalid queue');
    const start=performance.now();runtime=await classifier(data.engine);const initMs=performance.now()-start;
    const warm=performance.now();if(data.texts.length)await runtime.predict(data.texts[0]);const warmupMs=performance.now()-warm;
    const probabilities=[],times=[];const inferenceAt=performance.now();
    for(const text of data.texts){const t=performance.now();const p=await runtime.predict(text);times.push(performance.now()-t);probabilities.push(p);}
    const inferenceMs=performance.now()-inferenceAt;
    self.postMessage({probabilities,metrics:{initMs,warmupMs,inferenceMs,p50WindowMs:pct(times,.5),p95WindowMs:pct(times,.95),modelBytes:runtime.modelBytes,runtimeBytes:runtime.runtimeBytes,featureVersion:VERSION,wasmThreads: data.engine==='onnx'?1:null,crossOriginIsolated:self.crossOriginIsolated}});
  } catch(error){self.postMessage({error:String(error?.message??error)});}
  finally{await runtime?.dispose?.();}
};
