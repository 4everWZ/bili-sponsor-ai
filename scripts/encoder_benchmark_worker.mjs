// Private local research benchmark only, independent of the production extension.
import {features,predictJS,DIM} from '/src/features.mjs';
const duration=()=>performance.now();
const stats=a=>({p50Ms:[...a].sort((x,y)=>x-y)[Math.ceil(a.length*.5)-1],
  p95Ms:[...a].sort((x,y)=>x-y)[Math.ceil(a.length*.95)-1],firstMs:a[0],totalMs:a.reduce((x,y)=>x+y,0)});
async function get(path,type='json'){
  const response=await fetch(path,{cache:'no-store'});
  if(!response.ok)throw Error('Resource unavailable: '+path);
  return response[type]();
}
self.onmessage=async({data:{engine,batch,workload}})=>{
  let session;
  try {
    const at=duration();
    if(engine==='linear-js'){
      const raw=await get('/linear.bin','arrayBuffer'),view=new DataView(raw);
      const weights=Float32Array.from({length:DIM*3},(_,i)=>view.getFloat32(i*4,true));
      const bias=Float32Array.from({length:3},(_,i)=>view.getFloat32((weights.length+i)*4,true));
      const initMs=duration()-at,times=[];
      for(const text of workload.texts){const t=duration();predictJS(features(text),{weights,bias});times.push(duration()-t);}
      return self.postMessage({engine,batch:1,initMs,...stats(times),modelBytes:raw.byteLength,windows:times.length});
    }
    const {Tokenizer}=await import('/vendor/tokenizers.min.mjs');
    const ort=await import('/vendor/ort.wasm.min.mjs');
    ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=new URL('/vendor/',self.location.href).href;
    const [json,config,raw]=await Promise.all([get('/candidate/tokenizer.json'),get('/candidate/tokenizer_config.json'),get('/candidate/encoder-'+engine+'.onnx','arrayBuffer')]);
    const tokenizer=new Tokenizer(json,config),maxLength=config.model_max_length;
    session=await ort.InferenceSession.create(raw,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
    const initMs=duration()-at,tokAt=duration(),ids=[],masks=[];
    for(const text of workload.texts){
      // The JS tokenizer handles the BERT vocabulary, normalization and WordPiece.
      // Apply the same fixed right truncation/padding as the Python tokenizer.
      const e=tokenizer.encode(text).ids;
      if(e.length>maxLength)e.splice(maxLength-1,e.length-maxLength+1,json.model.vocab['[SEP]']);
      masks.push([...Array(e.length).fill(1),...Array(maxLength-e.length).fill(0)]);
      ids.push([...e,...Array(maxLength-e.length).fill(json.model.vocab['[PAD]'])]);
    }
    const tokenizeMs=duration()-tokAt;
    const mismatch=ids.filter((r,i)=>r.some((x,k)=>x!==workload.ids[i][k])||masks[i].some((x,k)=>x!==workload.masks[i][k])).length;
    if(mismatch)throw Error('Tokenizer parity failed on '+mismatch+' windows');
    const times=[],logits=[];
    for(let i=0;i<ids.length;i+=batch){
      const t=duration(),part=ids.slice(i,i+batch),flat=part.flat();
      const tensor=a=>new ort.Tensor('int64',BigInt64Array.from(a,BigInt),[part.length,maxLength]);
      const feed={input_ids:tensor(flat),attention_mask:tensor(masks.slice(i,i+batch).flat()),token_type_ids:tensor(flat.map(()=>0))};
      const out=(await session.run(feed)).logits.data;
      const values=Array.from(out,Number);
      if(values.length!==part.length*3||values.some(x=>!Number.isFinite(x)))throw Error('Invalid model output');
      logits.push(...values);times.push(duration()-t);
    }
    self.postMessage({engine,batch,initMs,tokenizeMs,...stats(times),modelBytes:raw.byteLength,windows:ids.length,batches:times.length,tokenizerMismatch:mismatch,logits});
  }catch(error){self.postMessage({engine,batch,error:String(error?.message??error)});}
  finally{await session?.release();}
};
