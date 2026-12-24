import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import * as ort from '../public/vendor/ort.wasm.min.mjs';
import {DIM,LABELS,features,predictJS} from '../src/features.mjs';

test('real ONNX WASM and direct-JS weights match the Python trained model',async()=>{
  const modelFile = await readFile(new URL('../public/model/linear.bin',import.meta.url));
  const weights = new Float32Array(DIM*3), bias= new Float32Array(3);
  weights.forEach((_,i)=>weights[i]=modelFile.readFloatLE(4*i));
  bias.forEach((_,i)=>bias[i]=modelFile.readFloatLE(4*(weights.length+i)));
  ort.env.wasm.wasmPaths=new URL('../public/vendor/',import.meta.url).href;
  ort.env.wasm.numThreads=1;
  const session=await ort.InferenceSession.create(await readFile(new URL('../public/model/linear.onnx',import.meta.url)),{executionProviders:['wasm']});
  const cases=JSON.parse(await readFile(new URL('../docs/synthetic-eval.json',import.meta.url),'utf8')).cases;
  try{
    for(const sample of cases){
      const x=features(sample.text);
      const js=predictJS(x,{weights,bias});
      const out=await session.run({features:new ort.Tensor('float32',x,[1,DIM])});
      const onnx=Array.from(out.probabilities.data);
      LABELS.forEach((_,i)=>{
        assert.ok(Math.abs(js[i]-onnx[i])<1e-5,JSON.stringify({sample:sample.text,js,onnx}));
        assert.ok(Math.abs(js[i]-sample.probabilities[i])<1e-5,JSON.stringify({sample:sample.text,js,python:sample.probabilities}));
      });
    }
  }finally{await session.release();}
});
