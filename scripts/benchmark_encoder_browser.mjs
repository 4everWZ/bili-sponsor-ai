// Read-only local-host benchmark, never modifies the installed extension/profile.
import {createServer} from 'node:http';
import {readFile,stat} from 'node:fs/promises';
import {resolve,join,extname} from 'node:path';
import puppeteer from 'puppeteer-core';
const candidate=resolve(process.argv[2]||'data/encoder-resource');
const precision=['fp32','int8','fp16'];
const meta=JSON.parse(await readFile(join(candidate,'candidate.json'),'utf8'));
if(meta.kind!=='pretrained-resource-only')throw Error('Use the resource-only export, not a trained checkpoint');
const workload=JSON.parse(await readFile(join(candidate,'benchmark-inputs.json'),'utf8'));
const files=new Map([
  ['/worker.mjs',resolve('scripts/encoder_benchmark_worker.mjs')],
  ['/src/features.mjs',resolve('src/features.mjs')],
  ['/linear.bin',resolve('public/model/linear.bin')],
  ['/vendor/tokenizers.min.mjs',resolve('node_modules/@huggingface/tokenizers/dist/tokenizers.min.mjs')],
  ...['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'].map(n=>['/vendor/'+n,resolve('node_modules/onnxruntime-web/dist/'+n)]),
  ...['tokenizer.json','tokenizer_config.json',...precision.map(k=>'encoder-'+k+'.onnx')].map(n=>['/candidate/'+n,join(candidate,n)])
]);
const mime={'.mjs':'text/javascript','.wasm':'application/wasm','.json':'application/json','.onnx':'application/octet-stream','.bin':'application/octet-stream'};
const server=createServer(async(req,res)=>{
  if(req.url==='/'){res.setHeader('content-type','text/html');res.end('<!doctype html><meta charset="utf-8"><title>Local resource benchmark</title>');return;}
  const file=files.get(req.url);
  if(!file){res.writeHead(404);res.end();return;}
  try{res.setHeader('content-type',mime[extname(file)]||'application/octet-stream');res.setHeader('cache-control','no-store');res.end(await readFile(file));}
  catch{res.writeHead(404);res.end();}
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
let browser;
try{
  if(!process.env.CHROME_BIN)throw Error('Set CHROME_BIN to existing Chromium/Edge executable');
  browser=await puppeteer.launch({executablePath:process.env.CHROME_BIN,headless:true,pipe:true,args:['--disable-background-networking']});
  const page=await browser.newPage();
  const origin='http://127.0.0.1:'+server.address().port;
  await page.goto(origin);
  const cases=[['linear-js',1],...precision.filter(k=>Object.hasOwn(meta.export.onnx_bytes,'encoder-'+k+'.onnx')).flatMap(k=>[[k,1],[k,16]])];
  const results=[],reference={};
  for(const [engine,batch] of cases){
    const result=await page.evaluate(async({engine,batch,workload})=>{
      const start=performance.now(),worker=new Worker('/worker.mjs',{type:'module'});
      const v=await new Promise(resolve=>{
        const timer=setTimeout(()=>resolve({engine,batch,error:'timeout'}),120000);
        worker.onmessage=e=>{clearTimeout(timer);resolve(e.data);};
        worker.onerror=e=>{clearTimeout(timer);resolve({engine,batch,error:e.message||'worker error'});};
        worker.postMessage({engine,batch,workload});
      });
      worker.terminate();
      return {...v,wallMs:performance.now()-start};
    },{engine,batch,workload});
    if(result.logits){
      if(engine==='fp32')reference[batch]=result.logits;
      const ref=reference[batch];
      result.meanAbsLogitDeltaVsFP32=ref?result.logits.reduce((s,x,i)=>s+Math.abs(x-ref[i]),0)/ref.length:null;
      delete result.logits;
    }
    results.push(result);
  }
  const runtimeBytes=(await Promise.all([...files].filter(([key])=>key.startsWith('/vendor/')).map(async([k,v])=>[k,(await stat(v)).size]))).reduce((s,[,v])=>s+v,0);
  console.log(JSON.stringify({kind:'actual pretrained graph + original synthetic resource workload, no detection accuracy',
    browser:await browser.version(),workers:'fresh Worker per case, single WASM thread; loopback static assets; no network inputs',
    runtimeBytes,tokenizerBytes:meta.export.tokenizer_bytes,results},null,2));
  if(results.some(r=>r.engine!=='fp16'&&r.error))process.exitCode=1;
}finally{await browser?.close();server.close();}
