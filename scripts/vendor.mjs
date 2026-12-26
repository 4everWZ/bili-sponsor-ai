import {mkdir,copyFile} from 'node:fs/promises';
import {writeInferenceIdentity} from './inference_identity.mjs';
const src=new URL('../node_modules/onnxruntime-web/dist/',import.meta.url);
const dst=new URL('../public/vendor/',import.meta.url);
await mkdir(dst,{recursive:true});
for(const name of ['ort.wasm.min.mjs','ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm']) {
  await copyFile(new URL(name,src),new URL(name,dst));
}
await copyFile(new URL('../licenses/onnxruntime-MIT.txt',import.meta.url),new URL('LICENSE-onnxruntime-web',dst));
await writeInferenceIdentity(new URL('../',import.meta.url),'demo');
