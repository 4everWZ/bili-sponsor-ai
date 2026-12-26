import {createHash} from 'node:crypto';
import {readFile,readdir,writeFile} from 'node:fs/promises';

const manifest='public/model/inference-identity.json';
const roots={
  demo:['src','public/model','public/vendor'],
  extension:['src','extension','public/model'],
};

async function files(root,dir){
  const paths=[];
  for(const entry of await readdir(new URL(dir+'/',root),{withFileTypes:true})){
    const path=dir+'/'+entry.name;
    if(entry.isDirectory())paths.push(...await files(root,path));
    else if(entry.isFile()&&path!==manifest)paths.push(path);
  }
  return paths;
}

// Compute from the files actually shipped, not the model's marketing/version label.
// In particular, the present tokenizer is code in features.mjs; future packaged
// model/tokenizer files and changes anywhere in the inference modules also change it.
export async function inferenceIdentity(root,type){
  if(!roots[type])throw new Error('unknown inference package');
  const paths=(await Promise.all(roots[type].map(dir=>files(root,dir)))).flat().sort();
  const hash=createHash('sha256');
  for(const path of paths){
    const bytes=await readFile(new URL(path,root));
    hash.update(JSON.stringify([path,bytes.length])+'\n');
    hash.update(bytes);
  }
  return 'sha256:'+hash.digest('hex');
}

export async function writeInferenceIdentity(root,type){
  const identity=await inferenceIdentity(root,type);
  await writeFile(new URL(manifest,root),JSON.stringify({version:1,identity})+'\n');
  return identity;
}
