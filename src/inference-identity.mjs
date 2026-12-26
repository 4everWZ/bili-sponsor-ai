export const validInferenceIdentity=value=>typeof value==='string'&&/^sha256:[a-f0-9]{64}$/.test(value);

let loaded;
export function loadInferenceIdentity(){
  // One small, local, build-generated manifest per page/extension context.
  // If it cannot be read, inference remains available but result caching is disabled.
  return loaded??=(async()=>{
    try{
      const response=await fetch(new URL('../public/model/inference-identity.json',import.meta.url),{credentials:'omit',cache:'no-store',redirect:'error'});
      if(!response.ok)return null;
      const manifest=await response.json();
      return manifest.version===1&&validInferenceIdentity(manifest.identity)?manifest.identity:null;
    }catch{return null;}
  })();
}
