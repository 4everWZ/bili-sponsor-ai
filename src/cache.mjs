const NAME='bili-sponsor-ai';
function openDB(){
  return new Promise((resolve,reject)=>{
    const req=indexedDB.open(NAME,1);
    req.onupgradeneeded=()=>req.result.createObjectStore('segments');
    req.onsuccess=()=>resolve(req.result);
    req.onerror=()=>reject(req.error);
  });
}
export async function readCache(key){
  const db=await openDB();
  try{return await new Promise((resolve,reject)=>{
    const req=db.transaction('segments','readonly').objectStore('segments').get(key);
    req.onsuccess=()=>resolve(req.result??null);req.onerror=()=>reject(req.error);
  });}finally{db.close();}
}
export async function writeCache(key,value){
  const db=await openDB();
  try{await new Promise((resolve,reject)=>{
    const t=db.transaction('segments','readwrite');t.objectStore('segments').put(value,key);
    t.oncomplete=()=>resolve();t.onerror=()=>reject(t.error);t.onabort=()=>reject(t.error);
  });}finally{db.close();}
}
