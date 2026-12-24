// Self-contained functions are serialized by chrome.scripting.executeScript.
// Only current ordinary Bilibili video identity and subtitle metadata cross into the extension.
export function pageSnapshot(){
  const url=new URL(location.href);
  const match=url.pathname.match(/^\/video\/(BV[0-9A-Za-z]{10})\/?$/u);
  if(url.origin!=='https://www.bilibili.com'||!match)return {status:'unsupported-page'};
  const bvid=match[1],part=Number(url.searchParams.get('p')??1);
  if(!Number.isInteger(part)||part<1)return {status:'player-not-ready'};
  let manifest=null;
  try{manifest=window.player?.getManifest?.()??null;}catch{}
  const state=window.__INITIAL_STATE__??{},v=state.videoData??{};
  const stateBvid=String(v.bvid??state.bvid??''),manifestBvid=String(manifest?.bvid??'');
  if(manifestBvid&&manifestBvid!==bvid)return {status:'identity-mismatch'};
  const stateMatch=stateBvid===bvid;
  const pages=stateMatch&&Array.isArray(v.pages)?v.pages:[];
  const page=pages.find(p=>Number(p.page)===part);
  const manifestPart=Number(manifest?.p??manifest?.page??part);
  if(manifest?.cid&&Number.isInteger(manifestPart)&&manifestPart>0&&manifestPart!==part)return {status:'identity-mismatch'};
  const pageCid=String(page?.cid??((stateMatch&&part===1&&pages.length===0)?v.cid??'':''));
  const manifestCid=String(manifest?.cid??'');
  if(pageCid&&manifestCid&&pageCid!==manifestCid)return {status:'identity-mismatch'};
  // Manifest must match the URL BVID, or agree with the verified state part.
  const cid=manifestBvid===bvid&&manifestCid?manifestCid:pageCid;
  if(!/^\d+$/u.test(cid)||cid==='0')return {status:'player-not-ready'};
  const nativeVideo=document.querySelector('#bilibili-player video, .bpx-player-container video, video');
  const playerDuration=Number(nativeVideo?.duration);
  const declaredDuration=Number(page?.duration??manifest?.duration??(stateMatch&&part===1?v.duration:NaN));
  if(Number.isFinite(playerDuration)&&playerDuration>0&&Number.isFinite(declaredDuration)&&declaredDuration>0&&Math.abs(playerDuration-declaredDuration)>3)
    return {status:'player-not-ready'};
  const duration=Number.isFinite(playerDuration)&&playerDuration>0?playerDuration:declaredDuration;
  if(!Number.isFinite(duration)||duration<=0||duration>86400)return {status:'player-not-ready'};
  // Current manifest only: generic initialState subtitle metadata can belong to another part.
  const direct=manifestCid===cid&&manifestBvid===bvid?(manifest.subtitle??manifest.data?.subtitle):null;
  const tracks=Array.isArray(direct?.subtitles)?direct.subtitles.slice(0,64).map(t=>({
    lan:String(t.lan??''), id:String(t.id_str??t.id??''),subtitle_url:String(t.subtitle_url??''),type:t.type
  })):[];
  return {status:'ready',video:{bvid,cid,part,duration},metadata:{bvid,cid,subtitles:tracks,need_login_subtitle:Boolean(direct?.need_login_subtitle)}};
}
export async function pageMetadata(kind,video,signedQuery=''){
  function stillCurrent(){
    const u=new URL(location.href);
    return u.origin==='https://www.bilibili.com'&&u.pathname.replace(/\/$/,'')==='/video/'+video.bvid&&Number(u.searchParams.get('p')??1)===video.part;
  }
  if(!stillCurrent())return {status:'identity-mismatch'};
  let url;
  if(kind==='nav')url='https://api.bilibili.com/x/web-interface/nav';
  else if(kind==='player'){
    const p=new URLSearchParams(signedQuery);
    if(p.size!==4||p.get('bvid')!==video.bvid||p.get('cid')!==video.cid||!/^\d{9,12}$/.test(p.get('wts')??'')||!(/^[a-f0-9]{32}$/.test(p.get('w_rid')??'')))return {status:'request-error'};
    url='https://api.bilibili.com/x/player/wbi/v2?'+p.toString();
  } else return {status:'request-error'};
  try{
    // Use the ordinary first-party Bilibili web session in the current authorized tab.
    // No cookies, authorization headers, or unrelated navigation/account data are exposed.
    const response=await fetch(url,{credentials:'include',redirect:'error',signal:AbortSignal.timeout(12000),headers:{Accept:'application/json'}});
    if(!stillCurrent())return {status:'identity-mismatch'};
    if(!response.ok)return {status:[401,403,412,429].includes(response.status)?'access-unavailable':'request-error',http:response.status};
    const length=Number(response.headers.get('content-length')??0);if(length>1024*1024)return {status:'request-error'};
    const raw=await response.text();if(raw.length>1024*1024)return {status:'request-error'};
    const data=JSON.parse(raw);
    if(!stillCurrent())return {status:'identity-mismatch'};
    if(kind==='nav'){
      const keys=data.data?.wbi_img;
      if(!keys?.img_url||!keys?.sub_url)return {status:data.code===-101?'login-required':'unavailable'};
      return {status:'ready',imgUrl:String(keys.img_url),subUrl:String(keys.sub_url)};
    }
    if(data.code!==0)return {status:data.code===-101?'login-required':[-352,-412,-403].includes(data.code)?'access-unavailable':'request-error',code:data.code};
    const player=data.data??{},subtitle=player.subtitle??{};
    // The standard player query is explicitly bound to the requested BVID and CID.
    // Reject a response claiming a different identity when identity fields are present.
    if(player.bvid&&String(player.bvid)!==video.bvid||player.cid&&String(player.cid)!==video.cid)return {status:'identity-mismatch'};
    const subtitles=Array.isArray(subtitle.subtitles)?subtitle.subtitles.slice(0,64).map(t=>({lan:String(t.lan??''),id:String(t.id_str??t.id??''),subtitle_url:String(t.subtitle_url??''),type:t.type})):[];
    return {status:'ready',metadata:{bvid:video.bvid,cid:video.cid,subtitles,need_login_subtitle:Boolean(player.need_login_subtitle??subtitle.need_login_subtitle)}};
  }catch{return {status:'request-error'};}
}
