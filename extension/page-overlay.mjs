// Runs in the extension's isolated content-script world. It owns only its small local marker panel.
export function renderMarkerPanel(video,result){
  const url=new URL(location.href),currentKey=url.pathname.replace(/\/$/,'')+'?p='+Number(url.searchParams.get('p')??1);
  const key='/video/'+video.bvid+'?p='+video.part;
  if(url.origin!=='https://www.bilibili.com'||currentKey!==key)return {status:'identity-mismatch'};
  const player=document.querySelector('#bilibili-player, .bpx-player-container');
  if(!player||!player.parentElement)return {status:'player-not-ready'};
  const old=document.getElementById('bili-sponsor-ai-marker-panel');
  if(old){try{old.__biliSponsorDispose?.();}catch{}old.remove();}
  const host=document.createElement('div');
  host.id='bili-sponsor-ai-marker-panel';host.dataset.status=String(result.status);
  host.setAttribute('aria-label','Bili Sponsor AI 本地标记');host.setAttribute('role','region');
  const root=host.attachShadow({mode:'open'});
  const sheet=document.createElement('style');
  sheet.textContent=`:host{display:block;box-sizing:border-box;margin:6px 0;color:#22303b;font:12px/1.5 system-ui,sans-serif}
  .panel{border:1px solid #d7dfe5;border-radius:5px;background:#fff;padding:8px 11px;max-width:100%;box-sizing:border-box}
  header{display:flex;align-items:center;gap:8px;justify-content:space-between}
  strong{font-size:13px;color:#23475b}small{color:#68757c}button{font:inherit;color:#42515a;border:0;background:transparent;cursor:pointer;padding:3px}
  .timeline{position:relative;height:6px;margin:7px 0;background:#e5ebee;border-radius:2px;overflow:hidden}.segment{position:absolute;height:100%;background:#c38c38}.selfpromo{background:#6789b8}
  .list{display:flex;flex-wrap:wrap;gap:5px 12px;max-height:65px;overflow:auto}.item{font-variant-numeric:tabular-nums;color:#435861;white-space:nowrap}
  @media(prefers-color-scheme:dark){:host{color:#e0e7eb}.panel{background:#202a32;border-color:#354654}strong{color:#bde1ef}small,button,.item{color:#a7bac5}.timeline{background:#384650}}`;
  if('adoptedStyleSheets'in root&&typeof CSSStyleSheet==='function'){
    try{const css=new CSSStyleSheet();css.replaceSync(sheet.textContent);root.adoptedStyleSheets=[css];}catch{root.append(sheet);}
  }else root.append(sheet);
  const panel=document.createElement('div');panel.className='panel';
  const top=document.createElement('header');const title=document.createElement('strong');title.textContent='Bili Sponsor AI · 本地标记';
  const status=document.createElement('small'),close=document.createElement('button');close.textContent='关闭';close.setAttribute('aria-label','关闭 AI 标记');
  const names={'ready':'候选已生成','cached':'使用本地候选缓存','login-required':'字幕需在正常登录状态下访问','unavailable':'当前没有可用中文字幕','request-error':'字幕请求失败','access-unavailable':'网站暂不允许本次访问','unapproved-origin':'字幕来源未获允许','cancelled':'已取消'};
  status.textContent=names[result.status]??'检测未完成';
  top.append(title,status,close);panel.append(top);root.append(panel);
  const candidates=Array.isArray(result.segments)?result.segments.filter(x=>Number.isFinite(x.start)&&Number.isFinite(x.end)&&x.start>=0&&x.end>x.start&&x.end<=video.duration&&['sponsor','selfpromo'].includes(x.label)).slice(0,1000):[];
  if(result.status==='ready'||result.status==='cached'){
    status.textContent=candidates.length?'候选 '+candidates.length+' 段 · 仅标记':'未发现候选 · 仅标记';
    const timeline=document.createElement('div');timeline.className='timeline';
    const list=document.createElement('div');list.className='list';
    const time=s=>Math.floor(s/60)+':'+String(Math.floor(s%60)).padStart(2,'0');
    for(const candidate of candidates){
      const bar=document.createElement('span');bar.className='segment '+candidate.label;
      bar.style.left=100*candidate.start/video.duration+'%';bar.style.width=100*(candidate.end-candidate.start)/video.duration+'%';
      const label=candidate.label==='sponsor'?'商业赞助':'自营推广';
      bar.title=label+' '+time(candidate.start)+'–'+time(candidate.end);timeline.append(bar);
      const row=document.createElement('span');row.className='item';row.textContent=bar.title+'（模型分数 '+Math.round((candidate.confidence??0)*100)+'%）';list.append(row);
    }
    panel.append(timeline,list);
    const footer=document.createElement('small');footer.textContent='小型实验模型，候选需人工核对。不会改变播放或上传结果。';panel.append(footer);
  }
  // Never touch video.currentTime, existing SponsorBlock elements, controls or playback timers.
  player.insertAdjacentElement('afterend',host);
  const nativeVideo=player.querySelector('video')??document.querySelector('video');
  let timer=0;
  function dispose(){
    clearInterval(timer);window.removeEventListener('pagehide',dispose);window.removeEventListener('popstate',check);
    nativeVideo?.removeEventListener('loadedmetadata',check);host.remove();
  }
  function check(){
    const current=new URL(location.href),currentPart=Number(current.searchParams.get('p')??1);
    const currentVideo=player.querySelector('video')??document.querySelector('video');
    if(current.origin!=='https://www.bilibili.com'||current.pathname.replace(/\/$/,'')!=='/video/'+video.bvid||currentPart!==video.part||!host.isConnected||!player.isConnected||
       (nativeVideo&&currentVideo!==nativeVideo)||(Number.isFinite(currentVideo?.duration)&&currentVideo.duration>0&&Math.abs(currentVideo.duration-video.duration)>3))dispose();
  }
  host.__biliSponsorDispose=dispose;close.addEventListener('click',dispose);
  window.addEventListener('pagehide',dispose,{once:true});window.addEventListener('popstate',check);
  nativeVideo?.addEventListener('loadedmetadata',check);timer=setInterval(check,1000);
  return {status:'rendered',candidateCount:candidates.length};
}
