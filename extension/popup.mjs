import {createExtensionAnalyzer} from './analyze.mjs';
const $=id=>document.getElementById(id);
const analyzer=createExtensionAnalyzer();
const labels={'reading-player':'读取当前视频…','reading-subtitles':'读取当前会话已有字幕轨…','analyzing':'正在本地分析字幕…','ready':'分析完成，已显示本地候选。','cached':'已显示本地缓存候选。','cancelled':'已取消分析。','unsupported-page':'请打开 www.bilibili.com 普通视频页。','player-not-ready':'播放器尚未准备好，请待正常播放后重试。','identity-mismatch':'视频或分 P 已变化，已停止旧任务。','login-required':'当前字幕轨需网站正常登录，未启动 ASR。','unavailable':'当前无可用中文字幕，未启动 ASR。','access-unavailable':'网站暂不允许本次字幕访问，已停止。','unapproved-origin':'当前字幕来源未获扩展权限，已停止。','request-error':'读取或本地分析失败，原视频不受影响。'};
let run=0;
function busy(on){$('analyze').disabled=on;$('cancel').disabled=!on;}
$('analyze').addEventListener('click',async()=>{
  const id=++run;busy(true);$('metrics').hidden=true;$('status').textContent=labels['reading-player'];
  try{
    const [tab]=await chrome.tabs.query({active:true,currentWindow:true});
    if(!tab?.id)throw new Error('missing active tab');
    const result=await analyzer.analyze(tab.id,stage=>{if(id===run)$('status').textContent=labels[stage]??'读取中…';});
    if(id!==run)return;
    $('status').textContent=labels[result.status]??'未完成';
    if(['ready','cached'].includes(result.status)){
      $('metrics').hidden=false;$('count').textContent=String(result.rendered??0);
      $('elapsed').textContent=result.status==='cached'?'缓存':(Number(result.metrics?.totalMs??0).toFixed(1)+' ms');
    }
  }catch{$('status').textContent=labels['request-error'];}finally{if(id===run)busy(false);}
});
$('cancel').addEventListener('click',()=>{run++;analyzer.cancel();busy(false);$('status').textContent=labels.cancelled;});
window.addEventListener('pagehide',()=>analyzer.cancel(),{once:true});
