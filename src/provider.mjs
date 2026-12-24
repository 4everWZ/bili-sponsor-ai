import {parseTranscript,selectChineseTrack} from './transcript.mjs';
// Input is a page-owned, current-player metadata snapshot. The host must prove video identity.
// Remote requests are made only to specific Bilibili subtitle origins, through the host's authorized transport.
export class BilibiliSubtitleProvider{
  constructor(fetchJson,allowedHosts=['aisubtitle.hdslb.com','i0.hdslb.com','i1.hdslb.com','i2.hdslb.com','s1.hdslb.com']) {this.fetchJson=fetchJson;this.allowedHosts=new Set(allowedHosts);}
  inspect(video,metadata){
    if(!video?.bvid||!video?.cid||String(metadata?.bvid)!==String(video.bvid)||String(metadata?.cid)!==String(video.cid))return {status:'identity-mismatch'};
    const track=selectChineseTrack(metadata.subtitles);
    if(!track)return {status:metadata.need_login_subtitle?'login-required':'unavailable'};
    try{
      const url=new URL(track.subtitle_url.startsWith('//')?'https:'+track.subtitle_url:track.subtitle_url);
      if(url.protocol!=='https:'||!this.allowedHosts.has(url.hostname)||url.username||url.password||url.port||url.href.length>4096)return {status:'unapproved-origin'};
      // The identity must be nonempty; never persist signed URL query tokens to the result cache.
      return {status:'ready',track:String(track.id_str||track.id||track.lan+':'+url.hostname+url.pathname),url:url.href};
    }catch{return {status:'unapproved-origin'};}
  }
  async load(video,metadata,signal){
    const selected=this.inspect(video,metadata);
    if(selected.status!=='ready')return {status:selected.status,cues:[]};
    try{
      const json=await this.fetchJson(selected.url,{signal,credentials:'omit'});
      if(signal?.aborted)return {status:'cancelled',cues:[]};
      const cues=parseTranscript(json,video.duration);
      return {status:cues.length?'ready':'unavailable',cues,track:selected.track};
    }catch(error){return {status:signal?.aborted?'cancelled':'request-error',cues:[]};}
  }
}
