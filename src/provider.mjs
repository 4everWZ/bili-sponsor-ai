import {parseTranscript,selectChineseTrack} from './transcript.mjs';
// Input is a page-owned, current-player metadata snapshot. The host must prove video identity.
// Remote requests are made only to specific Bilibili subtitle origins, through the host's authorized transport.
export class BilibiliSubtitleProvider{
  constructor(fetchJson,allowedHosts=['aisubtitle.hdslb.com','i0.hdslb.com','i1.hdslb.com','i2.hdslb.com','s1.hdslb.com']) {this.fetchJson=fetchJson;this.allowedHosts=new Set(allowedHosts);}
  async load(video,metadata,signal){
    if(!video?.bvid || !video?.cid || String(metadata?.bvid)!==String(video.bvid)||String(metadata?.cid)!==String(video.cid)) return {status:'identity-mismatch',cues:[]};
    const track=selectChineseTrack(metadata.subtitles);
    if(!track) return {status:metadata.need_login_subtitle?'login-required':'unavailable',cues:[]};
    try {
      const url=new URL(track.subtitle_url.startsWith('//')?'https:'+track.subtitle_url:track.subtitle_url);
      if(url.protocol!=='https:' || !this.allowedHosts.has(url.hostname)||url.username||url.password||url.port) return {status:'unapproved-origin',cues:[]};
      const json=await this.fetchJson(url.href,{signal,credentials:'omit'});
      if(signal?.aborted) return {status:'cancelled',cues:[]};
      const cues=parseTranscript(json,video.duration);
      return {status:cues.length?'ready':'unavailable',cues,track:String(track.id??track.id_str??track.lan)};
    }catch(error){return {status:signal?.aborted?'cancelled':'request-error',cues:[]};}
  }
}
