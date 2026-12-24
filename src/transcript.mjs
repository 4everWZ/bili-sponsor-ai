export const MAX_CUES = 30_000;
export const MAX_TEXT = 500;
export function parseTranscript(raw, duration, source = 'subtitle') {
  if (!Number.isFinite(duration) || duration <= 0 || duration > 24 * 3600) throw new TypeError('invalid duration');
  if (!Array.isArray(raw?.body) || raw.body.length > MAX_CUES) throw new TypeError('invalid subtitle body');
  return raw.body.flatMap(cue => {
    if(!cue || typeof cue!=='object') return [];
    const {from,to,content}=cue;
    if (!Number.isFinite(from) || !Number.isFinite(to) || typeof content !== 'string' || from < 0 || to <= from || from >= duration || to > duration + .5) return [];
    const text = content.trim().slice(0, MAX_TEXT);
    return text ? [{start: from, end: Math.min(to, duration), text, source}] : [];
  }).sort((a,b) => a.start-b.start || a.end-b.end);
}
export function selectChineseTrack(tracks) {
  if (!Array.isArray(tracks)) return null;
  const rank = ({lan} = {}) => {
    if (['zh-Hans','zh-CN','zh'].includes(lan)) return 0;
    if (lan === 'ai-zh') return 1;
    if (['zh-Hant','zh-TW','zh-HK'].includes(lan)) return 2;
    return Infinity;
  };
  return tracks.filter(t => t && typeof t.subtitle_url === 'string' && Number.isFinite(rank(t))).sort((a,b) => rank(a)-rank(b))[0] ?? null;
}
export function createWindows(cues, duration, {windowSeconds=10, stepSeconds=2.5}={}) {
  if (!Number.isFinite(duration) || duration <= 0 || duration > 86400 || windowSeconds <= 0 || stepSeconds <= 0) throw new TypeError('invalid window parameters');
  let cursor=0; const windows=[];
  // Monotone cue pointers; preserve cue times so overlapping windows never invent boundaries.
  for (let start=0; start<duration; start+=stepSeconds) {
    const end=Math.min(duration,start+windowSeconds);
    while (cursor<cues.length && cues[cursor].end <= start) cursor++;
    const indices=[];
    for(let i=cursor;i<cues.length && cues[i].start<end;i++) {
      if(cues[i].end>start) indices.push(i);
    }
    if(indices.length) windows.push({start,end,indices,text:indices.map(i=>cues[i].text).join(' ').slice(0,1000)});
  }
  return windows;
}
export function cacheKey({bvid,cid,track,version}) {
  if(![bvid,cid,track,version].every(x=>typeof x==='string' && x.length)) throw new TypeError('missing cache identity');
  return JSON.stringify([bvid,cid,track,version]);
}
