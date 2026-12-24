// The upstream app owns player seek, settings, timeline and server data.
// Consumers must use a distinct local AI SourceType registered by the host.
export function selectCandidates(segments,existing,policy={enabled:false,autoSkipSponsor:false,autoSkipSelfpromo:false}) {
  if(!policy.enabled) return [];
  return segments.filter(s=>Number.isFinite(s.start)&&Number.isFinite(s.end)&&s.start>=0&&s.end>s.start&&['sponsor','selfpromo'].includes(s.label))
    .filter(s=>!existing.some(e=>s.start<e.segment[1]&&s.end>e.segment[0]))
    .map(s=>({...s,action:'mark',eligibleForSkip:s.label==='sponsor'?Boolean(policy.autoSkipSponsor):Boolean(policy.autoSkipSelfpromo)}));
}
export function runtimeSegments(candidates,{cid,duration,aiSource,skipAction}) {
  // V0.1 integration allows a subsequent host decision after independently validating production precision.
  // mark-only output never enters runtime's auto-seek list.
  if(aiSource===undefined) throw new Error('register distinct AI source first');
  return candidates.filter(s=>s.action==='skip'&&s.eligibleForSkip).map(s=>({
    cid, segment:[s.start,s.end], UUID:'local-ai:'+cid+':'+s.label+':'+s.start+':'+s.end,
    category:s.label, actionType:skipAction, source:aiSource, videoDuration:duration
  }));
}
export const isServerReportable=(segment,aiSource)=>segment.source!==aiSource && !String(segment.UUID).startsWith('local-ai:');
