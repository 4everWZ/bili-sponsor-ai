export const DETECTOR_VERSION='demo-v1';
export function detectSegments(cues, windows, probabilities,{start=.90, sustain=.60, confirmation=2, minSeconds=3, maxGap=1.0}={}) {
  if(windows.length!==probabilities.length) throw new Error('prediction count mismatch');
  if(probabilities.some(p=>!Array.isArray(p)||p.length!==3||p.some(v=>!Number.isFinite(v)||v<0||v>1))) throw new Error('invalid probabilities');
  // A cue must receive support from at least two overlapping windows. High score starts candidate;
  // subsequent support maintains it. Ties prefer organic/none and never emit two overlapping labels.
  const evidence=cues.map(()=>({scores:[0,0],support:[0,0],samples:[0,0]}));
  windows.forEach((w,i)=>{
    const p=probabilities[i];
    for(const ci of w.indices) {
      const e=evidence[ci];
      if(!e) continue;
      for(let k=0;k<2;k++) {
        e.samples[k]++;
        e.scores[k]+=p[k];
        if(p[k]>=sustain && p[k]>p[2] && p[k]>p[1-k]) e.support[k]++;
      }
    }
  });
  const segments=[];
  let active=null;
  function close() {
    if(active && active.peak>=start && active.end-active.start>=minSeconds) {
      const {count,peak,total,...s}=active;
      segments.push({...s,confidence:total/count,detectorVersion:DETECTOR_VERSION});
    }
    active=null;
  }
  let lastEnd=-Infinity;
  cues.forEach((cue,i)=>{
    const e=evidence[i], p=e.scores.map((v,k)=>e.samples[k]?v/e.samples[k]:0);
    const k=(p[0]>p[1]?0:p[1]>p[0]?1:-1);
    const label=k===0?'sponsor':k===1?'selfpromo':null;
    if(!label||e.support[k]<confirmation||p[k]<sustain) {close();return;}
    const peak= p[k];
    if(active && (active.label!==label||cue.start>active.end+maxGap)) close();
    // Start only on cue evidence, not entire sliding-window extents.
    if(!active) {
      if (peak<start) return;
      active={start:Math.max(cue.start,lastEnd),end:cue.end,label,peak,total:p[k],count:1};
    } else {active.end=Math.max(active.end,cue.end);active.peak=Math.max(active.peak,peak);active.total+=p[k];active.count++;}
    lastEnd=Math.max(lastEnd,active.end);
  });
  close();
  return segments;
}
