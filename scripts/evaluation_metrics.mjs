const overlap=(x,y)=>Math.max(0,Math.min(x.end,y.end)-Math.max(x.start,y.start));
function merge(ranges){
  const out=[];
  for(const x of [...ranges].sort((a,b)=>a.start-b.start||a.end-b.end)){
    if(x.end<=x.start)continue;
    const z=out.at(-1);
    if(z&&z.end>=x.start)z.end=Math.max(z.end,x.end);else out.push({start:x.start,end:x.end});
  }
  return out;
}
const seconds=ranges=>merge(ranges).reduce((sum,r)=>sum+r.end-r.start,0);
const intersect=(a,b)=>{
  const x=merge(a),y=merge(b),out=[];
  let i=0,j=0;
  while(i<x.length&&j<y.length){
    const start=Math.max(x[i].start,y[j].start),end=Math.min(x[i].end,y[j].end);
    if(end>start)out.push({start,end});
    if(x[i].end<y[j].end)i++;else j++;
  }
  return out;
};
export const covered=(a,b)=>seconds(intersect(a,b));
const iou=(x,y)=>overlap(x,y)/(x.end-x.start+y.end-y.start-overlap(x,y));
const boundary=(x,y)=>Math.abs(x.start-y.start)+Math.abs(x.end-y.end);
// Independent cardinality-maximizing bipartite matching for the two declared
// criteria; sorted neighbor preference only breaks ties.
function match(pred,truth,qualify,priority){
  const choices=pred.map(p=>truth.map((t,j)=>({j,t})).filter(o=>qualify(p,o.t)).sort((a,b)=>priority(p,a.t)-priority(p,b.t)).map(o=>o.j));
  const assigned=new Array(truth.length).fill(-1);
  function visit(i,visited){
    for(const j of choices[i])if(!visited.has(j)){
      visited.add(j);
      if(assigned[j]<0||visit(assigned[j],visited)){assigned[j]=i;return true;}
    }
    return false;
  }
  pred.forEach((_,i)=>visit(i,new Set()));
  return assigned.flatMap((i,j)=>i<0?[]:[{i,j}]);
}
export function score(pred,truth,keep,cues){
  const skipSpeech=intersect(truth,cues),keepSpeech=intersect(keep,cues);
  const both=match(pred,truth,(p,t)=>overlap(p,t)>0&&Math.abs(p.start-t.start)<=5&&Math.abs(p.end-t.end)<=5,boundary);
  const half=match(pred,truth,(p,t)=>iou(p,t)>=.5,(p,t)=>-iou(p,t));
  const matched=new Set(both.map(x=>x.i)),allowed=truth.map(t=>({start:Math.max(0,t.start-5),end:t.end+5}));
  let wrongKeep=0,partialOrBoundary=0,unknown=0;
  for(const [i,p] of pred.entries()){
    if(matched.has(i))continue;
    const k=intersect([p],keepSpeech),outside=seconds(k)-covered(k,allowed);
    if(outside>1e-9)wrongKeep++;
    else if(covered([p],[...skipSpeech,...keepSpeech])>1e-9)partialOrBoundary++;
    else unknown++;
  }
  const predictedSeconds=seconds(pred),coveredSkipSpeechSeconds=covered(pred,skipSpeech),coveredKeepSpeechSeconds=covered(pred,keepSpeech);
  return {predicted:pred.length,referenceSkipSegments:truth.length,matchedEndpoint5s:both.length,matchedIoU05:half.length,
    wrongKeepMarkings:wrongKeep,partialOrBoundary,unknownMarkings:unknown,
    predictedSeconds,reviewedSkipSpeechSeconds:seconds(skipSpeech),reviewedKeepSpeechSeconds:seconds(keepSpeech),
    coveredSkipSpeechSeconds,coveredKeepSpeechSeconds,unknownPredictionSeconds:Math.max(0,predictedSeconds-coveredSkipSpeechSeconds-coveredKeepSpeechSeconds),
    boundaryAbsErrorSum:half.reduce((s,{i,j})=>s+boundary(pred[i],truth[j])/2,0),
    videosWithMarkings:pred.length?1:0,videosWithNoReviewedSkipAndMarks:truth.length===0&&pred.length?1:0};
}
