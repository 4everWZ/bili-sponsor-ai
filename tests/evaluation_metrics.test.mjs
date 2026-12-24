import test from 'node:test';
import assert from 'node:assert/strict';
import {score,covered} from '../scripts/evaluation_metrics.mjs';

test('evaluation matches one-to-one and does not count subtitle gaps as known negatives',()=>{
 const cues=[{start:0,end:5},{start:8,end:10},{start:20,end:25},{start:35,end:37}];
 const result=score([{start:0,end:10},{start:20,end:25},{start:27,end:29}],
                    [{start:0,end:10}],[{start:20,end:25}],cues);
 assert.equal(result.referenceSkipSegments,1);
 assert.equal(result.matchedIoU05,1);
 assert.equal(result.matchedEndpoint5s,1);
 assert.equal(result.reviewedSkipSpeechSeconds,7);
 assert.equal(result.coveredSkipSpeechSeconds,7);
 assert.equal(result.coveredKeepSpeechSeconds,5);
 assert.equal(result.unknownPredictionSeconds,5);
 assert.equal(result.wrongKeepMarkings,1);
 assert.equal(result.unknownMarkings,1);
});
test('overlaps use merged intervals and multiple fragments cannot duplicate credit',()=>{
 assert.equal(covered([{start:0,end:6},{start:4,end:10}],[{start:0,end:10}]),10);
 const out=score([{start:0,end:6},{start:4,end:10}],[{start:0,end:10}],[],[{start:0,end:10}]);
 assert.equal(out.matchedIoU05,1);assert.equal(out.matchedEndpoint5s,1);
 assert.equal(out.predictedSeconds,10);
});
