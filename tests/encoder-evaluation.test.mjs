import test from 'node:test';
import assert from 'node:assert/strict';
import {scoreClasses,checkedProbabilities} from '../scripts/evaluate_encoder.mjs';

test('class mismatch and unlabeled regions are separated',()=>{
  const input={labels:[{start:0,end:10,label:'sponsor'},{start:10,end:20,label:'selfpromo'},
    {start:20,end:30,label:'organic'}],cues:[{start:0,end:40}]};
  const result=scoreClasses([{start:10,end:20,label:'sponsor'},{start:30,end:40,label:'sponsor'}],input);
  assert.equal(result.allSponsorLike.matchedIoU05,1);
  assert.equal(result.sponsor.matchedIoU05,0);
  assert.equal(result.sponsor.coveredKeepSpeechSeconds,10);
  assert.equal(result.sponsor.unknownPredictionSeconds,10);
  assert.equal(result.allSponsorLike.coveredKeepSpeechSeconds,0);
});

test('reject mismatched timestamp and insufficient probability normalization',()=>{
  const w=[{start:0,end:10}];
  assert.throws(()=>checkedProbabilities([{start:1,end:10,probabilities:[.8,.1,.1]}],w));
  assert.throws(()=>checkedProbabilities([{start:0,end:10,probabilities:[.8,.8,.1]}],w));
  assert.deepEqual(checkedProbabilities([{start:0,end:10,probabilities:[.8,.1,.1]}],w),[[.8,.1,.1]]);
});
