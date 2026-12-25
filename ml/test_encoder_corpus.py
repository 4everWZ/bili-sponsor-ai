import json
import tempfile
import unittest
from pathlib import Path
from encoder_corpus import load_manifest, supervised_windows, window_report
from import_captions import load_caption


def fixture():
    """Original disposable plumbing fixture; no real-world inference claims."""
    records = []
    for split in ('train', 'val', 'test'):
        for i in range(2):
            key = f'{split}-{i}'
            texts = [f'{key} 实验例句 品牌赞助', f'{key} 实验例句 个人店铺', f'{key} 实验例句 科学教程']
            spans = [(0,15,'sponsor'),(20,35,'selfpromo'),(40,55,'organic')]
            record = {'bvid':key, 'cid':'1', 'group_key':key, 'split':split, 'duration':55,
                'reviewed_full_video':False,
                'provenance':{'source':'original testing fixture', 'permission':'self-authored fixture',
                  'usage':'training-and-evaluation', 'kind':'synthetic-fixture',
                  'caption_training_permission':'self-authored', 'annotation_training_permission':'self-authored'},
                'cues':[{'start':t,'end':min(t+2.5,b), 'text':texts[j]} for j,(a,b,_) in enumerate(spans)
                          for t in [a+x*2.5 for x in range(6)]],
                'labels':[dict(start=a,end=b,label=l) for a,b,l in spans]}
            record['cues'].append({'start':15,'end':20,'text':'未审核片段'})
            records.append(record)
    return records


class EncoderCorpusTests(unittest.TestCase):
    def validate(self, records, *, fixture_mode=True):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'records.jsonl'
            path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')
            return load_manifest(path,fixture=fixture_mode)

    def test_unknown_windows_are_masked(self):
        rows=supervised_windows(self.validate(fixture()))
        self.assertTrue(all(r['end']<=15 or 20<=r['start']<r['end']<=35
                            or 40<=r['start']<r['end']<=55 for split in rows.values() for r in split))
        result=window_report(rows['val'], [[1,0,0]]*len(rows['val']))
        self.assertEqual(result['classes']['selfpromo']['precision'],None)
        self.assertEqual(result['classes']['selfpromo']['recall'],0)

    def test_text_of_cue_crossing_unknown_is_not_supervised(self):
        r=fixture();r[0]['cues'].append({'start':12.5,'end':17.5,'text':'混合边界内容'})
        rows=supervised_windows(self.validate(r))['train']
        self.assertTrue(all(x['bvid']!=r[0]['bvid'] or x['end']<=12.5 or x['start']>=20 for x in rows))

    def test_evaluation_only_fails(self):
        r=fixture();r[0]['provenance']['usage']='evaluation-only'
        with self.assertRaisesRegex(ValueError,'training-and-evaluation'):
            self.validate(r)

    def test_fixture_cannot_be_claimed_real(self):
        with self.assertRaisesRegex(ValueError,'Fixture'):
            self.validate(fixture(),fixture_mode=False)

    def test_uploader_and_video_leakage_rejected(self):
        r=fixture();r[2]['group_key']=r[0]['group_key']
        with self.assertRaisesRegex(ValueError,'Uploader'):
            self.validate(r)
        r=fixture();r[2]['bvid']=r[0]['bvid'];r[2]['cid']='2'
        with self.assertRaisesRegex(ValueError,'Video parts'):
            self.validate(r)

    def test_local_caption_intake_preserves_actual_time_ranges(self):
        with tempfile.TemporaryDirectory() as d:
            for kind,text in [('srt','1\n00:00:01,000 --> 00:00:02,500\n示例\n'),('sbv','0:00:01.000,0:00:02.500\n示例\n'),('vtt','WEBVTT\n\n00:01.000 --> 00:02.500 align:start\n<c>示例</c>\n')]:
                p=Path(d)/('cue.'+kind);p.write_text(text,encoding='utf-8')
                self.assertEqual(load_caption(p),[{'start':1.,'end':2.5,'text':'示例'}])

    def test_annotation_permission_required(self):
        r=fixture();del r[0]['provenance']['annotation_training_permission']
        with self.assertRaisesRegex(ValueError,'annotation_training_permission'):
            self.validate(r)


class StrictWindowCoverageAuditTests(unittest.TestCase):
    def audit(self, skip, cues, duration=40):
        from scripts.audit_strict_window_coverage import audit_row
        row = {'bvid':'fixture', 'cid':'1', 'duration':duration,
               'skip':[dict(start=a,end=b) for a,b in skip],
               'keep':[], 'subtitles':[{'from':a,'to':b,'content':'original fixture'} for a,b in cues]}
        return audit_row(row)[0]

    def test_duration_grid_and_eof(self):
        for span, expected in [((10,18),0),((10,20),1),((10.1,20.1),0)]:
            r, = self.audit([span],[(12,15)])
            self.assertEqual(r['strictContained'],expected)
        r, = self.audit([(15,20)],[(17.5,20)],duration=20)
        self.assertEqual(r['strictContained'],2)

    def test_crossing_unknown_masks_and_shared_cue(self):
        r, = self.audit([(10,20)],[(9,11),(12,15)])
        self.assertEqual((r['pureSpeech'],r['strictContained']),(1,0))
        r, = self.audit([(10,22.5)],[(10,11),(21,22)])
        self.assertEqual(r['strictContained'],2)
        self.assertFalse(r['hasTwoStrictOnOneCue'])
        r, = self.audit([(10,22.5)],[(14,16)])
        self.assertTrue(r['hasTwoStrictOnOneCue'])

    def test_adjacent_intervals_report_union_without_inventing_a_gap_label(self):
        refs = self.audit([(10,17.5),(17.5,25)],[(14,16),(18,20)])
        self.assertEqual([r['strictContained'] for r in refs],[0,0])
        self.assertTrue(all(r['strictTouching']>0 for r in refs))


if __name__=='__main__':
    unittest.main()
