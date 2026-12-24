import unittest
from build_dataset import windows,partition
from import_bsb_labels import join

class CorpusTests(unittest.TestCase):
    def test_unknown_is_not_organic(self):
        r={'bvid':'BVfixture','cid':'1','duration':30,'cues':[{'start':0,'end':30,'text':'测试'}],
           'labels':[{'start':0,'end':10,'label':'sponsor'},{'start':20,'end':30,'label':'organic'}],
           'provenance':{'source':'synthetic self-created','permission':'owner-authored fixture'}}
        w=list(windows(r))
        self.assertTrue(w);self.assertTrue(all((x['label']=='sponsor' and x['start']<2.5) or (x['label']=='organic' and x['start']>=20) for x in w))
        self.assertEqual({x['split']for x in w},{partition(r['bvid'])})
        r['cid']='2';self.assertEqual({x['split']for x in windows(r)},{partition(r['bvid'])})
    def test_preserve_prior_split_and_verify_caption_timings(self):
        p={'videoID':'BVfixture','cid':'1','duration':5,'source':'bili_cc','sub_lan':'ai-zh','split':'test','label_tier':'clean_v1','cues':[{'from':0,'to':5}],'positives':[]}
        c={'bvid':'BVfixture','cid':'1','duration':5,'sub_lan':'ai-zh','cues':[{'start':0,'end':5,'text':'示例'}],'provenance':{'source':'original caption','permission':'creator-approved'}}
        self.assertEqual(join(p,c)['labels'],[])
        r=join(p,c,allow_clean_negatives=True)
        self.assertEqual(r['split'],'test');self.assertFalse(r['reviewed_full_video']);self.assertEqual({w['split'] for w in windows(r)},{'test'})
        c['cues'][0]['start']=1
        with self.assertRaises(ValueError):join(p,c)
    def test_requires_recorded_permission(self):
        with self.assertRaises(ValueError):list(windows({'bvid':'BVfixture','cid':'1','duration':5,'cues':[],'labels':[]}))
if __name__=='__main__':unittest.main()
