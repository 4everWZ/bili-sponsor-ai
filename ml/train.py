"""Tiny supervised character model, trained on original synthetic text, not production labels."""
from pathlib import Path
import json, unicodedata
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT=Path(__file__).resolve().parents[1]; DIM=2048
LABELS=['sponsor','selfpromo','organic']
BRANDS=['星桥科技','青树商城','白鲸桌面','云杉工作室','南星数据','蓝港软件','白鹭品牌','墨海相机','山谷云','晨雾笔记']
PRODUCTS=['插线板','键盘','笔记软件','电脑配件','耳机','旅行杯','学习工具','显示器','阅读灯']
TRAIN={
 'sponsor':[
 '本期视频由{b}赞助播出，点击简介了解这次合作。','感谢{b}对本期节目的赞助与支持，链接就在下方。','接下来插播一段{b}的品牌合作内容，大家可以去看看。','这次和{b}合作了，购买{p}可以使用评论区里的优惠码。','本视频含有{b}的付费推广，感谢品牌方提供支持。','这次商业合作的伙伴是{b}，专属优惠链接放在简介。','{b}邀请我介绍他们新推出的{p}，感谢品牌赞助。','今天的节目获得了{b}的广告合作，购买可享优惠。','感谢赞助商{b}支持这期节目，下面介绍他们的服务。','这一段是品牌赞助口播，感谢{b}提供的合作费用。','用了我的专属口令购买{b}的{p}，活动本周截止，感谢赞助。','这一期的推广由{b}委托，使用优惠码可以立减。'],
 'selfpromo':[
 '我自己的店铺上架了新的{p}，感兴趣可以到我的主页看看。','我的周边今天开卖啦，想支持我的创作可以到小店购买。','我做了一套自己的课程，链接放在我的专栏里。','喜欢这个频道的话可以开通我的会员，支持我们更新。','我自己设计的{p}已经放在自己的小店，欢迎试试。','我把新的个人服务放在主页，如果想报名可以点击。','我的付费专栏推出了新的教程，谢谢大家支持。','这里推荐一下我自己做的{p}，订单链接在主页。','我运营的独立店铺今天上新了，感谢支持我的工作室。','想入手我的自制周边可以去我的小店，下周会补货。','我开了一个自己的会员计划，会把独家内容放进去。','我自己写的新教程发售啦，大家可以在频道主页购买。'],
 'organic':[
 '这次测评我自己花钱买了{b}的{p}，没有任何商业合作。','新闻说{b}昨天推出了新款{p}，我们来分析市场变化。','我自己一直在用这个{p}，觉得性价比一般。','谈谈节目里广告的识别，为什么有些赞助口播特别明显。','{b}的{p}和另一款相比，材料与做工差距很大。','我不推荐购买{b}的{p}，它有三个很严重的缺点。','这是记录日常使用体验，不是广告，也没有赞助。','{b}以前赞助过活动，我们从公开资料讨论这家公司。','从数据来看{p}销量减少，和最近价格变化有关。','今天我用{p}把这个程序的错误复现出来。','优惠信息可以对比价格，但我们没有收取推广费用。','这里有个来自{b}的例子，不代表我推荐他们。','有人问过课程和会员是什么区别，今天解释这两个概念。','我在分析自己的店铺数据，这是一个技术展示案例。','屏幕上展示的是{b}的{p}外观，不需要点击任何链接。','这款产品广告宣传的参数和实测有差异。','感谢大家观看本期节目，明天继续更新普通教程。','今天来做一个免费的计算题，和商品没关系。'],
}
HOLDOUT=[
 ('sponsor','这条内容是在和商家合作后制作的，感谢厂商为本视频提供经费。'),
 ('sponsor','这次品牌投放找到了我，大家使用口令可以领取专属折扣。'),
 ('sponsor','节目制作费用由合作伙伴承担，谢谢品牌对节目的支持。'),
 ('sponsor','这几分钟属于品牌方的商业广告时间，详情如下。'),
 ('selfpromo','我的个人作品集新增收费内容，想看可以从主页进去。'),
 ('selfpromo','支持我长期创作的方法是成为频道会员。'),
 ('selfpromo','自己的手作钥匙扣今日发货，欢迎来店里选购。'),
 ('selfpromo','我最近录了一套付费教学内容，在个人专栏开放报名。'),
 ('organic','我们先对这款商品的续航进行评测，购买过程完全是自费。'),
 ('organic','商业赞助和个人推荐都属于视频的一部分，我们分析监管规则。'),
 ('organic','这条新闻说白桦公司买了企业广告，广告费用增加了三成。'),
 ('organic','比较两种课程平台的使用成本，没有推广，也不收任何钱。'),
]
def hash_chars(chars):
    h=2166136261
    for c in chars:h=((h^ord(c))*16777619)&0xffffffff
    return h%DIM
def featurize(text):
    chars=[c for c in unicodedata.normalize('NFKC',text).lower() if unicodedata.category(c)[0] in 'LN'][:256]
    out=np.zeros(DIM,dtype=np.float32)
    for i in range(len(chars)):
        for n in range(1,4):
            if i+n<=len(chars):out[hash_chars(chars[i:i+n])]+=1
    np.log1p(out,out=out)
    norm=np.linalg.norm(out)
    if norm:out/=norm
    return out
def main():
    samples=[]
    for label,templates in TRAIN.items():
        for i,template in enumerate(templates):
            for j,brand in enumerate(BRANDS):
                samples.append((label,template.format(b=brand,p=PRODUCTS[(i+j)%len(PRODUCTS)])))
    x=np.stack([featurize(t) for _,t in samples]);y=np.array([LABELS.index(l) for l,_ in samples])
    model=LogisticRegression(random_state=1,C=80,max_iter=300,class_weight='balanced').fit(x,y)
    w=np.ascontiguousarray(model.coef_.T,dtype='float32');b=model.intercept_.astype('float32')
    dest=ROOT/'public'/'model';dest.mkdir(exist_ok=True,parents=True)
    (dest/'linear.bin').write_bytes(np.concatenate([w.ravel(),b]).astype('<f4').tobytes())
    graph=helper.make_graph([helper.make_node('MatMul',['features','weights'],['weighted']),helper.make_node('Add',['weighted','bias'],['logits']),helper.make_node('Softmax',['logits'],['probabilities'],axis=1)],'synthetic-character-ngram',
        [helper.make_tensor_value_info('features',TensorProto.FLOAT,['batch',DIM])],
        [helper.make_tensor_value_info('probabilities',TensorProto.FLOAT,['batch',3])],
        [numpy_helper.from_array(w,name='weights'),numpy_helper.from_array(b,name='bias')])
    artifact=helper.make_model(graph,producer_name='bili-sponsor-ai',opset_imports=[helper.make_opsetid('',17)],ir_version=9)
    onnx.checker.check_model(artifact);onnx.save(artifact,dest/'linear.onnx')
    test_x=np.stack([featurize(t) for _,t in HOLDOUT]);test_y=[LABELS.index(l) for l,_ in HOLDOUT]
    probs=model.predict_proba(test_x)
    predictions=np.argmax(probs,axis=1)
    result={'source':'hand-written synthetic template families, no Bilibili video transcripts','train_examples':len(samples),'train_template_families':sum(map(len,TRAIN.values())),'heldout_examples':len(HOLDOUT),'labels':LABELS,
            'heldout_confusion_matrix':confusion_matrix(test_y,predictions,labels=range(3)).tolist(),'heldout_accuracy':float(np.mean(predictions==test_y)),
            'note':'This synthetic sanity check is not real-video accuracy or calibration.',
            'cases':[{'expected':l,'text':t,'probabilities':p.tolist()} for (l,t),p in zip(HOLDOUT,probs)]}
    (ROOT/'docs'/'synthetic-eval.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
