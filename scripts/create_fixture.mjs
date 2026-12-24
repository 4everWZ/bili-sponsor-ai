import {writeFile} from 'node:fs/promises';
// Original, synthetic, explicitly annotated 10 minute video surrogate with mixed context and hard negatives.
const cues=[],truth=[];
const sets={
  organic:['今天我们来比较两种显示器的响应速度。','测量时先把亮度固定，然后记录响应结果。','这款产品是我自己花钱买的，没有商业合作。','主播的广告和促销经常会用折扣词，接下来讨论这个现象。','实际结果和品牌介绍的数据差异比较明显。','现在看到的是程序界面，我们测试新的功能。','扫描的结果存在不同的噪声，需要重新分析。','有些观众推荐这款产品，但我并没有收取推广费用。'],
  sponsor:['本期视频由星桥科技赞助播出，感谢赞助商。','感谢星桥科技对本期节目的赞助与支持。','这次商业合作的伙伴是星桥科技，专属优惠链接放在简介。','本视频含有星桥科技的付费推广，感谢品牌方提供支持。','这次品牌赞助的伙伴是星桥科技，感谢商业合作。'],
  selfpromo:['我的周边今天开卖啦，想支持我的创作可以到小店购买。','我自己的店铺上架了新的笔记软件，感兴趣可以到我的主页看看。','我的付费专栏推出了新的教程，谢谢大家支持。','喜欢这个频道的话可以开通我的会员，支持我们更新。','我自己写的新教程发售啦，大家可以在频道主页购买。']
};
const plan=[[0,100,'organic'],[100,130,'sponsor'],[130,300,'organic'],[300,325,'selfpromo'],[325,480,'organic'],[480,510,'sponsor'],[510,600,'organic']];
for(const [start,end,label] of plan){if(label!=='organic')truth.push({start,end,label});for(let t=start,n=0;t<end;t+=2.5,n++)cues.push({from:t,to:Math.min(t+2.5,end),content:sets[label][n%sets[label].length]});}
await writeFile(new URL('../public/fixtures/demo.json',import.meta.url),JSON.stringify({identity:{bvid:'synthetic-demo',cid:'1',duration:600},body:cues,truth},null,2));
