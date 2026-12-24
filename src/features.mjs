export const DIM=2048;
export const LABELS=['sponsor','selfpromo','organic'];
export const VERSION='char-ngram-v1-fnv1a-d2048';
function normalize(text) {
  return Array.from(text.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'')).slice(0,256);
}
function hash(s) {
  let h=2166136261;
  for (const c of s) { h=Math.imul((h^c.codePointAt(0))>>>0,16777619)>>>0; }
  return h%DIM;
}
export function features(text) {
  const chars=normalize(text), out=new Float32Array(DIM);
  for(let i=0;i<chars.length;i++) for(let n=1;n<=3 && i+n<=chars.length;n++) out[hash(chars.slice(i,i+n))]++;
  let sum=0;
  for(let i=0;i<DIM;i++){out[i]=Math.log1p(out[i]);sum+=out[i]*out[i];}
  if(sum>0) for(let i=0;i<DIM;i++) out[i]/=Math.sqrt(sum);
  return out;
}
export function predictJS(x,model) {
  const scores=Array.from(model.bias);
  for(let j=0;j<DIM;j++) for(let k=0;k<3;k++) scores[k]+=x[j]*model.weights[j*3+k];
  const max=Math.max(...scores), ex=scores.map(v=>Math.exp(v-max)), sum=ex.reduce((a,b)=>a+b,0);
  return ex.map(v=>v/sum);
}
export function ruleBaseline(text) {
  const sponsor=/本期.{0,15}(赞助|贊助|品牌合作)|感谢.{0,16}(赞助|贊助)|本视频.{0,15}(推广|贊助|赞助)|广告合作|商业合作|商業合作|付费推广|品牌方.{0,10}(提供|赞助)/u.test(text);
  const self=/我的.{0,12}(店铺|課程|课程|周边|会员|网店)|我的.{0,12}(商品|专栏)|自己做的.{0,10}(周边|课程)|我的小店|我的频道会员/u.test(text);
  const neg=/没有.{0,7}(赞助|合作|推广)|无.{0,5}(广告|赞助)|不是.{0,7}(广告|赞助)|自费购买|自掏腰包|拒绝.{0,6}赞助|未收.{0,4}费用|谈谈.{0,7}广告/u.test(text);
  if (neg) return [0.05,0.05,.90];
  return sponsor ? [.97,.01,.02] : self ? [.01,.97,.02] : [.05,.05,.90];
}
