"""Read-only anonymous P0. Print metadata only; never collect or store subtitles."""
import argparse, hashlib, json, time, urllib.request, urllib.parse, urllib.error

PERMUTATION = [46,47,18,2,53,8,23,32,15,50,10,31,58,3,45,35,27,43,5,49,33,9,42,19,29,28,14,39,12,38,41,13,37,48,7,16,24,55,40,61,26,17,0,1,60,51,30,4,22,25,54,21,56,59,6,63,57,62,11,36,20,34,44,52]
BASE='https://api.bilibili.com'
def request(path, query=None):
    url=BASE+path+('?' + urllib.parse.urlencode(query) if query else '')
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'BiliSponsorAI-MVP/0.1'}),timeout=18) as r:
        return json.load(r), r.status

def main():
    parser=argparse.ArgumentParser();parser.add_argument('bvid',nargs='?',default='BV1MU411S7iJ');parser.add_argument('--page',type=int,default=1);args=parser.parse_args()
    out={'bvid':args.bvid,'page':args.page,'authenticated':False}
    try:
        j,status=request('/x/web-interface/view',{'bvid':args.bvid})
        out.update(view_http=status,view_code=j.get('code'))
        if j.get('code')!=0: return out
        d=j['data'];page=next(p for p in d['pages'] if p['page']==args.page)
        out.update(cid=page['cid'],duration=page['duration'])
        nav,status=request('/x/web-interface/nav')
        out.update(nav_http=status,nav_code=nav.get('code'))
        images=nav['data']['wbi_img']
        keys=''.join(urllib.parse.urlparse(images[key]).path.rsplit('/',1)[-1].split('.')[0] for key in ['img_url','sub_url'])
        mixin=''.join(keys[i] for i in PERMUTATION)[:32]
        q={'bvid':args.bvid,'cid':str(page['cid']),'wts':str(round(time.time()))}
        encoded=urllib.parse.urlencode(sorted(q.items()))
        q['w_rid']=hashlib.md5((encoded+mixin).encode()).hexdigest()
        player,status=request('/x/player/wbi/v2',q)
        data=player.get('data') or {}; subtitle=data.get('subtitle') or {}
        tracks=subtitle.get('subtitles') or []
        out.update(player_http=status,player_code=player.get('code'),need_login_subtitle=data.get('need_login_subtitle',subtitle.get('need_login_subtitle')),track_count=len(tracks),languages=[t.get('lan') for t in tracks])
        return out
    except (urllib.error.URLError,KeyError,ValueError,StopIteration) as e:
        if isinstance(e,urllib.error.HTTPError):out.update(error='HTTPError',http_status=e.code)
        else: out.update(error=type(e).__name__)
        return out
if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False,indent=2))
