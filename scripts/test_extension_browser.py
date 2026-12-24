"""Actual MV3 browser test against a controlled local Bilibili-shaped player fixture.

No request reaches live Bilibili: its player, metadata and subtitle HTTPS URLs are routed
to original fixtures by Playwright. A disposable copy gives the test harness Bilibili host
access in lieu of a human toolbar click. The production manifest uses activeTab only.
"""
import base64,hashlib,json,os,shutil,subprocess,tempfile
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT/'dist'/'extension'
BVID='BV1Unit2Test'
CID='444'
URL=f'https://www.bilibili.com/video/{BVID}/'
CDN='https://aisubtitle.hdslb.com/fixture.json'
KEYS={'img_url':'https://i0.hdslb.com/bfs/wbi/0123456789abcdef0123456789abcdef.png',
      'sub_url':'https://i0.hdslb.com/bfs/wbi/fedcba9876543210fedcba9876543210.png'}
HTML=f"""<!doctype html><meta charset="utf-8"><title>Isolated fixture, not a live video</title>
<div id="bilibili-player" style="width:640px;height:160px;background:#d7dfe5"><video></video></div>
<script>
window.player={{getManifest:()=>({{bvid:'{BVID}',cid:'{CID}',p:1}})}};
window.__INITIAL_STATE__={{videoData:{{bvid:'{BVID}',pages:[{{page:1,cid:{CID},duration:600}}]}}}};
window.__seekWrites=0;
Object.defineProperty(document.querySelector('video'),'currentTime',{{get:()=>0,set:()=>window.__seekWrites++}});
</script>"""
def main():
    if not (EXT/'manifest.json').is_file():raise RuntimeError('npm run build:extension first')
    production=json.loads((EXT/'manifest.json').read_text())
    assert production['permissions']==['activeTab','scripting']
    assert not any('www.bilibili.com' in host for host in production['host_permissions'])
    fixture=json.loads((ROOT/'public'/'fixtures'/'demo.json').read_text())
    state={'mode':'ready','nav':0,'player':0,'cdn':0}
    errors=[]
    with tempfile.TemporaryDirectory(prefix='bili-extension-browser-') as tmp:
        tmp=Path(tmp);extension=tmp/'extension';shutil.copytree(EXT,extension)
        # Only the isolated fixture copy has this extra host permission to substitute for the
        # inaccessible toolbar user gesture in a headless run. It is never packaged/released.
        m=json.loads((extension/'manifest.json').read_text())
        m['host_permissions'].append('https://www.bilibili.com/*')
        # A fresh public test key gives a deterministic extension ID independent of
        # service-worker startup (the production extension intentionally has none).
        private=subprocess.check_output(['openssl','genpkey','-algorithm','RSA','-pkeyopt','rsa_keygen_bits:2048'],stderr=subprocess.DEVNULL)
        public=subprocess.check_output(['openssl','pkey','-pubout','-outform','DER'],input=private,stderr=subprocess.DEVNULL)
        del private
        m['key']=base64.b64encode(public).decode('ascii')
        extension_id=''.join(chr(ord('a')+int(d,16)) for d in hashlib.sha256(public).hexdigest()[:32])
        (extension/'manifest.json').write_text(json.dumps(m),encoding='utf-8')
        with sync_playwright() as p:
            opts={'channel':'chromium','headless':os.environ.get('EXTENSION_TEST_HEADED')!='1','ignore_default_args':['--disable-extensions'],'args':[f'--disable-extensions-except={extension}',f'--load-extension={extension}']}
            if os.environ.get('CHROME_BIN'):opts.update(executable_path=os.environ['CHROME_BIN'])
            ctx=p.chromium.launch_persistent_context(str(tmp/'profile'),**opts)
            try:
                def page_route(route):
                    # Fail closed when test navigates elsewhere on Bilibili.
                    if route.request.url.startswith(URL):route.fulfill(status=200,content_type='text/html',body=HTML)
                    else:route.abort()
                def api_route(route):
                    u=urlparse(route.request.url)
                    cors={'access-control-allow-origin':'https://www.bilibili.com','access-control-allow-credentials':'true'}
                    if u.path=='/x/web-interface/nav':
                        state['nav']+=1
                        if state['mode']=='blocked':route.fulfill(status=412,headers=cors,body='blocked');return
                        route.fulfill(status=200,headers=cors,json={'code':0,'data':{'wbi_img':KEYS}})
                    elif u.path=='/x/player/wbi/v2':
                        state['player']+=1
                        q=parse_qs(u.query)
                        assert q['bvid']==[BVID] and q['cid']==[CID] and len(q['w_rid'][0])==32
                        tracks=[] if state['mode']=='login' else [{'lan':'ai-zh','id_str':'fixture-track','subtitle_url':CDN}]
                        route.fulfill(status=200,headers=cors,json={'code':0,'data':{'bvid':BVID,'cid':CID,'need_login_subtitle':state['mode']=='login','subtitle':{'subtitles':tracks}}})
                    else:route.abort()
                def cdn_route(route):
                    state['cdn']+=1
                    assert route.request.url==CDN
                    route.fulfill(status=200,content_type='application/json',body=json.dumps({'body':fixture['body']},ensure_ascii=False),headers={'access-control-allow-origin':'*'})
                # Fail closed for unexpected HTTPS requests: later precise routes override this.
                ctx.route('https://**/*',lambda r:r.abort())
                ctx.route('https://www.bilibili.com/**',page_route)
                ctx.route('https://api.bilibili.com/**',api_route)
                ctx.route('https://aisubtitle.hdslb.com/**',cdn_route)
                page=ctx.new_page();page.on('pageerror',lambda e:errors.append(str(e)));page.goto(URL,wait_until='load')
                pop=ctx.new_page();pop.on('pageerror',lambda e:errors.append(str(e)))
                try:
                    pop.goto(f'chrome-extension://{extension_id}/extension/popup.html',timeout=15000)
                    expect(pop.locator('#analyze')).to_have_text('分析当前 B 站视频',timeout=10000)
                    assert pop.evaluate('chrome.runtime.id')==extension_id
                except Exception:
                    # Print only the isolated test browser's extension loading UI for diagnosis.
                    diag=ctx.new_page();diag.goto('chrome://extensions/',timeout=10000)
                    print('Test extension discovery:',diag.locator('extensions-item').evaluate_all('(items)=>items.map(i=>({id:i.id,name:i.data?.name,state:i.data?.state}))'),flush=True)
                    raise
                # Run the popup's same exported composition path through real Chrome scripting APIs.
                run="""async (url)=>{const tabs=await chrome.tabs.query({url:url+'*'}); if(tabs.length!==1)throw Error('fixture tab ambiguous');
                  const m=await import(chrome.runtime.getURL('extension/analyze.mjs'));return await m.createExtensionAnalyzer().analyze(tabs[0].id);}"""
                out=pop.evaluate(run,URL)
                assert out['status']=='ready',out
                assert out['rendered']==3,out
                assert [(x['label'],x['start'],x['end']) for x in out['segments']]==[('sponsor',102.5,130),('selfpromo',302.5,325),('sponsor',480,510)],out
                panel=page.locator('#bili-sponsor-ai-marker-panel')
                expect(panel).to_have_attribute('data-status','ready')
                expect(panel.locator('.segment')).to_have_count(3)
                assert page.evaluate('window.__seekWrites')==0
                assert state['cdn']==1
                hit=pop.evaluate(run,URL)
                assert hit['status']=='cached',hit
                assert state['cdn']==1,'cache should not re-download currently authorized track'
                expect(panel).to_have_attribute('data-status','cached')
                # Normal login-gated track is never fetched or treated as cached.
                state['mode']='login';login=pop.evaluate(run,URL)
                assert login['status']=='login-required',login
                assert state['cdn']==1;expect(panel).to_have_attribute('data-status','login-required')
                # A 412 is one request and stops, never tries another website route.
                state['mode']='blocked';before=(state['nav'],state['player'],state['cdn'])
                blocked=pop.evaluate(run,URL)
                assert blocked['status']=='access-unavailable',blocked
                assert (state['nav'],state['player'],state['cdn'])==(before[0]+1,before[1],before[2])
                expect(panel).to_have_attribute('data-status','access-unavailable')
                page.evaluate("history.replaceState({},'',location.pathname+'?p=2')")
                expect(panel).to_have_count(0,timeout=3000)
                assert page.evaluate('window.__seekWrites')==0
                assert not errors,errors
                report={'browserVersion':ctx.browser.version if ctx.browser else 'Chromium persistent context',
                        'userAgent':page.evaluate('navigator.userAgent'),'fixtureOnly':True,'target':'Mocked Bilibili ordinary-video HTTPS origin; no network to live site',
                        'extensionLoaded':True,'segments':out['segments'],'workerMetrics':out.get('metrics'),
                        'checks':['signed page-owned metadata request','three real worker candidates','rendered shadow panel','no seek','duplicate cache without CDN fetch','login-required marker','412 stops','part change clears panel']}
                print(json.dumps(report,ensure_ascii=False,indent=2))
            finally:ctx.close()
if __name__=='__main__':main()
