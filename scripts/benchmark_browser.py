"""Drive the actual local page in Chromium. Synthetic transcript, fresh contexts, no network after setup."""
import contextlib, functools, http.server, json, os, platform, statistics, threading, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self,*args): pass
def matched_metrics(pred,truth):
    def intersection(a,b):return max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
    pairs=[]
    for i,a in enumerate(pred):
        for j,b in enumerate(truth):
            if a['label']==b['label']:
                overlap=intersection(a,b)
                if overlap:
                    iou=overlap/(a['end']-a['start']+b['end']-b['start']-overlap)
                    if iou>=.5:pairs.append((iou,i,j))
    matched_p=set();matched_t=set()
    for _,i,j in sorted(pairs,reverse=True):
        if i not in matched_p and j not in matched_t:matched_p.add(i);matched_t.add(j)
    false_seconds=sum(a['end']-a['start']-sum(intersection(a,b) for b in truth if a['label']==b['label']) for a in pred)
    tp=len(matched_p);p=tp/len(pred) if pred else 0;r=tp/len(truth) if truth else 0
    return {'matches_iou_0_5':tp,'precision':p,'recall':r,'false_or_wrong_label_seconds':round(false_seconds,3)}
def main():
    fixture=json.loads((ROOT/'public/fixtures/demo.json').read_text())
    results=[]; errors=[]; requests=[]
    handler=functools.partial(Handler,directory=ROOT)
    with http.server.ThreadingHTTPServer(('127.0.0.1',0),handler) as server:
      threading.Thread(target=server.serve_forever,daemon=True).start()
      url=f'http://127.0.0.1:{server.server_port}/'
      with sync_playwright() as pw:
        launch={'headless':True}
        if os.environ.get('CHROME_BIN'):launch['executable_path']=os.environ['CHROME_BIN']
        browser=pw.chromium.launch(**launch)
        browser_info={'version':browser.version,'platform':platform.platform(),'arch':platform.machine()}
        for i in range(3):
          ctx=browser.new_context();p=ctx.new_page()
          p.on('pageerror',lambda e:errors.append(str(e)))
          p.on('request',lambda r:requests.append(r.url))
          p.add_init_script("""window.longTasks=[]; window.observation=PerformanceObserver.supportedEntryTypes.includes('longtask'); if(window.observation)new PerformanceObserver(list=>window.longTasks.push(...list.getEntries().map(e=>e.duration))).observe({entryTypes:['longtask']})""")
          p.goto(url,wait_until='networkidle')
          # Benchmark clicks the exact rendered control; same app actions as a human.
          p.click('#compare')
          p.wait_for_function('window.lastResults?.length===3 || window.lastError',timeout=120000)
          if p.evaluate('window.lastError'):raise AssertionError(p.evaluate('window.lastError'))
          outs=p.evaluate('window.lastResults')
          assert p.locator('#metrics tbody tr').count()==3
          assert [o['engine'] for o in outs]==['onnx','js','rules']
          assert all(o['status']=='ready' and o['metrics']['windowCount']==240 for o in outs)
          assert [(s['start'],s['end'],s['label']) for s in outs[0]['segments']]==[(s['start'],s['end'],s['label']) for s in outs[1]['segments']]
          for o in outs:o['synthetic_segment_metrics']=matched_metrics(o['segments'],fixture['truth'])
          result={'run':i+1,'runs':outs,'page_long_tasks_ms':p.evaluate('window.longTasks'),'long_task_observer_supported':p.evaluate('window.observation')}
          results.append(result)
          browser_info.update(p.evaluate('({userAgent:navigator.userAgent, hardwareConcurrency:navigator.hardwareConcurrency, deviceMemoryGiB:navigator.deviceMemory, crossOriginIsolated:crossOriginIsolated})'))
          if i==0:
            # Same UI: caching and missing data handling.
            p.select_option('#engine','js');p.evaluate('window.lastResults=null');p.click('#run');p.wait_for_function('window.lastResults?.[0]?.status==="ready"')
            p.evaluate('window.lastResults=null');p.click('#run');p.wait_for_function('window.lastResults?.[0]?.status==="cached"')
            p.select_option('#source','file');p.locator('#file').set_input_files({'name':'empty.json','mimeType':'application/json','buffer':b'{"body":[]}'})
            p.evaluate('window.lastResults=null');p.click('#run');p.wait_for_function('window.lastResults?.[0]?.status==="unavailable"')
            # Run cancellation via real UI while an actual worker is initializing.
            p.select_option('#source','demo');p.select_option('#engine','onnx');p.click('#run');p.click('#cancel');assert p.locator('#status').inner_text()=='已取消'
          ctx.close()
        browser.close()
      server.shutdown()
    assert not errors,errors
    external=[u for u in requests if not u.startswith(url) and not u.startswith('blob:')]
    assert not external,external
    fields=['initMs','warmupMs','p50WindowMs','p95WindowMs','inferenceMs','totalMs','modelBytes','runtimeBytes','windowCount']
    medians={}
    for k in ('onnx','js','rules'):
      matches=[next(o for o in r['runs'] if o['engine']==k) for r in results]
      medians[k]={f:round(statistics.median(o['metrics'][f] for o in matches),3) for f in fields}
      medians[k]['synthetic_segment_metrics']=matches[0]['synthetic_segment_metrics']
      medians[k]['segments']=matches[0]['segments']
    report={'browser':browser_info,'fixture':'original synthetic 600s, 240 cues; no real-video metrics','run_count':3,'cold_context_per_run':True,'runtime_order':'onnx -> JS same weights -> rules; page requested by Playwright','medians':medians,'long_tasks_ms': [r['page_long_tasks_ms'] for r in results],'external_request_count':len(external),'cache_empty_cancel_test':'passed','runs':results}
    (ROOT/'docs/browser-benchmark.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps({k:v for k,v in report.items() if k!='runs'},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
