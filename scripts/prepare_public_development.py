"""Materialize the frozen development evaluation set only, with source-reviewed corrections."""
import argparse,gzip,hashlib,json,subprocess
from pathlib import Path
from collections import Counter

REVISION="2d9bc2d0aab40b140617f98a53c8b195c49bd843"
MANIFEST="eval/benchmarks/content-438-v1/manifest.json"
MANIFEST_SHA="9293860c178d883a8a809e21829a24c366b013cd89a4a88b01ca1dd1a27b074a"
REPRESENTATIVE_SEED="bili-sponsor-ai-creator-representative-2026-12-25"
def digest(v):return hashlib.sha256(v).hexdigest()
def read_bytes(root,name,expected):
    p=(root/name).resolve()
    assert root in p.parents
    v=p.read_bytes();assert digest(v)==expected,"frozen source changed"
    return v
def identity(x):return str(x["bvid"]),str(x["cid"]),float(x["duration"])
def cut(ranges,start,end):
    out=[]
    for x in ranges:
        if x["end"]<=start or x["start"]>=end:out.append(x)
        else:
            if x["start"]<start:out.append({**x,"end":start})
            if x["end"]>end:out.append({**x,"start":end})
    return out
def apply_corrections(review,decisions,human):
    result={**review,"segments":list(review["segments"]),"normalSpeechRanges":list(review["normalSpeechRanges"])}
    for d in decisions:
        if d["bvid"]!=review["bvid"]:continue
        confirmed=human[d["bvid"]]["segments"][d["humanSegmentIndex"]]
        assert confirmed["skipConfidence"]=="high" and all(confirmed[k]==d[k] for k in ("start","end","skipDecision"))
        matching=[i for i,s in enumerate(result["segments"]) if all(s[k]==d["replaces"][k] for k in ("start","end","skipDecision"))]
        assert len(matching)==1
        old=result["segments"].pop(matching[0]);start,end=confirmed["start"],confirmed["end"]
        result["segments"].extend(cut([old],start,end))
        result["segments"].append({**confirmed,"confidence":"high"})
        if confirmed["skipDecision"]=="skip":result["normalSpeechRanges"]=cut(result["normalSpeechRanges"],start,end)
    return result
def prepare(root,output):
    root=root.resolve();output=output.resolve()
    assert output.is_relative_to(Path(__file__).resolve().parents[1]/"data")
    assert subprocess.check_output(["git","-C",root,"rev-parse","HEAD"],text=True).strip()==REVISION
    m=json.loads(read_bytes(root,MANIFEST,MANIFEST_SHA))
    dev=[x for x in m["records"] if x["split"]=="development"];val=[x for x in m["records"] if x["split"]=="validation"]
    assert len(dev)==413 and len(val)==25 and len({identity(x)[:2] for x in dev})==413
    assert not {x["author"] for x in dev}&{x["author"] for x in val}
    assert not {x["bvid"] for x in dev}&{x["bvid"] for x in val}
    reps={}
    for x in dev:
        rank=digest((REPRESENTATIVE_SEED+"\0"+x["bvid"]).encode());g=x["author"]
        if g not in reps or rank<reps[g][0]:reps[g]=(rank,x["bvid"])
    assert len(reps)==219
    h=m["inputs"][2];human={x["bvid"]:x for x in json.loads(read_bytes(root,h["humanSource"],h["humanSourceSha256"]))["records"]}
    corrections=json.loads(read_bytes(root,h["corrections"],h["correctionsSha256"]))
    archive_info=json.loads((root/"eval/labels/assistant-content-351-20261004/source-bundles.json").read_text())["bundles"][0]
    archive=gzip.decompress(read_bytes(root,archive_info["file"],archive_info["compressedSha256"]))
    assert digest(archive)==archive_info["sha256"]
    old={identity(x)[:2]:x for x in map(json.loads,archive.splitlines())};assert len(old)==351
    counts=Counter();out=[]
    for item in dev:
        wrapper=json.loads(read_bytes(root,item["recordFile"],item["recordSha256"]));review=wrapper["record"]
        if item["cohort"]=="old351":
            assert item["transcriptSha256"]==archive_info["sha256"];source=old[identity(item)[:2]]
        else:
            source=json.loads(read_bytes(root,item["transcriptFile"],item["transcriptSha256"]))
            assert review["reviewStatus"]=="reviewed" and wrapper["communityAdLabelsSeen"] is False and wrapper["danmakuJumpTimesSeen"] is False
            assert review["readCoverage"]["allRowsRead"] and review["readCoverage"]["subtitleRows"]==len(source["subtitles"])
        assert identity(item)==identity(review)==identity(source)
        assert review["fullTranscriptRead"] and wrapper["algorithmPredictionsSeen"] is False and source["subtitles"]
        review=apply_corrections(review,corrections["decisions"],human)
        skip=[{"start":x["start"],"end":x["end"]} for x in review["segments"] if x["confidence"]=="high" and x["skipDecision"]=="skip"]
        keep=[{"start":x["start"],"end":x["end"]} for x in review["normalSpeechRanges"]+[v for v in review["segments"] if v["confidence"]=="high" and v["skipDecision"]=="keep"]]
        for v in skip+keep:assert 0<=v["start"]<v["end"]<=item["duration"]+.001
        assert not any(min(a["end"],b["end"])-max(a["start"],b["start"])>1e-8 for a in skip for b in keep)
        human_reviewed=item["bvid"] in human and str(human[item["bvid"]]["cid"])==str(item["cid"])
        representative=reps[item["author"]][1]==item["bvid"]
        counts.update({"videos":1,"reviewedSkipSegments":len(skip),"videosWithReviewedSkip":bool(skip),"humanOverlapVideos":human_reviewed,"declaredSampledFrameReviewVideos":"frame" in wrapper["modality"],"creatorRepresentativeVideos":representative,item["cohort"]:1})
        out.append({"scope":"public evaluation only; never train","bvid":item["bvid"],"cid":str(item["cid"]),"duration":item["duration"],"creatorGroup":digest(item["author"].encode()),"creatorRepresentative":representative,"cohort":item["cohort"],"humanOverlap":human_reviewed,"modality":wrapper["modality"],"uncertainSegments":item["uncertainSegments"],"sourceRecordSha256":item["recordSha256"],"sourceTranscriptSha256":item["transcriptSha256"],"subtitles":source["subtitles"],"skip":skip,"keep":keep})
    output.write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in out),encoding="utf-8")
    print(json.dumps({"sourceRevision":REVISION,"manifestSha256":MANIFEST_SHA,"creators":len(reps),"representativeSeed":REPRESENTATIVE_SEED,"scope":"evaluation only",**counts},indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("benchmark_root",type=Path);p.add_argument("output",type=Path);a=p.parse_args();prepare(a.benchmark_root,a.output)
