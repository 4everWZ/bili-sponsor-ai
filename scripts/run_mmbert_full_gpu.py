"""Frozen FP16 mmBERT development-only batch inference on a single CUDA GPU."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import torch
import onnxruntime as ort
from tokenizers import Tokenizer
from run_mmbert_prior import infer, read_cues, MODEL_REVISION, REVISION

FILES={
 "config.json":(2220,None),"postprocess.json":(400,None),"tokenizer_config.json":(544,None),
 "tokenizer.json":(34363188,"609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f"),
 "onnx/model_fp16.onnx":(727403,"90f1cad224aae41a78a8111cfb224f560b574a0af740bd1b51ef2a322aedcdfd"),
 "onnx/model_fp16.onnx_data":(281249280,"2d0a31cbf384ab4a9ddb11439a7773e796beaa76e32ac5fcd2f029c3d572d4b3")
}

def sample_peak(stop, samples):
    while not stop.is_set():
        try:
            text=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory","--format=csv,noheader,nounits"],text=True,timeout=5)
            for row in text.splitlines():
                pid,mib=(x.strip() for x in row.split(","))
                if int(pid)==os.getpid() and mib.isdigit():samples.append(int(mib))
        except (ValueError,subprocess.SubprocessError):pass
        stop.wait(.5)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("input",type=Path);parser.add_argument("model",type=Path);parser.add_argument("output",type=Path);a=parser.parse_args()
    data_root=Path(__file__).resolve().parents[1]/"data"
    assert a.output.resolve().is_relative_to(data_root)
    rows=[json.loads(x) for x in a.input.read_text().splitlines() if x.strip()]
    assert len(rows)==413 and len({x["creatorGroup"] for x in rows})==219
    assert all(x["scope"]=="public evaluation only; never train" for x in rows)
    assert torch.cuda.device_count()==1 and "CUDAExecutionProvider" in ort.get_available_providers()
    for name,(size,digest) in FILES.items():
        p=a.model/name;assert p.stat().st_size==size
        if digest:
            with p.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    config=json.loads((a.model/"postprocess.json").read_text())
    assert (config["window_size"],config["window_overlap"],config["recommended_threshold"],config["merge_gap_seconds"],config["min_duration_seconds"],config["stitch_policy"])==(1024,128,.90,6,5,"bidirectional_max_margin")
    stop=threading.Event();samples=[];monitor=threading.Thread(target=sample_peak,args=(stop,samples),daemon=True);monitor.start()
    try:
        t0=time.perf_counter()
        tok=Tokenizer.from_file(str(a.model/"tokenizer.json"))
        options=ort.SessionOptions();options.intra_op_num_threads=4;options.inter_op_num_threads=1
        options.enable_profiling=True;options.profile_file_prefix=str(data_root/"mmbert-gpu-profile")
        session=ort.InferenceSession(str(a.model/"onnx/model_fp16.onnx"),sess_options=options,providers=[("CUDAExecutionProvider",{"device_id":0,"gpu_mem_limit":str(6*1024**3)}),"CPUExecutionProvider"])
        assert session.get_providers()[0]=="CUDAExecutionProvider","no active CUDA provider"
        session.disable_fallback()
        load_ms=(time.perf_counter()-t0)*1000;timings=[];t0=time.perf_counter();profile_counts=Counter();profile_op_counts=Counter();profile_duration=Counter()
        with a.output.open("w",encoding="utf-8") as out:
            for i,row in enumerate(rows,1):
                pred=infer(read_cues(row),tok,session,config,timings)
                out.write(json.dumps({"bvid":row["bvid"],"cid":row["cid"],"segments":pred})+"\n")
                if i==1:
                    profile=Path(session.end_profiling())
                    entries=json.loads(profile.read_text());profile.unlink()
                    for event in entries:
                        args=event.get("args",{});provider=args.get("provider")
                        if provider:
                            profile_counts[provider]+=1
                            profile_op_counts[provider+":"+args.get("op_name","unknown")]+=1
                            profile_duration[provider]+=event.get("dur",0)
                    assert profile_counts["CUDAExecutionProvider"]>0,"profile did not show CUDA kernels"
                    print("CUDA profile confirmed",dict(profile_counts),flush=True)
                if i%20==0 or i==len(rows):print(f"Completed {i}/{len(rows)} development videos, {len(timings)} windows",flush=True)
        elapsed=(time.perf_counter()-t0)*1000
    finally:
        stop.set();monitor.join(timeout=6)
    report={"modelRevision":MODEL_REVISION,"benchmarkRevision":REVISION,"scope":"413 development only; creator-clustered and preselected creator-representative subset; 25 validation untouched",
            "engine":"ONNX Runtime CUDA FP16","gpu":torch.cuda.get_device_name(0),"runtimeVersion":ort.__version__,"tokenizerVersion":version("tokenizers"),"cudaVersion":torch.version.cuda,"gpuMemoryLimitMiB":6144,
            "gpuPeakProcessMiBSampled":max(samples) if samples else None,"gpuMemorySamples":len(samples),
            "profiledFirstVideoProviderNodeEvents":dict(profile_counts),"profiledFirstVideoProviderKernelDurationUs":dict(profile_duration),"profiledFirstVideoProviderOperatorEvents":dict(profile_op_counts),
            "videos":len(rows),"windows":len(timings),"modelBytes":sum(FILES[x][0] for x in FILES if x.startswith("onnx/")),"tokenizerBytes":FILES["tokenizer.json"][0],"allResourcesBytes":sum(x[0] for x in FILES.values()),
            "loadMs":load_ms,"firstWindowMs":timings[0],"p50WindowMs":float(np.median(timings)),"p95WindowMs":float(np.percentile(timings,95)),"modelInferenceMs":sum(timings),"totalMs":elapsed}
    (data_root/"expanded-gpu-runtime.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="profiledFirstVideoProviderOperatorEvents"},indent=2))

if __name__=="__main__":main()
