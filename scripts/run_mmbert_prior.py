"""Frozen public mmBERT INT8 comparison on the preselected 30-video development sample.

Requires the model files already present locally; no network access, training, or
upload. The local prediction file contains IDs/intervals and must remain ignored.
Inference settings follow the author's published model card/postprocess contract.
"""
import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import time

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from importlib.metadata import version

REVISION = "2d9bc2d0aab40b140617f98a53c8b195c49bd843"
MODEL_REVISION = "18597e002f6ff5044cd7a03badc36d1db215e258"
SEED = "bili-sponsor-ai-development-diagnostic:2026-12-24"
BENCHMARK = "eval/benchmarks/content-438-v1/manifest.json"
MANIFEST_DIGEST = "9293860c178d883a8a809e21829a24c366b013cd89a4a88b01ca1dd1a27b074a"
ARTIFACTS = {
    "config.json": (2220, None),
    "postprocess.json": (400, None),
    "tokenizer_config.json": (544, None),
    "tokenizer.json": (34363188, "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f"),
    "onnx/model_int8.onnx": (1276427, "61c1d205a4dfd6a301c83b72817023b373c335a32b1954a6fac346193f67ca0e"),
    "onnx/model_int8.onnx_data": (169893888, "9e5ed3786e777c8493b00cbfc7edc7200394d1bb90031be2ff315362096c4665"),
}


def read_frozen(root, name, digest):
    p = (root / name).resolve()
    if root not in p.parents:
        raise ValueError("invalid archive path")
    content = p.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("frozen source changed")
    return json.loads(content)


def read_cues(source):
    duration = source["duration"]
    rows = []
    for cue in source["subtitles"]:
        t0, t1, text = cue["from"], cue["to"], cue["content"].strip()
        if text and 0 <= t0 < t1 <= duration + .5 and t0 < duration:
            rows.append((t0, min(t1, duration), text[:500]))
    return sorted(rows, key=lambda x: (x[0], x[1]))


def infer(cues, tokenizer, session, config, timings):
    texts = [re.sub(r"\r?\n+", " ", c[2]).strip() for c in cues]
    chunks = tokenizer.encode_batch(texts, add_special_tokens=False)
    sep = tokenizer.encode("\n", add_special_tokens=False).ids or [108]
    ids, intervals = [], []
    for i, chunk in enumerate(chunks):
        if i:
            ids.extend(sep)
        first = len(ids)
        ids.extend(chunk.ids)
        intervals.append((first, len(ids)))
    n = len(ids)
    token_probs = np.zeros(n, dtype=np.float32)
    best_margin = np.full(n, -1, dtype=np.int32)
    size, step = config["window_size"], config["window_size"] - config["window_overlap"]
    for start in range(0, n, step):
        chunk = np.array(ids[start:start + size], dtype=np.int64)[None, :]
        count = chunk.shape[-1]
        begin = time.perf_counter()
        logits = session.run(["logits"], {"input_ids": chunk, "attention_mask": np.ones_like(chunk)})[0][0]
        timings.append((time.perf_counter() - begin) * 1000)
        assert logits.shape == (count, 2)
        p = 1 / (1 + np.exp(-np.clip(logits[:, 1].astype(np.float32) - logits[:, 0].astype(np.float32), -80, 80)))
        margin = np.minimum(np.arange(count), count - np.arange(count) - 1)
        chosen = margin > best_margin[start:start + count]
        token_probs[start:start + count][chosen] = p[chosen]
        best_margin[start:start + count][chosen] = margin[chosen]
        if start + count >= n:
            break
    cue_prob = [float(token_probs[a:b].mean()) if b > a else 0.0 for a, b in intervals]
    merged = []
    for (start, end, _), prob in zip(cues, cue_prob):
        if prob < config["recommended_threshold"]:
            continue
        if merged and start - merged[-1][1] <= config["merge_gap_seconds"]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [{"start": start, "end": end, "label": "sponsor"} for start, end in merged if end-start >= config["min_duration_seconds"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("benchmark_root", type=pathlib.Path)
    ap.add_argument("model_root", type=pathlib.Path)
    ap.add_argument("output", type=pathlib.Path)
    args = ap.parse_args()
    root, model, out = args.benchmark_root.resolve(), args.model_root.resolve(), args.output.resolve()
    if not out.is_relative_to(pathlib.Path(__file__).resolve().parents[1] / "data") or out.suffix != ".jsonl":
        raise ValueError("write predictions only in ignored data/")
    assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() == REVISION
    manifest = read_frozen(root, BENCHMARK, MANIFEST_DIGEST)
    development = [x for x in manifest["records"] if x["split"] == "development" and x["cohort"] == "extra300"]
    selected = sorted(development, key=lambda x: hashlib.sha256((SEED + "\0" + x["bvid"]).encode()).hexdigest())[:30]
    assert len(selected) == 30
    for name, (size, digest) in ARTIFACTS.items():
        p = model / name
        assert p.stat().st_size == size
        if digest:
            with p.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    postprocess = json.loads((model / "postprocess.json").read_text())
    assert postprocess["window_size"] == 1024 and postprocess["window_overlap"] == 128
    assert postprocess["stitch_policy"] == "bidirectional_max_margin"
    assert postprocess["recommended_threshold"] == .90
    assert postprocess["merge_gap_seconds"] == 6 and postprocess["min_duration_seconds"] == 5
    t0 = time.perf_counter()
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model / "onnx/model_int8.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter()-t0)*1000
    assert set(x.name for x in session.get_inputs()) == {"input_ids", "attention_mask"}
    timings, records = [], []
    start = time.perf_counter()
    for n, item in enumerate(selected, 1):
        source = read_frozen(root, item["transcriptFile"], item["transcriptSha256"])
        assert source["bvid"] == item["bvid"] and source["cid"] == item["cid"] and source["duration"] == item["duration"]
        segments = infer(read_cues(source), tokenizer, session, postprocess, timings)
        records.append({"bvid": item["bvid"], "cid": item["cid"], "segments": segments})
        print(f"Completed {n}/30 development videos ({len(timings)} windows)", flush=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    report = {"modelRevision": MODEL_REVISION, "benchmarkRevision": REVISION, "split": "development diagnostic only",
              "engine": "ONNX Runtime CPU INT8", "runtimeVersion": ort.__version__, "tokenizerVersion": version("tokenizers"), "threads": 4,
              "videos": len(records), "windows": len(timings), "modelBytes": sum(ARTIFACTS[x][0] for x in ARTIFACTS if x.startswith("onnx/")),
              "tokenizerBytes": ARTIFACTS["tokenizer.json"][0], "allResourcesBytes": sum(x[0] for x in ARTIFACTS.values()),
              "loadMs": load_ms, "firstWindowMs": timings[0], "p50WindowMs": float(np.median(timings)),
              "p95WindowMs": float(np.percentile(timings,95)), "modelInferenceMs": sum(timings), "totalMs": (time.perf_counter()-start)*1000}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
