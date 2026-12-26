# Bili Sponsor AI

Subtitle-first, local-only sponsor-segment detection research MVP. Designed to be integrated into [BiliFlashDrop](https://github.com/BilibiliSponsorBlock/plugin), with a compact browser benchmark and separate candidate/host rules interfaces.

**Status:** Experimental browser lab plus an independently loadable Chromium MV3 mark-only companion. No extension-store release, no upstream-runtime merge, and no automatic skipping. Live Bilibili access depends on the website's normal subtitle availability.

## Run

```sh
npm ci
npm run setup
npm test
npm run serve
```

Open **http://127.0.0.1:8769/**. Select the built-in 10-minute original synthetic fixture, click **三种运行时实测** to compare an ONNX/WASM worker, the same learned weights executed directly in a JS worker, and a separate keyword rule baseline. Upload your own Bilibili subtitle JSON (body[].from/to/content) to test privately. Nothing is sent to a remote inference API; local result keys include video/part/track, engine, duration, thresholds and a build-generated inference identity. Setup and extension packaging each generate this identity from their actual local assets and code, including model bytes, character tokenizer, preprocessing and temporal decoder. Run setup again after editing inference inputs; missing identity disables caching, not inference. The page is mark-only.

Hosted demo: when GitHub Pages is enabled for this repository, the included Pages action builds the same static UI with locally bundled WASM assets. Source itself requires no server-side runtime.

## Load the browser extension

Every main-branch push runs the unit/model tests, corpus tests, actual Chrome extension fixture and package validation before uploading the **Browser extension package** artifact. Download the latest successful run from [GitHub Actions](https://github.com/4everWZ/bili-sponsor-ai/actions/workflows/extension.yml). The stable artifact downloads as `bili-sponsor-ai-extension.zip` (manifest at archive root; seven-day retention). The [first verified downloadable build](https://github.com/4everWZ/bili-sponsor-ai/actions/runs/51628178534/artifacts/17784294550) was 48,255 bytes. Alternatively:

```sh
npm run build:extension
```

In Chrome / Edge open `chrome://extensions` / `edge://extensions`, enable Developer mode and **Load unpacked** the extracted artifact directory or `dist/extension`. On a normally accessible Bilibili ordinary-video page, wait for playback, select the extension icon and **分析当前 B 站视频**. It reads only the currently authorized subtitle track and displays a small AI marker panel by that player. Nothing is sought, voted on or submitted. Missing subtitles/login gates show their actual status. Closing the popup cancels ongoing analysis; the completed marker panel can be closed independently and is removed on navigation.

The extension packages only the ~24 KiB direct-JS learned model; no ORT runtime, embedded remote code, audio decoding, persistent content script or broad site permission. It is independent of separately installed BiliFlashDrop. The [automated Chrome 151 fixture](https://github.com/4everWZ/bili-sponsor-ai/actions/runs/51628178534) passed actual extension installation, signed metadata retrieval, subtitle-only worker inference, three rendered candidates, cache reuse, inaccessible-track handling, 412 termination, part-change cleanup and zero seeks. It uses synthetic Bilibili-shaped responses and a disposable installed test copy, with temporary test-only host permission in lieu of a human toolbar gesture. A normal live-page verification still needs an authorized accessible subtitle track.

## Architecture

```text
VideoContext + current authorized subtitle tracks / local subtitle JSON
  -> SubtitleProvider -> timestamped cues
  -> 10s windows / 2.5s stride
  -> worker (ONNX or JS learned classifier, independent regex comparison)
  -> cue-supported temporal detector
  -> local AI candidates
  -> host timeline and policy adapter
```

- Three classes: third-party sponsor, creator self-promotion, organic. Model output is normalized scores, not calibrated real-world certainty.
- Trained character n-gram logistic model (2048 hashed features, 3 logits). It is an intentionally tiny learned baseline before collecting a real-video corpus and fine-tuning a small Chinese encoder. Exported ONNX weights and raw FP32 weights produce equivalent predictions, verified against the training output.
- Current paths: `src/provider.mjs`, `src/transcript.mjs`, `src/classifier.worker.mjs`, `src/segments.mjs`, `src/controller.mjs`, `src/cache.mjs`, and `src/upstream-adapter.mjs`.
- WebAssembly is loaded only on the ONNX choice; the JS and rules engines do not download the runtime. The default UI never changes player position, accesses microphone/audio, or submits segments.
- If a host has no authorized Chinese subtitle track, it returns unavailable or login-required. The provider validates BVID/CID identity and known subtitle origins. No alternate login bypass.

## Evidence

- [Anonymous metadata P0](docs/anonymous-p0.json): five convenience public examples. Standard WBI player requests returned HTTP 200 / code 0; four reported that subtitle login was required and no tracks; one had no tracks and no login flag. Four additional samples from the direct prior label dataset had current matching CIDs and all explicitly required login with zero anonymous subtitle tracks. These access checks are not an estimate of subtitle prevalence.
- [Synthetic check](docs/synthetic-eval.json): 420 training examples across 42 hand-authored template families; 12 independent hand-authored checks, 11 classification matches. No real video transcripts or real-video precision claim.
- [Measured browser performance](docs/browser-benchmark.md): one actual cloud Chrome run; 10 min / 240 windows. Direct JS (same learned model) completes in 772.4 ms, ONNX/WASM in 6393.1 ms including startup; regex baseline 37.8 ms. Zero observed page main-thread tasks ≥50 ms during comparison.
- [Extension performance](docs/browser-benchmark.md#installed-extension-fixture): actual Chrome 151, 240 cues/windows; learned JS worker 77.3 ms total, 25.1 ms inference, p50/p95 0.10/0.20 ms. The verified ZIP omits the WASM runtime. This is controlled-fixture runtime, not live-video accuracy.
- [Browser benchmark method](scripts/benchmark_browser.py): three fresh browser contexts, identical 10-minute/240-cue synthetic workload, per-window timing, cold initialization, worker round-trip, actual rendered controls, long tasks and cache/cancel checks. The browser page provides the same interactive performance table.
- [Real-video evaluation](docs/real-data.md#measured-held-out-evaluation-december-25): the frozen synthetic model and regex had zero candidates on 25 public evaluation-only videos with 26 reviewed skip references. Development diagnostics identify an emission-domain failure; the prior mmBERT-small INT8 model matched 24/32 references in a separate 30-video development sample, with possible prior-training/source overlap. Expanded prior FP16 GPU evaluation over all 413 development videos (219 creators, 415 reviewed references): 343/415 IoU matches, 249/415 ±5 s boundary matches, 87.57% reviewed sponsor speech covered; keep speech also marked, so default remains mark-only. Real RTX 3090 execution for 1,535 windows took 18.02 s total. No target-video training was performed; a paired corpus with source authorization is still required.
- [Licensed-caption acquisition and real-ad language control](docs/real-data.md#licensed-caption-acquisition-pilot-and-positive-origin-control-december-26): verified text-only CC/NC candidates and a 256-document non-commercial AdsTrace emission diagnostic. Existing linear and rules both produced no final marks; authentic paired Chinese sponsor captions remain missing. No new training or public weight release.
- [Integration boundary](docs/upstream-integration.md): current upstream code routes and actual status.

### Reproduce the trained model

```sh
python -m pip install -r ml/requirements.txt
python ml/train.py
```

### Repeat the automated browser benchmark

```sh
python -m pip install playwright
python -m playwright install chromium
npm run benchmark
```

If Chromium is already installed, set `CHROME_BIN` to its executable path. The script runs a local HTTP server, exercises the actual page, and writes `docs/browser-benchmark.json`. Browser measurements must come from this or an identified actual browser; Node WASM checks are separate.

## Next step

[Real-data training](docs/real-data.md#compact-encoder-training-and-export) now supports local SRT/SBV/VTT/Bilibili caption intake, explicit caption/annotation training permission, uploader/video-disjoint splits, strict unknown/cross-boundary cue masking, a compact Chinese encoder, matched linear training and full-video/class-aware evaluation. Pinned 3.18M-parameter PAI BERT Tiny exports (resource-only, untrained classification head) ran in actual Chrome 159 Worker/WASM: INT8 model+tokenizer 3.725 MB, FP16 6.850 MB, FP32 13.218 MB; runtime resources are separate (14.983 MB). On the 240-window original synthetic workload, INT8 batch-16 wall time was 1.17 s and 4.02 s across two local runs. [Benchmark details](docs/browser-benchmark.md#compact-encoder-resource-benchmark). The six-video fixture verified training, export and temporal evaluation, not detection accuracy. The [strict-window audit](docs/real-data.md#strict-window-supervision-availability-december-25) found 44/47 development references under 15 s lack two strictly eligible windows; compare cue-level supervision once authorized real data exist. Actual paired authorized caption+ad labels remain the blocker; keep the 413 evaluation-only development videos and fixed 25 held-out videos out of fitting. Validate on uploader-disjoint real labels before promoting a candidate; the extension remains mark-only with its existing demo weights. ASR is deferred.

## License

GPL-3.0-only, compatible with the upstream project. Original synthetic examples and model assets are included under the same license. ONNX Runtime Web is MIT (see [license](licenses/onnxruntime-MIT.txt)); the runtime is installed through the pinned package rather than committed as vendored binaries. This project is an independent experimental repository and does not contain upstream video, subtitle, user, or crowdsourced data.
