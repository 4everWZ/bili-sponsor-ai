# Bili Sponsor AI

Subtitle-first, local-only sponsor-segment detection research MVP. Designed to be integrated into [BiliFlashDrop](https://github.com/BilibiliSponsorBlock/plugin), with a compact browser benchmark and separate candidate/host rules interfaces.

**Status:** P0–P3 experimental prototype with a functional independent browser page. No extension-store release and no upstream integration/auto-seek yet.

## Run

```sh
npm ci
npm run setup
npm test
npm run serve
```

Open **http://127.0.0.1:8769/**. Select the built-in 10-minute original synthetic fixture, click **三种运行时实测** to compare an ONNX/WASM worker, the same learned weights executed directly in a JS worker, and a separate keyword rule baseline. Upload your own Bilibili subtitle JSON (body[].from/to/content) to test privately. Nothing is sent to a remote inference API; local results are cached by video/part/track/model/threshold configuration. The page is mark-only.

Hosted demo: when GitHub Pages is enabled for this repository, the included Pages action builds the same static UI with locally bundled WASM assets. Source itself requires no server-side runtime.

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
- [Browser benchmark method](scripts/benchmark_browser.py): three fresh browser contexts, identical 10-minute/240-cue synthetic workload, per-window timing, cold initialization, worker round-trip, actual rendered controls, long tasks and cache/cancel checks. The browser page provides the same interactive performance table.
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

[Real-data training](docs/real-data.md) now provides a labels-only joiner for the established BSB model dataset, a local corpus builder, CPU training entry point and full-video evaluator. Its six-video synthetic pipeline smoke passed. Actual paired Bilibili subtitle text remains the blocker; use authorized caption exports and preserve the prior split for matched comparisons. Validate segment precision, boundary error and false-skip duration on independently labeled videos split by BVID. Then compare an appropriately licensed Chinese encoder against the current learned and rule baselines; decide whether to enable host auto-skip only after calibrated real-video evaluation. The original host's existing playback and submission paths remain unchanged. ASR is deferred.

## License

GPL-3.0-only, compatible with the upstream project. Original synthetic examples and model assets are included under the same license. ONNX Runtime Web is MIT (see [license](licenses/onnxruntime-MIT.txt)); the runtime is installed through the pinned package rather than committed as vendored binaries. This project is an independent experimental repository and does not contain upstream video, subtitle, user, or crowdsourced data.
