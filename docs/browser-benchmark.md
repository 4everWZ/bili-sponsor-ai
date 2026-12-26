# Browser performance baseline

One actual cloud Chrome browser run on the public Pages benchmark (initial MVP commit `d1647c8`), using the same built-in original synthetic ten-minute transcript (240 subtitle cues, 240 sliding windows). The page's “三种运行时实测” action bypassed result cache and executed each backend in a new worker in order: ONNX/WASM, direct JavaScript with the identical learned coefficients, and the independent regex baseline. Reported measurements are from this single run, not repeated averages, hardware-general estimates, or real-video detection accuracy.

| Backend | Initialize | First window / warmup | Window P50 | Window P95 | Inference total | End-to-end | Model | Runtime resource |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ONNX / WASM | 4696.1 ms | 14.6 ms | 0.10 ms | 0.70 ms | 52.4 ms | 6393.1 ms | 24.3 KiB | 14.2 MiB |
| Direct JS / same weights | 586.5 ms | 3.6 ms | 0.10 ms | 2.10 ms | 91.8 ms | 772.4 ms | 24.0 KiB | — |
| Regex / independent | 0.1 ms | 0.3 ms | 0.00 ms | 0.00 ms | 0.4 ms | 37.8 ms | — | — |

Initialization includes model/resource fetching and runtime setup, not pure compute. The inference sum includes character-feature extraction and model evaluation; end-to-end includes worker orchestration, output transfer, and temporal decode. Browser timer resolution limits interpretation of near-zero values. The main-page long-task observer reported zero tasks of at least 50 ms during the overall comparison. These observations do not measure process memory, energy, or native Bilibili page impact.

The ONNX model and direct-JS model encode the same coefficients and match the Python training output within 1e-5 in the separate model test. The first browser run makes direct JS the appropriate MVP default for a small linear model: considerably less startup overhead and no 14.2 MiB WASM runtime dependency, with no changed learned predictions. Keep ONNX available for later neural model candidates and matched benchmarks.

Repeat using the interactive page or `npm run benchmark`, which exercises three fresh browser contexts and records raw timings and browser metadata. Measure real-video precision, recall, false-skip duration and playback impact separately once authorized subtitles are available.


## Installed extension fixture

On 24 December 2026, the [actual GitHub Actions Chrome 151.0.7922.34 run](https://github.com/4everWZ/bili-sponsor-ai/actions/runs/51628178534) installed the MV3 companion via Puppeteer's official browser-level extension API in a fresh profile. The Web API and CDN responses were intercepted with the same original synthetic 10-minute transcript (240 cues/windows). The extension retained real Chrome scripting, a real local Worker, actual IndexedDB cache and Shadow DOM marker rendering. The temporary fixture manifest allows direct scripted analysis of the test page; the production manifest remains activeTab + scripting.

| Metric | Direct JS learned baseline |
|---|---:|
| Worker startup/model load | 2.6 ms |
| First-window warmup | 1.9 ms |
| Window p50 / p95 | 0.10 / 0.20 ms |
| Inference total | 25.1 ms |
| Worker/controller total | 77.3 ms |
| Model / WASM runtime bytes | 24,588 / 0 |
| Packaged downloadable extension | 48,255 bytes |

One analysis produced the three expected fixture segments (102.5–130 s sponsor, 302.5–325 s selfpromo, 480–510 s sponsor). Repeated analysis reused the authorized-track result cache without another CDN fetch; login-required and HTTP 412 checks stopped without accessing the unavailable subtitle; changing the part on the foreground player removed old markers. All steps preserved the video's playback position. These are one-run controlled browser measurements on different hardware and resource-loading conditions from the Pages table above. They measure neither access to live captions nor accuracy on real video.

Run `npm ci && npm run build:extension` and set `CHROME_BIN` to Chrome for Testing 151 before `node scripts/test_extension_browser.mjs`; the GitHub workflow installs the matching browser and runs the fixture in a temporary profile. CI validates the ZIP root manifest and uploads the extension directory as the ZIP contents (no nested ZIP). A [successful artifact download](https://github.com/4everWZ/bili-sponsor-ai/actions/runs/51628178534/artifacts/17784294550) was verified.

### Inference cache provenance

The actual analyzer regression applies the unchanged learned JS coefficients (artifact A) and a disposable, same-shape all-organic model (artifact B) to identical synthetic subtitles. Using the production feature extraction and prediction functions with a controlled worker message transport, the sequence returns 3 marks (ready), 3 (cached), 0 (ready), 0 (cached). There are two subtitle loads and one inference for each artifact. A missing build identity runs inference without reading or writing the result cache.

The packaged extension was then installed in actual Chromium 156 on Windows using the isolated fixture. The unchanged model rendered the same three marks, the stored IndexedDB key contained the identity generated from the installed package's inference inputs, and same-package reuse fetched no additional subtitle. Login gating, 412, part changes and zero seeks were preserved. The full JavaScript test suite passed 24/24, including original ONNX/WASM model parity. No production model was replaced and no live Bilibili page or account was used.


## Native GPU reference model, not browser latency

The 413-video evaluation-only development batch used the frozen published mmBERT-small FP16 weights on one RTX 3090 via ONNX Runtime CUDA 13.0. All 1,535 windows processed in 18.02 s total (16.72 s session execution), load 964.5 ms, first window 133.0 ms, p50/p95 11.19/13.78 ms, and sampled peak process allocation 798 MiB. The CUDA profiler confirmed matrix multiplications executed on the GPU, with CPU shape/helper operators. The larger model's tokenizer-inclusive files total 316.34 MB and are not shipped in the browser extension. See [full evaluation details](real-data.md#expanded-gpu-development-evaluation-december-25). This native GPU test is separate from the measured Chrome worker results above.

## Compact encoder resource benchmark

Resource-only export of the actual pinned Apache-2.0 PAI BERT Tiny backbone (3,183,875 parameters including a randomly initialized three-class head; no sponsor fitting). ONNX opset 17, dynamic batch and fixed sequence length 128. The INT8 graph uses dynamic QInt8 MatMul/Gather, including embeddings. Model sizes exclude runtime; tokenizer JSON and configuration total 438,531 bytes.

| Engine | Model bytes | Model + tokenizer bytes |
|---|---:|---:|
| Direct JS existing linear | 24,588 | 24,588 |
| PAI INT8 | 3,286,363 | 3,724,894 |
| PAI FP16 | 6,411,707 | 6,850,238 |
| PAI FP32 | 12,779,477 | 13,218,008 |

Two actual Chrome 159.0.8154.113 headless runs on the local Windows machine used a fresh worker per case, local loopback assets, original 240-window ten-minute synthetic fixture, and ONNX Runtime Web 1.31.1 WASM single thread. The @huggingface/tokenizers 0.3.0 JS tokenizer independently produced identical token IDs across all 240 windows; the repeat also checked attention masks against Python, with zero mismatches for all three precisions. No access to a real video or user's browser profile. Staged ORT and tokenizer JS runtime files totaled 14,982,652 bytes; a first installation with INT8 would therefore require roughly 18.71 MB of these model/tokenizer/runtime assets, before packaging/compression. The direct JS linear model needs no WASM or WordPiece runtime.

| Engine / batch | Run 1 init | Run 1 p50/p95 (per batch) | Run 1 inference sum | Run 1 worker wall | Run 2 worker wall |
|---|---:|---:|---:|---:|---:|
| Direct JS / 1 | 3.8 ms | 0.10 / 0.20 ms | 22.2 ms | 39.2 ms | 448.6 ms |
| FP32 / 1 | 343.2 ms | 5.4 / 6.1 ms | 1,360.5 ms | 1,730.8 ms | 7,637.5 ms |
| FP32 / 16 | 362.6 ms | 83.2 / 150.1 ms | 1,307.3 ms | 1,704.6 ms | 6,783.3 ms |
| INT8 / 1 | 274.4 ms | 3.6 / 4.7 ms | 927.7 ms | 1,228.4 ms | 5,590.1 ms |
| INT8 / 16 | 276.3 ms | 53.9 / 110.8 ms | 871.7 ms | 1,174.0 ms | 4,021.0 ms |
| FP16 / 1 | 327.0 ms | 6.2 / 7.4 ms | 1,552.3 ms | 1,906.4 ms | 6,145.2 ms |
| FP16 / 16 | 304.9 ms | 94.7 / 164.1 ms | 1,493.9 ms | 1,825.4 ms | 5,818.3 ms |

Initialization includes model and implementation loading/session creation; per-batch timings include feed construction and inference, wall also includes tokenization, worker start and result transfer. The second run had materially slower observed timings on the shared machine; no device-wide latency guarantee or controlled-load determination follows. INT8 was fastest of the three neural variants on both runs. The untrained-head INT8 logit mean absolute error vs FP32 was approximately 0.00678 (batch 1) / 0.00590 (batch 16); FP16 about 0.000135. These are numerical/export checks, not a detection/calibration evaluation. No browser process-memory measurement was taken.

Native resource comparison, AMD Ryzen 9 7950X workstation / ONNX Runtime CPU 1.32.0, four threads: same 240 pretokenized windows, total inference for FP32/INT8/FP16 batch 16 was 64.88/41.05/67.04 ms in the first recorded run. RTX 3090 GPU1, PyTorch 2.10.0+cu130, batch 16 for FP32/FP16: 15.32/16.12 ms total with device transfer/synchronization, peaks 37.04/23.34 MB of allocated Torch tensor memory (not total GPU process usage). Both CUDA variants had much larger first-call costs at batch 1 (131.8/98.6 ms). The tiny model does not warrant dedicated GPU compute for the browser, and FP16 does not automatically improve CPU/WASM latency.

Reproduce the resource-only path with the pinned model resources and separate Python environment in [training instructions](real-data.md#compact-encoder-training-and-export). No data license/annotation is needed for this original artificial timing workload and untrained head.

```sh
CUDA_VISIBLE_DEVICES=1 python ml/train_encoder.py data/pai-bert-tiny-zh data/encoder-resource --resource-only --device cuda:0
CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_encoder_native.py data/encoder-resource --base data/pai-bert-tiny-zh --cuda
npm ci
npm install --no-save --package-lock=false --cache data/npm-cache @huggingface/tokenizers@0.3.0
# Set CHROME_BIN to an installed Chrome/Chromium.
node scripts/benchmark_encoder_browser.mjs data/encoder-resource
```

The browser runner serves only named local test assets, and obtains no live video data. All model files, local workload inputs and temporary dependencies are ignored; the actual extension build still ships only its prior demo weights.
