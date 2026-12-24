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


## Native GPU reference model, not browser latency

The 413-video evaluation-only development batch used the frozen published mmBERT-small FP16 weights on one RTX 3090 via ONNX Runtime CUDA 13.0. All 1,535 windows processed in 18.02 s total (16.72 s session execution), load 964.5 ms, first window 133.0 ms, p50/p95 11.19/13.78 ms, and sampled peak process allocation 798 MiB. The CUDA profiler confirmed matrix multiplications executed on the GPU, with CPU shape/helper operators. The larger model's tokenizer-inclusive files total 316.34 MB and are not shipped in the browser extension. See [full evaluation details](real-data.md#expanded-gpu-development-evaluation-december-25). This native GPU test is separate from the measured Chrome worker results above.
