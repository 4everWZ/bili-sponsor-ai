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
