# Real-data training pilot

## Data access evidence

The repository's five public Bilibili metadata probes completed with valid WBI signatures. Four returned `need_login_subtitle:true` with no subtitle tracks; one returned an empty track list without the login flag. This convenience sample identifies a practical login/access bottleneck; it is not population coverage. A publicly visible upload, a title saying “中文字幕”, and a machine-readable authorized subtitle track are different inputs.

- Current [BilibiliSponsorBlock/plugin](https://github.com/BilibiliSponsorBlock/plugin) provides a community-maintained player and uses an independently maintained [server directory](https://github.com/BilibiliSponsorBlock/server_list). The directory's MIT license covers its own code/docs, not necessarily submitted segment records. Verify the chosen provider's current API/data use terms before collecting for supervised training or distributing derived datasets.
- Original [hanydd/BilibiliSponsorBlock](https://github.com/hanydd/BilibiliSponsorBlock) states that its associated server has stopped. Do not treat the old bulk database link as a current training feed.
- [YouTube SponsorBlock database/API license](https://github.com/ajayyy/SponsorBlock/wiki/Database-and-API-License) specifies CC BY-NC-SA 4.0 unless separately authorized. This is a potentially useful research source, but matching captions must be lawfully available, the population differs, and any resulting distribution must follow the applicable terms.
- For the first Bilibili corpus, use current-user authorized caption exports and permitted label sources, or creator-provided captions and independently annotated segments. No authentication workarounds, bulk anonymous scraping, private cookies, or media/audio capture.

A second anonymous probe used four test records from the direct prior dataset, all marked `bili_cc/ai-zh` at collection time: two clean and two sponsor-labeled videos. In all four, the exact original CID still matched the present video; the standard player endpoint returned HTTP 200/code 0, `need_login_subtitle:true` and zero subtitle tracks. Combined with the five initial convenience examples, eight of nine requests explicitly required login for subtitles; the remaining response also had no tracks. These are observed access outcomes, not an estimate of Bilibili-wide availability. No real paired Bilibili corpus is yet available to this project. The existing model was trained on original synthetic prompts only. The following entry points are ready for authorized paired data.

## Format and execution

Keep the input JSONL and trained candidate out of Git under `data/` and `artifacts/`; both are ignored. One record per (BVID,CID), with exact start/end in seconds:

```json
{"bvid":"example-video","cid":"1","duration":60,"provenance":{"source":"creator-approved captions + manually annotated video","permission":"record actual permission/license here"},"reviewed_full_video":true,"cues":[{"start":10,"end":13,"text":"示例字幕"}],"labels":[{"start":0,"end":25,"label":"organic"},{"start":25,"end":40,"label":"sponsor"},{"start":40,"end":60,"label":"organic"}]}
```

```sh
python -m pip install -r ml/requirements.txt
python ml/build_dataset.py data/videos.jsonl data/windows.jsonl
python ml/train_corpus.py data/windows.jsonl artifacts/candidate
node scripts/evaluate_corpus.mjs data/videos.jsonl data/windows.jsonl artifacts/candidate/linear.bin val 0.9
# Once threshold is frozen on validation:
node scripts/evaluate_corpus.mjs data/videos.jsonl data/windows.jsonl artifacts/candidate/linear.bin test 0.9
```

The builder uses the browser's 10 s / 2.5 s windows, requires 80% agreement with a labeled interval and excludes mixed-label windows. An unannotated interval is unknown, not an organic negative. Use explicitly reviewed negatives, particularly normal product reviews, news, recommendations, coupons and discussions of sponsorship. BVID-grouped 70/15/15 train/val/test allocation is deterministic across CIDs; inspect class and video counts before running. Train on at most 20,000 windows for the initial CPU pilot and use video-balanced sample weights to avoid one long part dominating. Candidate outputs never replace the current bundled model automatically.

The corpus evaluator uses the actual JS features, same trained logits and browser temporal detector; matches segments of the same class one-to-one at IoU ≥0.5; reports false-skip duration, wrong-category duration, boundary error, precision and recall. Use only fully reviewed video parts for the final segment scores. Window accuracy is secondary. Do not tune on the test split. Aim for ≥95% segment-level precision at the selected threshold, measure recall and false-skip duration; keep mark-only when uncertain.

## Learned-model comparison

1. Current character hash classifier and rules: minimal-runtime baselines on the identical split.
2. [hfl/minirbt-h256](https://huggingface.co/hfl/minirbt-h256), Apache-2.0 Chinese pretraining, and [hfl/rbt3](https://huggingface.co/hfl/rbt3), Apache-2.0 three-layer Chinese RoBERTa: promising small encoder candidates for three-way fine-tuning. Compare actual tokenizer+model bytes, INT8/FP32 CPU-browser latency, and the same segment metrics; use an embedding/linear-head pilot before expensive full tuning. Obtain a pinned model artifact and verify source/weight format before training.
3. [AxcLogo Chinese Text Genre Classifier](https://huggingface.co/AxcLogo/chinese-roberta-text-genre-classifier-onnx) is an Apache-2.0 10.2 MiB MiniRBT INT8 Chinese ad/genre classifier. Possible binary-ad reference baseline; its published seven genres do not distinguish creator selfpromo vs sponsor, and its data are web posts/comments rather than subtitle segments. Do not report its model-card score as Bilibili performance.

Only export a candidate as the default public model after the matched real-data evaluation and licence/distribution review. Preserve the old weights via Git; do not stack multiple model-version files in the repo.

## Compact encoder training and export

The selected first candidate is [PAI BERT Tiny Chinese, pinned revision 4acdb9757ebe593f0e65f829339a8818a90094e1](https://huggingface.co/alibaba-pai/pai-bert-tiny-zh/tree/4acdb9757ebe593f0e65f829339a8818a90094e1), declared Apache-2.0. The actual two-layer, 128-hidden-width backbone and three-class classifier head total 3,183,875 parameters. We use its own Chinese WordPiece vocabulary, fixed 128-token sequences, 10-second windows / 2.5-second stride, and retain the existing player-side temporal decoder. The pretrained backbone and random head have been exported and profiled, not trained on video text. Actual tokenizer-inclusive INT8 is 3.725 MB; see the [measured resource benchmark](browser-benchmark.md#compact-encoder-resource-benchmark).

The encoder path accepts records with the same cue/label schema above, plus a stable uploader `group_key` and explicit training rights. Specify the actual permission/license evidence, not generic placeholders:

```json
{"bvid":"creator-video","cid":"1","group_key":"creator-identifier","duration":60,"provenance":{"source":"original caption URL/creator export and local annotation source","permission":"actual applicable license or agreement","usage":"training-and-evaluation","kind":"real","caption_training_permission":"actual caption training grant/terms","annotation_training_permission":"actual annotation training grant/terms"},"reviewed_full_video":false,"caption_file":"creator-video.srt","labels":[{"start":0,"end":20,"label":"organic"},{"start":27,"end":47,"label":"sponsor"}]}
```

`caption_file` can be a local SRT, SBV, WebVTT or Bilibili JSON body relative to the intake manifest; the importer preserves actual timings. Existing `cues` JSONL can go directly to the encoder. The omitted 20–27 s and 47–60 s remain unknown. Both training rights must be documented, and the validation is a check of the supplied declaration, not a grant of rights. The public evaluation archive is evaluation-only. No training or weight selection on its frozen 25-video split. An uploader may be present in only one split; multipart videos must use the same uploader/split. Use the seeded uploader partition by default, or a consistent explicitly assigned group-disjoint split. Require all three reviewed categories and at least two usable uploader groups per split for plumbing; a meaningful model requires many more actual creators. A supervised window must be fully covered by one reviewed class, including the entire timespan of any overlapping cue whose text enters that window. Mixed and unknown examples are masked from training.

The current trainable implementation uses AdamW, uploader/class balancing, one three-way head, validation macro-F1 checkpoint selection, and a frozen test report. The manifest identity is saved with the candidate; the full-video prediction tool will reject a different manifest for this initial protocol. Class-level scores include confusion, precision, recall, F1, video/uploader-balanced accuracy. The temporal evaluator consumes complete video predictions rather than only known-label windows, compares encoder, matched linear and independent rules with the same decoder, and reports one-to-one IoU and ±5s endpoint matching, known keep and skip speech coverage, unknown time, boundary error and uploader macro. For category-specific scoring, another reviewed advertisement category counts as wrong-class time; binary sponsor-like scoring merges both. Unreviewed time never becomes a known negative. Keep the existing independent public prior score as a separate reference.

Run in a separate Python environment; download only the three pinned Apache model resources into ignored storage. The loader verifies their pinned digests, uses tensor-only loading for the original .bin and requires the entire backbone to load. Keep a source/attribution record with any future released artifacts.

```sh
python -m pip install -r ml/requirements-encoder.txt -r ml/requirements.txt
mkdir -p data/pai-bert-tiny-zh
for f in config.json vocab.txt pytorch_model.bin; do
  curl -fL "https://huggingface.co/alibaba-pai/pai-bert-tiny-zh/resolve/4acdb9757ebe593f0e65f829339a8818a90094e1/$f" -o "data/pai-bert-tiny-zh/$f"
done
python ml/import_captions.py data/intake.jsonl data/videos.jsonl
python ml/encoder_corpus.py data/videos.jsonl data/strict-windows.jsonl
python ml/train_corpus.py data/strict-windows.jsonl artifacts/linear
CUDA_VISIBLE_DEVICES=1 python ml/train_encoder.py data/pai-bert-tiny-zh artifacts/encoder --manifest data/videos.jsonl --device cuda:0
python ml/predict_encoder.py data/videos.jsonl artifacts/encoder artifacts/encoder-val.jsonl --precision int8 --split val
node scripts/evaluate_encoder.mjs data/videos.jsonl artifacts/encoder-val.jsonl artifacts/linear/linear.bin val
# Freeze the model, threshold and decoder before evaluating the independent test split.
python ml/predict_encoder.py data/videos.jsonl artifacts/encoder artifacts/encoder-test.jsonl --precision int8 --split test
node scripts/evaluate_encoder.mjs data/videos.jsonl artifacts/encoder-test.jsonl artifacts/linear/linear.bin test
```

The linear pilot currently accepts up to 20,000 windows; for large matched comparisons, select a predeclared uploader/video-level subset rather than giving the models different data. CPU training is supported by `--device cpu` (CUDA-specific FP16 export omitted). Dynamic INT8 quantizes MatMul/Gather weights, including embeddings; logits and vocabulary stay in the same three-class order. New outputs go under ignored `artifacts/` or other user-selected local storage and never enter extension assets automatically. The dataset/weight publication permission is a separate decision.

Completed plumbing check: original six synthetic videos with two independent groups per split, 72 strictly supervised windows (24 each), 44 complete test windows. This exercised one GPU training epoch, safe checkpoint/export, native INT8 inference, matched linear fitting and full-timeline separate-class temporal scoring. Unit tests cover uploader/video leakage, explicit caption/annotation authorization, fixture isolation, unknown and crossing-cue masks, local subtitle import, and temporal wrong-category/unknown accounting. No real training observations or synthetic accuracy claims follow.

## Direct prior work: BSB Subtitle Sponsor Detector

The most relevant direct baseline is [wrinkle1146/BSB-Subtitle-Sponsor-Detector](https://github.com/wrinkle1146/BSB-Subtitle-Sponsor-Detector), with [published ONNX model](https://huggingface.co/wrinkle1146/BSB-Subtitle-Sponsor-Detector), [label dataset](https://huggingface.co/datasets/wrinkle1146/BSB-Subtitle-Sponsor-Detector), and [extension fork](https://github.com/wrinkle1146/BilibiliSponsorBlock). It already implements Chinese video subtitle sponsor classification and browser-native model integration. Use this as the strong reference case; the present project explores far smaller CPU-first inference and an explicit separate selfpromo class.

| Reported configuration | Prior author's result |
|---|---:|
| Model | mmBERT-small, 0.14B token classifier, sponsor vs non_sponsor |
| Cue F1 (threshold .90) | 0.9432; P 0.9765, R 0.9122 |
| Segment F1 IoU ≥ .50 / .75 | 0.9267 / 0.8872 |
| Boundary MAE | 1.905 s |
| Clean-video false positives | 4 / 314 |
| Browser WebGPU q4f16 (RTX 4070 Ti; 1024 tokens) | 102.6 MB; p50 / p95 24.5 / 27.9 ms |
| Browser WASM INT8, 4 threads | 171.2 MB; p50 / p95 894.5 / 952.8 ms |

These are the author's own metrics on their published 1,363-video held-out set and separate 50-video Chromium acceptance subset. The current project's synthetic browser workload is neither the same task nor the same dataset/hardware and does not establish comparative accuracy.

The upstream token classifier stitches 1024-token windows with a 128-token overlap and cue probability aggregation; their threshold, merging and short-fragment filtering form a materially valuable segmentation baseline. The actual [extension fork cfd32478](https://github.com/wrinkle1146/BilibiliSponsorBlock/tree/cfd3247812c0bef31bef5984b18bf3a0fee33d2d/src/ai) exposes capability-dependent WebGPU/WASM, model loading, and a Manifest V3 offscreen worker (device.ts, modelStore.ts, offscreen/inference.worker.ts, postprocess.ts, subtitleFetcher.ts); the [training source 59544dc4](https://github.com/wrinkle1146/BSB-Subtitle-Sponsor-Detector/tree/59544dc444da9455c133e1234d9e7918fdc2540c) publishes the training/evaluation/export and browser harnesses. Their prior test comparison indicates the effect of ASR quality and temporal merge tuning on segmentation; measure those independently from model size. Do not copy a broad architecture when a lightweight CPU option achieves the desired accuracy.

Dataset revision [3fef23114ffb402027ee8318eef116e248bbe23f](https://huggingface.co/datasets/wrinkle1146/BSB-Subtitle-Sponsor-Detector/tree/3fef23114ffb402027ee8318eef116e248bbe23f): train / validation / test 26,911 / 1,363 / 1,363 videos. The 3,022,189-byte public compressed test label file was actually streamed and inspected without saving: subtitle-source positives 798, clean 218; Whisper-source positives 251, clean 96. It contains only timestamps/labels and no transcript text. Do not claim the full corpus is paired. Model card declares MIT weights; the constituent annotations are CC BY-NC-SA 4.0; transcripts are not licensed/distributed by the dataset. Treat code, model, and labels as distinct assets subject to their respective terms.

The new local joiner consumes downloaded permitted labels and creator-authorized local caption exports keyed by BVID/CID. It requires a matching language, cue count/timing, and video duration; rejects stale/mismatched tracks; preserves the author's original uploader/video split; excludes ASR records. Use `--allow-clean-negatives` only for weakly supervised labeled-clean records. The prior data does not define selfpromo as its own class and does not automatically prove unmarked intervals organic. Independently review any test set, and create separate genuine selfpromo annotations to evaluate the expanded task.

```sh
python ml/import_bsb_labels.py data/test.jsonl.gz data/authorized_captions.jsonl data/joined_test.jsonl
```

Caption input records: `bvid`, `cid`, `duration`, `sub_lan`, `cues:[{start,end,text}]`, and `provenance:{source,permission}`. Add `group_key` and the separate explicit caption/annotation training permission fields above when preparing encoder training; the joiner preserves these declarations but does not infer independent permissions. Do not publish the joined data. For a future fair comparison, repeat on the same verified title/uploader-separated test split and time alignment, evaluate binary sponsor detection against the existing 140M model, then evaluate the separate three-way task using additional human-reviewed labels.

For matched sponsor-only evaluation, set the local environment variable `SPONSOR_ONLY=1` while running `scripts/evaluate_corpus.mjs`. Supply `PRIOR_PREDICTIONS=artifacts/prior-spans.jsonl` to score the prior model's local output alongside the learned and rule baselines, with records `{bvid,cid,segments:[{start,end,label}]}` for the same reviewed parts. Missing prior predictions stop the comparison (they never silently change the test set). Keep prior artifacts outside Git and do not download its 100–171 MB variants until enough authorized matching captions are available.

## Direct lightweight alternative: BiliSmartSkip

[BiliSmartSkip](https://github.com/wzy403/BiliSmartSkip) is a separate current Bilibili extension with both a learned subtitle scorer and additional chapter, description and danmaku signals. Its [December 10 experimental report](https://github.com/wzy403/BiliSmartSkip/blob/test-branch/eval/experiments/bsb-archive-20261210/NOTES.txt) and [generated scorer header](https://github.com/wzy403/BiliSmartSkip/blob/master/scr/pitch-model.js) report training on 1,419 video parts and 555,413 subtitle lines, 15,979 retained features in a compact roughly 100 KB logistic weights table. Full-video two-state dynamic programming imposes a transition penalty and breaks long silent gaps; a per-video baseline adjusts the emission score to reduce mistaken sponsorship on entire product reviews. On the author's subtitle-only development learning curve, segment IoU ≥0.5 recall rose from 54.1% with 150 training videos to 71.6% with 1,200; both endpoints within ±5 seconds improved from 37.6% to 55.7%. Their separate 423-video community-labeled holdout, including multi-signal fusion, reported 281 of 452 segments with both endpoints within ±5 seconds (62.2%, compared with 220/452 for the older baseline). These are source-reported coverage/boundary results, not our measurements or precision.

The [438-video content benchmark](https://github.com/wzy403/BiliSmartSkip/tree/test-branch/eval/benchmarks/content-438-v1) has 413 development and 25 uploader-disjoint validation videos, 441 high-confidence skip spans, and 213 excluded incomplete records. The [verification record](https://github.com/wzy403/BiliSmartSkip/blob/test-branch/eval/benchmarks/content-438-v1/verification.json) records 14 videos compared against human review; most references are assistant-reviewed subtitles rather than full audiovisual human annotations. Their [source bundle inventory](https://github.com/wzy403/BiliSmartSkip/blob/test-branch/eval/labels/assistant-content-351-20261004/source-bundles.json) explicitly describes two compressed cached transcript/danmaku bundles (about 18 MB) as evaluation data. Their larger December training corpus was collected through logged-in subtitle access and is not published in the repository.

The repository declares GPL-2.0 for software; the cached subtitles are third-party content and no independent caption redistribution/training authorization was found. The public source bundle explicitly permits evaluation. We used only those frozen evaluation records locally and did not commit, publish, train on, or redistribute the archived captions. That evaluation permission does not grant training rights; the larger December training corpus is not available. No upstream code, coefficients or data are distributed in this GPL-3.0 project. For authorized captions, compare our current feature hashing and hysteresis against independent implementations of cue-level scoring with video-relative calibration and two-state boundary decoding. Evaluate temporal IoU, ±5 s endpoint agreement, wrong-keep duration and clean video false-markings, and keep multi-signal fusion outside the required subtitle-only comparison.

A further direct local reference, [Gilbert-Wang-30/bilibili-ad-skipper](https://github.com/Gilbert-Wang-30/bilibili-ad-skipper#learned-models-subtitles-danmaku-heat-v300-2026-10-27), reports uploader-disjoint cross-validation of its v3 scorer, with 40% of reads under 20 s matched at IoU ≥0.4 versus 91% for 40–90 s reads. Its later [v4 neural line scorer](https://github.com/Gilbert-Wang-30/bilibili-ad-skipper#neural-line-model-v400-2026-11-10) runs in plain JS and documents a stricter rerun using teachers excluded from the tested fold. These are the author's results using different labels, signals, thresholds, and IoU criteria, not a matched comparison. Trained line-scoring assets are published, but the real paired corpus and training scripts are private; use the design as related work, not training data.

### Measured held-out evaluation (December 25)

Run `node scripts/evaluate_public_benchmark.mjs data/bilismartskip-eval` with the pinned `test-branch` revision and the manifest's validation review/source files checked out locally. This script verifies the source revision, frozen record/track files, BVID/CID/duration and creator-group separation. It applies the actual browser features, learned weights, rule baseline and temporal decoder at the unchanged production thresholds. The [aggregate-only result](public-evaluation.json) uses 25 videos from 24 uploaders, 8,192 subtitle cues, 6,481 windows, 16,775 seconds of video, 21 videos containing 26 high-confidence reference skip segments, and four uncertain segments. All references are assistant content reviews; seven records declare some sampled-frame review, zero overlap the human-review set. The task scores both candidate classes against reviewed skip intervals because these references do not independently label sponsor versus self-promotion.

| Frozen engine | Candidate segments | Reference matches (IoU ≥0.5) | Reference matches (both ends within ±5 s) | Reviewed keep-speech marked |
|---|---:|---:|---:|---:|
| 24 KiB learned baseline | 0 | 0 / 26 | 0 / 26 | 0 s |
| Regex baseline | 0 | 0 / 26 | 0 / 26 | 0 s |

Both failed to detect real held-out sponsorship references at defaults. Precision is undefined (no candidates). The absence of false positives is not a useful accuracy claim. This is agreement with independently frozen review records, not human-verified population accuracy. Do not adjust the model or thresholds against this held-out split. Diagnose the cause on a fixed development sample under evaluation-only permission, then select methods using separately authorized training text and real annotations.

### Development diagnostics (disjoint, frozen model)

A fixed SHA-256 ranking using seed `bili-sponsor-ai-development-diagnostic:2026-12-24` selected 30 extra300 development videos before inference, excluding the validation cohort according to the upstream split. Run `node scripts/evaluate_public_benchmark.mjs data/bilismartskip-eval development-diagnostic`. These 28 uploaders, 25,719 seconds, 12,588 cues and 10,101 windows contained 32 reviewed skip segments (27 positive videos). A diagnostic skip or keep window must overlap the corresponding high-confidence interval for ≥80% of its temporal length; other windows remain mixed/unknown.

| Diagnostic | Learned | Regex |
|---|---:|---:|
| Reviewed skip windows | 730 | 730 |
| Ad-dominant score on those windows | 13 | 14 |
| Ad-dominant ≥0.60 | 3 | 14 |
| Ad-dominant ≥0.90 | 0 | 14 |
| Highest skip-window ad score | 0.8065 | 0.97 |
| Cues passing both start and overlapping support | 0 | 10 |
| Candidate segments | 0 | 3 |
| IoU ≥0.5 or both endpoints ±5 s (each criterion) | 0 / 32 | 1 / 32 |
| Reviewed skip speech covered | 0% | 1.62% |

The synthetic model's real-text emissions rarely recognize a reference sponsor window, even before temporal confirmation. Its highest ad score on 6,654 reviewed keep windows was 0.7062; lowering the start threshold alone would risk organic marks without fixing the sparse useful evidence. Keyword rules also miss most sponsor context. The next model experiment therefore requires real authorized Chinese caption text and better sequence/context supervision, followed by temporal calibration/decoding on an independent development corpus. No training or threshold adaptation was carried out on this evaluation-only archive, and the 25 validation records were not reused for this diagnostic.

### Frozen direct-prior development comparison

We ran the [public mmBERT-small INT8 weights revision 18597e0](https://huggingface.co/wrinkle1146/BSB-Subtitle-Sponsor-Detector/tree/18597e002f6ff5044cd7a03badc36d1db215e258) locally on these same 30 development videos, preserving its published 1024-token windows, 128-token overlap, farthest-edge token stitching, cue-mean threshold 0.90, maximum merge gap 6 seconds, and minimum segment length 5 seconds. The model card declares MIT weights but separately identifies the non-commercial/share-alike community training-label source. This is a local non-commercial frozen evaluation; neither model nor captions are bundled or redistributed.

| Model | Candidates | IoU ≥0.5 matches / 32 | Both endpoints ±5 s matches / 32 | Reviewed sponsor speech covered | Reviewed keep speech marked |
|---|---:|---:|---:|---:|---:|
| Synthetic 24 KiB linear | 0 | 0 | 0 | 0% | 0 s |
| Independent regex | 3 | 1 | 1 | 1.62% | 0 s |
| Public Chinese mmBERT-small INT8 | 25 | 24 | 14 | 75.28% | 73.231 s |

The prior matched 24/25 candidates at IoU ≥0.5 (96% annotation agreement per marking), and covered 24/32 reference segments (75%). Both endpoints matched for 14 candidates, with one unmatched wrong-keep marking and ten partial/boundary mismatches; mean endpoint absolute error on IoU-matched pairs was 3.60 seconds. It marked no videos with no reviewed skip segment in this 30-video sample. There were no human reference-set overlaps in these materials. The source training labels may overlap this benchmark, so these are development agreement measurements and not independent model generalization or claims of human-labelled precision. The 25-video validation split remained untouched.

Actual native CPU ONNX Runtime 1.32.0, four threads, 132 token windows: model/tokenizer initialization 2.10 s, first window 738.4 ms, p50 657.1 ms, p95 876.5 ms, model execution 82.27 s, development-run inference/postprocess total 82.82 s. Model and external data are 171.17 MB; tokenizer 34.36 MB; all six local files total 205.54 MB. This real prior's sponsor signal motivates an approximately 10–20 MB Chinese encoder, but illustrates why the 140M implementation is not the default extension runtime. These timings are native CPU, not browser WASM.

Reproduce the external comparator using the pinned files listed in `scripts/run_mmbert_prior.py` under ignored `data/mmbert-prior/`; download only tokenizer/config/postprocess/int8 ONNX files from the stated model revision. The runner validates pinned sizes and available official SHA-256 digests. With the preselected public development archive already checked out:

```sh
python -m pip install onnxruntime==1.32.0 tokenizers==0.22.1 numpy
python scripts/run_mmbert_prior.py data/bilismartskip-eval data/mmbert-prior data/mmbert-prior-predictions.jsonl
PRIOR_PREDICTIONS=data/mmbert-prior-predictions.jsonl node scripts/evaluate_public_benchmark.mjs data/bilismartskip-eval development-diagnostic
```

The predictions file remains private/ignored; the [aggregate](public-evaluation.json) includes only counts, duration, runtime, and source provenance. The external predictor cannot be passed into the held-out mode.

### Expanded GPU development evaluation (December 25)

We expanded the explicitly evaluation-only public archive to **all 413 development videos, 219 uploaders, 415 reviewed skip intervals, 85.95 hours, 149,053 subtitle cues**. The original 25 creator-disjoint validation videos were excluded throughout selection and inference. Frozen old351 cached inputs and extra300 reviewed sources were verified by their published hashes, identity, duration, and review provenance. We applied the two published human-decision corrections, preserving uncertain intervals. Fourteen development videos overlap the earlier human review set and 19 declare some sampled-frame checking, but this is still agreement with the frozen reference review, not fully independent human ground truth. The mmBERT prior may share training-source videos; no independent generalization claim follows.

We use the same subtitle-only candidate criteria and unchanged thresholds. For GPU inference the published **FP16** variant of the exact pinned mmBERT revision was selected before outcomes, rather than forcing the CPU-oriented INT8 variant onto CUDA. The published original postprocessing remains unchanged.

| Frozen engine | Marks | IoU ≥0.5 matches / 415 | ±5 s both endpoints / 415 | Reviewed skip speech covered | Reviewed keep speech marked |
|---|---:|---:|---:|---:|---:|
| Synthetic 24 KiB linear | 5 | 0 | 0 | 0% | 39.239 s |
| Regex | 23 | 2 | 2 | 0.58% | 35.490 s |
| Public mmBERT-small FP16 | 400 | 343 (82.65%) | 249 (60.00%) | 87.57% | 1,587.011 s |

For mmBERT, 343/400 marks match a reference at IoU ≥0.5 (85.75% agreement per mark). Matched mean endpoint absolute error is 2.68 s. Reviewed keep speech marked is 0.691% of 229,513.694 s; 51 marks overlap reviewed keep content outside the boundary tolerance and 22 of 66 videos without a reviewed skip interval have candidate marks. Unknown speech remains unknown. This is still mark-only and does not warrant auto-skip.

To reduce domination by prolific creators, a fixed identity hash selected **one video per uploader before prediction** (219 videos, 211 reference intervals). mmBERT marked 193 intervals, matched 166/211 at IoU ≥0.5 (78.67% recall, 166/193 = 86.01% agreement per mark), matched both endpoints within ±5 s for 113/211 (53.55%), and covered 84.20% of reviewed skip speech. Across uploader clusters the mean IoU agreement recall was 85.38% (178 creators with references), agreement per mark 87.77% (179 with predictions), and endpoint agreement recall 60.55%. These macro denominators exclude undefined groups instead of pretending zero-mark groups have perfect precision. Full and stratified aggregate data (human-reference overlap, old/extra cohorts, creator-macro and one-uploader selection) are in [public-evaluation.json](public-evaluation.json).

**Actual workstation GPU:** one RTX 3090, CUDA 13.0, ONNX Runtime GPU 1.32.0 / tokenizers 0.23.3; no CPU fallback to a completely CPU session. FP16 model and external data 281.98 MB, tokenizer 34.36 MB, total local files 316.34 MB. GPU0 was untouched. A first-video ORT profile assigned the matrix multiplication kernels to CUDA (1,120 MatMul and 220 FusedMatMul events); CUDA node duration 178.761 ms, CPU node duration 11.712 ms (CPU shape/Gather and elementwise operations). Actual 1,535 token windows: load 964.5 ms, first window 133.0 ms, p50/p95 11.19/13.78 ms, model inference 16.72 s, full batch 18.02 s. Peak GPU process memory sampled via nvidia-smi every 0.5 s was 798 MiB (34 samples). The GPU was released after the batch. These are native GPU statistics on this device, not WebGPU or browser latency.

Reproduction: sparse-checkout the public frozen benchmark revision `2d9bc2d0aab40b140617f98a53c8b195c49bd843` into ignored `data/bilismartskip-eval`; select only manifest development records' record/source paths, the old351 archive, source-bundle inventory, and original human corrections (do not select validation record/source files). `scripts/prepare_public_development.py` verifies files and writes evaluation-only local input. Download the exact public FP16 resources from the model revision in `scripts/run_mmbert_full_gpu.py` into `data/mmbert-prior-fp16`; the runner verifies size and published digests. Use one available CUDA 13 GPU with ONNX Runtime GPU 1.32.0 and its matching CUDA/cuDNN environment, not a shared environment modification.

```sh
python scripts/prepare_public_development.py data/bilismartskip-eval data/expanded-development.jsonl
CUDA_VISIBLE_DEVICES=1 python scripts/run_mmbert_full_gpu.py data/expanded-development.jsonl data/mmbert-prior-fp16 data/expanded-fp16-predictions.jsonl
node scripts/score_expanded_development.mjs data/expanded-development.jsonl data/expanded-fp16-predictions.jsonl
```

The intermediate local captions, record IDs, model parameters and per-video predictions are not redistributed. GPU/provider logs, frozen model settings and aggregate reports are the only outputs included in this repository.

### Strict-window supervision availability (December 25)

The same pinned 413 development videos, 219 uploaders, 149,053 accepted subtitle cues and 415 high-confidence reviewed skip references were used for an aggregate-only mask audit. The source checkout contains only the development record/source paths, the pinned old351 evaluation bundle (the validation cohort is entirely extra300), manifest and correction evidence; the 25 validation records and their subtitle files were not selected. The existing `prepare_public_development.py` verifies the frozen inputs. The audit calls the actual strict 10 s / 2.5 s training window constructor with the reviewed skip union as a binary ad proxy, keeping reviewed keep ranges separate and unknown gaps masked. No training data are written. Same-class overlapping/touching review ranges are unioned for the mask, but each original reference is counted individually.

| Reference duration | References | 0 eligible strict windows | 1 | ≥2 |
|---|---:|---:|---:|---:|
| <10 s | 27 | 27 | 0 | 0 |
| 10–<15 s | 20 | 6 | 11 | 3 |
| 15–<20 s | 20 | 0 | 0 | 20 |
| ≥20 s | 348 | 1 | 0 | 347 |
| All | 415 | 34 | 11 | 370 |

A window qualifies in this table only when contained within that particular reference; clipped end-of-video windows are included under the actual constructor. There are **44/47 references under 15 s with fewer than two eligible windows**, including all 27 references shorter than 10 s with zero. Counting strict windows that overlap a reference but lie in the union of contiguous high-confidence skip intervals changes 44/47 to 43/47. All 370 references with two or more contained windows have at least one cue overlapping two such windows.

Of the 34 zero-window references, 33 have no grid window wholly inside the interval and one has no eligible nonempty caption window. The pure-label grid yields 8,251 contained positions; 8,222 have usable text, and all 8,222 survive the strict crossing-cue mask on this particular set. The mask can exclude crossing cues (covered by fixture tests), but in this audit the short-span loss comes from window duration/grid alignment, rather than that additional criterion. These are diagnostics of available pure supervision, not empirical inference recall or an accuracy ceiling: the decoder can receive confident evidence from mixed windows, and this archive does not distinguish sponsor from selfpromo. The previous frozen mmBERT report stores only aggregate matches (343/415 at IoU ≥0.5); its private per-video predictions were removed after evaluation. Recall by duration is therefore unavailable without another frozen inference pass, which was not performed here.

Reproduce the aggregate with the same frozen prepared development input:

```sh
python scripts/audit_strict_window_coverage.py data/expanded-development.jsonl
```

The exact aggregate and method metadata are retained in [public-evaluation.json](public-evaluation.json). On a separately authorized real corpus, compare the current strict-window head with a cue-level target using the same encoder and surrounding context; supervise only fully reviewed cues, mask mixed/unknown labels, retain the same uploader-disjoint splits, and evaluate the same whole-video segment metrics stratified by duration. This isolates a supervision bottleneck without treating the evaluation-only archive as a fitting dataset.

## Cross-domain resources and actual corpus collection

- [Xenova/sponsorblock-768](https://huggingface.co/datasets/Xenova/sponsorblock-768) has labelled English caption windows; its dataset page does not specify a license and the [project](https://github.com/xenova/sponsorblock-ml) uses CC BY-NC-SA SponsorBlock labels. [ScriptSmith/sponsorblock-youtube-metadata-2024](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024) lists 62,819 videos with caption data but the compilation's CC BY 4.0 does not grant creators' underlying transcript rights. Neither supplies Chinese Bilibili annotations.
- The [Flow Android Ettin 17M detector](https://huggingface.co/CuriousDragon/ettin-17m-sponsor-combined-android-int8-mm) reports a ~17.97 MB INT8 model and ~3.58 MB tokenizer, English caption BILOU token classification, overlapping 768-token windows, and held-out combined span F1 0.7308. It is a useful resource/architecture reference, with its own CC BY-NC-SA license and different language/task.
- [Matters Spam Research Subset](https://huggingface.co/datasets/thematters/matters-spam-research) has 211 deidentified real Chinese articles, explicitly CC0 underlying source text and CC BY 4.0 annotations. It lacks time alignment and sponsor versus selfpromo semantics; if used, only a separate cross-domain false-positive sanity check, not the primary task. RedNote advertising datasets and synthetic sponsor exemplars similarly cannot replace matched video captions.

The lowest-friction real-data route is a creator-authorized caption corpus with an initial 30–60 genuine examples followed by at least 150–300 creator-separated videos including true sponsor passages, genuine self-promotion, ordinary product reviews and fully reviewed clean videos, then expansion with compatible archived labels. Keep creator IDs for split isolation locally, use original SRT/VTT or Bilibili JSON cue timestamps, record permission and annotation source, and independently review an uploader-disjoint held-out set. Start with the existing linear baseline and published mmBERT reference. After training permission and class coverage are verified, prioritize the Apache-2.0 [PAI BERT Tiny Chinese](https://huggingface.co/alibaba-pai/pai-bert-tiny-zh) (official 2×128, vocabulary 21,128, approximately 3.17M encoder parameters, 12.9 MB FP32 checkpoint) against Apache-2.0 [MiniRBT-H256](https://github.com/iflytek/MiniRBT) (6×256, 10.4M parameters). Export actual tokenizer-inclusive quantized size and browser latency; compare cue-level versus full-video/calibrated two-state boundary decoding on an independent development set. Teacher distillation requires permitted training text and applicable derivative use rights; no part of the evaluation-only archive is used for student fitting. Seek explicit authorization before training on public caption archives or redistributing new weights whose source licenses constrain them. No live-site scraping retries or ASR are needed for this plan.

### Additional source audit, December 25

| Candidate | Observed permission/coverage | Decision |
|---|---|---|
| [YouTube 野生字幕组 / YTSubtitles](https://github.com/immoonancient/YTSubtitles/tree/b737ee8637005b80f6915793ce9bf1f0ca009b58) | Official project README says collaborating channels supplied time-aligned Mandarin captions; repository declares CC BY-NC-SA 4.0. The pinned tree (last commit 2021-02-08) has 500 SBV + 191 SRT files, including 673 across the four principal creator groups (237/198/154/84). A fixed three-file sample per group, 12/12, had Chinese text. | Most concrete creator-origin candidate, but the translation collaboration and repository license do not independently verify the scope of the creators' underlying caption rights for model training. No sponsor timestamps; old and concentrated creator/domain distribution. Confirm scope, annotate real sponsor/selfpromo/organic passages, and add more independent creators before a noncommercial isolated pilot. No training/download of the whole archive. |
| [NJU 2026 GSE captions](https://github.com/NinZeige/NJU-2026-GSE-Captions) | Repository separately attributes original course CC BY-NC 4.0 and editor contributions under the same license; 15 lectures listed, one manually proofread at the checked revision. Source raw timing files are locally archived, not committed. | Candidate for permission-verified technical hard-negative text, not evidence that all lecture speech is organic. Verify the actual timing-bearing release and original source permission; single creator cannot establish a disjoint sponsor training corpus. |
| [Hanyu listening videos](https://hanyuonline.tools/videos/) | Five examples; specific [tech](https://hanyuonline.tools/videos/iphone-duo-unboxing/) and [travel](https://hanyuonline.tools/videos/chinese-travel-vlog-kas-turkey/) pages attribute named creators and say underlying videos are CC BY. Displayed text has time markers. | Verify creator's original license and independently check rights/timing of educationally adapted transcript. Too few examples; product discussion is not automatically commercial sponsorship. |
| [PleIAs YouTube-Commons](https://huggingface.co/datasets/PleIAs/YouTube-Commons/blob/main/README.md) | Explicit CC BY caption-text training use and attribution metadata for millions of multilingual video transcripts. Original text schema has no cue times or sponsor labels. [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) timecoded captions are English-selected and gated. | Candidate for separately scoped text-domain research or exact video-ID/authorized timing join, not a directly trainable Mandarin interval corpus. Do not invent timestamps. |
| [Tabahi/yt-cc-speakers](https://huggingface.co/datasets/Tabahi/yt-cc-speakers) | Explicit creator CC BY 3.0 metadata and timecoded captions, 13.1k English-source rows. | No Mandarin target corpus; cross-language experiment only after protocol and permissions. |
| [WenetSpeech](https://wenet-e2e.github.io/WenetSpeech/) / [ST-News](https://huggingface.co/datasets/szcoolj/ST-News) | WenetSpeech's release distinguishes original audio copyright and requires access form/password; ST-News specifically prohibits creating/releasing derivative annotations. | Not acquired or repurposed for sponsor training. |

The near-term acquisition path is an actual creator-approved, independently labeled batch (including genuine sponsorship and self-promotion) with original timecodes and uploader groups. Purpose-specific consent/permission for a local research model and any future redistribution must be recorded separately. No source in this audit yet supplies all of authentic target-language timed captions, sufficient sponsor/selfpromo/organic annotations, independently grouped creators, and confirmed training scope simultaneously. We have deliberately not manufactured the missing supervision or repurposed the evaluation-only archive.

## Completed implementation check

A private disposable, original synthetic fixture of six distinct videos (two BVIDs per train/validation/test split, 108 eligible windows) exercised the corpus builder, local candidate training/export and the full-video evaluator. The original three dataset tests verify unknown gaps, caption timing alignment, split preservation, and recorded provenance; the new encoder tests extend these checks. The browser-core/model/extension tests separately verify WASM/JS/Python parity and class-aware temporal metrics. This demonstrates the pipeline, not learned accuracy on Bilibili. Real training is waiting for authorized paired caption text and manually reviewed sponsor/selfpromo/organic labels.

### Licensed-caption acquisition pilot and positive-origin control (December 26)

The data bottleneck is matching timecoded spoken Chinese, genuine third-party sponsorship (distinct from creator donations or ordinary channel interaction), a verified creator/license, and permission for both captions and labels. We audited additional sources before selecting a training method. These source-only checks are independent of the previous Bilibili benchmark; the 413-video archive and 25-video holdout were not opened, downloaded, or reused here.

| Candidate and observed source permission | Actual acquisition and outcome |
|---|---|
| [Chinese YODAS2 caption cuts](https://huggingface.co/datasets/liberoaphpollo/sn85-dub-train-zh/tree/e461d212dd5973d84fa6d98d1feb74fa3a99265a) (compilation CC BY 4.0, source YODAS2 says CC BY 3.0 creator uploads) | Read the **text-only** manifest and video metadata of four fixed, evenly spaced shards (0, 10, 20, 30), 12.50 MB, no audio. 11,842 clips from 165 videos; filtering `v_lid=zh`, `v_lid_p>=0.9`, `v_lid_yue<0.05` gives 11,069 clips, 152 videos, 32,852 distinct original timed subtitle lines and zero invalid lines. There is no uploader-group metadata beyond original video identity. A broad sponsorship/advertising keyword screen found 4 videos/9 lines; local agent inspection of adjacent subtitle context found discussion of ads, creator donations, or thanking livestream supporters, not clear third-party paid placements. Another 63 videos/105 lines have subscribe/member/etc. lexicon cues, which are not automatically self-promotion positives. A bounded read-only [SponsorBlock API](https://github.com/ajayyy/SponsorBlock/wiki/API-Docs/b225cf1d1560a950cd5d92e2b48f890c8937b06d) join checked those four keyword candidates plus 20 predetermined hash-ranked videos, requested `sponsor/selfpromo/interaction`; 24/24 returned HTTP 404. That means no returned label, not a clean-video reference. Treat this source as a timecoded text/hard-negative acquisition candidate; no automatic labels or training. |
| [CCU Mandarin](https://huggingface.co/datasets/picheny/ccu-hf-data/tree/38103b7e3f62f8477f72e840cba28bba24fdb711) (separate source-video license CSV explicitly distinguishes CC BY-confirmed from uncertain entries) | Actual dev metadata contains segment-relative file names with source video ID and segment index, but no original start/end coordinates. Do not infer coordinates from filenames or join with sponsor times. |
| [ScriptSmith SponsorBlock metadata](https://huggingface.co/datasets/ScriptSmith/sponsorblock-youtube-metadata-2024/tree/74ef9e552073db1869f18082cbf7e875ab104655) (compilation CC BY 4.0) | Filtered metadata by exact per-video license field `Creative Commons Attribution license (reuse allowed)` using the [documented Hugging Face viewer filter](https://huggingface.co/docs/dataset-viewer/filter). 1,844 records matched across all languages, 0 under the five exact metadata language codes `zh/zh-CN/zh-TW/zh-Hans/zh-Hant`; many metadata language fields are absent. A bounded read of the first 100 exact-license records yielded three Chinese-title candidates from two channels; the next page timed out, so no population-rate claim. Public SponsorBlock API returned **six sponsor interval records across all three videos** (all unlocked, zero votes; not independent ground truth). One candidate metadata duration was 1,417 s versus the community submission’s 1,419.781 s, an edition/alignment risk. Exact-ID subtitle lookup initially returned 503 (index loading); one retry gave HTTP 200 with `partial=true` and two records from the same channel. The returned `en-zh-TW` captions were **English translations**, 834 cues, no Han characters; only one of five sponsor interval records for those two videos intersects any captions, and only four cues intersect. Third video was not returned by the partial index. The three historic per-video CC license fields are stronger than a compilation license, but current original-video licensing/ownership could not be independently inspected here. Community labels are separately [CC BY-NC-SA 4.0](https://github.com/ajayyy/SponsorBlock/wiki/Database-and-API-License). **Zero verified target-language, time-aligned training pairs** from this bounded join. Do not train, mark unknown intervals as negatives, or claim direct Bilibili equivalence. |
| [AdsTrace](https://huggingface.co/datasets/Xiuze/AdsTrace/tree/d449d193c20fec73ed913697edd13e07de748f9f) (CC BY-NC 4.0, non-commercial research; author describes professional ecommerce ads and Whisper transcripts) | Actual `transcripts.zip` 1,876,336 bytes has 2,833 unique video IDs, 33,316 original start/end/text segments; 18 documents have no subtitles, zero invalid timestamps in nonempty data. Not mid-roll sponsorship or creator-domain labels. Retain as a frozen real advertising-language positive-origin control only, with attribution; no student fitting or public weight release from it. |

**Positive-origin emission control.** A fixed SHA-256 video ranking (`adstrace-positive-origin-control-2026-12-26`) selected 256 nonempty AdsTrace documents before inference. The frozen packaged 24 KiB character linear model and independent existing regex from code revision `9a2a9e3` both use the actual browser feature functions, 10 s / 2.5 s windows, and unchanged cue-supported segment detector. Only the observed caption timeline, not full video duration, is used. There are 3,003 cues, 2,265 nonempty windows and 5,317.66 seconds of union caption coverage across sampled documents.

| Frozen engine | Documents with any ad-dominant window / 256 | Ad-dominant windows / 2,265 | Windows ad-dominant ≥0.90 | Documents with any final mark | Native CPU prediction only |
|---|---:|---:|---:|---:|---:|
| 24 KiB JS linear | 7 | 15 | 0 | 0 | 108.63 ms |
| Existing regex | 0 | 0 | 0 | 0 | 1.52 ms |

The decoder marked zero caption seconds for both. These are genuine professional advertisement-origin texts, but not necessarily advertising in every individual cue, and the videos have no known sponsor insertion boundaries. This isolates a weak real advertising-language signal from the temporal confirmation problem: the existing tiny model rarely ranks ad above organic even on these ad-origin documents; the faster disclosure-focused regex does not fire at all. Do not infer segment recall, precision, false-positive rate, or a Chinese Bilibili domain improvement from it. An independently validated stronger text representation or a well-trained cheap classical classifier remains worth comparing; no method is promoted by this result. No GPU, no new paid service, no old-archive rerun. Reproduce the aggregate with the pinned source's text-only archive under ignored `data/` (never commit texts):

```sh
python scripts/audit_adstrace_positive_control.py data/adstrace-transcripts.zip
```

**Next actionable intake.** Start with 30–60 verified creator-provided SRT/VTT/JSON-caption videos (or explicitly original CC BY uploads with an authorized dated caption export), across multiple independent uploaders. Use a platform-qualified video ID, part/CID, actual duration, original source URL and creator/group identity, original caption file and its language/version, exact permission and checked date, plus a distinct annotation source/permission. The existing `encoder_corpus.py` contract requires `group_key`, `provenance.kind=real`, `usage=training-and-evaluation`, `caption_training_permission`, `annotation_training_permission`, and actual `cues` and `labels`. For initial sponsor candidates with time labels, confirm the same video edition/duration, retain only labels supported by original caption/visual context and keep uncertain spans unknown. For independently annotating a general-release corpus, review true sponsor/self-promo/ordinary product-review content separately; ordinary subscribe/like reminders are not paid placements. A no-sponsor reference requires reviewing the **complete** timeline (including uncaptioned portions), not an empty API response. Unknown ranges remain masked, and uploader groups—not individual parts—must stay disjoint. Community NC-SA labels and AdsTrace NC text stay in a non-commercial research branch; do not transfer them into public model fitting without separate applicable permissions. Compare the traditional char-ngram classifier, compact encoder, and established mmBERT against the same approved labels, with identical split/decoder and matched marks versus known-keep seconds by duration; no additional inference solely to populate a metric.
