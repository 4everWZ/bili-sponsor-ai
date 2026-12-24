# Source and integration notice

This independent local-marker companion is licensed GPL-3.0-only.

The WBI signing helper in extension/wbi.mjs adapts the RFC 1321 MD5 and signing functions from [wrinkle1146/BilibiliSponsorBlock, commit cfd3247812c0bef31bef5984b18bf3a0fee33d2d, src/ai/subtitleFetcher.ts](https://github.com/wrinkle1146/BilibiliSponsorBlock/blob/cfd3247812c0bef31bef5984b18bf3a0fee33d2d/src/ai/subtitleFetcher.ts), GPL-3.0. TypeScript annotations were removed and the original protocol operations preserved. The source license is included at the package root.

The standalone extension uses the repository's original synthetic-trained linear model (GPL-3.0-only) and direct JS worker. It does not bundle third-party trained weights, Bilibili subtitle files, ONNX Runtime, or the host SponsorBlock extension. Host-side integration with the GPL [BilibiliSponsorBlock/plugin](https://github.com/BilibiliSponsorBlock/plugin) SkipRulesRuntime is documented separately in the repository.

Actual player skip policy and community submission/telemetry remain the existing host's responsibility. This companion only inserts its own scoped marker panel.
