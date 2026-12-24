# Upstream integration boundary

Verified upstream: [BilibiliSponsorBlock/plugin@7f9984e](https://github.com/BilibiliSponsorBlock/plugin/tree/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580), GPL-3.0, version 0.1.10.

The standalone benchmark exercises the detection modules and a local mark-only UI. Its integration contract does not currently modify or install the upstream extension. P4/P5 should be a small upstream-compatible integration after the subtitle and real-data gates.

| Existing path | Observed responsibility | Integration change |
|---|---|---|
| [src/document/videoInfo.ts](https://github.com/BilibiliSponsorBlock/plugin/blob/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580/src/document/videoInfo.ts) | Player manifest / initial state, BVID, CID and part identity | Supply verified video identity to provider; on navigation cancel its worker and clear local results |
| [src/content/state.ts](https://github.com/BilibiliSponsorBlock/plugin/blob/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580/src/content/state.ts) | rawSegments, sponsorTimes, sponsorTimesSubmitting | Add independent aiSegments/aiStatus (do not modify existing arrays) |
| [src/content/skipRules/runtime.ts](https://github.com/BilibiliSponsorBlock/plugin/blob/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580/src/content/skipRules/runtime.ts#L107-L126) | segments() combines existing sources with UUID dedup; policy options and source conversion | add authorized, validated AI candidates only once real-video auto-skip reaches quality target; reuse existing event/rules/seek machinery |
| [src/content/previewBarManager.ts](https://github.com/BilibiliSponsorBlock/plugin/blob/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580/src/content/previewBarManager.ts#L143-L161) | creates displayed server/local and submission timeline fragments | render AI candidates with separate local label/confidence, no voting/submitting |
| [src/content/skipStats.ts](https://github.com/BilibiliSponsorBlock/plugin/blob/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580/src/content/skipStats.ts) | records skips and reports viewedVideoSponsorTime | exclude local AI UUIDs from server reports and online contribution counters |
| [src/content.ts](https://github.com/BilibiliSponsorBlock/plugin/blob/7f9984eb1e3c44bb5a323ed0204fb1bb1c1ae580/src/content.ts) | existing content-app registrations | register detection lifecycle and local settings in existing composition point |

Create an explicit distinct AI source in the host's enum (verify the current assigned values; no guessed integer). The adapter's `selectCandidates` keeps existing overlapping segments authoritative and defaults to `mark`. `runtimeSegments` emits a local ID only if a host later converts a mark to a policy-approved skip after accuracy validation. `isServerReportable` provides a secondary guard for AI telemetry. A real extension test is still needed for host CSP, manifest worker/WASM resources, player metadata and native skip policy.

WBI P0 probe: requests the public video view, then public nav metadata, and signs the standard player request without cookies. It records only status, identity, duration, languages, and track count, never subtitle contents. The provider uses a host-provided current-video metadata snapshot and authorized fetch transport. It does not query a secondary subtitle endpoint to avoid authentication constraints.

## Independently loadable companion extension

The repository now includes a minimal Chromium MV3 companion under `extension/`, assembled with `npm run build:extension` into `dist/extension`. The package uses the same lightweight learned JS classifier tested by the public browser lab, not the heavier ONNX runtime.

1. On the normal, already accessible Bilibili video page, the user clicks the extension's action and explicitly starts detection. `activeTab` and `scripting` grant only that user's chosen tab; there is no always-on content script.
2. `pageSnapshot` executes in the MAIN world, follows the upstream video-info pattern (manifest and exact current part identity) and reads only current-player subtitle metadata where it exists. Otherwise the scoped MAIN-world bridge signs the standard WBI player metadata request using the upstream GPL helper and the website's normal session. It does not read or export cookies. A 412/auth gate or missing tracks is returned as a status rather than retried through another endpoint.
3. The subtitle provider validates the track's exact HTTPS CDN host before a bounded, credential-free subtitle JSON fetch. It uses the result cache only when the same subtitle track remains authorized; repeated analysis skips model work and the subtitle download.
4. The popup-owned extension-origin Web Worker performs local JS inference, decodes candidates, and returns only timestamps/labels/scores to the content-script marker panel. This avoids a page-origin worker/CSP dependency, remote inference, persistent background tasks and extra runtime assets.
5. A compact Shadow DOM panel is inserted adjacent to the active player; the companion has no access to another extension's state and never calls player seek, community submission or telemetry. It checks the active BVID/CID immediately before injection and cleans stale UI on navigation, part change or replacement of the video element.

For a **direct integration into BiliFlashDrop**, continue using its actual `SkipRulesRuntime`, preview-bar state and category policy as listed above. Do not run the companion and upstream-integrated feature simultaneously. In an isolated extension context there is no supported direct path into another installed extension's private runtime; this first deliverable exercises mark-only detection without modifying the user's current extension installation.

The actual-browser acceptance fixture uses a temporary Chromium profile, synthetic player HTML and mocked standard Bilibili responses. It exercises the real extension scripting APIs, local Worker, visible overlay, cache, authentication/unavailable response and no-seek behavior. Test-only host permission replaces the human toolbar gesture in the isolated fixture; it is excluded from the shipped manifest. The public site rejected an attempted live cloud browser visit with HTTP 412. Live Bilibili integration still requires a normally accessible video and authorized subtitle track; the fixture does not establish that success.
