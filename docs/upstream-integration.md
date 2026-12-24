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
