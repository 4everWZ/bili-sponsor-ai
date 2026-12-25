"""Aggregate strict-window eligibility for the frozen public *evaluation-only* development cohort.

Calls the production window constructor for a geometry/mask audit, not training.
No captions, identities, per-video measures, weights or predictions are emitted.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml"))
from build_dataset import windows
if __package__:
    from .prepare_public_development import REVISION, MANIFEST_SHA
else:
    from prepare_public_development import REVISION, MANIFEST_SHA

BINS = ("<10", "10–<15", "15–<20", ">=20")
EPS = 1e-9


def numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def parse_cues(row):
    # Match the frozen browser evaluation's actual accepted cue timing rules.
    # Text is used only to distinguish nonempty cues; the training constructor
    # performs its own UTF-16 truncation, which cannot make these cues empty.
    duration = row["duration"]
    cues = []
    for raw in row["subtitles"]:
        start, end, text = raw.get("from"), raw.get("to"), raw.get("content")
        if (numeric(start) and numeric(end) and isinstance(text, str)
                and 0 <= start < end and start < duration and end <= duration + .5
                and text.strip()):
            cues.append({"start": start, "end": min(end, duration), "text": text.strip()})
    return cues


def merged_labels(ranges, label):
    """Union same-class overlapping/touching intervals; do not fill gaps."""
    result = []
    for span in sorted(ranges, key=lambda x: (x["start"], x["end"])):
        a, b = span["start"], span["end"]
        if result and a <= result[-1]["end"]:
            result[-1]["end"] = max(b, result[-1]["end"])
        else:
            result.append({"start": a, "end": b, "label": label})
    return result


def contains(span, w):
    return span["start"] <= w["start"] + EPS and span["end"] >= w["end"] - EPS


def overlaps(a, b):
    return min(a["end"], b["end"]) > max(a["start"], b["start"])


def dur_bin(length):
    return BINS[0] if length < 10 else BINS[1] if length < 15 else BINS[2] if length < 20 else BINS[3]


def count_bucket(n):
    return "0" if n == 0 else "1" if n == 1 else "2+"


def audit_row(row):
    cues = parse_cues(row)
    duration = row["duration"]
    # All high-confidence skip references collapse to a single proxy positive
    # class; the archive does not supply trusted separate sponsor/selfpromo
    # labels. Keep speech intervals may overlap; union them before checked().
    record = {
        "bvid": row["bvid"], "cid": row["cid"], "duration": duration,
        "provenance": {"source": "frozen development review", "permission": "evaluation only"},
        "split": "val", "cues": cues,
        "labels": merged_labels(row["skip"], "sponsor") + merged_labels(row["keep"], "organic"),
    }
    # Use the *actual* production constructor and class/unknown coverage
    # semantics. It returns rows in memory only; never materialize training rows.
    pure = [w for w in windows(record, purity=1-EPS) if w["label"] == "sponsor"]
    strict = [w for w in windows(record, purity=1-EPS, strict_cues=True) if w["label"] == "sponsor"]
    all_grid = [{"start": k * 2.5, "end": min(duration, k * 2.5 + 10)}
                for k in range(math.ceil(duration / 2.5))]
    out = []
    for span in row["skip"]:
        grid = [w for w in all_grid if contains(span, w)]
        speech = [w for w in pure if contains(span, w)]
        isolated = [w for w in strict if contains(span, w)]
        touching = [w for w in strict if overlaps(w, span)]
        # Two eligible positive windows is not sufficient if no one cue
        # appears in both. This is a stricter supervision-availability diagnostic,
        # not a bound on inference recall (the decoder can use mixed windows).
        two_on_cue = any(
            sum(overlaps(w, cue) for w in isolated) >= 2
            for cue in cues if contains(span, cue)
        ) if len(isolated) >= 2 else False
        out.append({
            "bin": dur_bin(span["end"] - span["start"]),
            "grid": len(grid), "pureSpeech": len(speech),
            "strictContained": len(isolated), "strictTouching": len(touching),
            "hasTwoStrictOnOneCue": two_on_cue,
        })
    return out, len(cues)


def empty_summary():
    return {
        "references": 0,
        **{k: {"0": 0, "1": 0, "2+": 0}
           for k in ("grid", "pureSpeech", "strictContained", "strictTouching")},
        "referencesWithTwoStrictContainedOnOneCue": 0,
        "containedWindowTotals": {k: 0 for k in ("grid", "pureSpeech", "strictContained")},
        "referencesWithCrossingCueWindowLoss": 0,
        "zeroStrictContainedReasons": {"noGrid": 0, "noSpeech": 0, "crossingCueMask": 0},
    }


def add(summary, ref):
    summary["references"] += 1
    for k in ("grid", "pureSpeech", "strictContained", "strictTouching"):
        summary[k][count_bucket(ref[k])] += 1
    summary["referencesWithTwoStrictContainedOnOneCue"] += int(ref["hasTwoStrictOnOneCue"])
    for k in summary["containedWindowTotals"]:
        summary["containedWindowTotals"][k] += ref[k]
    summary["referencesWithCrossingCueWindowLoss"] += int(ref["pureSpeech"] > ref["strictContained"])
    if not ref["strictContained"]:
        reason = "noGrid" if not ref["grid"] else "noSpeech" if not ref["pureSpeech"] else "crossingCueMask"
        summary["zeroStrictContainedReasons"][reason] += 1


def audit(path):
    totals = {key: empty_summary() for key in ("all", *BINS)}
    nrows, ncues = 0, 0
    keys, groups = set(), set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("scope") != "public evaluation only; never train":
                raise ValueError("Expected the prepared evaluation-only development rows")
            key = (row["bvid"], row["cid"])
            if key in keys:
                raise ValueError("Duplicate video part")
            keys.add(key)
            groups.add(row["creatorGroup"])
            nrows += 1
            refs, count = audit_row(row)
            ncues += count
            for ref in refs:
                add(totals["all"], ref)
                add(totals[ref["bin"]], ref)
    if (nrows, len(groups), ncues, totals["all"]["references"]) != (413, 219, 149053, 415):
        raise ValueError("Not the frozen 413-video development cohort")
    return {
        "scope": "Frozen development evaluation only; no fitting or validation record access",
        "sourceRevision": REVISION, "manifestSha256": MANIFEST_SHA,
        "videos": nrows, "creators": len(groups), "cues": ncues,
        "windowSeconds": 10, "strideSeconds": 2.5,
        "policy": "Count each high-confidence skip interval separately. Grid includes clipped EOF windows. "
                  "PureSpeech and strictContained count only windows contained in the interval. "
                  "StrictTouching additionally counts eligible windows touching adjacent reviewed skip "
                  "intervals; the masks never turn unknown time into organic. Skip is a binary proxy; "
                  "no category-level training claims. No frozen per-reference prior scores available.",
        "durationBinsSeconds": totals,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prepared_development", type=Path)
    print(json.dumps(audit(p.parse_args().prepared_development), indent=2, ensure_ascii=False))
