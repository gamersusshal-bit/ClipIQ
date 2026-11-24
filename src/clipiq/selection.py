"""Evidence-based continuity, bounded segmentation and review-first ranking.

Signal continuity is not semantic understanding. Scores are relative heuristics.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import json
import re
from typing import Protocol

import numpy as np
from clipiq.boundaries import BoundaryConfig, refine_candidates


@dataclass(frozen=True)
class SelectionConfig:
    max_duration: float = 60.
    min_duration: float = 2.
    continuity_gap: float = 1.
    duplicate_overlap: float = .8

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError("Selection settings must be finite")
        if not 0 < self.min_duration <= self.max_duration or self.continuity_gap < 0:
            raise ValueError("Require 0 < min_duration <= max_duration and nonnegative gap")
        if not 0 < self.duplicate_overlap <= 1:
            raise ValueError("duplicate_overlap must be in (0,1]")


class SemanticAdapter(Protocol):
    """Optional caller-supplied local adapter; never loaded/downloaded by default."""
    def assess(self, *, video_path: str, proposal: dict, transcript: list[dict]) -> dict: ...


def overlap(a, b):
    return max(0., min(a["end"], b["end"]) - max(a["start"], b["start"]))


def shared_event(a, b):
    # Explicit semantic event labels, when supplied by a caller, take precedence.
    if a.get("event_id") and b.get("event_id"):
        return a["event_id"] == b["event_id"]
    ta = set(re.findall(r"\w+", a.get("speech", "").lower()))
    tb = set(re.findall(r"\w+", b.get("speech", "").lower()))
    if ta and tb and len(ta & tb) / len(ta | tb) < .25:
        return False
    ea, eb = set(a.get("evidence", [])), set(b.get("evidence", []))
    return bool(ea and eb and len(ea & eb) / len(ea | eb) >= .35)


def merge_events(rows, config):
    groups = []
    for row in sorted(rows, key=lambda r: (-r.get("ranking_score", 0), r["start"])):
        row = {**row, "source_candidate_ids": list(row["source_candidate_ids"]),
               "evidence": list(row.get("evidence", []))}
        match = None
        for g in groups:
            gap = max(g["start"], row["start"]) - min(g["end"], row["end"])
            span = max(g["end"], row["end"]) - min(g["start"], row["start"])
            # Preserve brief nested payoffs inside much longer context.
            ratio = min(g["end"]-g["start"], row["end"]-row["start"]) / max(g["end"]-g["start"], row["end"]-row["start"])
            if gap <= config.continuity_gap and span <= config.max_duration and ratio >= .35 and shared_event(g, row):
                match = g
                break
        if match is None:
            groups.append(row)
        else:
            match["start"] = min(match["start"], row["start"])
            match["end"] = max(match["end"], row["end"])
            match["source_start"] = min(match["source_start"], row["source_start"])
            match["source_end"] = max(match["source_end"], row["source_end"])
            match["source_candidate_ids"] = sorted(set(match["source_candidate_ids"] + row["source_candidate_ids"]))
            match["evidence"] = sorted(set(match["evidence"] + row.get("evidence", [])))
            match["merged"] = True
    return groups


def split_interval(start, end, segments, visual, config):
    """Prefer speech ends/pause boundaries, then low-action cuts outside speech."""
    pieces = []
    while end - start > config.max_duration + 1e-6:
        cap = start + config.max_duration
        if 0 < end - cap < config.min_duration:
            cap = start + (end-start)/2
        low = min(cap, start + max(config.min_duration, (cap-start) * .5))
        def safe(t):
            return not any(s["start"] + .05 < t < s["end"] - .05 for s in segments)
        options = [s["end"] for s in segments if low <= s["end"] <= cap and safe(s["end"])]
        forced = False
        if options:
            cut = max(options)
        else:
            times = np.asarray(visual.get("times", []))
            values = np.asarray(visual.get("visual_activity", []))
            indices = [i for i, t in enumerate(times) if low <= t <= cap and safe(t)]
            if indices:
                cut = float(times[min(indices, key=lambda i: (values[i], -times[i]))])
            else:
                cut, forced = cap, True
        pieces.append((start, cut, forced))
        start = cut
    if end > start:
        pieces.append((start, end, False))
    return pieces


def deduplicate(rows, threshold=.8):
    winners = []
    for row in sorted(rows, key=lambda r: (-r["score"], r["start"])):
        match = next((w for w in winners if shared_event(w, row) and
                      overlap(w, row) / max(w["end"]-w["start"], row["end"]-row["start"]) >= threshold), None)
        if match:
            match["source_candidate_ids"] = sorted(set(match["source_candidate_ids"] + row["source_candidate_ids"]))
            match["reason_codes"] = sorted(set(match["reason_codes"] + ["duplicate_suppressed"]))
            match["suppressed_proposals"] = match.get("suppressed_proposals", []) + [
                {"start": row["start"], "end": row["end"], "source_candidate_ids": row["source_candidate_ids"]}]
        else:
            winners.append(row)
    return winners


def propose(results, config=None, semantic_adapter: SemanticAdapter | None = None):
    config = config or SelectionConfig()
    duration = results["video_duration"]
    segments = results["transcription"].get("segments", [])
    events = results.get("audio_events", [])
    visual = results["visual_features"]
    vt, vv = np.asarray(visual["times"]), np.asarray(visual["visual_activity"])
    visual_threshold = max(1., float(np.percentile(vv, 85))) if len(vv) else 1.

    def evidence(start, end):
        out = [f"speech:{i}" for i, s in enumerate(segments) if s["start"] < end and s["end"] > start]
        out += [f"audio:{i}" for i, e in enumerate(events) if e["start"] <= end and e["end"] >= start]
        out += [f"visual:{int(t//2)}" for t, v in zip(vt, vv) if start <= t <= end and v >= visual_threshold]
        return sorted(set(out))

    rows = []
    for strategy in ("audio_speech", "multimodal_activity"):
        for row in results[strategy]["ranked"].to_dict(orient="records"):
            start, end = max(0., float(row["start"])), min(duration, float(row["end"]))
            if end <= start:
                continue
            ids = row.get("source_candidate_ids") or [row["candidate_id"]]
            rows.append({**row, "candidate_id": f"{strategy}:{row['candidate_id']}",
                         "start": start, "end": end, "source_start": start, "source_end": end,
                         "source_candidate_ids": [f"{strategy}:{cid}" for cid in ids],
                         "evidence": evidence(start, end)})
    proposals = []
    for group in merge_events(rows, config):
        refined = refine_candidates([group], segments, duration,
                     BoundaryConfig(max_clip_s=config.max_duration, max_cluster_span_s=config.max_duration))[0]
        reasons = list(refined["reason_codes"])
        mapping = {"aligned_start_to_speech": "mid_speech", "completed_cut_speech_segment": "mid_speech",
                   "followed_unfinished_utterance": "continuation", "possible_long_tail": "excess_tail",
                   "lookahead_cap_reached": "payoff_incomplete"}
        reasons += [mapping[r] for r in reasons if r in mapping]
        start, end = refined["start"], refined["end"]
        # Strong activity continuing beyond the end supports a bounded extension,
        # but cannot certify a motorsport finish or other semantic payoff.
        near = np.flatnonzero((vt >= end-1) & (vt <= end+1) & (vv >= visual_threshold))
        if len(near):
            after = np.flatnonzero((vt > end) & (vt <= min(duration, end+5)))
            for idx in after:
                end = min(duration, float(vt[idx]) + .2)
                if vv[idx] < visual_threshold:
                    break
            reasons += ["continuation", "payoff_incomplete"]
        pieces = split_interval(start, end, segments, visual, config)
        for lo, hi, forced in pieces:
            codes = reasons + (["segmented_long_sequence"] if len(pieces)>1 else [])
            if forced:
                codes += ["uncertain", "segmentation_requires_review"]
            if hi-lo < config.min_duration:
                codes.append("short_fragment_review")
            cut_speech = any(s["start"]+.05 < edge < s["end"]-.05 for s in segments for edge in (lo, hi))
            has_speech = any(s["start"] < hi and s["end"] > lo for s in segments)
            if cut_speech:
                codes += ["mid_speech", "uncertain"]
            if not has_speech:
                codes += ["uncertain", "payoff_incomplete"]
            if group.get("merged"):
                codes.append("shared_event_continuity")
            coherence = 0. if cut_speech else (1. if has_speech else .5)
            context = .4 if lo == 0 or cut_speech else .7
            if cut_speech:
                codes.append("missing_context")
            components = {"baseline_interest": float(group.get("ranking_score", 0)),
                          "speech_coherence": coherence, "context": context,
                          "observed_boundary_completeness": .3 if "payoff_incomplete" in codes else .7}
            score = sum(components[k]*w for k,w in [("baseline_interest",.65), ("speech_coherence",.15),
                        ("context",.1), ("observed_boundary_completeness",.1)])
            row = {**refined, "start": lo, "end": hi, "duration": hi-lo, "score": score,
                   "baseline_score": components["baseline_interest"], "score_components": components,
                   "source_candidate_ids": group["source_candidate_ids"],
                   "source_start": group["source_start"], "source_end": group["source_end"],
                   "evidence": evidence(lo,hi), "speech": group.get("speech", ""),
                   "reason_codes": sorted(set(codes + ["uncertain"])), "review_required": True,
                   "review_notes": list(refined["review_notes"]),
                   "eligible_for_export": hi-lo >= config.min_duration,
                   "confidence": "low" if not has_speech or cut_speech else "medium",
                   "confidence_basis": "Uncalibrated confidence in observed boundaries, not semantic quality",
                   "transcript_excerpt": " ".join(s["text"] for s in segments if s["start"]<hi and s["end"]>lo)[:600]}
            if semantic_adapter:
                try:
                    assessment = semantic_adapter.assess(
                        video_path=results["video_path"], proposal=dict(row), transcript=segments)
                    json.dumps(assessment, allow_nan=False)
                    row["optional_semantic_assessment"] = assessment
                except Exception as exc:
                    row["review_notes"].append(f"Optional semantic adapter failed: {type(exc).__name__}; heuristic fallback")
            proposals.append(row)
    selected = deduplicate(proposals, config.duplicate_overlap)
    # Greedy diversity adjustment only uses observed event overlap, not semantic similarity.
    diverse, covered = [], set()
    while selected:
        for row in selected:
            event_ids = set(row["evidence"])
            repetition = len(event_ids & covered) / max(1, len(event_ids))
            row["score_components"]["repetition_penalty"] = .1 * repetition
            row["diversity_adjusted_score"] = row["score"] - .1 * repetition
        winner = max(selected, key=lambda r: (r["diversity_adjusted_score"], -r["start"]))
        selected.remove(winner)
        winner["score"] = winner.pop("diversity_adjusted_score")
        if winner["score_components"]["repetition_penalty"]:
            winner["reason_codes"].append("repeated_event_evidence")
        covered.update(winner["evidence"])
        diverse.append(winner)
    selected = diverse
    for i, row in enumerate(selected, 1):
        row["clip_id"] = f"highlight_{i:03d}"
    return selected
