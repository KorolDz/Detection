"""Формирование визуальной части общего JSON-отчёта."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..core.config import PROJECT_ROOT
from ..core.schemas import VideoReport, Verdict

_VERDICTS = {
    Verdict.ORIGINAL: "no_signs_found",
    Verdict.MANIPULATED: "suspected_fake",
    Verdict.UNKNOWN: "inconclusive",
}


def report_to_dict(report: VideoReport) -> dict[str, Any]:
    media = report.media
    fusion = report.fusion
    return {
        "sha256": media.sha256,
        "status": "inconclusive" if fusion.verdict is Verdict.UNKNOWN else "ok",
        "verdict": _VERDICTS[fusion.verdict],
        "probability": None if fusion.verdict is Verdict.UNKNOWN else fusion.prob_fake,
        "created_at": report.created_at,
        "file": {
            "container": media.container,
            "size_bytes": media.size_bytes,
            "duration_sec": media.duration_sec,
            "fps": media.fps,
            "resolution": [media.width, media.height],
            "frames_total": media.frame_count,
        },
        "analysis": {
            "modality": media.modality.value,
            "frames_sampled": report.frames_sampled,
            "frames_with_face": report.frames_with_face,
            "method": fusion.method,
            "threshold": fusion.threshold,
        },
        "confidence": fusion.confidence,
        "issues": list(report.issues),
        "detectors": [
            {
                "id": score.detector_id,
                "name": score.detector_name,
                "dataset": score.dataset,
                "available": score.available,
                "prob_fake": score.prob_fake,
                "frames_scored": score.frames_scored,
                "error": score.error,
            }
            for score in fusion.per_detector
        ],
        "evidence_frames": [
            {**frame, "path": Path(frame["path"]).relative_to(PROJECT_ROOT).as_posix()}
            for frame in report.evidence_frames
        ],
    }
