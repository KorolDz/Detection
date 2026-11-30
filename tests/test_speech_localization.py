from copy import deepcopy

import numpy as np
import pytest

from media_verify import speech_tf
from media_verify.config import SPEECH_TF_ACTIVE_ROOT
from media_verify.pipeline import analyze_file
from media_verify.speech_localization import localize_speech
from scripts.evaluate_partial_speech import interval_iou, replace_range, summarize


def window(start, end, score, status="ok"):
    return {"start_seconds": start, "end_seconds": end, "raw_score": score, "status": status}


def test_positive_windows_merge_without_changing_the_input():
    windows = [window(11, 15, 4), window(2, 6, 1), window(0, 4, -1), window(8, 12, None, "insufficient_speech"),
               window(4, 8, 5), window(6, 10, -1), window(13, 16, 2)]
    original = deepcopy(windows)
    result = localize_speech(windows, 1)
    assert result["status"] == "suspected_intervals"
    assert result["threshold"] == 1
    assert result["regions"] == [
        {"start_seconds": 2, "end_seconds": 8, "peak_score": 5, "window_indices": [1, 4]},
        {"start_seconds": 11, "end_seconds": 16, "peak_score": 4, "window_indices": [0, 6]},
    ]
    assert windows == original


@pytest.mark.parametrize(("windows", "status"), [
    ([], "insufficient_speech"),
    ([window(0, 3, None, "insufficient_speech")], "insufficient_speech"),
    ([window(0, 4, .99), window(2, 6, 5, "insufficient_speech")], "no_signs_found"),
])
def test_localization_distinguishes_a_negative_result_from_a_refusal(windows, status):
    result = localize_speech(windows, 1)
    assert result["status"] == status and result["regions"] == []


def test_pipeline_shows_local_evidence_without_overriding_the_file_verdict(tmp_path, monkeypatch):
    path = tmp_path / "voice.wav"
    path.write_bytes(b"fixture")
    baseline = {"model": "mlp", "verdict": "no_signs_found", "raw_score": -2, "threshold": 1,
                "status": "ok", "segments": [window(0, 4, -2), window(2, 6, 3), window(4, 8, -2)]}
    calls = []

    def analyze(file, root, *, device):
        calls.append((file, root, device))
        return baseline

    monkeypatch.setattr(speech_tf, "analyze_file", analyze)
    result = analyze_file(path, device="cpu")
    assert calls == [(path, SPEECH_TF_ACTIVE_ROOT, "cpu")]
    assert result["model_version"] == "v2"
    assert result["raw_score"] == -2 and result["verdict"] == "no_signs_found"
    assert result["speech_localization"]["regions"] == [
        {"start_seconds": 2, "end_seconds": 6, "peak_score": 3, "window_indices": [1]},
    ]


def test_replacement_preserves_length_and_signal_outside_the_labelled_span():
    control = np.zeros(4000, dtype=np.float32)
    synthetic = np.ones(2000, dtype=np.float32)
    mixed = replace_range(control, synthetic, 1000, 1500)
    assert len(mixed) == len(control)
    np.testing.assert_array_equal(mixed[:1000], control[:1000])
    np.testing.assert_array_equal(mixed[2500:], control[2500:])
    assert mixed[1000] == mixed[2499] == 0 and mixed[1750] == 1
    assert not control.any()
    with pytest.raises(ValueError, match="границы"):
        replace_range(control, synthetic, 3000, 1500)


def test_benchmark_counts_true_time_overlap_and_false_alerts():
    truth = {"start_seconds": 10, "end_seconds": 12}
    region = {"start_seconds": 9, "end_seconds": 13}
    unrelated = {"start_seconds": 12, "end_seconds": 16}
    assert interval_iou(truth, region) == .5
    assert interval_iou(truth, unrelated) == 0
    rows = [{"truth": label, "best_iou": iou, "duration": 2, "verdict": "no_signs_found",
             "speech_localization": {"regions": [span]}}
            for label, span, iou in [(None, unrelated, 0), (truth, region, .5), (truth, unrelated, 0)]]
    report = summarize(rows, (2,))
    assert report["controls"] == {"count": 1, "local_alerts": 1, "median_alerts": 0}
    assert report["inserts"]["2s"] == {"count": 2, "any_local_alerts": 2, "overlap": 1,
                                        "iou_at_least_half": 1, "median_iou": .25, "median_alerts": 0}
