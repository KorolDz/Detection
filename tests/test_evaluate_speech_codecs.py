import hashlib

import numpy as np
import pytest

from media_verify.config import SAMPLE_RATE
from media_verify.speech_models import write_json
from scripts import evaluate_speech_codecs as codecs


def test_sample_is_seeded_and_excludes_known_pcm_and_encoded_asv(monkeypatch, tmp_path):
    monkeypatch.setattr(codecs, "SOURCES", {"ASVspoof5": ("previous", "en", ("real", "fake"), ())})
    manifest = tmp_path / "previous/ASVspoof5/sample.json"
    rows = [{"id": name, "label": label, "codec": codec, "duration_seconds": 2.0, "pcm_offset": index * 8,
             "pcm16_sha256": name, "pcm_float_sha256": name, "decode_error": error}
            for index, (name, label, codec, error) in enumerate([
                ("known", "real", "-", None), ("encoded", "real", "C04", None), ("broken", "fake", "-", "error"),
                ("real-a", "real", "-", None), ("real-b", "real", "-", None), ("fake-a", "fake", "-", None),
                ("fake-b", "fake", "-", None), ("fake-c", "fake", "-", None),
            ])]
    write_json(manifest, {"recordings": rows})
    selected = codecs.select_sample(tmp_path, 4, {"known"})["recordings"]
    write_json(manifest, {"recordings": rows[::-1]})
    assert codecs.select_sample(tmp_path, 4, {"known"})["recordings"] == selected
    assert {row["id"] for row in selected if row["label"] == "real"} == {"real-a", "real-b"}
    assert len([row for row in selected if row["id"].startswith("fake-")]) == 2
    with pytest.raises(ValueError, match="класса real"):
        codecs.select_sample(tmp_path, 6, {"known"})


@pytest.mark.parametrize("variant", list(codecs.VARIANTS))
def test_waveform_checks_sha_and_uses_same_source_for_every_codec(tmp_path, monkeypatch, variant):
    waveform = (0.4 * np.sin(np.arange(SAMPLE_RATE) * 2 * np.pi * 440 / SAMPLE_RATE)).astype("<f4")
    payload = waveform.tobytes()
    pcm = tmp_path / "sample.pcm"
    pcm.write_bytes(b"prefix" + payload + b"suffix")
    row = {"id": "voice", "corpus": "source", "pcm_offset": 6, "duration_seconds": 1.0,
           "pcm_float_sha256": hashlib.sha256(payload).hexdigest()}
    monkeypatch.setattr(codecs, "windows_for", lambda samples: ([samples], {"status": "ok"}))
    (actual,), status = codecs.prepare_windows(row, pcm, variant)
    assert status == "ok"
    assert actual.shape == waveform.shape and np.isfinite(actual).all()
    assert np.array_equal(actual, waveform) == (variant == "original")
    pcm.write_bytes(b"prefix" + b"\0" * len(payload))
    with pytest.raises(ValueError, match="Изменился контрольный сигнал"):
        codecs.prepare_windows(row, pcm, variant)


def test_pairs_follow_ids_and_count_threshold_ties_and_refusals():
    a = {"corpus": "test", "id": "a", "label": "real", "raw_score": 0.0}
    b = {"corpus": "test", "id": "b", "label": "fake", "raw_score": 2.0}
    c = {"corpus": "test", "id": "c", "label": "fake", "raw_score": None}
    after = [{**c, "raw_score": 2.0}, {**a, "raw_score": 1.0}, {**b, "raw_score": None}]
    result = codecs.paired_stats([a, b, c], after, 1.0)
    assert result["changed"] == 3 and result["scored_pairs"] == 1
    assert result["median_score_delta"] == result["median_absolute_score_delta"] == 1.0
    assert result["transitions_by_true_label"] == {
        "real": {"real->fake": 1}, "fake": {"fake->undecided": 1, "undecided->fake": 1},
    }
    with pytest.raises(ValueError, match="один и тот же набор"):
        codecs.paired_stats([a, b, c], after[:2], 1.0)
    with pytest.raises(ValueError, match="без дублей"):
        codecs.paired_stats([a, a], [a], 1.0)


def test_scoring_uses_median_and_restores_checkpoint(tmp_path, monkeypatch):
    rows = [dict(corpus="test", label="real", id=str(i), duration_seconds=1, attack=None) for i in range(2)]
    sample = {"sources": {"test": {"manifest": str(tmp_path / "source/sample.json")}}, "recordings": rows}
    calls = []

    def prepare(row, path, variant):
        calls.append((row["id"], path.name, variant))
        return ([1, 5], "ok") if row["id"] == "0" else ([], "insufficient_audio")

    monkeypatch.setattr(codecs, "prepare_windows", prepare)
    monkeypatch.setattr(codecs, "window_logits", lambda model, features: features)
    params = ("original", sample, tmp_path, {"sample": "hash"}, np.asarray, None)
    result = codecs.score_variant(*params)
    assert [row["raw_score"] for row in result] == [3.0, None]
    assert [row["windows"] for row in result] == [2, 0]
    assert codecs.score_variant(*params) == result and len(calls) == 2
    with pytest.raises(ValueError, match="Контрольная точка от другого запуска"):
        codecs.score_variant(*params[:3], {"sample": "new hash"}, *params[4:])
