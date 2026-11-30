import hashlib
import io
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from scripts import evaluate_speech_benchmarks as bench


def recording(identity, label):
    return bench.Recording(identity, label, "en", "fixture", "-", "-", "-", bench.AudioLocation(identity, ""))


def fixture_decoder(values):
    def decode(location):
        value = values[location.file]
        if value is None:
            return None, None, "unreadable"
        return 16000, np.array([value], dtype="<f4") / 32768, None

    return decode


def test_catalog_joins_official_wild_labels_and_rejects_missing_audio(tmp_path):
    path = tmp_path / "release_in_the_wild.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("release_in_the_wild/meta.csv", "file,speaker,label\n0.wav,One,bona-fide\n1.wav,One,spoof\n")
        archive.writestr("release_in_the_wild/0.wav", b"audio0")
        archive.writestr("release_in_the_wild/1.wav", b"audio1")
    rows, metadata = bench.wild_catalog(tmp_path)
    assert [(row.id, row.label, row.speaker) for row in rows] == [("0.wav", "real", "One"), ("1.wav", "fake", "One")]
    assert metadata["files"] == [path.name]
    with ZipFile(path, "w") as archive:
        archive.writestr("release_in_the_wild/meta.csv", "file,speaker,label\n2.wav,Two,spoof\n")
    with pytest.raises(ValueError, match="2.wav"):
        bench.wild_catalog(tmp_path)


def test_asv_track1_parsing_preserves_codec_attack_and_label():
    lines = ["E_1607 E_0009538969 M C05 2 E_0009486171 AC1 A26 spoof -",
             "E_2192 E_0004993854 F - 0 - - bonafide bonafide -"]
    assert bench.read_asv_protocol(lines) == {"E_0009538969": ("fake", "A26", "E_1607", "C05"),
                                              "E_0004993854": ("real", "bonafide", "E_2192", "-")}
    with pytest.raises(ValueError, match="E_0009538969"):
        bench.read_asv_protocol(lines + lines[:1])


@pytest.mark.parametrize("subtype", ["FLOAT", "PCM_16"])
def test_native_waveform_preserves_float_input(subtype):
    signal = np.array([0, 0.1, -0.2], dtype=np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, signal, 16000, format="WAV", subtype=subtype)
    rate, samples = bench.decode_audio(buffer.getvalue())
    assert rate == 16000 and samples.dtype == np.dtype("<f4")
    np.testing.assert_allclose(samples, signal, atol=0 if subtype == "FLOAT" else 1 / 32768)


def test_sampling_replaces_known_duplicates_and_conflicting_labels(monkeypatch):
    monkeypatch.setattr(bench, "stable_key", lambda key: key)
    values = {"r0": 1, "r1": 2, "r2": 2, "r3": 3, "r4": 4, "f0": 3, "f1": 5, "f2": None}
    rows = [recording(key, "real" if key.startswith("r") else "fake") for key in values]
    known = {hashlib.sha256(b"\x01\x00").hexdigest()}
    selected, audit = bench.choose_sample(rows, 4, known, io.BytesIO(), fixture_decoder(values))
    assert [row["id"] for row in selected] == ["f1", "f2", "r1", "r4"]
    assert audit["sample_counts"] == {"real": 2, "fake": 2}
    assert audit["exclusions"] == {"known_or_conflicting_pcm": 1, "duplicate_pcm": 1, "conflicting_labels": 2}
    assert selected[1]["decode_error"] == "unreadable"


def test_sampling_can_redistribute_but_fails_if_too_few_unique_records():
    values = {"r1": 1, "f1": 2, "f2": 3, "f3": 4}
    rows = [recording(key, "real" if key.startswith("r") else "fake") for key in values]
    _, audit = bench.choose_sample(rows, 4, set(), io.BytesIO(), fixture_decoder(values))
    assert audit["sample_counts"] == {"real": 1, "fake": 3}
    with pytest.raises(ValueError, match="После исключения"):
        bench.choose_sample(rows, 4, set(), io.BytesIO(), fixture_decoder(dict(values, f3=2)))


def test_scoring_keeps_abstentions_uses_median_and_reuses_checkpoint(tmp_path, monkeypatch):
    def windows(rows, _):
        assert len(rows) == 2
        return [("ok", 3), ("insufficient_audio", 0)], [1.0, 3.0, 8.0]

    monkeypatch.setattr(bench, "speech_windows", windows)
    monkeypatch.setattr(bench, "window_logits", lambda model, features: features)
    sample = {"recordings": [{"id": "f", "label": "fake"}, {"id": "r", "label": "real"}]}
    scored = bench.run_model("fixture", sample, tmp_path, {"model": "frozen"}, np.asarray, None)
    assert [(row["raw_score"], row["status"]) for row in scored] == [(3.0, "ok"), (None, "insufficient_audio")]
    assert bench.metrics(scored, 3.0)["confusion"] == {"tn": 0, "fp": 0, "fn": 0, "tp": 1,
                                                       "unknown_real": 1, "unknown_fake": 0}
    assert bench.run_model("fixture", sample, tmp_path, {"model": "frozen"}, None, None) == scored
    with pytest.raises(ValueError, match="несовместима"):
        bench.run_model("fixture", sample, tmp_path, {"model": "other"}, None, None)
