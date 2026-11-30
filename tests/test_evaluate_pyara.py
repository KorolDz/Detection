import io
import json
import wave

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import evaluate_pyara as pyara


def write_fixture(folder, label):
    pq.write_table(pa.table({"utterance_id": ["alg_1_0", "real_0"], "label": [1, 0]}), folder / "labels.parquet")
    table = pa.table({"path": ["Fake/alg_1_0.wav", "Real/real_0.wav"], "label": [label, 0],
                      "notes": [json.dumps({"utterance_id": "alg_1_0", "algorithm": "alg_1"}),
                                json.dumps({"utterance_id": "real_0"})]})
    pq.write_table(table, folder / "test-00000.parquet", row_group_size=1)


def test_catalog_joins_labels_and_indexes_audio_positions(tmp_path):
    write_fixture(tmp_path, label=1)
    fake, real = pyara.catalog(tmp_path)
    assert (fake.id, fake.group, fake.label, fake.row_group, fake.offset) == ("alg_1_0", "alg_1", "fake", 0, 0)
    assert (real.id, real.group, real.label, real.row_group, real.offset) == ("real_0", "real", "real", 1, 0)


def test_catalog_rejects_disagreement_with_gold_label(tmp_path):
    write_fixture(tmp_path, label=0)
    with pytest.raises(ValueError, match="Несогласованная разметка"):
        pyara.catalog(tmp_path)


def test_sample_replaces_known_conflicting_and_duplicate_pcm():
    def entry(identity, group):
        return pyara.Recording(identity, identity + ".wav", "real" if group == "real" else "fake", group, "test", 0, 0)

    pools = {"real": [entry(i, "real") for i in ("known", "clash_real", "original", "duplicate", "unreadable")],
             "alg_1": [entry(i, "alg_1") for i in ("clash_fake", "clean_fake")]}
    hashes = {"known": "old", "clash_real": "clash", "clash_fake": "clash", "original": "same",
              "duplicate": "same", "unreadable": None, "clean_fake": "unique"}
    decoded = {key: (16000, sha, np.array([1], dtype=np.int16), None) for key, sha in hashes.items()}
    decoded["unreadable"] = (None, None, None, "damaged")
    sample, exclusions = pyara.choose_sample(pools, decoded, {"old"}, {"real": 2, "alg_1": 1})
    assert [item[0].id for item in sample] == ["original", "unreadable", "clean_fake"]
    assert exclusions == {"historical_pcm": 1, "conflicting_labels": 2, "duplicate_pcm": 1}


def test_decode_keeps_native_pcm_and_resamples_other_rates(monkeypatch):
    signal = np.array([-32768, 0, 32767], dtype="<i2")

    def wav(rate):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as audio:
            audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            audio.writeframes(signal.tobytes())
        return buffer.getvalue()

    def convert(payload):
        assert payload == wav(22050)
        return signal[:2]

    monkeypatch.setattr(pyara, "decode_training_audio", convert)
    rate, pcm = pyara.decode_wav(wav(16000))
    assert rate == 16000
    np.testing.assert_array_equal(pcm, signal)
    rate, pcm = pyara.decode_wav(wav(22050))
    assert rate == 22050
    np.testing.assert_array_equal(pcm, signal[:2])


def test_batch_scoring_preserves_refusals_and_uses_file_median(monkeypatch):
    monkeypatch.setattr(pyara, "windows_for", lambda pcm: ([1., 3., 8.], {"status": "ok"}))
    monkeypatch.setattr(pyara, "window_logits", lambda model, features: features)
    real = pyara.Recording("r", "r.wav", "real", "real", "test", 0, 0)
    fake = pyara.Recording("f", "f.wav", "fake", "alg_1", "test", 0, 1)
    sample = [(real, 16000, "sha", np.ones(16000, dtype=np.int16), None), (fake, None, None, None, "broken")]
    scored = pyara.score_sample(sample, pyara.recording_manifest(sample), np.asarray, None)
    assert [(row["raw_score"], row["status"]) for row in scored] == [(3., "ok"), (None, "decode_error")]
    measured = pyara.measured(scored, 4.)
    assert measured["accuracy"] == .5
    assert measured["fake_recall"] == 0.
    assert measured["coverage"] == .5
