import hashlib
from io import BytesIO

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from media_verify import pipeline, speech_tf, storage
from media_verify.config import PROJECT_ROOT, SPEECH_TF_ACTIVE_ROOT
from media_verify.media import AudioData


@pytest.mark.parametrize("speech_samples", [0, 15999, 16000])
def test_web_upload_uses_saved_tf_model_and_one_second_gate(monkeypatch, speech_samples):
    threshold = 0.10284493118524551
    selection = {"model": "mlp", "model_sha256": "weights", "manifest_sha256": "manifest", "threshold": threshold}
    extraction = {"encoder_sha256": "encoder", "precision": "fp32"}
    audio = AudioData(np.zeros(48000, dtype=np.float32), 16000, 3.0, "audio")
    encoded, saved = [], []

    def encode(windows):
        encoded.extend(windows)
        return windows

    def save_result(result):
        saved.append(result)
        return 1

    def load_bundle(root, device):
        assert root == SPEECH_TF_ACTIVE_ROOT
        return selection, extraction, object()

    monkeypatch.setattr(speech_tf, "extraction_device", lambda device: "cpu")
    monkeypatch.setattr(speech_tf, "decode_media", lambda path: audio)
    monkeypatch.setattr(speech_tf, "load_bundle", load_bundle)
    monkeypatch.setattr(speech_tf, "FeatureEncoder", lambda root, device: encode)
    monkeypatch.setattr(speech_tf, "window_logits", lambda model, features: np.array([threshold] * len(features)))
    monkeypatch.setattr("media_verify.speech_inference.speech_intervals",
                        lambda samples: [(0, speech_samples)] if speech_samples else [])
    monkeypatch.setattr(storage, "list_results", lambda: [])
    monkeypatch.setattr(storage, "save_result", save_result)
    uploaded = BytesIO(b"fixture audio")
    uploaded.name = "voice.WAV"
    monkeypatch.setattr("streamlit.file_uploader", lambda *args, **kwargs: uploaded)

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15)
    app.run()
    assert app.radio[0].value == "Речь"
    assert any("XLS-R + MLP v2" in item.value for item in app.caption)
    app.session_state["last_result"] = {"mode": "speech_tf", "file_name": uploaded.name,
                                        "sha256": hashlib.sha256(uploaded.getvalue()).hexdigest()}
    app.run()
    assert not app.exception and not app.get("download_button")
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    result, = saved
    assert result["mode"] == "speech_tf" and result["model_id"] == "mlp"
    assert result["model_version"] == "v2"
    assert result["file_name"] == uploaded.name and result["schema_version"] == 1
    assert result["sha256"] == hashlib.sha256(uploaded.getvalue()).hexdigest()
    assert result["duration_seconds"] == 3.0
    assert result["threshold"] == threshold and result["probability"] is None
    assert result["segments"][0]["speech_seconds"] == speech_samples / 16000

    if speech_samples < 16000:
        assert any("Недостаточно речи" in element.value for element in app.warning)
        assert not app.metric and not encoded
        assert result["status"] == "insufficient_audio" and result["verdict"] == "inconclusive"
        assert result["raw_score"] is None
        assert result["speech_localization"]["status"] == "insufficient_speech"
    else:
        assert not app.warning
        assert app.metric[0].label == "Балл модели"
        assert len(encoded) == 1
        assert result["status"] == "ok" and result["verdict"] == "suspected_fake"
        assert result["raw_score"] == threshold
        assert result["speech_localization"]["regions"][0]["peak_score"] == threshold
        assert any(title.value == "Подозрительные фрагменты" for title in app.subheader)
        assert app.dataframe[0].value.iloc[0]["Конец, с"] == 3.0


def test_web_music_selection_device_and_upload_identity(monkeypatch):
    uploaded = BytesIO(b"first")
    uploaded.name = "track.WAV"
    current = [uploaded]
    calls = []
    upload_types = []

    def analyze(path, mode, *, device):
        assert path.suffix == ".wav"
        calls.append((mode, device))
        return {"mode": mode, "status": "ok", "verdict": "suspected_fake", "raw_score": .75,
                "threshold": .75, "duration_seconds": 12, "source_kind": "audio", "device": device,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "segments": [{"start_seconds": 0, "end_seconds": 12, "raw_score": .75, "status": "ok"}]}

    monkeypatch.setenv("MEDIA_VERIFY_MUSIC_DEVICE", "cuda")
    monkeypatch.setattr(pipeline, "analyze_file", analyze)
    monkeypatch.setattr(storage, "list_results", lambda: [])
    monkeypatch.setattr(storage, "save_result", lambda result: 12)
    def uploader(_label, *, type):
        upload_types.append(type)
        return current[0]

    monkeypatch.setattr("streamlit.file_uploader", uploader)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15).run()
    assert app.radio[0].value == "Речь"
    assert upload_types[-1] == ["wav", "mp3", "mp4", "avi", "mov"]
    app.radio[0].set_value("Музыка").run()
    assert upload_types[-1] == ["wav", "mp3", "mp4", "avi", "mov"]
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert calls == [("music_tf", "cuda")]
    assert app.session_state["last_result"]["history_id"] == 12
    assert app.metric[0].value == "0.750"
    assert app.get("download_button")
    assert any("cuda" in item.value for item in app.caption)
    changed = BytesIO(b"second")
    changed.name = uploaded.name
    current[0] = changed
    app.run()
    assert not app.metric
    app.button[0].click().run()
    assert app.metric
    unsupported = BytesIO(b"third")
    unsupported.name = "track.flac"
    current[0] = unsupported
    app.run()
    assert app.button[0].proto.disabled
    assert app.warning[0].value == "Допустимые форматы — WAV, MP3, MP4, AVI, MOV."
    assert not app.metric and len(calls) == 2
    app.radio[0].set_value("Речь").run()
    assert upload_types[-1] == ["wav", "mp3", "mp4", "avi", "mov"]
    assert app.button[0].proto.disabled
    assert app.warning[0].value == "Допустимые форматы — WAV, MP3, MP4, AVI, MOV."
    assert not app.metric and len(calls) == 2
