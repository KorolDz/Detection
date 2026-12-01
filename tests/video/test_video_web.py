import json
from io import BytesIO

from streamlit.testing.v1 import AppTest

from media_verify import pipeline, storage
from media_verify.config import PROJECT_ROOT
from media_verify.storage import list_results, save_result


def test_video_upload_exports_and_saves_single_report(tmp_path, monkeypatch):
    uploaded = BytesIO(b"test video")
    uploaded.name = "clip.MOV"
    formats, images, downloads = [], [], []
    database = tmp_path / "analysis.sqlite3"
    evidence = tmp_path / "frame.jpg"
    evidence.touch()

    def upload(label, *, type):
        formats.append(type)
        return uploaded if label == "Видео" else None

    def analyze(path, mode):
        assert path.suffix == ".mov" and mode == "video"
        digest = pipeline.file_sha256(path)
        return {"file_name": path.name, "sha256": digest, "mode": mode, "verdict": "suspected_fake",
                "overall_verdict": "suspected_fake", "probability": None, "raw_score": None,
                "audio": None,
                "video": {"verdict": "suspected_fake", "probability": 0.75,
                          "analysis": {"threshold": 0.5, "frames_with_face": 1, "frames_sampled": 2},
                          "evidence_frames": [{"path": evidence.name, "frame_index": 4,
                                               "timestamp_seconds": 0.8, "prob_fake": 0.8}]}}

    monkeypatch.setattr("streamlit.file_uploader", upload)
    monkeypatch.setattr("streamlit.image", lambda path, caption: images.append((path, caption)))
    monkeypatch.setattr("streamlit.download_button", lambda _label, **kwargs: downloads.append(kwargs["data"]))
    monkeypatch.setattr("media_verify.config.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(pipeline, "analyze_file", analyze)
    monkeypatch.setattr(storage, "list_results", lambda: list_results(database))
    monkeypatch.setattr(storage, "save_result", lambda report: save_result(report, database))

    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15).run()
    app.radio[0].set_value("Видео").run()
    assert formats[-1] == ["mp4", "avi", "mov"]
    app.button[0].click().run()

    assert not app.exception and not app.error
    assert app.metric[0].value == "75.0%"
    assert images == [(str(evidence), "Кадр 4 · балл 80.0% · 0.80 с")]
    assert any("нет звуковой дорожки" in item.value for item in app.caption)
    exported = json.loads(downloads[0])
    assert exported["file_name"] == uploaded.name
    assert exported["audio"] is None and exported["history_id"] == 1
    app.run()
    assert len(list_results(database)) == 1
