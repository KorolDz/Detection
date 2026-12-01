import json
import subprocess
import sys

import pytest

from media_verify import cli, speech_tf, storage
from media_verify.media import decode_media
from media_verify.pipeline import analyze_file, file_sha256
from media_verify.video.core.schemas import FusionResult, MediaInfo, Modality, Verdict, VideoReport
from media_verify.video.pipeline.orchestrator import VideoAnalyzer


def make_clip(path, with_audio):
    audio = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac"] if with_audio else ["-an"]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                    "color=c=black:s=64x64:r=5:d=1", *audio, "-c:v", "mpeg4", str(path)], check=True)


def stub_video(monkeypatch, verdict):
    def analyze(_self, path):
        media = MediaInfo(path, file_sha256(path), Modality.VIDEO, "mp4", path.stat().st_size)
        fusion = FusionResult("soft_voting", 0.8 if verdict is Verdict.MANIPULATED else 0.2,
                              0.5, verdict, 0.8)
        return VideoReport(media, fusion)

    monkeypatch.setattr(VideoAnalyzer, "analyze", analyze)


@pytest.mark.parametrize(("with_audio", "speech_verdict", "visual_verdict", "expected"), [
    (True, "no_signs_found", Verdict.ORIGINAL, "no_signs_found"),
    (True, "no_signs_found", Verdict.MANIPULATED, "suspected_fake"),
    (True, "suspected_fake", Verdict.UNKNOWN, "suspected_fake"),
    (True, "inconclusive", Verdict.ORIGINAL, "inconclusive"),
    (True, "no_signs_found", Verdict.UNKNOWN, "inconclusive"),
    (False, None, Verdict.ORIGINAL, "no_signs_found"),
])
def test_audiovisual_verdict(tmp_path, monkeypatch, with_audio, speech_verdict, visual_verdict, expected):
    path = tmp_path / "sample.MP4"
    make_clip(path, with_audio)
    stub_video(monkeypatch, visual_verdict)

    def analyze_speech(input_path, _root, *, device):
        audio = decode_media(input_path)
        assert audio.source_kind == "video" and device == "cpu"
        insufficient = speech_verdict == "inconclusive"
        score = None if insufficient else (0.75 if speech_verdict == "suspected_fake" else 0.25)
        return {"verdict": speech_verdict, "model": "mlp", "threshold": 0.5,
                "status": "insufficient_audio" if insufficient else "ok",
                "raw_score": score,
                "segments": [{"start_seconds": 0, "end_seconds": 1,
                              "status": "insufficient_speech" if insufficient else "ok", "raw_score": score}]}

    monkeypatch.setattr(speech_tf, "analyze_file", analyze_speech)
    report = analyze_file(path, "video", device="cpu")

    assert report["overall_verdict"] == report["verdict"] == expected
    assert report["sha256"] == report["video"]["sha256"] == file_sha256(path)
    assert report["probability"] is None and report["raw_score"] is None
    if with_audio:
        assert report["audio"]["verdict"] == speech_verdict
        assert report["audio"]["sha256"] == report["sha256"]
    else:
        assert report["audio"] is None
    if visual_verdict is Verdict.UNKNOWN:
        assert report["video"]["probability"] is None


def test_video_without_sound_skips_speech_device_and_saves_from_cli(tmp_path, monkeypatch, capsys):
    path = tmp_path / "silent.mp4"
    make_clip(path, False)
    stub_video(monkeypatch, Verdict.ORIGINAL)
    database = tmp_path / "analysis.sqlite3"
    audio_row = {"mode": "speech_tf", "file_name": "older.wav", "sha256": "older", "raw_score": 0.2,
                 "probability": None, "verdict": "no_signs_found"}
    storage.save_result(audio_row, database)
    monkeypatch.setattr(cli, "save_result", lambda report: storage.save_result(report, database))
    monkeypatch.setattr(sys, "argv", ["media-verify", "analyze", str(path), "--mode", "video", "--save"])

    def fail_device(_device):
        pytest.fail("Запрошено речевое устройство для видео без звука")

    monkeypatch.setattr(speech_tf, "extraction_device", fail_device)
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["audio"] is None
    assert report["verdict"] == "no_signs_found"
    assert report["history_id"] == 2
    saved = storage.list_results(database)
    assert [(row["mode"], row["file_name"]) for row in saved] == [("video", path.name), ("speech_tf", "older.wav")]


@pytest.mark.parametrize("filename", ["track.wav", "missing.mp4"])
def test_video_rejects_unsupported_or_missing_file(tmp_path, filename):
    with pytest.raises(ValueError, match="(поддерживает|не найден)"):
        analyze_file(tmp_path / filename, "video")


def test_speech_error_does_not_hide_visual_result(tmp_path, monkeypatch):
    path = tmp_path / "has-audio.mp4"
    make_clip(path, True)
    stub_video(monkeypatch, Verdict.ORIGINAL)

    def fail_bundle(*_args):
        raise FileNotFoundError("Речевой комплект отсутствует")

    monkeypatch.setattr(speech_tf, "load_bundle", fail_bundle)
    report = analyze_file(path, "video", device="cpu")
    assert report["audio"]["status"] == "error"
    assert report["video"]["probability"] == 0.2
    assert report["verdict"] == "inconclusive"


def test_corrupt_video_reports_decoding_errors(tmp_path):
    pytest.importorskip("cv2")
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")

    report = analyze_file(path, "video", device="cpu")

    assert report["verdict"] == "inconclusive"
    assert report["audio"]["status"] == report["video"]["status"] == "error"
    assert "декодировать файл" in report["audio"]["error"]
    assert "открыть видео" in report["video"]["error"]
