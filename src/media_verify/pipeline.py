"""Shared entry points for audio and audiovisual analysis."""

import hashlib
from pathlib import Path

from .config import (
    ANALYSIS_INPUT_EXTENSIONS, MUSIC_TF_ACTIVE_ROOT, SPEECH_TF_ACTIVE_ROOT,
    SPEECH_TF_ACTIVE_VERSION, VIDEO_EXTENSIONS,
)
from .media import NoAudioTrack, has_audio_track
from .speech_localization import localize_speech


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_speech_input(path: Path) -> None:
    if path.suffix.lower() not in ANALYSIS_INPUT_EXTENSIONS:
        formats = ", ".join(extension[1:].upper() for extension in ANALYSIS_INPUT_EXTENSIONS)
        raise ValueError(f"Режим «Речь» поддерживает только {formats}.")


def analyze_file(path: str | Path, mode: str = "speech_tf", *, device: str = "auto") -> dict:
    """Analyze a local file and return the shared web and CLI report."""
    if mode == "video":
        return _analyze_audiovisual(Path(path), device)
    if mode == "music_tf":
        from .music_tf_runtime import analyze

        return analyze(Path(path), MUSIC_TF_ACTIVE_ROOT, device)
    if mode != "speech_tf":
        raise ValueError("Доступны режимы speech_tf (речь), music_tf (музыка) и video (видео)")
    path = Path(path)
    validate_speech_input(path)
    from .speech_tf import analyze_file as analyze_keras

    analysis = analyze_keras(path, SPEECH_TF_ACTIVE_ROOT, device=device)
    if analysis["model"] != "mlp":
        raise ValueError("Для веб-анализа требуется сохранённый классификатор MLP")
    return {
        **analysis, "schema_version": 1, "file_name": path.name, "sha256": file_sha256(path),
        "mode": mode, "model": f"XLS-R + MLP {SPEECH_TF_ACTIVE_VERSION}", "model_id": analysis["model"],
        "model_version": SPEECH_TF_ACTIVE_VERSION,
        "speech_localization": localize_speech(analysis["segments"], analysis["threshold"]),
        "duration_seconds": round(analysis["segments"][-1]["end_seconds"], 3),
        "probability": None, "calibrated": False,
        "error": "Недостаточно речи для анализа. Нужно не менее 1 секунды речи в одном окне."
        if analysis["status"] == "insufficient_audio" else None,
    }


def _analyze_audiovisual(path: Path, device: str) -> dict:
    if path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("Режим «Видео» поддерживает MP4, AVI и MOV")
    if not path.is_file():
        raise ValueError("Файл не найден")
    sha256 = file_sha256(path)

    audio = None
    if has_audio_track(path) is not False:
        try:
            audio = analyze_file(path, "speech_tf", device=device)
        except NoAudioTrack:
            pass
        except Exception as exc:
            audio = {"status": "error", "verdict": "inconclusive", "error": str(exc)}

    try:
        from .video.pipeline.orchestrator import VideoAnalyzer
        from .video.reporting.report import report_to_dict

        video = report_to_dict(VideoAnalyzer().analyze(path))
    except ImportError as exc:
        video = {"status": "error", "verdict": "inconclusive",
                 "error": f"Установите видеозависимости командой pip install -e '.[video]'. {exc}"}
    except Exception as exc:
        video = {"status": "error", "verdict": "inconclusive", "error": str(exc)}

    for branch in (audio, video):
        if branch is not None:
            if branch.setdefault("sha256", sha256) != sha256:
                raise ValueError("Файл изменился во время проверки")
    combined = combine_with_video_result(audio, video)
    return {**combined, "schema_version": 1, "file_name": path.name, "sha256": sha256,
            "mode": "video", "verdict": combined["overall_verdict"], "probability": None, "raw_score": None}


def combine_with_video_result(audio_result: dict | None, video_result: dict | None) -> dict:
    """Keep each modality's score and flag either positive branch."""
    if any(value is not None and not isinstance(value, dict) for value in (audio_result, video_result)):
        raise ValueError("Результат каждого модуля должен быть объектом JSON")
    valid = {"suspected_fake", "no_signs_found", "inconclusive"}
    if audio_result is not None and audio_result.get("verdict") not in valid:
        raise ValueError("Некорректный результат аудиомодуля")
    if video_result is not None and video_result.get("verdict") not in valid:
        raise ValueError("Некорректный результат видеомодуля")
    if audio_result is not None and video_result is not None and video_result.get("sha256") and video_result["sha256"] != audio_result.get("sha256"):
        raise ValueError("Результаты аудио и видео относятся к разным файлам")
    verdicts = [result["verdict"] for result in (audio_result, video_result) if result is not None]
    if "suspected_fake" in verdicts:
        overall = "suspected_fake"
    elif verdicts and all(value == "no_signs_found" for value in verdicts):
        overall = "no_signs_found"
    else:
        overall = "inconclusive"
    return {"overall_verdict": overall, "audio": audio_result, "video": video_result}
