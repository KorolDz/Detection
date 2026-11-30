"""Shared speech analysis and JSON integration with the video branch."""

import hashlib
from pathlib import Path

from .config import MUSIC_TF_ACTIVE_ROOT, SPEECH_TF_ACTIVE_ROOT, SPEECH_TF_ACTIVE_VERSION
from .speech_localization import localize_speech


def file_sha256(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def analyze_file(path: str | Path, mode: str = "speech_tf", *, device: str = "auto") -> dict:
    """Analyze a local file with the saved MLP and return the web JSON contract."""
    if mode == "music_tf":
        from .music_tf_runtime import analyze

        return analyze(Path(path), MUSIC_TF_ACTIVE_ROOT, device)
    if mode != "speech_tf":
        raise ValueError("Доступны режимы speech_tf (речь) и music_tf (музыка)")
    from .speech_tf import analyze_file as analyze_keras

    path = Path(path)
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


def combine_with_video_result(audio_result: dict, video_result: dict | None) -> dict:
    """Keep each modality's score and flag either positive branch."""
    if not isinstance(audio_result, dict) or (video_result is not None and not isinstance(video_result, dict)):
        raise ValueError("Результат каждого модуля должен быть объектом JSON")
    valid = {"suspected_fake", "no_signs_found", "inconclusive"}
    if audio_result.get("verdict") not in valid:
        raise ValueError("Некорректный результат аудиомодуля")
    if video_result is not None and video_result.get("verdict") not in valid:
        raise ValueError("Некорректный результат видеомодуля")
    if video_result is not None and video_result.get("sha256") and video_result["sha256"] != audio_result.get("sha256"):
        raise ValueError("Результаты аудио и видео относятся к разным файлам")
    verdicts = [audio_result["verdict"]]
    if video_result is not None:
        verdicts.append(video_result["verdict"])
    if "suspected_fake" in verdicts:
        overall = "suspected_fake"
    elif all(value == "no_signs_found" for value in verdicts):
        overall = "no_signs_found"
    else:
        overall = "inconclusive"
    return {"overall_verdict": overall, "audio": audio_result, "video": video_result}
