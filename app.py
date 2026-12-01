"""Local Streamlit demonstration interface."""

import json
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from media_verify.config import ANALYSIS_INPUT_EXTENSIONS, PROJECT_ROOT, SPEECH_TF_ACTIVE_VERSION, VIDEO_EXTENSIONS
from media_verify.pipeline import analyze_file, combine_with_video_result
from media_verify.storage import list_results, save_result

VERDICT_LABELS = {
    "suspected_fake": "Есть признаки подделки",
    "no_signs_found": "Признаков подделки не найдено",
    "inconclusive": "Результат неоднозначен",
}
AUDIO_VERDICT_LABELS = {
    **VERDICT_LABELS,
    "suspected_fake": "Есть признаки синтеза",
    "no_signs_found": "Признаков синтеза не найдено",
}


def render_audio_result(result):
    if result["status"] != "ok":
        st.warning(result["error"])
    else:
        st.subheader(f"По записи в целом — {AUDIO_VERDICT_LABELS[result['verdict']].lower()}")
        st.metric("Балл модели", f"{result['raw_score']:.3f}")
        st.caption(f"Порог синтеза {result['threshold']:.3f} · Длительность {result['duration_seconds']:.1f} с")
    if result.get("mode") == "music_tf" and result.get("device"):
        st.caption(f"Устройство TensorFlow · {result['device']}")
    localization = result.get("speech_localization")
    if localization and localization["status"] != "insufficient_speech":
        st.subheader("Подозрительные фрагменты")
        if localization["regions"]:
            rows = [{"Начало, с": region["start_seconds"], "Конец, с": region["end_seconds"],
                     "Максимальный балл": region["peak_score"], "Окон выше порога или на пороге": len(region["window_indices"])}
                    for region in localization["regions"]]
            st.dataframe(pd.DataFrame(rows).round(3), hide_index=True)
            st.caption("Таймкоды показывают границы подозрительных окон. Границы подмены могут отличаться.")
        else:
            st.caption("По речевым окнам подозрительные фрагменты не найдены.")
    segments = pd.DataFrame(result["segments"])
    if not segments.empty:
        st.subheader("Оценки по участкам")
        if segments["raw_score"].notna().any():
            st.line_chart(segments.set_index("start_seconds")["raw_score"], y_label="Оценка модели")
        if "status" in segments:
            segments["status"] = segments["status"].map({"ok": "Проанализирован", "silence": "Тишина",
                                                        "insufficient_speech": "Недостаточно речи"})
        st.dataframe(segments.rename(columns={"start_seconds": "Начало, с", "end_seconds": "Конец, с", "speech_seconds": "Речь, с",
                                              "raw_score": "Оценка", "status": "Участок"}), hide_index=True)


def render_video_result(result):
    st.subheader(f"Общий вердикт — {VERDICT_LABELS[result['overall_verdict']].lower()}")
    st.subheader("Изображение")
    video = result["video"]
    st.write(VERDICT_LABELS[video["verdict"]])
    if video.get("error"):
        st.warning(video["error"])
    if video.get("probability") is not None:
        st.metric("Оценка видеомодели", f"{video['probability']:.1%}")
        analysis = video["analysis"]
        st.caption(
            f"Порог {analysis['threshold']:.1%} · Кадров с лицом "
            f"{analysis['frames_with_face']} из {analysis['frames_sampled']}"
        )
    for issue in video.get("issues", []):
        st.warning(issue)
    for frame in video.get("evidence_frames", []):
        path = PROJECT_ROOT / frame["path"]
        if path.is_file():
            caption = f"Кадр {frame['frame_index']} · балл {frame['prob_fake']:.1%}"
            if frame["timestamp_seconds"] is not None:
                caption += f" · {frame['timestamp_seconds']:.2f} с"
            st.image(str(path), caption=caption)

    st.subheader("Речь на звуковой дорожке")
    audio = result["audio"]
    if audio is None:
        st.caption("В видео нет звуковой дорожки.")
    elif audio["status"] == "error":
        st.warning(audio["error"])
    else:
        render_audio_result(audio)


st.set_page_config(page_title="Проверка аудио и видео на ИИ", layout="centered")
st.title("Проверка аудио и видео на ИИ")
st.write("Загрузите аудиофайл или видео. Файл обрабатывается на этом компьютере.")

choice = st.radio("Что проверяем", ("Речь", "Музыка", "Видео"), horizontal=True)
mode = {"Речь": "speech_tf", "Музыка": "music_tf", "Видео": "video"}[choice]
if mode == "music_tf":
    st.caption("Проверка полной генерации трека. Требуется хотя бы 12 секунд аудио.")
elif mode == "video":
    st.caption("Поиск лицевых подмен в кадрах и синтезированной речи на первой звуковой дорожке.")
else:
    st.caption(f"XLS-R + MLP {SPEECH_TF_ACTIVE_VERSION}. Для оценки нужна хотя бы 1 секунда распознанной речи в одном окне.")
extensions = VIDEO_EXTENSIONS if mode == "video" else ANALYSIS_INPUT_EXTENSIONS
upload_types = [extension.removeprefix(".") for extension in extensions]
uploaded = st.file_uploader("Видео" if mode == "video" else "Аудио или видео", type=upload_types)
suffix = Path(uploaded.name).suffix.lower() if uploaded is not None else ""
if uploaded is not None and suffix.removeprefix(".") not in upload_types:
    st.warning(f"Допустимые форматы — {', '.join(upload_types).upper()}.")
    uploaded = None
if st.button("Проверить", type="primary", disabled=uploaded is None):
    temp_path = None
    try:
        st.session_state.pop("last_result", None)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            temp_path = Path(temporary.name)
            temporary.write(uploaded.getbuffer())
        spinner = "Анализируем изображение и звуковую дорожку…" if mode == "video" else "Анализируем звуковую дорожку…"
        with st.spinner(spinner):
            if mode == "music_tf":
                result = analyze_file(temp_path, mode, device=os.getenv("MEDIA_VERIFY_MUSIC_DEVICE", "auto"))
            else:
                result = analyze_file(temp_path, mode)
        result["file_name"] = uploaded.name
        if mode == "video" and result["audio"] and "file_name" in result["audio"]:
            result["audio"]["file_name"] = uploaded.name
        result["history_id"] = save_result(result)
        st.session_state["last_result"] = result
    except Exception as exc:
        st.error(f"Анализ не выполнен: {exc}")
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

result = st.session_state.get("last_result")
if result is not None and (result["mode"] != mode or uploaded is None or
        (mode == "speech_tf" and result.get("model_version") != SPEECH_TF_ACTIVE_VERSION) or
        uploaded.name != result["file_name"] or hashlib.sha256(uploaded.getbuffer()).hexdigest() != result.get("sha256")):
    result = None
    st.session_state.pop("last_result", None)
if result:
    if mode == "video":
        render_video_result(result)
    else:
        render_audio_result(result)
    st.download_button("Скачать отчёт JSON", data=json.dumps(result, ensure_ascii=False, indent=2), file_name="analysis.json", mime="application/json")
    if mode == "speech_tf" and result["source_kind"] == "video":
        st.subheader("Общий результат для видео")
        visual_upload = st.file_uploader("JSON результата видеомодуля (необязательно)", type=["json"], key="visual_result")
        if visual_upload is not None:
            try:
                visual_result = json.load(visual_upload)
                combined = combine_with_video_result(result, visual_result)
                st.write({
                    "Итог": combined["overall_verdict"],
                    "Оценка аудио": result["probability"] if result["calibrated"] else result["raw_score"],
                    "Вывод видеомодуля": visual_result["verdict"],
                    "Оценка изображения": visual_result.get("probability", visual_result.get("raw_score")),
                })
                st.download_button("Скачать общий отчёт JSON", data=json.dumps(combined, ensure_ascii=False, indent=2), file_name="combined_analysis.json", mime="application/json")
            except (ValueError, TypeError) as exc:
                st.error(f"Не удалось объединить результаты: {exc}")
        else:
            st.caption("Результат изображения можно подключить через JSON от видеомодуля. Оценки выводятся раздельно.")

with st.expander("История проверок"):
    history = list_results()
    if history:
        st.dataframe(pd.DataFrame(history), hide_index=True)
    else:
        st.write("Проверок пока нет.")

