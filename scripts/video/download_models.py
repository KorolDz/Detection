"""Предзагрузка весов HF-моделей в локальный кэш.

Запустите один раз при наличии интернета, чтобы дальнейшие проверки работали
полностью офлайн (файлы на анализ никуда не отправляются).

Скачиваются только файлы, нужные для инференса: конфиг, препроцессор и веса
(на уровне корня репозитория). Промежуточные папки чекпоинтов не тянутся —
это экономит гигабайты трафика.
"""
from __future__ import annotations

import os
from pathlib import Path

from media_verify.video.core.config import HF_CACHE_DIR, load_config
from media_verify.video.detectors.hf_classifier import MODEL_FILES

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

def main() -> int:
    try:
        from huggingface_hub import snapshot_download, try_to_load_from_cache
    except ImportError:
        print("Установите huggingface-hub: pip install huggingface-hub")
        return 1

    config = load_config()
    model_ids = [
        detector.params.get("model_id")
        for detector in config.detectors
        if detector.type == "hf_classifier" and detector.enabled
    ]
    model_ids = [model_id for model_id in model_ids if model_id]

    if not model_ids:
        print("В реестре нет включённых HF-моделей.")
        return 0

    failed = []
    for model_id in model_ids:
        try:
            cached = [try_to_load_from_cache(model_id, name, cache_dir=HF_CACHE_DIR) for name in MODEL_FILES]
            if all(isinstance(path, str) and Path(path).is_file() for path in cached):
                print(f"Уже в кэше: {model_id}")
                continue
            print(f"Скачивание {model_id} ...", flush=True)
            path = snapshot_download(
                repo_id=model_id,
                cache_dir=HF_CACHE_DIR,
                allow_patterns=MODEL_FILES,
                max_workers=2,
            )
            missing = [name for name in MODEL_FILES if not (Path(path) / name).is_file()]
            if missing:
                raise ValueError(f"Снимок не содержит файлы {', '.join(missing)}")
            print(f"  OK -> {path}")
        except Exception as exc:  # noqa: BLE001
            print(f"  ОШИБКА: {exc}")
            failed.append(model_id)

    if failed:
        print("Не удалось загрузить:", ", ".join(failed))
        return 1
    print("Все модели Hugging Face готовы в локальном кэше.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
