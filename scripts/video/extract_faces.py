"""Готовит датасет кропов лиц из видео для обучения своих моделей.

Работает с «сырыми» видео-датасетами (Celeb-DF, DFDC, FF++ и т.п.), которые
обычно состоят из папок real/fake и видеофайлов внутри. Результат — структура
ImageFolder, которую напрямую читает scripts/video/train.py:

    <out>/real/*.jpg
    <out>/fake/*.jpg

Пример (Kaggle):
    python scripts/video/extract_faces.py \
        --src /kaggle/input/celeb-df-v2 \
        --out /kaggle/working/faces_celebdf \
        --per-video 8 --size 256

Класс файла определяется по ключевым словам в пути (см. --real-keys/--fake-keys),
поэтому один и тот же скрипт подходит для разных датасетов.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2  # noqa: E402

from media_verify.video.pipeline.face import FaceExtractor  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def _classify(relative: str, real_keys: list[str], fake_keys: list[str]) -> str | None:
    lowered = relative.lower()
    for key in fake_keys:
        if key in lowered:
            return "fake"
    for key in real_keys:
        if key in lowered:
            return "real"
    return None


def _sample_indices(frame_count: int, per_video: int) -> list[int]:
    if frame_count <= 0:
        return list(range(per_video))
    step = max(1, frame_count // per_video)
    return list(range(0, frame_count, step))[:per_video]


def _process_video(path: Path, out_dir: Path, label: str, per_video: int,
                   size: int, extractor: FaceExtractor, counter: list[int]) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return 0
    saved = 0
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        wanted = set(_sample_indices(frame_count, per_video))
        position = 0
        index = 0
        while capture.isOpened() and saved < per_video:
            ok, frame = capture.read()
            if not ok:
                break
            if position in wanted or (not wanted and index < per_video):
                crops = extractor.extract(frame, size, max_faces=1)
                if crops:
                    crop_bgr = cv2.cvtColor(crops[0], cv2.COLOR_RGB2BGR)
                    counter[0] += 1
                    target = out_dir / label / f"{path.stem}_{counter[0]:08d}.jpg"
                    cv2.imwrite(str(target), crop_bgr)
                    saved += 1
            position += 1
            index += 1
    finally:
        capture.release()
    return saved


def _process_image(path: Path, out_dir: Path, label: str, size: int,
                   extractor: FaceExtractor, counter: list[int]) -> int:
    frame = cv2.imread(str(path))
    if frame is None:
        return 0
    crops = extractor.extract(frame, size, max_faces=1)
    if not crops:
        return 0
    counter[0] += 1
    target = out_dir / label / f"{path.stem}_{counter[0]:08d}.jpg"
    cv2.imwrite(str(target), cv2.cvtColor(crops[0], cv2.COLOR_RGB2BGR))
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Извлечение кропов лиц из видео-датасета")
    parser.add_argument("--src", required=True, help="корень сырого датасета")
    parser.add_argument("--out", required=True, help="куда писать ImageFolder кропов")
    parser.add_argument("--per-video", type=int, default=8, help="кадров на одно видео")
    parser.add_argument("--size", type=int, default=256, help="сторона кропа лица")
    parser.add_argument("--detector", default="mtcnn", choices=["mtcnn", "haar"])
    parser.add_argument("--real-keys", default="real,original,authentic,genuine")
    parser.add_argument("--fake-keys", default="fake,synthetic,manipulated,deepfake,altered")
    parser.add_argument("--limit", type=int, default=0, help="макс. файлов (0 = все)")
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if not src.exists():
        print(f"Источник не найден: {src}", file=sys.stderr)
        return 2
    for label in ("real", "fake"):
        (out / label).mkdir(parents=True, exist_ok=True)

    real_keys = [s.strip().lower() for s in args.real_keys.split(",") if s.strip()]
    fake_keys = [s.strip().lower() for s in args.fake_keys.split(",") if s.strip()]
    extractor = FaceExtractor(args.detector)
    counter = [0]
    stats = {"real": 0, "fake": 0, "skipped": 0}
    processed = 0

    files = [p for p in src.rglob("*") if p.is_file()]
    print(f"Найдено файлов: {len(files)}")
    for path in files:
        rel = str(path.relative_to(src))
        label = _classify(rel, real_keys, fake_keys)
        if label is None:
            stats["skipped"] += 1
            continue
        if args.limit and processed >= args.limit:
            break
        suffix = path.suffix.lower()
        if suffix in VIDEO_EXT:
            saved = _process_video(path, out, label, args.per_video, args.size, extractor, counter)
        elif suffix in IMAGE_EXT:
            saved = _process_image(path, out, label, args.size, extractor, counter)
        else:
            stats["skipped"] += 1
            continue
        stats[label] += saved
        processed += 1
        if processed % 50 == 0:
            print(f"  обработано файлов: {processed}, кропов real={stats['real']} fake={stats['fake']}")

    print(f"Готово. real={stats['real']} fake={stats['fake']} пропущено={stats['skipped']}")
    print(f"Кропы: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
