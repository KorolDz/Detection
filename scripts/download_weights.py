"""Подготовить веса XLS‑R‑300M, ViT и EfficientNet‑B4 для Detection."""

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

from filelock import FileLock, Timeout

from media_verify.config import PROJECT_ROOT, SPEECH_TF_ACTIVE_ROOT
from media_verify.custom_sources import download
from media_verify.pipeline import file_sha256
from scripts.video import download_models

B4_PATH = Path("data/video/weights/effnet_b4_ffpp_fake.pth")
B4_SIZE = 70_966_043
B4_SHA256 = "1fbcf4f7ff9ef167ae23d5dca022194f439cd477f16d90bff07ec59f9d5f36b3"


def matches(path: Path, size: int, sha256: str) -> bool:
    return path.is_file() and path.stat().st_size == size and file_sha256(path) == sha256


def install_xlsr(root: Path) -> None:
    metadata = root / "encoder" / "provenance.json"
    source = json.loads(metadata.read_text(encoding="utf-8"))
    url, size, sha256 = source["url"], source["size"], source["sha256"]
    target = metadata.with_name(Path(urlsplit(url).path).name)
    if matches(target, size, sha256):
        print(f"Уже установлен: {target.name}")
        return

    print(f"Скачивание {target.name} ({size / 1e9:.2f} ГБ) ...", flush=True)
    staged = target.with_suffix(target.suffix + ".download")
    download(url, staged, size=size)
    if not matches(staged, size, sha256):
        staged.unlink(missing_ok=True)
        raise ValueError(f"Не совпала контрольная сумма {target.name}")
    staged.replace(target)
    print(f"Установлен: {target.name}")


def verify_efficientnet(root: Path) -> None:
    if not matches(root / B4_PATH, B4_SIZE, B4_SHA256):
        path = B4_PATH.as_posix()
        raise ValueError(f"Файл {path} отсутствует или повреждён. Восстановите его командой git restore -- {path}")
    print(f"Проверены веса из Git: {B4_PATH.name}")


def install_vit() -> None:
    if download_models.main():
        raise RuntimeError("Предзагрузка из Hugging Face завершилась с ошибкой")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    data = PROJECT_ROOT / "data"
    data.mkdir(exist_ok=True)
    steps = (
        ("XLS-R-300M", install_xlsr, (SPEECH_TF_ACTIVE_ROOT,)),
        ("ViT", install_vit, ()),
        ("EfficientNet", verify_efficientnet, (PROJECT_ROOT,)),
    )
    failed = False
    try:
        with FileLock(data / ".weights-download.lock", timeout=0):
            for name, install, arguments in steps:
                try:
                    install(*arguments)
                except Exception as exc:
                    print(f"{name} — {exc}", file=sys.stderr, flush=True)
                    failed = True
    except Timeout:
        print("Установка весов уже запущена.", file=sys.stderr)
        return 1
    if failed:
        return 1
    print("Все веса для речи и видео готовы.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
