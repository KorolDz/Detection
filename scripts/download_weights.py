"""Установить веса XLS‑R‑300M, ViT и двух EfficientNet для Detection."""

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

VIDEO_WEIGHTS = {
    "effnet_b0_ffc_fake.pth": (16_333_993, "4f0fd55577db5a8d24ebdeab2be4b5dee102866abd2f6232d466a9325da30ae8"),
    "effnet_b4_ffpp_fake.pth": (70_966_043, "1fbcf4f7ff9ef167ae23d5dca022194f439cd477f16d90bff07ec59f9d5f36b3"),
}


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
    for name, (size, sha256) in VIDEO_WEIGHTS.items():
        path = f"data/video/weights/{name}"
        if not matches(root / path, size, sha256):
            raise ValueError(f"Файл {path} отсутствует или повреждён. Восстановите его командой git restore -- {path}")
        print(f"Проверены веса из Git: {name}")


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
