"""Route Windows music jobs through the local GPU container when requested."""

import csv
import io
import json
import os
import subprocess
from pathlib import Path

IMAGE = "detection-music-tf:2.21"
DOCKER = ("docker", "--context", "desktop-linux")


def windows_host():
    return os.name == "nt" and os.environ.get("MEDIA_VERIFY_MUSIC_CONTAINER") != "1"


def bind(source, destination, readonly=True):
    row = ["type=bind", f"source={Path(source).resolve()}", f"target={destination}"]
    if readonly:
        row.append("readonly")
    output = io.StringIO()
    csv.writer(output, lineterminator="").writerow(row)
    return ["--mount", output.getvalue()]


def container(command, mounts=(), timeout=300):
    args = [*DOCKER, "run", "--rm", "--pull=never", "--gpus", "all", "--network", "none", *mounts, IMAGE, *command]
    try:
        result = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError as exc:
        raise ValueError("Для CUDA установите Docker Desktop с WSL2") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Время работы музыкального контейнера истекло") from exc
    if result.returncode:
        message = result.stderr.strip().splitlines()
        raise ValueError(f"Музыкальный контейнер завершился с ошибкой. {' '.join(message[-4:])}")
    return json.loads(result.stdout)


def gpu_ready():
    try:
        return container(["check-music-gpu"], timeout=45)["device"] == "cuda"
    except ValueError:
        return False


def analyze(path, root, device):
    from .music_tf import analyze as local, probe_gpu, tensorflow

    if device not in {"auto", "cuda", "cpu"}:
        raise ValueError("Устройство музыкальной модели должно быть auto, cuda или cpu")
    if device == "cpu":
        return local(path, root, "cpu")
    if not windows_host():
        tf, _, _, _ = tensorflow("cpu")
        try:
            probe_gpu()
        except (ValueError, RuntimeError, tf.errors.OpError) as exc:
            if device == "cuda":
                raise ValueError(f"CUDA недоступна для анализа музыки. {exc}") from exc
            return local(path, root, "cpu")
        return local(path, root, "cuda")
    if device == "auto" and not gpu_ready():
        return local(path, root, "cpu")
    if not path.is_file():
        raise ValueError("Файл не найден")
    if not (root / "bundle/selection.json").is_file():
        raise ValueError("Музыкальная модель не подготовлена. Выполните prepare-music-tf и train-music-tf.")
    filename = "/input/media" + path.suffix.lower()
    result = container(["analyze-music-tf", filename, "--root", "/app/data/music-tf", "--device", "cuda"],
                       [*bind(path, filename), *bind(root, "/app/data/music-tf")])
    return {**result, "file_name": path.name}


def run_gpu_job(command, root, source, output, downloads, fma, stress, external):
    root.mkdir(parents=True, exist_ok=True)
    source_target, root_target = "/app/data/_music_source", "/app/data/_music_root"
    mounts = [*bind(source, source_target), *bind(root, root_target, False)]
    for parent, names in ((source.parent, ("music-wideband", "music-expanded", "music-expanded-v2", "music-expanded-v3")),
                          (root.parent, ("music-tf-v3",))):
        for name in names:
            dependency = parent / name
            if dependency.is_dir():
                mounts.extend(bind(dependency, f"/app/data/{name}"))
    args = [command, "--source", source_target, "--root", root_target, "--device", "cuda"]
    if command == "evaluate-music-tf":
        output.mkdir(parents=True, exist_ok=True)
        mounts.extend(bind(output, "/app/reports/music-tf", False))
        args.extend(["--output", "/app/reports/music-tf", "--stress-per-class", str(stress)])
        if external:
            mounts.extend(bind(downloads, "/downloads"))
            mounts.extend(bind(fma, "/fma"))
            args.extend(["--external", "--downloads", "/downloads", "--fma", "/fma"])
    return container(args, mounts, timeout=6 * 60 * 60)
