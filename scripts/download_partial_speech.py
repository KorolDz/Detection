"""Download the Russian and English corpora for partial speech localization."""

import argparse
import json
import sys
from pathlib import Path

import requests
from filelock import FileLock, Timeout
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import GatedRepoError, LocalTokenNotFoundError

from media_verify.custom_sources import download
from media_verify.speech_models import digest_file, write_json
from scripts.download_speech_benchmarks import matches_zenodo_file


DOWNLOADS = Path("D:/Downloads")
SPADE_REPO = "rogertseng/spade"
SPADE_FILES = tuple(f"data/{subset}/testing-{index:05d}.parquet"
                    for subset in ("russian-original", "russian-xtts-edited") for index in range(2))
LLAMA_RECORD = 14214149
LLAMA_FILES = {
    "label_R01TTS.0.a.txt": "86c60280e4cb2957542b365c3c8f52ac",
    "metadata_crossfade.csv": "18c35c8fe5aa092ff61208c12e095f4c",
    "README.txt": "aac4156c57c6dd05abc7edc65c71af72",
    "LICENSE.txt": "2ab724713fdaf49e4523c4503bfd068d",
    "R01TTS.0.a.tgz": "685acfe986b50baaf3e25e9d5e3091a4",
}


def save_plan(path, plan):
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Манифест загрузки изменился: {path}")
    else:
        write_json(path, plan)


def download_llama(destination):
    record = f"https://zenodo.org/records/{LLAMA_RECORD}"
    response = requests.get(f"https://zenodo.org/api/records/{LLAMA_RECORD}", timeout=(20, 60))
    response.raise_for_status()
    metadata = {file["key"]: file for file in response.json()["files"]}
    files = {}
    for name, md5 in LLAMA_FILES.items():
        file = metadata.get(name, {})
        size = file.get("size")
        if file.get("checksum") != f"md5:{md5}" or not isinstance(size, int) or size <= 0:
            raise ValueError(f"Не удалось подтвердить размер или MD5 файла {name} на Zenodo")
        files[name] = {"bytes": size, "md5": md5}
    save_plan(destination / "download-manifest.json", {"source": record, "files": files})

    for name, file in files.items():
        target = destination / name
        size, md5 = file["bytes"], file["md5"]
        if matches_zenodo_file(target, md5, size):
            continue
        staging = target.with_name(target.name + ".download")
        print(f"LlamaPartialSpoof — {name} ({size / 1e9:.3f} ГБ)", flush=True)
        download(f"{record}/files/{name}?download=1", staging, size=size)
        if not matches_zenodo_file(staging, md5, size):
            staging.unlink(missing_ok=True)
            raise OSError(f"Размер или MD5 не совпали для {name}. Повторите команду.")
        staging.replace(target)


def download_spade(destination):
    plan_path = destination / "download-manifest.json"
    revision = json.loads(plan_path.read_text(encoding="utf-8"))["revision"] if plan_path.is_file() else None
    info = HfApi().dataset_info(SPADE_REPO, revision=revision, token=True, files_metadata=True, timeout=60)
    if not info.sha or (revision is not None and info.sha != revision):
        raise OSError("Не удалось подтвердить ревизию SPADE")
    metadata = {file.rfilename: file for file in info.siblings or []}
    files = {}
    for name in SPADE_FILES:
        file = metadata.get(name)
        if file is None or not file.size:
            raise OSError(f"В ревизии SPADE отсутствует тестовый файл {name}")
        files[name] = {"bytes": file.size, "sha256": file.lfs.sha256 if file.lfs else None}
    save_plan(plan_path, {"source": f"https://huggingface.co/datasets/{SPADE_REPO}",
                          "revision": info.sha, "files": files})

    def valid(path, file):
        return (path.is_file() and path.stat().st_size == file["bytes"]
                and (file["sha256"] is None or digest_file(path) == file["sha256"]))

    for name, file in files.items():
        target = destination / name
        if valid(target, file):
            continue
        print(f"SPADE-RU — {name}", flush=True)
        hf_hub_download(SPADE_REPO, name, repo_type="dataset", revision=info.sha, local_dir=destination,
                        token=True, force_download=target.is_file())
        if not valid(target, file):
            raise OSError(f"Размер или SHA-256 не совпали для {name}. Повторите команду.")


def main(argv=None):
    datasets = {"llama": ("LlamaPartialSpoof", download_llama), "spade": ("SPADE-RU", download_spade)}
    parser = argparse.ArgumentParser(description="Скачать аудио и разметку для проверки частичной подмены речи")
    parser.add_argument("--dataset", choices=("all", *datasets), default="all")
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    args = parser.parse_args(argv)

    failed = False
    for name, fetch in datasets.values() if args.dataset == "all" else (datasets[args.dataset],):
        destination = args.downloads / name
        try:
            destination.mkdir(parents=True, exist_ok=True)
            with FileLock(destination / ".download.lock", timeout=0):
                fetch(destination)
        except (GatedRepoError, LocalTokenNotFoundError):
            print(f"Для {name} откройте https://huggingface.co/datasets/{SPADE_REPO}, примите условия доступа "
                  "и войдите через .\\.venv\\Scripts\\hf.exe auth login.", file=sys.stderr)
            failed = True
        except (OSError, RuntimeError, ValueError, KeyError, Timeout, requests.RequestException) as exc:
            print(f"Не удалось скачать {name}. {exc}", file=sys.stderr)
            failed = True
        else:
            print(f"{name} сохранён в {destination}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
