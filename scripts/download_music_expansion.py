"""Download selected audio datasets at fixed revisions for the next music experiment."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download

from media_verify.music_tf import read_json, write_json
from scripts.download_music_tests import valid

GIGABYTE = 10**9
DOWNLOADS = Path("D:/Downloads")
DEFAULT_DATASETS = ("suno", "udio", "m6")


@dataclass(frozen=True)
class Dataset:
    folder: str
    repo: str
    revision: str
    file_pattern: str
    file_count: int
    total_bytes: int


DATASETS = {
    "suno": Dataset("Suno-v5.5-Music", "Kukedlc/suno-ai-music-dataset", "bdff424e70c10ef62dca13ba43659ad9e7e1fcdb",
                    r"README\.md|metadata\.csv|audio/[^/]+\.mp3", 861, 3_929_358_574),
    "udio": Dataset("Udio-Music-Training", "blanchon/udio_dataset", "94ad2be8002839f5abe3d7e75477bfbe82c2fd83",
                    r"README\.md|data/(0000|0072|0144|0216)\.tar", 5, 8_795_706_888),
    "m6": Dataset("M6-Music-Test", "yl7622/M6", "28394b04b098475095b5cf96f482e6df82481312",
                  r"M6_database\.tar\.gz", 1, 30_205_747_783),
    "aime": Dataset("AIME-Music-Test", "disco-eth/AIME", "b84d4be5eda830b6eb714998569dba73530f2601",
                    r"README\.md|data/train-\d{5}-of-00210\.parquet", 211, 62_281_477_503),
}


def build_plan(dataset, api):
    info = api.dataset_info(dataset.repo, revision=dataset.revision, files_metadata=True, token=False, timeout=60)
    if info.sha != dataset.revision:
        raise ValueError(f"Ревизия {dataset.repo} отличается от закреплённой")
    files = {}
    for entry in info.siblings or []:
        name = entry.rfilename
        if not re.fullmatch(dataset.file_pattern, name):
            continue
        sha256 = entry.lfs.sha256 if entry.lfs else None
        git_blob_sha1 = None if entry.lfs else entry.blob_id
        if not entry.size or not (sha256 or git_blob_sha1):
            raise ValueError(f"Нет размера или контрольной суммы для {name}")
        files[name] = {"bytes": entry.size, "sha256": sha256, "git_blob_sha1": git_blob_sha1}
    if len(files) != dataset.file_count or sum(row["bytes"] for row in files.values()) != dataset.total_bytes:
        raise ValueError(f"Состав {dataset.repo} отличается от проверенного")
    return {"repository": dataset.repo, "revision": dataset.revision, "files": files}


def download(dataset, destination, plan, *, workers=1):
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".download.lock", timeout=0):
        manifest = destination / "download-manifest.json"
        if manifest.is_file() and read_json(manifest) != plan:
            raise ValueError(f"В {destination} уже есть файлы другой ревизии или набора")
        def fetch(item):
            name, details = item
            target = destination / name
            if valid(target, details):
                return
            print(f"{dataset.folder} | {name}", flush=True)
            hf_hub_download(dataset.repo, name, local_dir=destination, repo_type="dataset",
                            revision=dataset.revision, token=False, force_download=target.is_file())
            if not valid(target, details):
                raise OSError(f"Не совпал размер или контрольная сумма {target}")
        files = sorted(plan["files"].items())
        if workers == 1:
            for item in files:
                fetch(item)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for _ in pool.map(fetch, files):
                    pass
        write_json(manifest, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=DATASETS, help="Можно указать несколько раз")
    parser.add_argument("--output", type=Path, default=DOWNLOADS)
    parser.add_argument("--max-gb", type=int, default=80)
    parser.add_argument("--plan", action="store_true", help="Показать закреплённый объём без сети и записи файлов")
    args = parser.parse_args()
    selected = [DATASETS[name] for name in dict.fromkeys(args.dataset or DEFAULT_DATASETS)]
    total = sum(dataset.total_bytes for dataset in selected)
    if total > args.max_gb * GIGABYTE:
        parser.error(f"Объём {total / GIGABYTE:.3f} ГБ превышает лимит {args.max_gb} ГБ")
    for dataset in selected:
        print(f"{args.output / dataset.folder} | {dataset.total_bytes / GIGABYTE:.3f} ГБ", flush=True)
    print(f"Всего {total / GIGABYTE:.3f} ГБ", flush=True)
    if args.plan:
        return
    api = HfApi()
    plans = [build_plan(dataset, api) for dataset in selected]
    for dataset, plan in zip(selected, plans, strict=True):
        download(dataset, args.output / dataset.folder, plan)


if __name__ == "__main__":
    main()
