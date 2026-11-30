"""Download the pinned ArtifactBench music test files on explicit invocation."""

import argparse
import hashlib
import re
from pathlib import Path

from filelock import FileLock
from huggingface_hub import HfApi, hf_hub_download

from media_verify.music_tf import file_hash, read_json, write_json

REPO = "intrect/artifactbench"
REVISION = "7d0cd354151f8a5f21f0af30e987681ec9ebd05b"
MANIFEST = "v1.1/artifactbench_v1.1_test_purged.json"
LIMIT = 16_000_000_000
DESTINATION = Path("D:/Downloads/ArtifactBench-Music")


def download(destination):
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".download.lock", timeout=0):
        info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True, token=False, timeout=60)
        if info.sha != REVISION:
            raise ValueError("Hugging Face вернул другую ревизию ArtifactBench")
        files = {}
        for entry in info.siblings or []:
            name = entry.rfilename
            if name != MANIFEST and not re.fullmatch(r"ai_tracks/[^/]+\.parquet", name):
                continue
            if not entry.size:
                raise ValueError(f"Не указан размер {name}")
            if entry.lfs is None and not entry.blob_id:
                raise ValueError(f"Не указана контрольная сумма {name}")
            files[name] = {"bytes": entry.size, "sha256": entry.lfs.sha256 if entry.lfs else None,
                           "git_blob_sha1": None if entry.lfs else entry.blob_id}
        if MANIFEST not in files or len(files) < 2:
            raise ValueError("В ревизии нет манифеста или аудиошардов")
        total = sum(row["bytes"] for row in files.values())
        if total > LIMIT:
            raise ValueError(f"Объём {total / 1e9:.3f} ГБ превышает лимит 16 ГБ")
        plan = {"repository": REPO, "revision": REVISION, "files": files}
        path = destination / "download-manifest.json"
        if path.is_file() and read_json(path) != plan:
            raise ValueError("В папке есть манифест другого выпуска ArtifactBench")
        for name in (MANIFEST, *sorted(set(files) - {MANIFEST})):
            target = destination / name
            if not valid(target, files[name]):
                print(f"ArtifactBench — {name}", flush=True)
                hf_hub_download(REPO, name, repo_type="dataset", local_dir=destination, revision=REVISION,
                                token=False, force_download=target.is_file())
                if not valid(target, files[name]):
                    raise OSError(f"Не совпал размер или SHA-256 {name}")
        write_json(path, plan)
        print(f"Сохранено {total / 1e9:.3f} ГБ в {destination}")


def valid(path, info):
    if not path.is_file() or path.stat().st_size != info["bytes"]:
        return False
    if info["sha256"] is not None:
        return file_hash(path) == info["sha256"]
    content = path.read_bytes()
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == info["git_blob_sha1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()
    download(args.output)


if __name__ == "__main__":
    main()
