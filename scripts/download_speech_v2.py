"""Download the pinned speech v2 training archives under a 30 GB limit."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock
from huggingface_hub import hf_hub_download

DOWNLOADS = Path("D:/Downloads")

LIMIT = 30_000_000_000


@dataclass(frozen=True)
class Dataset:
    folder: str
    repo: str
    revision: str


XMAD = Dataset("XMAD-Bench-RU", "unibuc-cs/XMAD-Bench", "362ff67b107e130465a0a00ff4353e46d6430f76")
ODSS = Dataset("ODSS", "SpeechAntiSpoofingBenchmarks/ODSS", "1968e6d0ef141c4572073695bdc1d17a8706177f")
CODEC = Dataset("CodecDeepfakeDetection-EN", "Flux9665/CodecDeepfakeDetection",
                "8539d4f787f28a177ab49c675f0b2cbeff419210")


def valid(path, info):
    if not path.is_file() or path.stat().st_size != info["bytes"]:
        return False
    with path.open("rb") as stream:
        if info["sha256"] is not None:
            return hashlib.file_digest(stream, "sha256").hexdigest() == info["sha256"]
        git_blob = hashlib.sha1(f"blob {info['bytes']}\0".encode())
        return hashlib.file_digest(stream, lambda: git_blob).hexdigest() == info.get("git_blob_sha1")


def download(dataset, destination, plan):
    from media_verify.speech_models import write_json

    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".download.lock", timeout=0):
        manifest = destination / "download-manifest.json"
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"В {destination} уже есть файлы другой ревизии или набора")
        for name, details in sorted(plan["files"].items()):
            target = destination / name
            if valid(target, details):
                continue
            print(f"{dataset.folder} | {name}", flush=True)
            hf_hub_download(dataset.repo, name, local_dir=destination, repo_type="dataset",
                            revision=dataset.revision, token=False, force_download=target.is_file())
            if not valid(target, details):
                raise OSError(f"Не совпал размер или SHA-256 для {target}")
        write_json(manifest, plan)


def build_plan():
    metadata = json.loads(Path(__file__).with_name("speech_v2_downloads.json").read_text(encoding="utf-8"))
    xmad = [{"path": "ru.zip", "size": 17_336_619_734,
             "sha256": "4c0573d872663974f28f001ecc5e02cc70f5ad828805faccdcf4f7ca5a3a5aa4"}]
    odss = [row for row in metadata[ODSS.folder] if row["path"].startswith("data/test-")]
    codec = sorted(metadata[CODEC.folder], key=lambda row: row["path"])
    if len(odss) != 8 or len(codec) != 48:
        raise ValueError("Неверный состав закреплённых ревизий")
    remaining = LIMIT - sum(row["size"] for row in [*xmad, *odss])
    chosen = []
    for offset in range(12):
        for quarter in range(4):
            row = codec[offset + 12 * quarter]
            if row["size"] <= remaining:
                chosen.append(row)
                remaining -= row["size"]
    if remaining < 0 or not chosen:
        raise ValueError("Набор не помещается в лимит загрузки")
    return {
        dataset: {"repository": dataset.repo, "revision": dataset.revision,
                  "files": {row["path"]: {"bytes": row["size"], "sha256": row["sha256"],
                                         "git_blob_sha1": None} for row in files}}
        for dataset, files in ((XMAD, xmad), (ODSS, odss), (CODEC, chosen))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Show exact files and sizes offline")
    parser.add_argument("--output", type=Path, default=DOWNLOADS)
    args = parser.parse_args()
    plan = build_plan()
    total = 0
    for dataset, manifest in plan.items():
        print(f"{args.output / dataset.folder} [{dataset.revision}]")
        for name, info in manifest["files"].items():
            print(f"  {name:<33} {info['bytes']:>14,} B")
            total += info["bytes"]
    print(f"Total: {total:,} B / {LIMIT:,} B ({total / 1e9:.3f} GB)", flush=True)
    if not args.plan:
        for dataset, manifest in plan.items():
            download(dataset, args.output / dataset.folder, manifest)


if __name__ == "__main__":
    main()
