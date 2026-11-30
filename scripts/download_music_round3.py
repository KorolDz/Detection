"""Download a bounded selection of additional music datasets."""

import argparse
import csv
import hashlib
import io
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from filelock import FileLock
from huggingface_hub import HfApi

from media_verify.custom_sources import download as download_file
from media_verify.music_tf import file_hash, read_json, write_json
from scripts.download_music_expansion import DOWNLOADS, GIGABYTE, Dataset, build_plan, download as download_hub
from scripts.download_speech_benchmarks import matches_zenodo_file


HUB = {
    "globaldisco": Dataset("GlobalDISCO-Music", "disco-eth/GlobalDISCO", "498dbb1111604e31c6648b1f0fa15389587ae9e4",
                          r"README\.md|data/train-(00020|00080)-of-00283\.parquet", 3, 1_911_235_206),
    "musebench": Dataset("MuseBench-Music-Test", "Anonymousv22222/MuseBench-part1", "7c7131dba082dcee0858327d1beac17b1bb540f8",
                        r"README\.md|part1_(010|015)\.tar", 3, 19_536_654_333),
}
SONG_FOLDER = "Song-Describer-Music"
SONG_RECORD = "https://zenodo.org/records/10072001"
SONG_FILES = {
    "audio.zip": {"bytes": 3_318_019_617, "md5": "2126b8facfe9468cf806c6154e09bbe5"},
    "audio_licenses.txt": {"bytes": 162_171, "md5": "cda13a080c03e14b8319430e1486ae6e"},
    "audio_metadata.tsv": {"bytes": 97_667, "md5": "fa5d126659b08680719d189387d61e39"},
    "song_describer.csv": {"bytes": 186_208, "md5": "e90e9459c22bfbe69f5462dc1434d573"},
}
SONG_KEY = "song-describer"
MULJAM_KEY = "muljam-ru"
MULJAM_FOLDER = "MulJam-RU-Music"
MULJAM_REVISION = "d43b63aac4f11ba80ba30bff04beefbd86921847"
MULJAM_SOURCE = "https://github.com/jhuang448/ALT-Preprocess"
MULJAM_META = f"https://raw.githubusercontent.com/jhuang448/ALT-Preprocess/{MULJAM_REVISION}/input/preconstructed-split"
MULJAM_AUDIO = "https://cdn.freesound.org/mtg-jamendo/raw_30s/audio-low"
MULJAM_HASHES = {
    "train": "3f65b45b940ee1ca389b41f845ab30cd4b971adaa2ab627cd5ab45ebae972fe7",
    "valid": "b5008e0c59eaeec0139014a83c28410ce423f7da40ea1681a827b5336c61c31f",
    "test": "b459d35042b65a96584deecfab5d48c020903effe4cc69d6934b88f98f65c00e",
}
MULJAM_LIMIT = 500_000_000
FOLDERS = {**{key: ds.folder for key, ds in HUB.items()}, SONG_KEY: SONG_FOLDER, MULJAM_KEY: MULJAM_FOLDER}
SIZES = {**{key: ds.total_bytes for key, ds in HUB.items()}, SONG_KEY: sum(f["bytes"] for f in SONG_FILES.values()),
         MULJAM_KEY: MULJAM_LIMIT}


def zenodo_plan(record, files):
    response = requests.get(f"https://zenodo.org/api/records/{record}", timeout=(20, 60))
    response.raise_for_status()
    remote = {entry["key"]: entry for entry in response.json()["files"]}
    for name, info in files.items():
        entry = remote.get(name, {})
        if entry.get("size") != info["bytes"] or entry.get("checksum") != f"md5:{info['md5']}":
            raise ValueError(f"Размер или MD5 {name} отличаются от закреплённой записи Zenodo {record}")
    return {"source": f"https://zenodo.org/records/{record}", "files": files}


def song_plan():
    return zenodo_plan(10072001, SONG_FILES)


def download_zenodo(destination, plan):
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".download.lock", timeout=0):
        manifest = destination / "download-manifest.json"
        if manifest.is_file() and read_json(manifest) != plan:
            raise ValueError(f"В {destination} уже есть манифест другого набора")
        for name, expected in plan["files"].items():
            target = destination / name
            size, md5 = expected["bytes"], expected["md5"]
            if matches_zenodo_file(target, md5, size):
                continue
            staging = target.with_name(f"{target.name}.download")
            print(f"{destination.name} | {name}", flush=True)
            download_file(f"{plan['source']}/files/{name}?download=1", staging, size=size)
            if not matches_zenodo_file(staging, md5, size):
                staging.unlink(missing_ok=True)
                raise OSError(f"Размер или MD5 не совпали для {name}. Повторите загрузку.")
            staging.replace(target)
        write_json(manifest, plan)


def download_song(destination, plan):
    download_zenodo(destination, plan)


def muljam_catalog():
    tracks = {}
    for split, expected in MULJAM_HASHES.items():
        response = requests.get(f"{MULJAM_META}/muljam_{split}.meta", timeout=(20, 60))
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != expected:
            raise ValueError(f"Изменились аннотации MulJam {split}")
        lines = csv.DictReader(io.StringIO(response.content.decode("utf-8-sig")))
        for row in lines:
            if row["lang"] != "ru":
                continue
            member = row["file"]
            if not re.fullmatch(r"\d{2}/\d+\.low\.mp3", member) or tracks.get(member, split) != split:
                raise ValueError(f"Некорректная запись MulJam: {member}")
            tracks[member] = split
    return dict(sorted(tracks.items()))


def muljam_size(member):
    try:
        response = requests.head(f"{MULJAM_AUDIO}/{member}", timeout=(15, 25), allow_redirects=True)
        size = response.headers.get("Content-Length", "")
        kind = response.headers.get("Content-Type", "").partition(";")[0]
        if response.status_code == 200 and kind in {"audio/mpeg", "application/octet-stream"} and size.isdigit():
            return int(size) or None
    except requests.RequestException:
        pass
    return None


def muljam_plan():
    tracks = muljam_catalog()
    if len(tracks) != 126:
        raise ValueError("Состав русскоязычного MulJam отличается от закреплённого")
    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = dict(zip(tracks, pool.map(muljam_size, tracks), strict=True))
    if sum(size or 0 for size in sizes.values()) > MULJAM_LIMIT:
        raise ValueError("Подтверждённый объём MulJam-RU превышает 0,50 ГБ")
    return {member: {"publisher_split": split, "bytes": sizes[member]} for member, split in tracks.items()}


def download_muljam(destination, tracks):
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".download.lock", timeout=0):
        manifest = destination / "download-manifest.json"
        previous = read_json(manifest) if manifest.is_file() else {}
        if previous and previous.get("revision") != MULJAM_REVISION:
            raise ValueError(f"В {destination} уже есть манифест другого набора")
        files, missing = {}, []
        saved = previous.get("files", {})
        for member, record in tracks.items():
            name = f"audio/{member.rsplit('/', 1)[1]}"
            target = destination / name
            size, known = record["bytes"], saved.get(name, {})
            if (known and target.is_file() and target.stat().st_size == known["bytes"]
                    and size in (None, known["bytes"]) and file_hash(target) == known["sha256"]):
                files[name] = known
                continue
            if size is None:
                missing.append(member)
                continue
            staging = target.with_suffix(".mp3.download")
            print(f"{MULJAM_FOLDER} | {member}", flush=True)
            try:
                download_file(f"{MULJAM_AUDIO}/{member}", staging, size=size)
            except (OSError, requests.RequestException):
                missing.append(member)
                continue
            with staging.open("rb") as stream:
                magic = stream.read(3)
            if magic != b"ID3" and (len(magic) < 2 or magic[0] != 255 or magic[1] & 0xe0 != 0xe0):
                staging.unlink(missing_ok=True)
                missing.append(member)
                continue
            staging.replace(target)
            files[name] = {**record, "source_path": member, "sha256": file_hash(target),
                           "label": "real", "language": "ru"}
        write_json(manifest, {"source": MULJAM_SOURCE, "revision": MULJAM_REVISION, "files": files, "unavailable": missing})
        print(f"MulJam-RU | сохранено {len(files)}/{len(tracks)}, недоступно {len(missing)}. Повторный запуск проверит пропуски.")
        if not files:
            raise OSError("Аудиохранилище MulJam временно недоступно")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=FOLDERS, help="Можно указать несколько раз")
    parser.add_argument("--output", type=Path, default=DOWNLOADS)
    parser.add_argument("--plan", action="store_true", help="Показать состав и объём без сети и записи")
    args = parser.parse_args()
    selected = tuple(dict.fromkeys(args.dataset or FOLDERS))
    for key in selected:
        extent = "до " if key == MULJAM_KEY else ""
        print(f"{args.output / FOLDERS[key]} | {extent}{SIZES[key] / GIGABYTE:.3f} ГБ", flush=True)
    extent = "до " if MULJAM_KEY in selected else ""
    print(f"Всего {extent}{sum(SIZES[key] for key in selected) / GIGABYTE:.3f} ГБ", flush=True)
    if args.plan:
        return
    api = HfApi()
    plans = {}
    for key in selected:
        if key in HUB:
            plans[key] = build_plan(HUB[key], api)
        elif key == SONG_KEY:
            plans[key] = song_plan()
        else:
            plans[key] = muljam_plan()
    for key in selected:
        destination = args.output / FOLDERS[key]
        if key in HUB:
            download_hub(HUB[key], destination, plans[key])
        elif key == SONG_KEY:
            download_song(destination, plans[key])
        else:
            download_muljam(destination, plans[key])


if __name__ == "__main__":
    main()
