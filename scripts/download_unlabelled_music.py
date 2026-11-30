"""Download two small music collections for descriptive scoring with v4."""

import argparse
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from filelock import FileLock
from huggingface_hub import HfApi

from media_verify import music_tf as music
from scripts.check_unlabelled_music import GENERATED, GENERATORS, ORIGINAL, TRACK_NAME
from scripts.download_music_expansion import DOWNLOADS, Dataset, download
from scripts.prepare_music_expansion import digest

REPO = "homura23/MUSIC8K"
REVISION = "05232438ba76a7bc55cbebfdc6d5f4011c980bba"
TRACKS_PER_GENERATOR = 30
ALBUMS = (
    ("45", "old-orchard-ave"), ("46", "returnofthenetbloc"), ("47", "grooves-for-the-sentient"),
    ("48", "still"), ("49", "music-for-the-civilized-war-for-the-mad-men"), ("50", "supersonic"),
    ("51", "embark"), ("52", "back-to-your-regularly-scheduled-program"),
    ("53", "bang-plunk-squelch-thump"), ("54", "goodbye-2020"),
)
ARCHIVE_LIMIT = 160_000_000


def select_generated(entries):
    selected, prompts = {}, set()
    for generator in GENERATORS:
        pattern = re.compile(rf"{re.escape(generator)}/({TRACK_NAME})\.mp3")
        candidates = [(entry, match[1]) for entry in entries if (match := pattern.fullmatch(entry.rfilename))
                      and entry.size and entry.lfs and entry.lfs.sha256]
        count = 0
        for entry, reference in sorted(candidates, key=lambda item: digest(f"{music.SEED}/{item[0].rfilename}")):
            reference = reference.casefold()
            if reference in prompts:
                continue
            prompts.add(reference)
            selected[entry.rfilename] = {"bytes": entry.size, "sha256": entry.lfs.sha256, "git_blob_sha1": None}
            count += 1
            if count == TRACKS_PER_GENERATOR:
                break
        if count != TRACKS_PER_GENERATOR:
            raise ValueError(f"В MUSIC8K не хватает файлов {generator}")
    return selected


def download_generated(destination):
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True, token=False, timeout=45)
    if info.sha != REVISION:
        raise ValueError("Изменилась ревизия MUSIC8K")
    files = select_generated(info.siblings or [])
    size = sum(row["bytes"] for row in files.values())
    if size > 650_000_000:
        raise ValueError("Превышен лимит загрузки MUSIC8K")
    dataset = Dataset(GENERATED, REPO, REVISION, "", len(files), size)
    print(f"{GENERATED} | {len(files)} MP3 | {size / 1e6:.1f} МБ", flush=True)
    download(dataset, destination, {"repository": REPO, "revision": REVISION, "files": files}, workers=6)


def album_page(volume, slug):
    return f"https://blocsonic.com/releases/various-artists/netbloc-vol-{volume}-{slug}/"


def archive_link(html, volume):
    matches = re.findall(rf'https://assets\.blocsonic\.com/archive/download/BSCOMP00{volume}/[^"\s<>]+\.zip', html)
    options = sorted({url for url in matches if "320" in url.rsplit("/", 1)[-1] and "MP3" in url.upper()})
    if len(options) != 1:
        raise ValueError(f"Для netBloc {volume} отсутствует однозначная ссылка на MP3 320 кбит/с")
    return options[0]


def download_album(destination, volume, slug, previous):
    target = destination / f"netBloc-{volume}.zip"
    existing = previous.get(target.name)
    if existing and target.is_file() and music.file_hash(target) == existing["sha256"]:
        return target.name, existing
    page = album_page(volume, slug)
    response = requests.get(page, timeout=40)
    response.raise_for_status()
    url = archive_link(response.text, volume)
    part = target.with_suffix(".zip.part")
    with requests.get(url, stream=True, timeout=(15, 60)) as audio:
        audio.raise_for_status()
        declared = int(audio.headers.get("Content-Length") or 0)
        if declared > ARCHIVE_LIMIT:
            raise ValueError(f"Слишком большой архив {volume}")
        count = 0
        with part.open("wb") as stream:
            for block in audio.iter_content(1024 * 1024):
                count += len(block)
                if count > ARCHIVE_LIMIT:
                    raise ValueError(f"Слишком большой архив {volume}")
                stream.write(block)
    with zipfile.ZipFile(part) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".mp3") and not name.startswith("__MACOSX/")]
        if not names or archive.testzip() is not None:
            raise ValueError(f"Некорректный архив netBloc {volume}")
    part.replace(target)
    print(f"netBloc {volume} | {len(names)} MP3", flush=True)
    return target.name, {"page": page, "url": url, "sha256": music.file_hash(target), "bytes": count, "tracks": len(names)}


def download_original(destination):
    destination.mkdir(parents=True, exist_ok=True)
    with FileLock(destination / ".download.lock", timeout=0):
        manifest = destination / "download-manifest.json"
        previous = music.read_json(manifest)["files"] if manifest.is_file() else {}
        with ThreadPoolExecutor(max_workers=5) as workers:
            files = dict(workers.map(lambda album: download_album(destination, *album, previous), ALBUMS))
        music.write_json(manifest, {"files": files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DOWNLOADS)
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as workers:
        original = workers.submit(download_original, args.output / ORIGINAL)
        generated = workers.submit(download_generated, args.output / GENERATED)
        original.result()
        generated.result()


if __name__ == "__main__":
    main()
