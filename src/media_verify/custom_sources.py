"""Import the official ASVspoof archive and pinned Hugging Face dataset files."""

import csv
import hashlib
import io
import json
import re
import tarfile
import time
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from threading import local
from zipfile import ZipFile, is_zipfile

import requests
from huggingface_hub import HfApi, hf_hub_url

from .custom_data import (
    DOMAINS, Candidate, Recording, asvspoof_candidates, group_split, save_manifest, stable_key, validate_recordings,
    write_recordings,
)

ASVSPOOF = "https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download"
ASVSPOOF_SIZE = 7640952520
RUASD = "lab260/RuASD"
HAIM = "mippia/HAIM"
HAIM_ROOT = "A_full_generation"
MUSIC_TRAIN_PREFIX = 2 * 1024 * 1024
THREAD = local()


def session() -> requests.Session:
    if not hasattr(THREAD, "session"):
        THREAD.session = requests.Session()
    return THREAD.session


def hub_url(repo: str, revision: str, member: str) -> str:
    return hf_hub_url(repo, member, revision=revision, repo_type="dataset")


def remote_bytes(url: str, prefix_size: int | None = None) -> bytes:
    headers = {"Range": f"bytes=0-{prefix_size - 1}"} if prefix_size else {}
    for attempt in range(3):
        try:
            with session().get(url, headers=headers, stream=bool(prefix_size), timeout=(20, 90)) as response:
                response.raise_for_status()
                if prefix_size is None:
                    return response.content
                if response.status_code == 206 and not response.headers.get("Content-Range", "").startswith("bytes 0-"):
                    raise OSError("Получен неверный диапазон аудиофайла")
                chunks = bytearray()
                for part in response.iter_content(chunk_size=256 * 1024):
                    chunks.extend(part[:prefix_size - len(chunks)])
                    if len(chunks) >= prefix_size:
                        break
                return bytes(chunks)
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def asvspoof_range(start: int, end: int) -> bytes:
    for attempt in range(3):
        try:
            header = {"Range": f"bytes={start}-{end - 1}"}
            with session().get(ASVSPOOF, headers=header, stream=True, timeout=(20, 90)) as response:
                if response.status_code != 206:
                    raise OSError(f"ASVspoof не поддерживает чтение диапазона: HTTP {response.status_code}")
                if response.headers.get("Content-Range") != f"bytes {start}-{end - 1}/{ASVSPOOF_SIZE}":
                    raise OSError("ASVspoof вернул другой диапазон архива")
                result = response.content
                if len(result) != end - start:
                    raise OSError("Неполный диапазон архива ASVspoof")
                return result
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


class ASVArchiveReader:
    """Seekable view of the official ZIP for extracting only selected tracks."""
    def __init__(self, partial: Path, central: bytes) -> None:
        self.partial = partial
        self.central = central
        self.offset = 0
        self.buffer = b""
        self.buffer_start = 0

    def seek(self, offset: int, whence: int = 0) -> int:
        origin = (0, self.offset, ASVSPOOF_SIZE)[whence]
        self.offset = origin + offset
        return self.offset

    def tell(self) -> int:
        return self.offset

    def seekable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        start = self.offset
        end = ASVSPOOF_SIZE if size < 0 else min(start + size, ASVSPOOF_SIZE)
        if end <= start:
            return b""
        self.offset = end
        if start >= ASVSPOOF_SIZE - len(self.central):
            return self.central[start - ASVSPOOF_SIZE + len(self.central):end - ASVSPOOF_SIZE + len(self.central)]
        if self.partial.exists() and end <= self.partial.stat().st_size:
            with self.partial.open("rb") as handle:
                handle.seek(start)
                return handle.read(end - start)
        if not self.buffer_start <= start <= end <= self.buffer_start + len(self.buffer):
            self.buffer = asvspoof_range(start, min(ASVSPOOF_SIZE, max(end, start + 128 * 1024)))
            self.buffer_start = start
        return self.buffer[start - self.buffer_start:end - self.buffer_start]


def download(url: str, target: Path, size: int | None = None, prefix_size: int | None = None) -> Path:
    if target.is_file() and (size is None or target.stat().st_size == size):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            if size is not None and offset == size:
                partial.replace(target)
                return target
            if size is not None and offset > size:
                offset = 0
            last = str(prefix_size - 1) if prefix_size else ""
            headers = {"Range": f"bytes={offset}-{last}"} if offset or prefix_size else {}
            with session().get(url, headers=headers, stream=True, timeout=(20, 45)) as response:
                response.raise_for_status()
                returned_range = response.headers.get("Content-Range", "")
                resumed = offset and response.status_code == 206 and returned_range.startswith(f"bytes {offset}-")
                if offset and response.status_code == 206 and not resumed:
                    raise OSError(f"Получен неверный диапазон: {target.name}")
                mode = "ab" if resumed else "wb"
                with partial.open(mode) as handle:
                    remaining = prefix_size - (offset if resumed else 0) if prefix_size else None
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if remaining is None:
                            handle.write(chunk)
                            continue
                        handle.write(chunk[:remaining])
                        remaining -= min(remaining, len(chunk))
                        if not remaining:
                            break
            if size is not None and partial.stat().st_size != size:
                raise OSError(f"Неполная загрузка: {target.name}")
            partial.replace(target)
            return target
        except (requests.RequestException, OSError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def raw_shard(shard, revision: str):
    url = hub_url(RUASD, revision, shard.path)
    for attempt in range(3):
        try:
            with session().get(url, headers={"Range": "bytes=0-8191"}, stream=True, timeout=(15, 30)) as response:
                response.raise_for_status()
                prefix = response.raw.read(8192)
            with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|") as data:
                member = data.next().name
            match = re.match(r"raw_(real|fake)_(.+)_[^_]+\.(wav|json)$", member)
            return (match.group(1), match.group(2)) if match else None
        except (requests.RequestException, OSError, tarfile.TarError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def speaker_key(metadata: dict) -> str:
    label = metadata["label"]
    subset = str(metadata.get("subset") or metadata.get("metadata_source") or "unknown").lower()
    speaker = metadata.get("speakers")
    if isinstance(speaker, dict):
        speaker = speaker.get("speaker_id") or speaker.get("id") or speaker.get("name")
    if isinstance(speaker, list):
        speaker = speaker[0] if len(speaker) == 1 else None
    if not isinstance(speaker, (str, int)) or str(speaker).lower() in {"", "unknown", "none", "nan", "-1"}:
        speaker = None
    if label == "fake":
        # A generator may label the same voice under several aliases.
        return f"ruasd:fake:{subset}"
    return f"ruasd:real:{subset}:{speaker if speaker is not None else 'unknown'}"


def read_ruasd_shard(path: Path) -> list[Candidate]:
    size = path.stat().st_size
    with tarfile.open(path, "r:") as archive:
        members = {}
        try:
            for member in archive:
                if member.offset_data + member.size > size:
                    break
                if member.isfile():
                    members[member.name] = member
        except tarfile.ReadError:
            # A byte-limited shard may end inside a TAR header.
            pass
        candidates = []
        for name, sidecar in members.items():
            if not name.endswith(".json") or not name.startswith("raw_"):
                continue
            metadata = json.load(archive.extractfile(sidecar))
            if metadata.get("group") != "raw" or metadata.get("label") not in {"real", "fake"}:
                continue
            audio_name = name.removesuffix(".json") + ".wav"
            audio = members.get(audio_name)
            if audio is None:
                continue
            candidates.append(Candidate(
                audio_name, "speech_ru", metadata["label"], speaker_key(metadata),
                f"RuASD:{metadata.get('subset')}", container=path, offset=audio.offset_data, size=audio.size,
            ))
    return candidates


def ruasd_candidates(api: HfApi, revision: str, downloads: Path, limits) -> list[Candidate]:
    directory = downloads / f"ruasd-{revision[:12]}"
    directory.mkdir(parents=True, exist_ok=True)
    index_path = directory / "shard-index.json"
    shards = [entry for entry in api.list_repo_tree(RUASD, repo_type="dataset", revision=revision)
              if entry.path.endswith(".tar")]
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        print(f"RuASD: проверяем заголовки {len(shards)} частей", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            labels = pool.map(lambda shard: raw_shard(shard, revision), shards)
            index = {shard.path: label for shard, label in zip(shards, labels, strict=True) if label}
        index_path.write_text(json.dumps(index), encoding="utf-8")
    pools = defaultdict(list)
    for shard in shards:
        if shard.path in index:
            label, source = index[shard.path]
            pools[label, source.split("_", 1)[0] if label == "real" else source].append(shard)

    def select_label(label):
        sources = sorted((key for key in pools if key[0] == label), key=lambda key: stable_key(key[1]))
        if label == "fake":
            by_split = [[source for source in sources if group_split(f"ruasd:fake:{source[1].lower()}") == split]
                        for split in ("validation", "test", "train")]
            # Sample a source from each partition before requesting more of that partition.
            sources = [part[i] for i in range(max(map(len, by_split), default=0))
                       for part in by_split if i < len(part)]
        options = [entry for source in sources for entry in sorted(pools[source], key=lambda x: stable_key(x.path))[:1]]
        options.extend(entry for source in sources for entry in sorted(pools[source], key=lambda x: stable_key(x.path))[1:3])
        cached = [
            shard for shard in shards if shard.path in index and index[shard.path][0] == label
            and any((directory / Path(shard.path).name).with_suffix(extension).exists()
                    for extension in (".tar", ".tar-prefix", ".tar.part"))
        ]
        options = list({entry.path: entry for entry in options}.values())
        counts = defaultdict(int)
        result = []

        def get_shard(shard):
            target = directory / Path(shard.path).name
            if target.is_file() and target.stat().st_size == shard.size:
                return read_ruasd_shard(target)
            prefix_size = min(shard.size, 128 * 1024 * 1024)
            legacy_partial = target.with_suffix(".tar.part")
            if legacy_partial.exists() and legacy_partial.stat().st_size >= prefix_size:
                return read_ruasd_shard(legacy_partial)
            prefix = target.with_suffix(".tar-prefix")
            if prefix.is_file() and prefix.stat().st_size >= prefix_size:
                return read_ruasd_shard(prefix)
            try:
                return read_ruasd_shard(download(
                    hub_url(RUASD, revision, shard.path), prefix, prefix_size, prefix_size=prefix_size,
                ))
            except (OSError, tarfile.TarError) as exc:
                warnings.warn(f"RuASD: пропущена часть {shard.path}: {exc}", stacklevel=2)
                return []

        def accept(items):
            for item in items:
                result.append(item)
                if item.label == label:
                    counts[group_split(item.group)] += 1

        def ready():
            return all(counts[split] >= limit // 2
                       for split, limit in zip(("train", "validation", "test"), limits))

        for cached_shard in cached:
            accept(get_shard(cached_shard))
        if ready():
            return result
        used = {entry.path for entry in cached}
        with ThreadPoolExecutor(max_workers=3) as pool:
            remaining = iter(entry for entry in options if entry.path not in used)
            for _ in range(6):
                selected = list(islice(remaining, 3))
                if not selected:
                    break
                print(f"RuASD/{label}: {', '.join(shard.path for shard in selected)}", flush=True)
                for items in pool.map(get_shard, selected):
                    accept(items)
                if ready():
                    break
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        return [item for part in pool.map(select_label, ("real", "fake")) for item in part]


def hub_table(repo: str, revision: str, member: str, delimiter=","):
    data = remote_bytes(hub_url(repo, revision, member)).decode("utf-8-sig")
    return csv.DictReader(io.StringIO(data), delimiter=delimiter)


def music_group(identifier: str) -> str:
    return f"haim:{identifier.strip().casefold()}"


def haim_candidates(api: HfApi, revision: str) -> list[Candidate]:
    directory = f"{HAIM_ROOT}/A1_real"
    tracks = hub_table(HAIM, revision, f"{directory}/original_MTG_Jamendo/autotagging.tsv", delimiter="\t")
    artists = {row["TRACK_ID"].removeprefix("track_").lstrip("0"): row["ARTIST_ID"] for row in tracks}
    music = []
    real_folder = f"{directory}/MTG-Jamendo music subset"
    for item in api.list_repo_tree(HAIM, real_folder, repo_type="dataset", revision=revision):
        if not item.path.endswith(".mp3"):
            continue
        track_id = Path(item.path).stem.lstrip("0")
        if artist := artists.get(track_id):
            music.append(Candidate(item.path, "music", "real", music_group(artist), "HAIM:MTG-Jamendo"))
    for generator in ("acestep", "lyria-pro3", "musicgen"):
        folder = f"{HAIM_ROOT}/A2_fake/{generator}"
        for row in hub_table(HAIM, revision, f"{folder}/metadata.csv"):
            member = f"{folder}/{row['file_name']}"
            prompt = " ".join((row.get("payload_prompt") or row.get("prompt") or "").casefold().split())
            track = row["track_id"]
            group = f"prompt:{stable_key(prompt)}" if prompt else f"{generator}:{track}"
            music.append(Candidate(member, "music", "fake", music_group(group), f"HAIM:{generator}"))
    if not music:
        raise ValueError("В HAIM не найдено аудио")
    return music


def prepare_custom(output: Path, limits: tuple[int, int, int], asvspoof_zip: Path | None = None,
                   downloads: Path | None = None, domain: str | None = None) -> Path:
    if any(limit < 40 or limit % 2 for limit in limits):
        raise ValueError("Лимиты должны быть чётными и не меньше 40")
    output = output.resolve()
    downloads = downloads or output / "sources"
    api = HfApi()
    requested = (domain,) if domain else DOMAINS
    source_for_domain = {"speech_en": "ASVspoof2019-LA", "speech_ru": RUASD, "music": HAIM}
    revisions = {"ASVspoof2019-LA": "2019-LA"}
    for name in requested:
        repo = source_for_domain[name]
        if repo in (RUASD, HAIM):
            revisions[repo] = api.dataset_info(repo).sha
    central = b""
    partial = downloads / "asvspoof2019.zip"

    def english_archive() -> ZipFile:
        if asvspoof_zip is not None or is_zipfile(partial):
            return ZipFile(asvspoof_zip or partial)
        return ZipFile(ASVArchiveReader(partial, central))

    def fetch(item: Candidate) -> bytes:
        if item.domain == "speech_en":
            if not hasattr(THREAD, "archive"):
                THREAD.archive = english_archive()
            return THREAD.archive.read(item.member)
        if item.container is None:
            url = hub_url(HAIM, revisions[HAIM], item.member)
            # Training uses short crops. Validation and test keep every selected track whole.
            if group_split(item.group) == "train":
                return remote_bytes(url, prefix_size=MUSIC_TRAIN_PREFIX)
            return remote_bytes(url)
        with item.container.open("rb") as handle:
            handle.seek(item.offset)
            return handle.read(item.size)

    def select(name: str) -> list[Recording]:
        nonlocal central
        key = f"{name}:{revisions[source_for_domain[name]]}:{limits}:{asvspoof_zip if name == 'speech_en' else ''}"
        if name == "music":
            key += f":prefix-{MUSIC_TRAIN_PREFIX}"
        if name == "speech_ru":
            key += ":generator-split"
        index = output / ("selected-" + hashlib.sha256(key.encode()).hexdigest()[:16] + ".json")
        if index.exists():
            selected = [Recording(**row) for row in json.loads(index.read_text(encoding="utf-8"))]
            if all((output / row.path).is_file() for row in selected):
                return selected
        if name == "speech_en":
            if asvspoof_zip is None and not is_zipfile(partial):
                central = asvspoof_range(ASVSPOOF_SIZE - 16 * 1024 * 1024, ASVSPOOF_SIZE)
            with english_archive() as archive:
                candidates = asvspoof_candidates(archive)
        elif name == "speech_ru":
            candidates = ruasd_candidates(api, revisions[RUASD], downloads, limits)
        else:
            candidates = haim_candidates(api, revisions[HAIM])
        if not candidates:
            raise ValueError(f"В источнике {name} не найдено записей")
        print(f"{name}: {len(candidates)} кандидатов", flush=True)
        rows = write_recordings(candidates, output, limits, fetch, workers=16 if name != "speech_ru" else 6)
        index.write_text(json.dumps([vars(row) for row in rows]), encoding="utf-8")
        return rows

    if domain:
        select(domain)
        return output
    rows = [row for name in requested for row in select(name)]
    validate_recordings(rows)
    save_manifest(output, rows, {
        "seed": 42,
        "asvspoof": {"url": ASVSPOOF, "version": "2019-LA", "license": "Open Data Commons Attribution"},
        RUASD: {"revision": revisions[RUASD], "license": "CC BY-NC-SA 4.0"},
        HAIM: {"revision": revisions[HAIM], "license": "CC BY-NC 4.0", "train_prefix_bytes": MUSIC_TRAIN_PREFIX},
    })
    return output / "manifest.csv"
