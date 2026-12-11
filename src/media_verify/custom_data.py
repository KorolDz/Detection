"""Select disjoint speech subsets and prepare local model inputs."""

import csv
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .config import SAMPLE_RATE

DOMAINS = ("speech_en", "speech_ru")
SPLITS = ("train", "validation", "test")
LABELS = ("real", "fake")
DEFAULT_LIMITS = (3000, 450, 450)


@dataclass(frozen=True)
class Recording:
    path: str
    domain: str
    label: str
    split: str
    group: str
    source: str
    sha256: str


@dataclass(frozen=True)
class Candidate:
    member: str
    domain: str
    label: str
    group: str
    source: str
    split: str = ""
    container: Path | None = None
    offset: int = 0
    size: int = 0


def stable_key(value: str) -> int:
    return int.from_bytes(hashlib.sha256(f"42:{value}".encode()).digest()[:8], "big")


def group_split(group: str) -> str:
    bucket = stable_key(group) % 100
    return "train" if bucket < 70 else "validation" if bucket < 85 else "test"


def asvspoof_candidates(data: ZipFile) -> list[Candidate]:
    result = []
    names = data.namelist()
    for official, split in zip(("train", "dev", "eval"), SPLITS, strict=True):
        protocol = next(name for name in names if name.endswith(f".{official}.{'trn' if official == 'train' else 'trl'}.txt"))
        paths = {
            Path(name).stem: name for name in names
            if name.endswith(".flac") and f"ASVspoof2019_LA_{official}/" in name
        }
        for line in data.read(protocol).decode().splitlines():
            speaker, recording, _, attack, label = line.split()
            if recording in paths:
                result.append(Candidate(
                    paths[recording], "speech_en", "real" if label == "bonafide" else "fake",
                    f"asvspoof:{speaker}", f"ASVspoof2019-LA:{attack}", split,
                ))
    return result


def ordered_candidates(candidates: list[Candidate]) -> list[Candidate]:
    pools = {}
    for item in sorted(candidates, key=lambda item: stable_key(item.member)):
        pools.setdefault(item.source, []).append(item)
    # Round-robin over corpora, generators and attack IDs to retain diversity.
    ordered = []
    for index in range(max(map(len, pools.values()), default=0)):
        ordered.extend(pool[index] for pool in pools.values() if index < len(pool))
    return ordered


def decode_training_audio(payload: bytes, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    process = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", "pipe:0",
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sample_rate), "-t", "1201",
        "-f", "s16le", "pipe:1",
    ], input=payload, capture_output=True, check=True, timeout=180)
    return np.frombuffer(process.stdout, dtype="<i2")


def write_recordings(candidates, root: Path, limits, fetch, workers=6, *, sample_rate: int = SAMPLE_RATE,
                     cached: Mapping[Candidate, Recording] | None = None) -> list[Recording]:
    import warnings

    counts = dict(zip(SPLITS, (limit // 2 for limit in limits), strict=True))
    rows = []
    excluded = set()
    audio_folder = root / "audio"
    audio_folder.mkdir(parents=True, exist_ok=True)

    def materialize(item: Candidate):
        if cached is not None and item in cached:
            return cached[item]
        try:
            payload = fetch(item)
            audio = decode_training_audio(payload, sample_rate=sample_rate)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            warnings.warn(f"Пропуск {item.member}: {exc}", stacklevel=2)
            return None
        if audio.size == 0 or audio.size > 20 * 60 * sample_rate:
            return None
        if not np.std(audio.astype(np.float32) / 32768, dtype=np.float64) >= 1e-5:
            return None
        digest = hashlib.sha256(audio).hexdigest()
        filename = audio_folder / f"{digest}.npy"
        if not filename.exists():
            # Each task gets a dedicated temporary file even for duplicate audio.
            import tempfile
            with tempfile.NamedTemporaryFile(dir=audio_folder, delete=False) as handle:
                temp = Path(handle.name)
                np.save(handle, audio, allow_pickle=False)
            try:
                temp.replace(filename)
            finally:
                temp.unlink(missing_ok=True)
        return Recording(filename.relative_to(root).as_posix(), item.domain, item.label,
                         item.split or group_split(item.group), item.group, item.source, digest)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for domain in dict.fromkeys(item.domain for item in candidates):
            for split in SPLITS:
                selected = {}
                for label in LABELS:
                    possible = ordered_candidates([
                        item for item in candidates if item.domain == domain and item.label == label
                        and (item.split or group_split(item.group)) == split
                    ])
                    accepted = []
                    remaining = iter(possible)
                    attempts = 0
                    while len(accepted) < counts[split]:
                        chunk = list(islice(remaining, min(workers, counts[split] - len(accepted))))
                        if not chunk:
                            break
                        for row in pool.map(materialize, chunk):
                            if row is not None and row.sha256 not in excluded:
                                accepted.append(row)
                                excluded.add(row.sha256)
                        attempts += 1
                        if attempts % 50 == 0:
                            print(f"{domain}/{split}/{label}: {len(accepted)} файлов", flush=True)
                    selected[label] = accepted
                count = min(len(part) for part in selected.values())
                if count < 20:
                    raise ValueError(f"{domain}/{split}: недостаточно записей каждого класса ({count})")
                for part in selected.values():
                    rows.extend(part[:count])
                print(f"{domain}/{split}: {2 * count} файлов", flush=True)
    validate_recordings(rows)
    return rows


def validate_recordings(rows: list[Recording]) -> None:
    groups = {}
    hashes = set()
    for row in rows:
        if row.domain not in DOMAINS or row.label not in LABELS or row.split not in SPLITS:
            raise ValueError(f"Некорректная строка манифеста: {row.path}")
        if not row.group or groups.setdefault(row.group, row.split) != row.split:
            raise ValueError(f"Группа пересекается между выборками: {row.group}")
        if not row.sha256 or row.sha256 in hashes:
            raise ValueError(f"Дубликат аудио в манифесте: {row.path}")
        hashes.add(row.sha256)


def save_manifest(root: Path, rows: list[Recording], provenance: dict) -> None:
    temporary = root / "manifest.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(Recording.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(vars(row) for row in rows)
    (root / "sources.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(root / "manifest.csv")


def read_recordings(manifest: Path, *, domains: tuple[str, ...] = DOMAINS) -> list[Recording]:
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        rows = [Recording(**row) for row in csv.DictReader(handle) if row["domain"] in DOMAINS]
    validate_recordings(rows)
    for domain in domains:
        for split in SPLITS:
            labels = {row.label for row in rows if row.domain == domain and row.split == split}
            if labels != set(LABELS):
                raise ValueError(f"{domain}/{split}: нужны оба класса")
    return rows


def read_waveform(root: Path, row: Recording) -> np.ndarray:
    return np.load(root / row.path, allow_pickle=False).astype(np.float32) / 32768
