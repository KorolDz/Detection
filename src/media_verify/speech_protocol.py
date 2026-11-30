"""Frozen, normalized speech manifests with fresh RuASD and GOLOS controls."""

import csv
import hashlib
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .custom_data import decode_training_audio, stable_key
from .custom_sources import RUASD, download, hub_url
from .golos_sources import acquire_golos, extract_golos_test
from .speech_models import digest_file, write_json

RUASD_REVISION = "fcbc87c57b54ef4f58e1135e2813f6f000c2b739"
PARTITIONS = {"validation", "ru_test", "en_control", "golos_control"}


@dataclass(frozen=True)
class SpeechSource:
    id: str
    name: str
    label: str
    language: str
    corpus: str
    condition: str = "original"


@dataclass(frozen=True)
class SpeechRecording:
    sha256: str
    path: str
    source_id: str
    duration_seconds: float
    original_id: str | None = None
    speaker_id: str | None = None
    text_sha256: str | None = None


@dataclass(frozen=True)
class Membership:
    recording_sha256: str
    partition: str


def text_identity(text: str | None) -> str | None:
    if not text or not isinstance(text, str):
        return None
    normalized = re.sub(r"[^\w\s]", " ", text.lower().replace("ё", "е"))
    normalized = " ".join(normalized.split())
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else None


def duration_bin(seconds: float) -> str | None:
    return "1-2" if 1 <= seconds < 2 else "2-4" if 2 <= seconds < 4 else "4-8" if 4 <= seconds <= 8 else None


def round_robin(rows, key, count: int):
    pools = defaultdict(list)
    for row in rows:
        pools[key(row)].append(row)
    for pool in pools.values():
        pool.sort(key=lambda row: stable_key(str(row)))
    result = []
    sources = sorted(pools, key=stable_key)
    for index in range(max(map(len, pools.values()), default=0)):
        for source in sources:
            if index < len(pools[source]):
                result.append(pools[source][index])
                if len(result) == count:
                    return result
    raise ValueError(f"Недостаточно исходников: нужно {count}, доступно {len(result)}")


def validate_protocol(protocol: dict, *, complete: bool = True) -> None:
    if protocol.get("version") != 1 or protocol.get("seed") != 42:
        raise ValueError("Неподдерживаемый речевой протокол")
    sources = {row["id"]: SpeechSource(**row) for row in protocol["sources"]}
    recordings = {row["sha256"]: SpeechRecording(**row) for row in protocol["recordings"]}
    if len(sources) != len(protocol["sources"]) or len(recordings) != len(protocol["recordings"]):
        raise ValueError("Повторные ключи сущностей в протоколе")
    canonical_sources = {(s.corpus, s.name.lower(), s.label, s.language, s.condition) for s in sources.values()}
    if len(canonical_sources) != len(sources):
        raise ValueError("Один источник представлен несколькими сущностями")
    for source in sources.values():
        if source.label not in {"real", "fake"} or source.language not in {"ru", "en"}:
            raise ValueError("Некорректный источник")
    seen = set()
    groups = {}
    counts = Counter()
    golos = Counter()
    real_sources, fake_sources = set(), set()
    excluded = set(protocol.get("excluded_historical_hashes", []))
    for entry in protocol["memberships"]:
        member = Membership(**entry)
        if member.partition not in PARTITIONS or member.recording_sha256 not in recordings or member.recording_sha256 in seen:
            raise ValueError("Повторная или некорректная принадлежность записи")
        seen.add(member.recording_sha256)
        row = recordings[member.recording_sha256]
        if row.source_id not in sources or not np.isfinite(row.duration_seconds) or row.duration_seconds <= 0:
            raise ValueError("Некорректная запись")
        source = sources[row.source_id]
        if member.partition == "validation" and (source.language != "ru" or source.corpus.upper() == "GOLOS"):
            raise ValueError("Калибровка требует русскую речь без GOLOS")
        if member.partition == "en_control" and source.language != "en":
            raise ValueError("Английский контроль содержит другой язык")
        if member.partition in {"ru_test", "golos_control"} and row.sha256 in excluded:
            raise ValueError("Новый тест пересекается с историческими записями")
        # Known speakers, source recording IDs, and normalized texts cannot cross calibration/test.
        if member.partition in {"validation", "ru_test"}:
            for kind, value in (("speaker", f"{source.corpus}:{row.speaker_id}" if row.speaker_id else None),
                                ("original", f"{source.corpus}:{row.original_id}" if row.original_id else None),
                                ("text", row.text_sha256)):
                if value and groups.setdefault((kind, value), member.partition) != member.partition:
                    raise ValueError(f"Пересечение {kind} между калибровкой и тестом")
        counts[member.partition, source.label] += 1
        if member.partition == "golos_control":
            if source.label != "real" or source.language != "ru" or source.condition not in {"crowd", "farfield"}:
                raise ValueError("GOLOS должен содержать только настоящую речь Crowd/Farfield")
            band = duration_bin(row.duration_seconds)
            if band is None:
                raise ValueError("GOLOS выходит за зафиксированные интервалы длительности")
            golos[source.condition, band] += 1
        if member.partition == "ru_test":
            if source.language != "ru":
                raise ValueError("Русский тест содержит другой язык")
            (real_sources if source.label == "real" else fake_sources).add(source.id)
    if seen != set(recordings):
        raise ValueError("В протоколе есть записи без принадлежности")
    if complete:
        expected = {("validation", "real"): 600, ("validation", "fake"): 600,
                    ("ru_test", "real"): 300, ("ru_test", "fake"): 300,
                    ("en_control", "real"): 225, ("en_control", "fake"): 225,
                    ("golos_control", "real"): 600}
        if dict(counts) != expected:
            raise ValueError(f"Квоты речевого протокола не выполнены: {dict(counts)}")
        if len(real_sources) < 3 or len(fake_sources) < 5:
            raise ValueError("Недостаточно корпусов или генераторов нового теста")
        if any(golos[domain, band] != 100 for domain in ("crowd", "farfield") for band in ("1-2", "2-4", "4-8")):
            raise ValueError("Квоты Crowd/Farfield по длительностям не выполнены")
        validation_sources = {recordings[m["recording_sha256"]].source_id for m in protocol["memberships"] if m["partition"] == "validation"}
        canonical = lambda source_id: (sources[source_id].corpus, sources[source_id].name.lower(), sources[source_id].label)
        if {canonical(s) for s in validation_sources} & {canonical(s) for s in real_sources | fake_sources}:
            raise ValueError("Источники нового русского теста присутствуют в калибровке")


def read_protocol(path: Path, *, verify_audio: bool = True) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    validate_protocol(protocol)
    if verify_audio:
        for item in protocol["recordings"]:
            pcm = np.load(path.parent / item["path"], allow_pickle=False, mmap_mode="r")
            if pcm.dtype != np.dtype("<i2") or pcm.ndim != 1 or pcm.size / 16000 != item["duration_seconds"]:
                raise ValueError("Формат или длительность подготовленного PCM не совпадает")
            if hashlib.sha256(pcm.tobytes()).hexdigest() != item["sha256"]:
                raise ValueError("SHA-256 подготовленного PCM не совпадает")
    return protocol


def protocol_rows(protocol: dict, partition: str) -> list[dict]:
    sources = {row["id"]: row for row in protocol["sources"]}
    recordings = {row["sha256"]: row for row in protocol["recordings"]}
    return [{**recordings[item["recording_sha256"]], "source": sources[recordings[item["recording_sha256"]]["source_id"]]}
            for item in protocol["memberships"] if item["partition"] == partition]


def _save_pcm(output: Path, pcm: np.ndarray) -> tuple[str, str]:
    identity = hashlib.sha256(pcm.tobytes()).hexdigest()
    path = output / "audio" / f"{identity}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        with path.with_suffix(".tmp").open("wb") as handle:
            np.save(handle, pcm, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
    return identity, path.relative_to(output).as_posix()


def ruasd_entries(path: Path):
    """Read complete raw records from an ordinary or byte-limited TAR."""
    size = path.stat().st_size
    with tarfile.open(path, "r:") as archive:
        members = {}
        try:
            for member in archive:
                if member.offset_data + member.size > size:
                    break
                if member.isfile() and member.name.startswith("raw_"):
                    members[member.name] = member
        except tarfile.ReadError:
            pass
        entries = []
        for name, member in members.items():
            audio = members.get(name.removesuffix(".json") + ".wav")
            if name.endswith(".json") and audio is not None:
                metadata = json.load(archive.extractfile(member))
                if metadata.get("group") == "raw":
                    entries.append((name, metadata, audio))
        for name, metadata, audio in sorted(entries, key=lambda row: stable_key(row[0])):
            yield name, metadata, archive.extractfile(audio).read()


def _speaker(metadata: dict) -> str | None:
    value = metadata.get("speakers")
    if isinstance(value, dict):
        value = value.get("speaker_id") or value.get("id") or value.get("name")
    if isinstance(value, list):
        value = value[0] if len(value) == 1 else None
    if isinstance(value, (str, int)) and str(value).lower() not in {"-1", "unknown", "none", "nan", ""}:
        return str(value)
    return None


def _add(protocol: dict, source: SpeechSource, recording: SpeechRecording, partition: str) -> None:
    if not any(item["id"] == source.id for item in protocol["sources"]):
        protocol["sources"].append(asdict(source))
    protocol["recordings"].append(asdict(recording))
    protocol["memberships"].append(asdict(Membership(recording.sha256, partition)))


def _fresh_ru(protocol: dict, output: Path, cache: Path, used_sources: set[str]) -> None:
    folder = cache / f"ruasd-{RUASD_REVISION[:12]}"
    index_path = folder / "shard-index.json"
    if not index_path.is_file():
        raise FileNotFoundError("Нужен индекс уже скачанного RuASD: data/sources/ruasd-fcbc87c57b54/shard-index.json")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    pools = defaultdict(list)
    for shard, (label, source) in index.items():
        source = source.split("_", 1)[0] if label == "real" else source
        if f"ruasd:{source}".lower() not in used_sources:
            pools[label, source].append(shard)
    excluded = set(protocol["excluded_historical_hashes"]) | {r["sha256"] for r in protocol["recordings"]}
    used_texts = {r["text_sha256"] for r in protocol["recordings"] if r["text_sha256"]}
    known_speakers = {r["speaker_id"] for r in protocol["recordings"] if r["speaker_id"]}
    for label, minimum in (("real", 3), ("fake", 5)):
        available = sorted((source for kind, source in pools if kind == label), key=stable_key)
        if len(available) < minimum:
            raise ValueError(f"RuASD: нет {minimum} неиспользованных источников {label}")
        selected_sources = available[:minimum]
        for source_name in selected_sources:
            source = SpeechSource(f"ruasd:{label}:{source_name.lower()}", f"RuASD:{source_name}", label, "ru", "RuASD")
            target = 300 // minimum
            accepted = 0
            for shard in sorted(pools[label, source_name], key=stable_key):
                path = folder / Path(shard).name
                local = [p for p in (path, path.with_suffix(".tar-prefix"), path.with_suffix(".tar.part")) if p.is_file()]
                if local:
                    path = max(local, key=lambda p: p.stat().st_size)
                else:
                    path = download(hub_url(RUASD, RUASD_REVISION, shard), path.with_suffix(".tar-prefix"),
                                    prefix_size=128 * 1024 * 1024)
                for name, metadata, payload in ruasd_entries(path):
                    if metadata.get("label") != label or str(metadata.get("subset", "")).lower() != source_name.lower():
                        continue
                    text = text_identity(metadata.get("ground_truth") or metadata.get("true_lines") or metadata.get("transcription"))
                    speaker = _speaker(metadata)
                    if text in used_texts or (speaker and speaker in known_speakers):
                        continue
                    pcm = decode_training_audio(payload)
                    if not pcm.size or pcm.size > 1200 * 16000:
                        continue
                    identity = hashlib.sha256(pcm.tobytes()).hexdigest()
                    if identity in excluded:
                        continue
                    identity, relative = _save_pcm(output, pcm)
                    _add(protocol, source, SpeechRecording(identity, relative, source.id, pcm.size / 16000,
                        metadata.get("sample_id") or name, speaker, text), "ru_test")
                    excluded.add(identity)
                    accepted += 1
                    if accepted >= target:
                        break
                print(f"Новый RU test: {source_name}: {accepted}/{target}", flush=True)
                if accepted >= target:
                    break
            if accepted < target:
                raise ValueError(f"Недостаточно независимых записей {source_name}: {accepted}/{target}")


def _historical_metadata(cache: Path, hashes: set[str]) -> dict[str, dict]:
    """Recover available original IDs/texts from cached raw PCM WAV records without VAD."""
    import io
    import wave
    from concurrent.futures import ThreadPoolExecutor

    metadata = {}
    folder = cache / f"ruasd-{RUASD_REVISION[:12]}"
    identity = hashlib.sha256("\n".join(sorted(hashes)).encode()).hexdigest()
    metadata_cache = cache / f"speech-metadata-v2-{identity[:16]}.json"
    if metadata_cache.is_file():
        return json.loads(metadata_cache.read_text(encoding="utf-8"))

    def recover(entry):
        _, item, payload = entry
        try:
            try:
                with wave.open(io.BytesIO(payload), "rb") as wav:
                    pcm = wav.readframes(wav.getnframes()) if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000) else None
            except wave.Error:
                pcm = None
            if pcm is None:
                pcm = decode_training_audio(payload).tobytes()
            digest = hashlib.sha256(pcm).hexdigest()
            return (digest, item) if digest in hashes else None
        except (OSError, ValueError):
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for path in sorted(folder.glob("*.tar*")):
            if path.suffix == ".json":
                continue
            try:
                for match in pool.map(recover, ruasd_entries(path)):
                    if match:
                        metadata[match[0]] = match[1]
                print(f"Метаданные {path.name}: восстановлено {len(metadata)}/{len(hashes)}", flush=True)
            except (tarfile.TarError, OSError):
                continue
    write_json(metadata_cache, metadata)
    return metadata


def prepare_speech(existing: Path, output: Path, cache: Path, *, golos_archive: Path | None = None,
                   golos_md5: str | None = None) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.is_file():
        protocol = read_protocol(manifest)
        if protocol["historical_manifest_sha256"] != digest_file(existing):
            raise ValueError("Исторический манифест изменился; используйте новую папку протокола")
        return {"manifest": str(manifest), "sha256": digest_file(manifest), "reused": True}
    with existing.open(encoding="utf-8-sig", newline="") as handle:
        historical = list(csv.DictReader(handle))
    checkpoint = output / "preparation.json"
    if checkpoint.is_file() and json.loads(checkpoint.read_text(encoding="utf-8")).get("metadata_recovery_version") == 2:
        protocol = json.loads(checkpoint.read_text(encoding="utf-8"))
        if protocol["historical_manifest_sha256"] != digest_file(existing):
            raise ValueError("Нельзя продолжить подготовку после изменения исторического манифеста")
    else:
        print("Восстанавливаем доступные метаданные исторической речи…", flush=True)
        history = _historical_metadata(cache, {row["sha256"] for row in historical if row["domain"] == "speech_ru"})
        protocol = {"version": 1, "seed": 42, "metadata_recovery_version": 2,
                    "sources": [], "recordings": [], "memberships": [],
                    "historical_manifest_sha256": digest_file(existing),
                    "excluded_historical_hashes": sorted({row["sha256"] for row in historical}),
                    "excluded_golos_ids": sorted({str(m.get("filename", "")).split("_")[0].split(".")[0]
                        for m in history.values() if m.get("subset") == "GOLOS"}),
                    "limitations": ["GOLOS не имеет идентификаторов дикторов; speaker-disjoint не гарантируется",
                        "Неизвестные исторические идентификаторы и тексты не восстанавливаются предположениями"],
                    "ruasd_revision": RUASD_REVISION}
        for partition in ("validation", "en_control"):
            if partition == "validation":
                eligible = [r for r in historical if r["domain"] == "speech_ru" and "golos" not in r["source"].lower()]
                selected = [r for label in ("real", "fake") for r in round_robin(
                    [r for r in eligible if r["label"] == label], lambda r: r["source"], 600)]
            else:
                selected = [r for r in historical if r["domain"] == "speech_en" and r["split"] == "test"]
            for row in selected:
                source = SpeechSource(f"historical:{row['domain']}:{row['label']}:{row['source'].lower()}", row["source"],
                                      row["label"], "ru" if row["domain"] == "speech_ru" else "en", "RuASD" if row["domain"] == "speech_ru" else "ASVspoof2019")
                path = (existing.parent / row["path"]).resolve()
                pcm = np.load(path, allow_pickle=False, mmap_mode="r")
                m = history.get(row["sha256"], {})
                speaker = _speaker(m)
                if not speaker and row["domain"] == "speech_en":
                    speaker = row["group"]
                _add(protocol, source, SpeechRecording(row["sha256"], Path(os.path.relpath(path, output)).as_posix(),
                    source.id, pcm.size / 16000, m.get("sample_id"), speaker,
                    text_identity(m.get("ground_truth") or m.get("true_lines") or m.get("transcription"))), partition)
        used_sources = {row["source"].lower() for row in historical if row["domain"] == "speech_ru"}
        _fresh_ru(protocol, output, cache, used_sources)
        validate_protocol(protocol, complete=False)
        write_json(checkpoint, protocol)
    archive, provenance = acquire_golos(cache / "golos", golos_archive, golos_md5)
    paths, metadata = extract_golos_test(archive, cache / "golos/test")
    counts = Counter()
    excluded = set(protocol["excluded_historical_hashes"]) | {row["sha256"] for row in protocol["recordings"]}
    old_ids = set(protocol["excluded_golos_ids"])
    for path in sorted(paths, key=lambda p: stable_key(metadata[p.name]["original_id"])):
        m = metadata[path.name]
        domain = m["domain"]
        if domain not in {"crowd", "farfield"} or m["original_id"] in old_ids:
            continue
        if all(counts[domain, band] == 100 for band in ("1-2", "2-4", "4-8")):
            continue
        pcm = decode_training_audio(path.read_bytes())
        band = duration_bin(pcm.size / 16000)
        if band is None or counts[domain, band] >= 100:
            continue
        identity = hashlib.sha256(pcm.tobytes()).hexdigest()
        if identity in excluded:
            continue
        identity, relative = _save_pcm(output, pcm)
        source = SpeechSource(f"golos:{domain}", "GOLOS", "real", "ru", "GOLOS", domain)
        _add(protocol, source, SpeechRecording(identity, relative, source.id, pcm.size / 16000,
            m["original_id"], None, text_identity(m.get("text"))), "golos_control")
        counts[domain, band] += 1
        excluded.add(identity)
        if sum(counts.values()) % 100 == 0:
            print(f"GOLOS: {sum(counts.values())}/600", flush=True)
        if sum(counts.values()) == 600:
            break
    protocol["golos_provenance"] = provenance
    protocol["metadata_coverage"] = {field: sum(row[field] is not None for row in protocol["recordings"])
        for field in ("original_id", "speaker_id", "text_sha256")}
    validate_protocol(protocol)
    write_json(manifest, protocol)
    read_protocol(manifest)
    write_json(output / "freeze.json", {"manifest_sha256": digest_file(manifest), "seed": 42,
                                       "selection_uses_predictions": False})
    return {"manifest": str(manifest), "sha256": digest_file(manifest), "counts": {
        name: len(protocol_rows(protocol, name)) for name in sorted(PARTITIONS)}}
