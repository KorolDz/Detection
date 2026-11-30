"""Prepare v4 with verified local music and a separate genuine instrumental holdout."""

import argparse
import csv
import json
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from media_verify import music_tf as music
from media_verify.music_tf_external import artist_key
from media_verify.music_tf_training import pcm_hash, provenance, waveform
from scripts import prepare_music_round3 as v3
from scripts.download_music_round4 import DOWNLOADS, HUB
from scripts.download_music_tests import valid
from scripts.prepare_music_expansion import FIELDS, digest

SOURCE = music.SOURCE.with_name("music-expanded-v4")
ROOT = music.ROOT.with_name("music-tf-v4")
PARENT_BENCHMARK = music.REPORTS.with_name("music-tf-v3") / "benchmark.json"


def verified_source(downloads, key):
    spec = HUB[key]
    folder = downloads / spec.folder
    plan = music.read_json(folder / "download-manifest.json")
    files = plan["files"]
    if (plan["revision"] != spec.revision or plan["repository"] != spec.repo or len(files) != spec.file_count
            or sum(entry["bytes"] for entry in files.values()) != spec.total_bytes):
        raise ValueError(f"Изменился манифест {spec.folder}")
    for name, entry in files.items():
        if not re.fullmatch(spec.file_pattern, name) or not valid(folder / name, entry):
            raise ValueError(f"Проверка файла {spec.folder}/{name} не прошла")
    print(f"{spec.folder}: проверено {len(files)} файлов", flush=True)
    return folder, sorted(files)


def arena_assets(folder, names, skipped):
    available = set(names)
    for name in names:
        if not name.startswith("battle_data/"):
            continue
        row = music.read_json(folder / name)
        if row["is_instrumental"] is not True:
            skipped["arena_noninstrumental_battle"] += 1
            continue
        prompt = artist_key(row.get("prompt") or "")
        group = f"arena:{digest(prompt).hex() if prompt else row['battle_uuid']}"
        for side in ("a", "b"):
            path = row.get(f"audio_{side}")
            generator = row.get(f"system_{side}") or ""
            if path not in available or not path.startswith("audio_files/"):
                skipped["arena_audio_not_downloaded"] += 1
                continue
            # The remaining generators are unverified aliases or belong to the local holdout.
            if not generator.startswith(("acestep", "magenta-", "musicgen-", "riffusion-", "sonauto-")):
                skipped["arena_held_out_or_unverified_generator"] += 1
                continue
            meta = {"track_id": f"arena:{row['battle_uuid']}:{side}", "group": group,
                    "source": "MusicArena:instrumental", "label": "fake", "generator": generator}
            yield meta, path, folder / path


def sonauto_assets(folder, names, skipped):
    for name in names:
        if not name.endswith(".tar"):
            continue
        with tarfile.open(folder / name, "r:") as archive:
            members = {entry.name: entry for entry in archive if entry.isfile()}
            for key, info in members.items():
                if not key.endswith(".json"):
                    continue
                with archive.extractfile(info) as text:
                    row = json.load(text)
                if row.get("user_upload") is not False:
                    skipped["sonauto_user_upload_or_unknown"] += 1
                    continue
                if not any(tag.casefold() == "instrumental" for tag in row.get("tags") or []):
                    skipped["sonauto_no_instrumental_tag"] += 1
                    continue
                audio = members.get(key[:-5] + ".ogg")
                if audio is None or not row.get("artist_id") or not row.get("id"):
                    skipped["sonauto_missing_audio_or_identity"] += 1
                    continue
                meta = {"track_id": f"sonauto:{row['id']}", "group": f"sonauto:artist:{row['artist_id']}",
                        "source": "Sonauto:instrumental", "label": "fake", "generator": f"Sonauto {row['version']}"}
                with archive.extractfile(audio) as stream:
                    yield meta, audio.name, stream.read()


def maestro_assets(folder, names, skipped):
    available = {name for name in names if name.endswith(".wav")}
    with (folder / "maestro-v3.0.0.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            path = row["audio_filename"]
            if path not in available:
                continue
            available.remove(path)
            if float(row["duration"]) > 20 * 60:
                skipped["maestro_longer_than_decoder_limit"] += 1
                continue
            composition = artist_key(row["canonical_composer"]) + "\n" + artist_key(row["canonical_title"])
            meta = {"track_id": f"maestro:{path}", "group": f"maestro:composition:{digest(composition).hex()}",
                    "source": "MAESTRO:2017", "label": "real", "split": row["split"], "genre": "classical piano"}
            yield meta, path, folder / path
    if available:
        raise ValueError("В MAESTRO есть WAV без строки в исходном CSV")


def guitar_assets(folder, _names, _skipped):
    with zipfile.ZipFile(folder / "audio_mono-mic.zip") as archive:
        for name in sorted(archive.namelist()):
            match = re.fullmatch(r"(0[0-5])_[^/]+_mic\.wav", name)
            if match:
                player = match[1]
                role = {"04": "validation", "05": "test"}.get(player, "train")
                meta = {"track_id": f"guitarset:{name}", "group": f"guitarset:player:{player}",
                        "source": "GuitarSet:mic", "label": "real", "split": role, "genre": "acoustic guitar"}
                yield meta, name, archive.read(name)


def inherit(rows, parent_source, parent_root=None):
    inherited = []
    for row in rows:
        row = dict(row)
        if not row["path"].startswith("../"):
            row["path"] = f"../{parent_source.name}/{row['path']}"
        if parent_root is not None and "features" in row:
            if not (parent_root / row["features"]).is_file():
                raise FileNotFoundError(parent_root / row["features"])
            row["features"] = f"../{parent_root.name}/{row['features']}"
        inherited.append(row)
    return inherited


def check_new_splits(rows):
    roles = {}
    for row in rows:
        role = row["split"]
        if role not in {"train", "validation", "test"} or roles.setdefault(row["group"], role) != role:
            raise ValueError(f"Группа {row['group']} имеет несовместимые разбиения")


def load_parent_protocol(root, source, benchmark):
    protocol = root / "prepared.json"
    prepared_sha = music.read_json(benchmark)["prepared_sha256"]
    previous = music.read_json(protocol)
    if music.file_hash(protocol) != prepared_sha or previous["identity"] != provenance(source):
        raise ValueError("Изменился протокол родительского эксперимента v3")
    return previous, prepared_sha


def prepare(downloads=DOWNLOADS, source=SOURCE, root=ROOT):
    source.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(root / "experiment.lock", timeout=0):
        prepared = root / "prepared.json"
        if prepared.is_file():
            current = music.read_json(prepared)
            if current["identity"] != provenance(source):
                raise ValueError("Изменился протокол v4")
            if all((root / row["features"]).is_file() for row in current["recordings"] if "features" in row):
                return current["audit"]
        parent_source, parent_root = v3.SOURCE, v3.ROOT
        previous, parent_sha = load_parent_protocol(parent_root, parent_source, PARENT_BENCHMARK)
        external = music.REPORTS / "external"
        external_sample = external / "sample.json"
        holdout = music.read_json(external_sample)["recordings"]
        old = previous["recordings"] + previous["excluded"]
        hashes = {r[k] for r in old + holdout for k in ("pcm16_sha256", "original_pcm16_sha256") if r.get(k)}
        ids = {r[k] for r in old + holdout for k in ("track_id", "original_id") if r.get(k)}
        prefixes = {pcm_hash(waveform(parent_source, row)[:music.WINDOW])
                    for row in previous["recordings"] if row["split"] != "train"}
        for row in holdout:
            pcm = np.load(external / row["path"], mmap_mode="r", allow_pickle=False)
            prefixes.add(pcm_hash(pcm[:music.WINDOW]))

        grouped = set(row["group"] for row in old + holdout)
        inputs = {"guitarset": guitar_assets, "maestro": maestro_assets, "arena": arena_assets, "sonauto": sonauto_assets}
        skipped, imported = {}, []
        input_manifests = {}
        with TemporaryDirectory(dir=source) as temporary:
            for key, assets in inputs.items():
                folder, names = verified_source(downloads, key)
                reasons = skipped[key] = Counter()
                data = (asset for asset in assets(folder, names, reasons) if asset[0]["group"] not in grouped)
                rows = v3.stage(data, source, Path(temporary), hashes, prefixes, ids, reasons)
                print(f"{key}: подготовлено {len(rows)} записей", flush=True)
                imported.extend(rows)
                input_manifests[key] = music.file_hash(folder / "download-manifest.json")
        check_new_splits(imported)
        diagnostic = [r for r in imported if r["split"] == "test"]
        added, excluded = v3.add_features(imported, source, root, subset="round4")
        if {r["split"] for r in added} != {"train", "validation"} or not diagnostic:
            raise ValueError("Недостаточно новых данных для обучения, калибровки или инструментального контроля")

        with (parent_source / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
            original = inherit(csv.DictReader(stream), parent_source)
        temporary_manifest = source / "manifest.tmp"
        with temporary_manifest.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(*FIELDS, "genre", "generator"), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(original + imported)
        temporary_manifest.replace(source / "manifest.csv")

        recordings = inherit(previous["recordings"], parent_source, parent_root) + added
        audit = {"counts": dict(Counter(f"{r['split']}/{r['label']}" for r in recordings)),
                 "added": dict(Counter(f"{r['split']}/{r['source']}" for r in added)),
                 "instrumental_holdout": dict(Counter(r["source"] for r in diagnostic)), "skipped_import": skipped,
                 "excluded_after_import": dict(Counter(r["reason"] for r in excluded)),
                 "parent_prepared_sha256": parent_sha,
                 "artifactbench_sample_sha256": music.file_hash(external_sample), "download_manifests": input_manifests}
        previous_exclusions = inherit(previous["excluded"], parent_source)
        diagnostic = [{**r, "reason": "instrumental_holdout"} for r in diagnostic]
        music.write_json(prepared, {"identity": provenance(source), "audit": audit, "recordings": recordings,
                                    "excluded": previous_exclusions + excluded + diagnostic})
        return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    args = parser.parse_args()
    print(json.dumps(prepare(args.downloads), ensure_ascii=False, indent=2))
