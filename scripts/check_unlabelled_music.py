"""Count frozen v4 verdicts separately for two collections without track labels."""

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock

from media_verify import music_tf as music
from media_verify.media import MediaError, decode_media
from media_verify.music_tf_training import pcm_hash

OUTCOMES = ("suspected_fake", "no_signs_found", "inconclusive")
GENERATED = "MUSIC8K-Unlabelled-Music"
ORIGINAL = "netBloc-Unlabelled-Music"
GENERATORS = ("heartmula", "minimax_2.6", "mureka_v9")
TRACK_NAME = r'[^/\\<>:"|?*\x00-\x1f]+'
NETBLOC_ARCHIVE = r"netBloc-(?:4[5-9]|5[0-4])\.zip"


def checked_files(folder, pattern, manifest=None):
    if manifest is None:
        path = folder / "download-manifest.json"
        if not path.is_file():
            raise ValueError(f"В {folder} нет манифеста загрузки")
        manifest = music.read_json(path)
    for name, item in sorted(manifest["files"].items()):
        target = folder / name
        if (not re.fullmatch(pattern, name) or not target.resolve().is_relative_to(folder.resolve())
                or not target.is_file() or target.stat().st_size != item["bytes"]
                or music.file_hash(target) != item["sha256"]):
            raise ValueError(f"Проверка файла {target} не прошла")
        yield name, target


def generated_tracks(folder):
    generators = "|".join(map(re.escape, GENERATORS))
    for name, target in checked_files(folder, rf"(?:{generators})/{TRACK_NAME}\.mp3"):
        yield name, name.split("/")[0], target


def available_netbloc(folder):
    files = {}
    for path in sorted(folder.glob("netBloc-*.zip")):
        if not re.fullmatch(NETBLOC_ARCHIVE, path.name):
            continue
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError(f"Архив находится вне папки netBloc: {path}")
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Повреждён архив {path}")
        files[path.name] = {"sha256": music.file_hash(path), "bytes": path.stat().st_size}
    if not files:
        raise ValueError(f"В {folder} нет архивов netBloc №45–54")
    return {"files": files}


def original_tracks(folder, temporary, manifest=None):
    catalog = []
    for name, target in checked_files(folder, NETBLOC_ARCHIVE, manifest):
        with zipfile.ZipFile(target) as archive:
            catalog.extend((name, target, member.filename) for member in archive.infolist()
                           if member.filename.lower().endswith(".mp3") and not member.filename.startswith("__MACOSX/"))
    def order(item):
        return hashlib.sha256(f"{music.SEED}/{item[0]}/{item[2]}".encode()).digest()

    for name, target, member in sorted(catalog, key=order):
        with zipfile.ZipFile(target) as archive:
            if archive.getinfo(member).file_size > 48_000_000:
                raise ValueError(f"Неожиданный объём MP3 {name}/{member}")
            temporary.write_bytes(archive.read(member))
        yield f"{name}/{member}", target.stem, temporary


def count_verdicts(rows):
    counts = Counter(row["verdict"] for row in rows)
    scores = [row["raw_score"] for row in rows if row["raw_score"] is not None]
    decided = counts["suspected_fake"] + counts["no_signs_found"]
    return {"files": len(rows), **{name: counts[name] for name in OUTCOMES},
            "coverage": decided / len(rows) if rows else None,
            "median_score": float(np.median(scores)) if scores else None}


def score_tracks(tracks, known, selection, predict, limit=None):
    rows, duplicate_count = [], 0
    for track_id, group, path in tracks:
        audio_sha = music.file_hash(path)
        try:
            audio = decode_media(path, sample_rate=music.RATE)
        except MediaError as error:
            rows.append({"track_id": track_id, "group": group, "file_sha256": audio_sha, "raw_score": None,
                         "verdict": "inconclusive", "error": str(error)})
        else:
            pcm = pcm_hash(audio.samples)
            if pcm in known:
                duplicate_count += 1
                continue
            known.add(pcm)
            windows = [part for _, part in music.extract_track(audio.samples) if part is not None]
            value = float(np.median(predict(windows))) if windows else None
            rows.append({"track_id": track_id, "group": group, "file_sha256": audio_sha, "pcm16_sha256": pcm,
                         "duration_seconds": audio.duration, "windows": len(windows), "raw_score": value,
                         "verdict": music.verdict(value, selection["threshold"], selection["operational"])})
        if len(rows) % 25 == 0:
            print(f"Прогнано {len(rows)} файлов", flush=True)
        if len(rows) == limit:
            break
    groups = sorted({row["group"] for row in rows})
    return {"overall": count_verdicts(rows), "exact_pcm_duplicates_skipped": duplicate_count,
            "by_group": {key: count_verdicts([row for row in rows if row["group"] == key]) for key in groups},
            "predictions": rows}


def evaluate(generated, original, root, external, output, device, use_available_netbloc=False):
    manifest_folders = (generated,) if use_available_netbloc else (generated, original)
    for folder in manifest_folders:
        if not (folder / "download-manifest.json").is_file():
            raise ValueError(f"В {folder} нет завершённой загрузки. Запустите scripts.download_unlabelled_music.")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "evaluation.lock", timeout=0), TemporaryDirectory(dir=output) as work:
        local_manifest = available_netbloc(original) if use_available_netbloc else None
        tf, target, actual, name = music.tensorflow(device)
        selection, model = music.load_bundle(root, tf, target)
        if actual == "cuda" and "GPU:0" not in model.weights[0].handle.device:
            raise music.MusicDeviceError("Веса v4 размещены вне GPU")
        protocol = root / "prepared.json"
        frozen = music.read_json(protocol)
        if (music.file_hash(protocol) != selection["prepared_sha256"]
                or music.file_hash(external) != frozen["audit"]["artifactbench_sample_sha256"]):
            raise ValueError("Изменился протокол v4 или зафиксированный внешний тест")
        known = {row[key] for row in frozen["recordings"] + frozen["excluded"] + music.read_json(external)["recordings"]
                 for key in ("pcm16_sha256", "original_pcm16_sha256") if row.get(key)}

        def predict(windows):
            return music.predict(tf, target, model, windows, selection["model"])

        print("MUSIC8K", flush=True)
        synthetic = score_tracks(generated_tracks(generated), known, selection, predict)
        limit = synthetic["overall"]["files"]
        if not limit:
            raise ValueError("В MUSIC8K нет доступных уникальных файлов")
        print("netBloc", flush=True)
        human = score_tracks(original_tracks(original, Path(work) / "song.mp3", local_manifest), known, selection, predict, limit)
        if not human["overall"]["files"]:
            raise ValueError("В netBloc нет доступных уникальных файлов")
        result = {"model_sha256": selection["model_sha256"], "threshold": selection["threshold"],
                  "device": actual, "device_name": name, "generated": synthetic, "original": human,
                  "download_manifests": {folder.name: music.file_hash(folder / "download-manifest.json")
                                         for folder in manifest_folders}}
        if local_manifest is not None:
            result["available_netbloc"] = local_manifest
        music.write_json(output / "verdicts.json", result)
        return {key: result[key]["overall"] for key in ("generated", "original")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path("D:/Downloads"))
    parser.add_argument("--root", type=Path, default=music.ROOT.with_name("music-tf-v4"))
    parser.add_argument("--output", type=Path, default=music.REPORTS.with_name("music-tf-v4") / "unlabelled")
    parser.add_argument("--external-sample", type=Path, default=music.REPORTS / "external/sample.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--available-netbloc", action="store_true", help="Проверить имеющиеся ZIP netBloc без манифеста загрузки")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.downloads / GENERATED, args.downloads / ORIGINAL,
                              args.root, args.external_sample, args.output, args.device, args.available_netbloc),
                     ensure_ascii=False, indent=2))
