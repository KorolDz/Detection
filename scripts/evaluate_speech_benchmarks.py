"""Evaluate the frozen XLS-R/Keras speech model on local labelled benchmarks."""

import argparse
import csv
import hashlib
import io
import json
import subprocess
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import numpy as np
import soundfile as sf
import torch
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.custom_data import stable_key
from media_verify.speech_benchmark import grouped_metrics, metrics
from media_verify.speech_external_data import duration_group, historical_hashes
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import FeatureEncoder, extraction_device, load_bundle, window_logits, windows_for
from media_verify.speech_tf_data import CUSTOM, DATA, EXTERNAL, XLSR
from scripts.download_speech_benchmarks import ASVSPOOF5_FILES, DOWNLOADS
from scripts.evaluate_pyara import write_predictions


OUTPUT = PROJECT_ROOT / "reports/speech-tf-benchmarks-20k"
SEED = 42
CHUNK = 128
ASV_PROTOCOL = "ASVspoof5.eval.track_1.tsv"


@dataclass(frozen=True)
class AudioLocation:
    file: str
    member: str
    offset: int = -1
    size: int = 0


@dataclass(frozen=True)
class Recording:
    id: str
    label: str
    language: str
    source_name: str
    attack: str
    speaker: str
    codec: str
    location: AudioLocation


def wild_catalog(folder):
    path = folder / "release_in_the_wild.zip"
    with ZipFile(path) as archive:
        metadata = "release_in_the_wild/meta.csv"
        labels = archive.read(metadata)
        names = set(archive.namelist())
    mapping = {"bona-fide": "real", "spoof": "fake"}
    rows = []
    for entry in csv.DictReader(io.StringIO(labels.decode("utf-8-sig"))):
        name = f"release_in_the_wild/{entry['file']}"
        if name not in names or entry["label"] not in mapping:
            raise ValueError(f"Некорректная строка разметки In-The-Wild для {name}")
        label = mapping[entry["label"]]
        rows.append(Recording(entry["file"], label, "en", "In-The-Wild",
                              "genuine" if label == "real" else "undisclosed", entry["speaker"],
                              "unspecified", AudioLocation(path.name, name)))
    return rows, {"files": [path.name], "labels_sha256": hashlib.sha256(labels).hexdigest()}


def read_asv_protocol(lines):
    labels = {}
    mapping = {"bonafide": "real", "spoof": "fake"}
    for line in lines:
        speaker, identity, _, codec, _, _, _, attack, key, _ = line.split()
        if identity in labels or key not in mapping:
            raise ValueError(f"Некорректная строка ASVspoof 5 Track 1 для {identity}")
        labels[identity] = (mapping[key], attack, speaker, codec)
    return labels


def asv_catalog(folder):
    protocol = folder / "ASVspoof5_protocols.tar.gz"
    with tarfile.open(protocol, "r:gz") as archive:
        with archive.extractfile(ASV_PROTOCOL) as handle:
            raw = handle.read()
    labels = read_asv_protocol(raw.decode("utf-8").splitlines())
    expected = {name: size for name, (_, size) in ASVSPOOF5_FILES.items() if name.endswith(".tar")}
    available = {name: size for name, size in expected.items()
                 if (folder / name).is_file() and (folder / name).stat().st_size == size}
    rows = []
    for name in available:
        print(f"ASVspoof5 — индекс {name}", flush=True)
        with tarfile.open(folder / name, "r:") as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith(".flac"):
                    continue
                identity = Path(member.name).stem
                if identity in labels:
                    label, attack, speaker, codec = labels[identity]
                    location = AudioLocation(name, member.name, member.offset_data, member.size)
                    rows.append(Recording(identity, label, "en", "ASVspoof5", attack, speaker, codec, location))
    return rows, {"files": list(available), "absent_or_incomplete": sorted(expected.keys() - available.keys()),
                  "protocol": ASV_PROTOCOL, "labels_sha256": hashlib.sha256(raw).hexdigest()}


class AudioReader:
    def __init__(self, folder, stack):
        self.folder = folder
        self.stack = stack
        self.handles = {}

    def read(self, location):
        path = self.folder / location.file
        if not location.member:
            return path.read_bytes()
        if path not in self.handles:
            stream = ZipFile(path) if path.suffix == ".zip" else path.open("rb")
            self.handles[path] = self.stack.enter_context(stream)
        stream = self.handles[path]
        if isinstance(stream, ZipFile):
            return stream.read(location.member)
        stream.seek(location.offset)
        payload = stream.read(location.size)
        if len(payload) != location.size:
            raise OSError(f"Неполная запись {location.member} в {location.file}")
        return payload


def decode_audio(payload):
    with sf.SoundFile(io.BytesIO(payload)) as sound:
        rate = sound.samplerate
        if rate == SAMPLE_RATE and sound.channels == 1:
            pcm = sound.read(frames=1200 * SAMPLE_RATE + 1, dtype="float32")
        else:
            result = subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", "pipe:0",
                "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-t", "1201",
                "-f", "f32le", "pipe:1",
            ], input=payload, capture_output=True, check=True, timeout=180)
            pcm = np.frombuffer(result.stdout, dtype="<f4")
    if not 0 < len(pcm) <= 1200 * SAMPLE_RATE or not np.isfinite(pcm).all():
        raise ValueError("Некорректный сигнал либо запись длиннее 20 минут")
    return rate, pcm.astype("<f4", copy=False)


def known_hashes():
    hashes, _ = historical_hashes(CUSTOM, XLSR)
    for path, table, column in ((DATA / "manifest.json", "recordings", "pcm_sha256"),
                                (EXTERNAL, "assets", "pcm16_sha256"),
                                (OUTPUT.parent / "speech-tf-pyara/sample.json", "recordings", "pcm16_sha256")):
        if path.exists():
            hashes.update(row[column] for row in json.loads(path.read_text(encoding="utf-8"))[table]
                          if row.get(column))
    return hashes


def choose_sample(rows, count, known, pcm_file, decode):
    if len({row.id for row in rows}) != len(rows):
        raise ValueError("Дубли идентификаторов в каталоге аудио")
    pools = {label: sorted((row for row in rows if row.label == label),
                           key=lambda row: (stable_key(f"{SEED}/{row.source_name}/{row.id}"), row.id))
             for label in ("real", "fake")}
    counts = {label: len(pool) for label, pool in pools.items()}
    if sum(counts.values()) < count or not all(counts.values()):
        raise ValueError(f"Для выборки из {count} файлов недостаточно размеченного аудио: {counts}")
    quota = min(counts["real"], max(count // 2, count - counts["fake"]))
    quotas = {"real": quota, "fake": count - quota}
    candidates = {label: iter(pool) for label, pool in pools.items()}
    selected = {label: {} for label in pools}
    hashes, conflicts, excluded = {}, set(), Counter()
    while sum(map(len, selected.values())) < count:
        changed = False
        for label, pool in candidates.items():
            while len(selected[label]) < quotas[label]:
                row = next(pool, None)
                if row is None:
                    if quotas[label] > len(selected[label]):
                        quota_field = "fake" if label == "real" else "real"
                        quotas[quota_field] += quotas[label] - len(selected[label])
                        quotas[label] = len(selected[label])
                    break
                changed = True
                decoded = decode(row.location)
                rate, pcm, error = decoded
                sha, offset, duration, float_sha = None, None, None, None
                if pcm is not None:
                    payload = pcm.tobytes()
                    normalized = np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2")
                    sha = hashlib.sha256(normalized.tobytes()).hexdigest()
                    if sha in known or sha in conflicts:
                        excluded["known_or_conflicting_pcm"] += 1
                        continue
                    prior = hashes.get(sha)
                    if prior is not None:
                        if prior.label == label:
                            excluded["duplicate_pcm"] += 1
                        else:
                            excluded["conflicting_labels"] += 2
                            conflicts.add(sha)
                            del hashes[sha], selected[prior.label][prior.id]
                        continue
                    hashes[sha] = row
                    offset = pcm_file.tell()
                    pcm_file.write(payload)
                    float_sha = hashlib.sha256(payload).hexdigest()
                    duration = len(pcm) / SAMPLE_RATE
                selected[label][row.id] = {**asdict(row), "original_sample_rate": rate, "pcm16_sha256": sha,
                                           "pcm_float_sha256": float_sha, "pcm_offset": offset,
                                           "duration_seconds": duration, "decode_error": error}
        if not changed and sum(map(len, selected.values())) < count:
            raise ValueError(f"После исключения PCM-совпадений осталось меньше {count} файлов: {dict(excluded)}")
    sample = [row for group in selected.values() for row in group.values()]
    sample.sort(key=lambda row: (stable_key(f"{SEED}/score/{row['id']}"), row["id"]))
    return sample, {"catalog_counts": counts, "sample_counts": dict(Counter(row["label"] for row in sample)),
                    "known_pcm_count": len(known), "exclusions": dict(excluded)}


def prepare_sample(folder, output, catalog, count, known):
    rows, metadata = catalog(folder)
    print(f"{folder.name} — размечено {len(rows):,} доступных файлов", flush=True)
    pcm_path = output / "sample.pcm"
    temporary = pcm_path.with_suffix(".part")
    with ExitStack() as stack, temporary.open("wb") as pcm_file:
        reader = AudioReader(folder, stack)

        def decode(location):
            try:
                rate, pcm = decode_audio(reader.read(location))
                return rate, pcm, None
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, BadZipFile) as exc:
                return None, None, str(exc)[-350:]

        sample, audit = choose_sample(rows, count, known, pcm_file, decode)
    temporary.replace(pcm_path)
    frozen = {"dataset": str(folder.resolve()), "count": count, "seed": SEED, "inputs": metadata,
              "audit": audit, "recordings": sample}
    write_json(output / "sample.json", frozen)
    return frozen


def speech_windows(rows, pcm_path):
    spans, windows = [], []
    with pcm_path.open("rb") as handle:
        for row in rows:
            if row["decode_error"] is not None:
                spans.append(("decode_error", 0))
                continue
            handle.seek(row["pcm_offset"])
            payload = handle.read(4 * round(row["duration_seconds"] * SAMPLE_RATE))
            if hashlib.sha256(payload).hexdigest() != row["pcm_float_sha256"]:
                raise ValueError(f"Изменились PCM-данные записи {row['id']}")
            pcm = np.frombuffer(payload, dtype="<f4").copy()
            current, detail = windows_for(pcm)
            windows.extend(current)
            spans.append((detail["status"], len(current)))
    return spans, windows


def run_model(name, sample, output, identity, encoder, model):
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    rows = sample["recordings"]
    batches = [(i, rows[i:i + CHUNK]) for i in range(0, len(rows), CHUNK)]
    scored, pending = [], []
    for start, batch in batches:
        path = checkpoints / f"{start:05d}.json"
        if path.exists():
            stored = json.loads(path.read_text(encoding="utf-8"))
            if stored["identity"] != identity or stored["ids"] != [row["id"] for row in batch]:
                raise ValueError(f"Контрольная точка несовместима с зафиксированным запуском: {path}")
            scored.extend(stored["scores"])
        else:
            pending.append((path, batch))
    pcm_path = output / "sample.pcm"

    with ThreadPoolExecutor(max_workers=1) as executor:
        current = executor.submit(speech_windows, pending[0][1], pcm_path) if pending else None
        for index, (path, batch) in enumerate(pending):
            spans, windows = current.result()
            if index + 1 < len(pending):
                current = executor.submit(speech_windows, pending[index + 1][1], pcm_path)
            scores = window_logits(model, encoder(windows)) if windows else []
            partial, offset = [], 0
            for row, (status, length) in zip(batch, spans, strict=True):
                raw = float(np.median(scores[offset:offset + length])) if length else None
                offset += length
                partial.append({**row, "status": status, "windows": length, "raw_score": raw,
                                "source": {"label": row["label"]}})
            write_json(path, {"identity": identity, "ids": [row["id"] for row in batch], "scores": partial})
            scored.extend(partial)
            if len(scored) % (4 * CHUNK) == 0 or len(scored) == len(rows):
                print(f"{name} — обработано {len(scored):,}/{len(rows):,}", flush=True)
    return scored


def pc(value):
    return "—" if value is None else f"{value:.2%}"


def table_row(name, value):
    fields = ("accuracy", "balanced_accuracy", "fpr", "fake_recall", "coverage", "auroc")
    return "| " + " | ".join([name.replace("|", "\\|"), str(value["count"]),
                              *(pc(value[field]) for field in fields)]) + " |"


def write_summary(path, datasets, threshold, unavailable):
    header = ["| Выборка | Файлы | Accuracy | Balanced accuracy | FPR | Полнота синтеза | Покрытие | AUROC |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines = ["# Внешняя проверка XLS-R + MLP", "",
             f"Замороженный порог `{threshold:.16f}`, seed {SEED}.", "", *header]
    lines.extend(table_row(name, result["overall"]) for name, result in datasets.items())
    lines.extend(["", "Отказы входят в знаменатели accuracy, balanced accuracy и полноты синтеза. "
                  "FPR считается среди настоящих записей с решением, AUROC — среди всех записей с оценкой.", ""])
    for name, result in datasets.items():
        m = result["overall"]["confusion"]
        lines.extend([f"## {name}", "",
                      f"Синтез обнаружен в {m['tp']} записях из {m['tp'] + m['fn'] + m['unknown_fake']}. "
                      f"Ложных тревог {m['fp']} из {m['tn'] + m['fp']} принятых решений на настоящей речи. "
                      f"Без решения {m['unknown_real'] + m['unknown_fake']} файлов.", ""])
        for filename in result["inputs"].get("files", []):
            lines.append(f"- `{filename}`")
        if result["inputs"].get("files"):
            lines.append("")
        lines.append(f"[Пофайловые решения]({name}/predictions.csv) · [Выборка]({name}/sample.json) · "
                     f"[Метрики и разрезы]({name}/benchmark.json)")
        lines.append("")
    if unavailable:
        lines.extend(["## Недоступные данные", "", *(f"- {name} — {reason}" for name, reason in unavailable.items()), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate(downloads, output, names, count, requested_device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = extraction_device(requested_device)
    selection_path, training = DATA / "bundle/selection.json", DATA / "manifest.json"
    model_identity = {"selection_sha256": digest_file(selection_path), "training_sha256": digest_file(training)}
    selection, extraction, model = load_bundle(DATA, device, manifest=training)
    model_identity["weights_sha256"] = selection["model_sha256"]
    threshold = selection["threshold"]
    catalogs = {"In-The-Wild": wild_catalog, "ASVspoof5": asv_catalog}
    known = known_hashes()
    reports, unavailable, encoder = {}, {}, None
    for name in names:
        folder = downloads / name
        target = output / name
        target.mkdir(exist_ok=True)
        sample_file = target / "sample.json"
        try:
            if sample_file.exists():
                sample = json.loads(sample_file.read_text(encoding="utf-8"))
                if sample["count"] != count or sample["dataset"] != str(folder.resolve()):
                    raise ValueError("Параметры отличаются от зафиксированной выборки. Укажите другой --output")
            else:
                sample = prepare_sample(folder, target, catalogs[name], count, known)
        except (FileNotFoundError, ValueError) as exc:
            unavailable[name] = str(exc)
            print(f"{name} — {exc}", flush=True)
            continue
        known.update(row["pcm16_sha256"] for row in sample["recordings"] if row["pcm16_sha256"])
        identity = {**model_identity, "device": device, "sample_sha256": digest_file(sample_file),
                    "runner_sha256": digest_file(Path(__file__))}
        print(f"{name} — выборка зафиксирована, {sample['audit']['sample_counts']}", flush=True)
        if encoder is None:
            encoder = FeatureEncoder(DATA, device)
        scored = run_model(name, sample, target, identity, encoder, model)
        if digest_file(selection_path) != model_identity["selection_sha256"] or digest_file(
                DATA / "bundle" / f"{selection['model']}.keras") != model_identity["weights_sha256"]:
            raise ValueError("Веса или сохранённый порог изменились во время оценки")
        report = {"model": selection["model"], "threshold": threshold, "identity": identity, "extraction": extraction,
                  "inputs": sample["inputs"], "audit": sample["audit"], "overall": metrics(scored, threshold),
                  "statuses": dict(Counter(row["status"] for row in scored)),
                  "by_duration": grouped_metrics(scored, threshold, lambda row: duration_group(row["duration_seconds"])),
                  **{f"by_{field}": grouped_metrics(scored, threshold, lambda row: row[field])
                     for field in ("language", "source_name", "attack", "codec", "speaker")}}
        write_predictions(target, scored, threshold)
        write_json(target / "benchmark.json", report)
        reports[name] = report
        print(table_row(name, report["overall"]), flush=True)
        write_summary(output / "summary.md", reports, threshold, unavailable)
    write_summary(output / "summary.md", reports, threshold, unavailable)
    return not unavailable


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--dataset", choices=("In-The-Wild", "ASVspoof5"), action="append")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.count < 2:
        parser.error("--count должен быть не меньше двух")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / "evaluation.lock", timeout=0):
        names = list(dict.fromkeys(args.dataset or ("In-The-Wild", "ASVspoof5")))
        return int(not evaluate(args.downloads, args.output, names, args.count, args.device))


if __name__ == "__main__":
    raise SystemExit(main())
