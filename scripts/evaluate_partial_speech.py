"""Measure localization on matched minute-long controls and synthetic replacements."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from filelock import FileLock

from media_verify.config import PROJECT_ROOT, SAMPLE_RATE
from media_verify.custom_data import stable_key
from media_verify.speech_localization import localize_speech
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import FeatureEncoder, extraction_device, load_bundle, window_logits, windows_for
from media_verify.speech_tf_data import DATA, SEED


REPORTS = PROJECT_ROOT / "reports"
OUTPUT = REPORTS / "speech-tf-partial"
CORPORA = {"ru": ("Dialogs-RU", "Tiny-Voca-RU"), "en": ("AMI-IHM-EN", "UncovAI-TTS-EN")}
DURATIONS = (2, 4, 8)
MINUTE = SAMPLE_RATE * 60
CASES_PER_LANGUAGE = 6


def sample_rows(report, corpus, *, min_seconds):
    path = REPORTS / report / corpus / "sample.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in data["recordings"] if not row["decode_error"] and row["duration_seconds"] >= min_seconds]
    rows.sort(key=lambda row: (stable_key(f"{SEED}/partial/{corpus}/{row['id']}"), row["id"]))
    return rows, path


def read_pcm(handle, row):
    handle.seek(row["pcm_offset"])
    payload = handle.read(4 * round(row["duration_seconds"] * SAMPLE_RATE))
    if hashlib.sha256(payload).hexdigest() != row["pcm_float_sha256"]:
        raise ValueError(f"Изменился контрольный сигнал {row['id']}")
    return np.frombuffer(payload, dtype="<f4")


def make_cases():
    cases, sources = [], {}
    for language, (real, fake) in CORPORA.items():
        controls, real_manifest = sample_rows("speech-tf-real-speech", real, min_seconds=2)
        inserts, fake_manifest = sample_rows("speech-tf-synthetic-speech", fake, min_seconds=max(DURATIONS))
        for corpus, path in ((real, real_manifest), (fake, fake_manifest)):
            sources[corpus] = {"manifest": str(path.relative_to(PROJECT_ROOT)), "sha256": digest_file(path)}
        by_speaker = defaultdict(list)
        for row in controls:
            by_speaker[row["speaker"]].append(row)
        speakers = sorted(by_speaker, key=lambda speaker: (stable_key(f"{SEED}/partial/{real}/{speaker}"), speaker))
        if len(inserts) < CASES_PER_LANGUAGE:
            raise ValueError(f"Для {fake} недостаточно пригодных для вставки записей")
        with real_manifest.with_name("sample.pcm").open("rb") as real_pcm, \
                fake_manifest.with_name("sample.pcm").open("rb") as fake_pcm:
            for index, insert in enumerate(inserts[:CASES_PER_LANGUAGE]):
                speaker = speakers[index % len(speakers)]
                selected, samples, length = [], [], 0
                while by_speaker[speaker] and length < MINUTE:
                    row = by_speaker[speaker].pop()
                    waveform = read_pcm(real_pcm, row)
                    samples.append(waveform)
                    selected.append(row["id"])
                    length += len(waveform)
                if length < MINUTE:
                    raise ValueError(f"Для диктора {speaker} из {real} недостаточно речи")
                case_id = f"{language}-{index + 1:02d}"
                start = 15 * SAMPLE_RATE + stable_key(f"{SEED}/{case_id}/start") % (25 * SAMPLE_RATE)
                case = {"id": case_id, "language": language, "speaker": speaker, "real_corpus": real,
                        "real_ids": selected, "synthetic_corpus": fake, "synthetic_id": insert["id"],
                        "replacement_start_sample": start}
                cases.append((case, np.concatenate(samples)[:MINUTE], read_pcm(fake_pcm, insert)))
    return cases, sources


def replace_range(control, synthetic, start, count):
    if start < 0 or count <= 0 or start + count > len(control) or count > len(synthetic):
        raise ValueError("Вставка выходит за границы записи")
    center = (len(synthetic) - count) // 2
    fragment = synthetic[center:center + count]
    weight = np.ones(count, dtype=np.float32)
    fade = min(round(.025 * SAMPLE_RATE), count // 2)
    if fade:
        weight[:fade] = np.linspace(0, 1, fade, dtype=np.float32)
        weight[-fade:] = weight[:fade][::-1]
    mixed = control.copy()
    target = slice(start, start + count)
    mixed[target] = control[target] * (1 - weight) + fragment * weight
    return mixed


def score(waveform, encoder, model, threshold):
    windows, analysis = windows_for(waveform)
    logits = window_logits(model, encoder(windows)) if windows else []
    scored = iter(logits)
    for window in analysis["segments"]:
        if window["status"] == "ok":
            window["raw_score"] = float(next(scored))
    median = float(np.median(logits)) if len(logits) else None
    verdict = "inconclusive" if median is None else ("suspected_fake" if median >= threshold else "no_signs_found")
    return {"raw_score": median, "verdict": verdict,
            "speech_localization": localize_speech(analysis["segments"], threshold)}


def interval_iou(truth, region):
    a, b = truth["start_seconds"], truth["end_seconds"]
    c, d = region["start_seconds"], region["end_seconds"]
    return max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))


def summarize(rows, durations=DURATIONS):
    controls = [row for row in rows if row["truth"] is None]
    all_mixed = [row for row in rows if row["truth"] is not None]
    report = {"controls": {"count": len(controls),
                           "local_alerts": sum(bool(row["speech_localization"]["regions"]) for row in controls),
                           "median_alerts": sum(row["verdict"] == "suspected_fake" for row in controls)},
              "inserts": {}}
    groups = {"all": all_mixed, **{f"{duration}s": [row for row in all_mixed if row["duration"] == duration]
                                   for duration in durations}}
    for group, inserts in groups.items():
        intersections = [row["best_iou"] for row in inserts]
        report["inserts"][group] = {"count": len(inserts), "any_local_alerts": sum(bool(row["speech_localization"]["regions"])
                                                                                 for row in inserts),
                                     "overlap": sum(iou > 0 for iou in intersections),
                                     "iou_at_least_half": sum(iou >= 0.5 for iou in intersections),
                                     "median_iou": float(np.median(intersections)) if intersections else None,
                                     "median_alerts": sum(row["verdict"] == "suspected_fake" for row in inserts)}
    return report


def evaluate(output, device):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = extraction_device(device)
    selection, extraction, model = load_bundle(DATA, device, manifest=DATA / "manifest.json")
    encoder = FeatureEncoder(DATA, device)
    threshold = selection["threshold"]
    cases, sources = make_cases()
    rows, example, best = [], None, 0.
    for case, control, synthetic in cases:
        rows.append({"case": case["id"], "language": case["language"], "duration": 0, "truth": None,
                     **score(control, encoder, model, threshold)})
        for duration in DURATIONS:
            start = case["replacement_start_sample"]
            mixed = replace_range(control, synthetic, start, duration * SAMPLE_RATE)
            truth = {"start_seconds": start / SAMPLE_RATE, "end_seconds": start / SAMPLE_RATE + duration}
            result = score(mixed, encoder, model, threshold)
            iou = max((interval_iou(truth, region) for region in result["speech_localization"]["regions"]), default=0.)
            rows.append({"case": case["id"], "language": case["language"], "duration": duration,
                         "truth": truth, "best_iou": iou, **result})
            if result["verdict"] == "no_signs_found" and iou > best:
                best = iou
                example = (case["id"], truth, control, mixed)
        print(f"Проверено {case['id']} · {len(rows)} из {len(cases) * (len(DURATIONS) + 1)} файлов", flush=True)

    demo = None
    if example is not None:
        case_id, truth, control, mixed = example
        sf.write(output / "example-control.wav", control, SAMPLE_RATE, subtype="FLOAT")
        sf.write(output / "example-mixed.wav", mixed, SAMPLE_RATE, subtype="FLOAT")
        demo = {"case": case_id, "truth": truth, "best_iou": best,
                "control": "example-control.wav", "mixed": "example-mixed.wav"}
    groups = {"overall": summarize(rows), **{lang: summarize([row for row in rows if row["language"] == lang])
                                              for lang in CORPORA}}
    write_json(output / "benchmark.json", {"seed": SEED, "threshold": threshold, "device": device,
               "selection_sha256": digest_file(DATA / "bundle/selection.json"), "model_sha256": selection["model_sha256"],
               "script_sha256": digest_file(Path(__file__)), "extraction": extraction, "sources": sources,
               "cases": [case for case, _, _ in cases], "predictions": rows, "groups": groups, "example": demo})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / "evaluation.lock", timeout=0):
        evaluate(args.output, args.device)


if __name__ == "__main__":
    main()
