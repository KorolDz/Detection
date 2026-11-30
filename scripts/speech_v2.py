"""Prepare, train and compare the isolated TensorFlow speech v2 experiment."""

import argparse
import os
import shutil
from pathlib import Path

from filelock import FileLock

from media_verify.config import PROJECT_ROOT
from media_verify.speech_models import digest_file, write_json
from media_verify.speech_tf import ENCODER_NAME, encoder_sha
from media_verify.speech_tf_data import DATA, load_manifest, rows
from media_verify.speech_tf_evaluation import diagnostic_sample
from media_verify.speech_tf_training import FeatureCache, train, training_variants
from scripts.download_speech_v2 import DOWNLOADS
from scripts.evaluate_speech_v2 import evaluate
from scripts.speech_v2_data import OUTPUT, REPORTS, V2, freeze_benchmarks, prepare


def copy_verified_file(source, target):
    if target.is_file():
        if digest_file(source) != digest_file(target):
            raise ValueError(f"Существующий файл несовместим: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_suffix(".pending")
    staged.unlink(missing_ok=True)
    try:
        os.link(source, staged)
    except OSError:
        shutil.copy2(source, staged)
    staged.replace(target)


def reuse_features(source, target, previous, current):
    if any(source.identity[key] != target.identity[key] for key in ("extraction", "augmentation_code_sha256")):
        return 0
    old_items = {row["id"]: row for row in previous}
    reused = 0
    for row in current:
        original = old_items.get(row["id"])
        if original is None:
            continue
        if any(original[key] != row[key] for key in
               ("partition", "pcm_sha256", "npy_sha256", "duration_seconds", "source_id")):
            raise ValueError(f"Изменилась прежняя запись {row['id']}")
        variants = training_variants(row) if row["partition"] == "train" else ("original",)
        for variant in variants:
            old_path, new_path = source.path(original, variant), target.path(row, variant)
            if old_path.is_file():
                source.load(original, variant)
                copy_verified_file(old_path, new_path)
                reused += 1
    return reused


def prepare_features(root, baseline, device, *, partitions=("train", "validation")):
    manifest = root / "manifest.json"
    previous = baseline / "manifest.json"
    with FileLock(root / ".features.lock", timeout=0):
        sha = encoder_sha(baseline)
        for filename in (ENCODER_NAME, "provenance.json"):
            copy_verified_file(baseline / "encoder" / filename, root / "encoder" / filename)
        source = FeatureCache(baseline, previous, device, sha)
        target = FeatureCache(root, manifest, device, sha)
        old_data, data = load_manifest(previous), load_manifest(manifest)
        items = rows(data, *partitions)
        if "test" in partitions:
            items += diagnostic_sample(rows(data, "diagnostic"))
        reused = reuse_features(source, target, rows(old_data, *partitions, "diagnostic"), items)
        print(f"Кэш v1 · переиспользовано массивов {reused}", flush=True)
        return {**target.materialize(items), "reused_arrays": reused}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "prepare", "train", "evaluate", "run"))
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--root", type=Path, default=V2)
    parser.add_argument("--baseline", type=Path, default=DATA)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--downloads", type=Path, default=DOWNLOADS)
    args = parser.parse_args()
    root, baseline, output = args.root.resolve(), args.baseline.resolve(), args.output.resolve()
    if root == baseline or baseline in root.parents or root in baseline.parents:
        parser.error("Укажите отдельные папки для v1 и v2")
    if output == args.reports.resolve() or any(output.is_relative_to(args.reports.resolve() / name)
                                                for name in ("speech-tf", "speech-tf-codecs", "speech-tf-pyara",
                                                     "speech-tf-real-speech", "speech-tf-synthetic-speech",
                                                     "speech-tf-benchmarks-20k", "speech-tf-partial",
                                                     "speech-tf-partial-public")):
        parser.error("Укажите отдельную папку отчётов v2")
    root.mkdir(parents=True, exist_ok=True)
    try:
        if args.action == "freeze":
            protocol = freeze_benchmarks(root, baseline, args.reports)
            print(f"Протокол v1 · файлов {sum(sha is not None for sha in protocol['references'].values())}")
        if args.action in ("prepare", "run"):
            prepare(root, baseline, args.downloads, args.reports)
            result = prepare_features(root, baseline, args.device)
            write_json(root / "features.json", result)
        if args.action in ("train", "run"):
            manifest = load_manifest(root / "manifest.json")
            if digest_file(root / "benchmarks.freeze.json") != manifest["audit"]["v2"]["benchmarks_freeze_sha256"]:
                raise ValueError("Изменился протокол отложенной оценки")
            with FileLock(root / ".train.lock", timeout=0):
                result = train(root, device=args.device, separate_validation_cohorts=True)
            print(f"Порог v2 · {result['threshold']}", flush=True)
        if args.action in ("evaluate", "run"):
            if not (root / "bundle/selection.json").is_file():
                raise ValueError("Сначала обучите и зафиксируйте комплект v2")

            def prepare_main():
                result = prepare_features(root, baseline, args.device, partitions=("test", "external"))
                write_json(root / "evaluation-features.json", result)

            notes = PROJECT_ROOT / "notes/speech-model-v2.md" if root == V2 and output == OUTPUT else None
            evaluate(root, baseline, args.reports.resolve(), output, args.downloads, args.device,
                     prepare_main=prepare_main, notes=notes)
            print(output / "summary.md")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
