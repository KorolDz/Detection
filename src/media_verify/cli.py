import argparse
import json
from pathlib import Path

from filelock import FileLock

from .config import (
    MUSIC_TF_ACTIVE_REPORTS, MUSIC_TF_ACTIVE_ROOT, MUSIC_TF_ACTIVE_SOURCE, PROJECT_ROOT,
    SPEECH_TF_ACTIVE_REPORTS, SPEECH_TF_ACTIVE_ROOT, SPEECH_TF_ACTIVE_VERSION,
)
from .pipeline import analyze_file, validate_speech_input
from .speech_localization import localize_speech
from .storage import list_results, save_result


def run_experiment(args):
    if args.command == "analyze-speech-tf":
        validate_speech_input(args.file)
        from .speech_tf import analyze_file as analyze_keras

        result = analyze_keras(args.file, args.root, device=args.device)
        if args.root.resolve() == SPEECH_TF_ACTIVE_ROOT:
            result["model_version"] = SPEECH_TF_ACTIVE_VERSION
        return {**result, "speech_localization": localize_speech(result["segments"], result["threshold"])}

    from .speech_tf_data import load_manifest

    args.root.mkdir(parents=True, exist_ok=True)
    manifest = args.root / "manifest.json"
    with FileLock(args.root / "experiment.lock", timeout=0):
        if args.command == "train-speech-tf":
            from .speech_tf_training import train

            data = load_manifest(manifest)
            return train(args.root, device=args.device, separate_validation_cohorts="v2" in data["audit"])
        if args.command == "evaluate-speech-tf":
            from .speech_tf_evaluation import evaluate

            return evaluate(args.root, output=args.output, device=args.device)

        from .speech_tf import acquire_encoder, encoder_sha
        from .speech_tf_data import prepare_manifest, rows
        from .speech_tf_training import FeatureCache

        if args.root.resolve() == SPEECH_TF_ACTIVE_ROOT:
            data = load_manifest(manifest)
            sha = encoder_sha(args.root)
        else:
            prepare_manifest(args.root)
            data = load_manifest(manifest)
            sha = acquire_encoder(args.root)["sha256"]
        cache = FeatureCache(args.root, manifest, args.device, sha=sha)
        return {"audit": data["audit"], **cache.materialize(rows(data, "train", "validation"))}


def main() -> None:
    parser = argparse.ArgumentParser(prog="media-verify", description="Локальная проверка речи, музыки и видео")
    commands = parser.add_subparsers(dest="command", required=True)
    analyze = commands.add_parser("analyze", help="Проверить файл и сформировать веб-отчёт")
    analyze.add_argument("file", type=Path)
    analyze.add_argument("--mode", choices=("speech_tf", "music_tf", "video"), default="speech_tf")
    analyze.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    analyze.add_argument("--save", action="store_true", help="Сохранить результат в SQLite")

    speech = commands.add_parser("prepare-speech", help="Подготовить речевые выборки и контроль GOLOS для манифеста MLP")
    speech.add_argument("--existing", type=Path, default=PROJECT_ROOT / "data/custom/manifest.csv")
    speech.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/speech-xlsr")
    speech.add_argument("--source-cache", type=Path, default=PROJECT_ROOT / "data/sources")
    speech.add_argument("--golos-archive", type=Path)
    speech.add_argument("--golos-md5")

    external = commands.add_parser("prepare-speech-external", help="Подготовить локальные контрольные записи для MLP")
    external.add_argument("--downloads", type=Path, default=Path("D:/Downloads"))
    external.add_argument("--output", type=Path, default=PROJECT_ROOT / "data/speech-external")

    for name, description in (
        ("prepare-speech-tf", "Зафиксировать данные и извлечь признаки XLS-R"),
        ("train-speech-tf", "Обучить MLP и выбрать порог на валидации"),
        ("evaluate-speech-tf", "Проверить MLP на отложенных данных"),
        ("analyze-speech-tf", "Проверить речь в аудио или видео сохранённым MLP"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--root", type=Path, default=SPEECH_TF_ACTIVE_ROOT)
        command.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        if name == "analyze-speech-tf":
            command.add_argument("file", type=Path)
        if name == "evaluate-speech-tf":
            command.add_argument("--output", type=Path, default=SPEECH_TF_ACTIVE_REPORTS)
    for name in ("prepare-music-tf", "train-music-tf", "evaluate-music-tf", "analyze-music-tf"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=MUSIC_TF_ACTIVE_ROOT)
        command.add_argument("--device", choices=("auto", "cuda", "cpu"),
                             default="auto" if name == "analyze-music-tf" else "cuda")
        command.add_argument("--source", type=Path, default=MUSIC_TF_ACTIVE_SOURCE)
        if name == "analyze-music-tf":
            command.add_argument("file", type=Path)
        if name == "evaluate-music-tf":
            command.add_argument("--output", type=Path, default=MUSIC_TF_ACTIVE_REPORTS)
            command.add_argument("--stress-per-class", type=int, default=24)
            command.add_argument("--external", action="store_true")
            command.add_argument("--downloads", type=Path, default=Path("D:/Downloads"))
            command.add_argument("--fma", type=Path, default=PROJECT_ROOT.parent)
    commands.add_parser("check-music-gpu", help="Проверить свёртку и градиент TensorFlow на GPU")
    commands.add_parser("history", help="Показать историю анализов")
    args = parser.parse_args()

    try:
        if args.command == "history":
            result = {"history": list_results()}
        elif args.command == "analyze":
            result = analyze_file(args.file, args.mode, device=args.device)
            if args.save:
                result["history_id"] = save_result(result)
        elif args.command == "prepare-speech":
            from .speech_protocol import prepare_speech

            result = prepare_speech(args.existing, args.output, args.source_cache,
                                    golos_archive=args.golos_archive, golos_md5=args.golos_md5)
        elif args.command == "prepare-speech-external":
            from .speech_external_data import local_sources, prepare_external

            dfbench = PROJECT_ROOT / "data/sources/dfbench-speech25"
            sources = [source for source in local_sources(args.downloads, dfbench) if source["id"] != "dfbench"]
            result = {"manifest": str(prepare_external(args.downloads, dfbench, args.output, sources=sources))}
        elif args.command == "check-music-gpu":
            from .music_tf import probe_gpu
            from .music_tf_runtime import container, windows_host

            result = container(["check-music-gpu"], timeout=60) if windows_host() else probe_gpu()
        elif args.command.endswith("-music-tf"):
            result = run_music_experiment(args)
        else:
            result = run_experiment(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


def run_music_experiment(args):
    from .music_tf_runtime import analyze, run_gpu_job, windows_host

    if args.command == "analyze-music-tf":
        return analyze(args.file, args.root, args.device)
    if (args.command == "prepare-music-tf" and args.root.resolve() == MUSIC_TF_ACTIVE_ROOT
            and args.source.resolve() == MUSIC_TF_ACTIVE_SOURCE):
        from .music_tf import read_json

        protocol = args.root / "prepared.json"
        if not protocol.is_file() or any(not (args.root / row["features"]).is_file()
                                        for row in read_json(protocol)["recordings"] if "features" in row):
            raise ValueError("Для подготовки выборок v4 запустите python -m scripts.prepare_music_round4 из корня проекта.")
    if windows_host() and args.device == "cuda":
        return run_gpu_job(args.command, args.root, args.source,
                           getattr(args, "output", None), getattr(args, "downloads", None),
                           getattr(args, "fma", None), getattr(args, "stress_per_class", 0), getattr(args, "external", False))
    if args.command == "prepare-music-tf":
        from .music_tf_training import prepare

        return prepare(args.root, args.source)
    if args.command == "train-music-tf":
        from .music_tf_training import train

        return train(args.root, args.source, args.device)
    from .music_tf_evaluation import evaluate

    return evaluate(args.root, args.source, args.output, args.device, args.stress_per_class,
                    args.downloads if args.external else None, args.fma)


if __name__ == "__main__":
    main()
