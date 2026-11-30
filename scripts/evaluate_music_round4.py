"""Compare the frozen v3 and v4 bundles on the same external and instrumental files."""

import argparse
import json
from pathlib import Path

import numpy as np
from filelock import FileLock

from media_verify import music_tf as music
from media_verify.music_tf_evaluation import score, summarize
from media_verify.music_tf_training import provenance, waveform


def check_holdouts(recordings, *holdouts):
    local = {row[key] for row in recordings for key in ("pcm16_sha256", "original_pcm16_sha256", "track_id")
             if row.get(key)}
    for rows in holdouts:
        for row in rows:
            if any(row.get(key) in local for key in ("pcm16_sha256", "original_pcm16_sha256", "track_id")):
                raise ValueError(f"Пересечение в зафиксированной проверке: {row['track_id']}")


def evaluate(device, include_v3=False):
    root = music.ROOT.with_name("music-tf-v4")
    source = music.SOURCE.with_name("music-expanded-v4")
    output = music.REPORTS.with_name("music-tf-v4")
    external = music.REPORTS / "external"
    sample = external / "sample.json"
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / "holdouts.lock", timeout=0):
        frozen = music.read_json(root / "prepared.json")
        if music.file_hash(sample) != frozen["audit"]["artifactbench_sample_sha256"]:
            raise ValueError("Изменился список внешнего теста ArtifactBench и FMA")
        controls = [row for row in frozen["excluded"] if row["reason"] == "instrumental_holdout"]
        artifacts = music.read_json(sample)["recordings"]
        check_holdouts(frozen["recordings"], controls, artifacts)
        tf, target, actual, device_name = music.tensorflow(device)
        results = {}
        for version in (("v3", "v4") if include_v3 else ("v4",)):
            model_root = root.with_name(f"music-tf-{version}")
            protocol = model_root / "prepared.json"
            selection, model = music.load_bundle(model_root, tf, target)
            model_source = source.with_name(f"music-expanded-{version}")
            if (music.file_hash(protocol) != selection["prepared_sha256"]
                    or music.read_json(protocol)["identity"] != provenance(model_source)):
                raise ValueError(f"Изменился протокол {version}")
            if actual == "cuda" and "GPU:0" not in model.weights[0].handle.device:
                raise music.MusicDeviceError(f"Веса {version} размещены вне GPU")
            print(f"{version}: отложенные GuitarSet и MAESTRO", flush=True)
            instrumental = score(tf, target, selection, model, controls, lambda row: waveform(source, row))
            print(f"{version}: ArtifactBench и FMA", flush=True)
            artifactbench = score(tf, target, selection, model, artifacts,
                                  lambda row: np.load(external / row["path"], mmap_mode="r", allow_pickle=False))
            results[version] = {"threshold": selection["threshold"], "model_sha256": selection["model_sha256"],
                                **{name: {**summarize(rows, selection["threshold"], selection["operational"]),
                                          "predictions": rows}
                                   for name, rows in (("instrumental", instrumental), ("artifactbench", artifactbench))}}
        report = {"device": actual, "device_name": device_name, "external_sample_sha256": music.file_hash(sample),
                  "models": results}
        music.write_json(output / ("holdouts.json" if include_v3 else "holdouts-v4.json"), report)
        return {version: {key: values[key]["overall"] for key in ("instrumental", "artifactbench")}
                for version, values in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--include-v3", action="store_true", help="Сравнить с v3, если её комплект доступен")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.device, args.include_v3), ensure_ascii=False, indent=2))
