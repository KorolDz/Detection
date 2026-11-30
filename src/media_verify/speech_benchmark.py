"""Calibration-only learning, validation selection and frozen speech evaluation."""

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve

from .config import CUSTOM_BUNDLE
from .custom_data import stable_key
from .speech_inference import SpeechEngine, decision, load_matching_calibration, preprocess_identity
from .speech_models import MODEL_IDS, ROOT, digest_file, write_json
from .speech_protocol import duration_bin, protocol_rows, read_protocol


def metrics(rows: list[dict], threshold: float) -> dict:
    if not rows:
        return {"count": 0, "coverage": 0., "accuracy": None}
    labels = np.array([row["source"]["label"] == "fake" for row in rows], dtype=bool)
    finite = np.array([row["raw_score"] is not None for row in rows])
    scores = np.array([row["raw_score"] if row["raw_score"] is not None else 0. for row in rows])
    if not np.isfinite(scores).all():
        raise ValueError("Нечисловые баллы нельзя включать в метрики")
    positive = finite & (scores >= threshold)
    negative = finite & ~positive
    tn, fp = int(np.sum(~labels & negative)), int(np.sum(~labels & positive))
    fn, tp = int(np.sum(labels & negative)), int(np.sum(labels & positive))
    ur, uf = int(np.sum(~labels & ~finite)), int(np.sum(labels & ~finite))
    real, fake = int(np.sum(~labels)), int(np.sum(labels))
    correct, count = tn + tp, len(rows)
    accuracy = correct / count
    z = 1.959963984540054
    center = (accuracy + z*z/(2*count)) / (1+z*z/count)
    radius = z*np.sqrt(accuracy*(1-accuracy)/count + z*z/(4*count*count))/(1+z*z/count)
    result = {"count": count, "scored_count": int(finite.sum()), "coverage": float(finite.mean()),
        "accuracy": accuracy, "accuracy_ci95_wilson": [center-radius, center+radius],
        "balanced_accuracy": ((tn / real) + (tp / fake))/2 if real and fake else None,
        "macro_f1": ((2*tp/(2*tp+fp+fn+uf) if 2*tp+fp+fn+uf else 0.) +
                     (2*tn/(2*tn+fn+fp+ur) if 2*tn+fn+fp+ur else 0.))/2 if real and fake else None,
        "fpr": fp / (tn+fp) if tn+fp else None, "fake_recall": tp/fake if fake else None,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp, "unknown_real": ur, "unknown_fake": uf},
        "auroc": None, "eer": None, "ranking_metrics_scope": "scored recordings only"}
    if len(set(labels[finite])) == 2:
        result["auroc"] = float(roc_auc_score(labels[finite], scores[finite]))
        fpr, tpr, _ = roc_curve(labels[finite], scores[finite], drop_intermediate=False)
        difference = fpr - (1-tpr)
        crossing = np.flatnonzero(difference >= 0)[0]
        if crossing == 0:
            result["eer"] = float(fpr[0])
        else:
            fraction = -difference[crossing-1] / (difference[crossing]-difference[crossing-1])
            result["eer"] = float(fpr[crossing-1] + fraction*(fpr[crossing]-fpr[crossing-1]))
    elapsed = [row["elapsed_seconds"] for row in rows if "elapsed_seconds" in row]
    if elapsed:
        result["latency_seconds"] = {"median": median(elapsed), "p95": float(np.quantile(elapsed, .95)), "total": sum(elapsed)}
    return result


def choose_threshold(rows: list[dict]) -> tuple[float, dict]:
    values = sorted({float(row["raw_score"]) for row in rows if row["raw_score"] is not None})
    if not values:
        raise ValueError("На валидации нет пригодной речи")
    candidates = [*values, float(np.nextafter(values[-1], np.inf))]
    candidates = [(value, metrics(rows, value)) for value in candidates]
    if any(item["balanced_accuracy"] is None for _, item in candidates):
        raise ValueError("Калибровка требует оба класса")
    return max(candidates, key=lambda pair: (pair[1]["balanced_accuracy"], -(pair[1]["fpr"] or 0.), pair[0]))


def fit_platt(rows: list[dict]) -> dict:
    scored = [row for row in rows if row["raw_score"] is not None]
    x = np.array([row["raw_score"] for row in scored], dtype=float)
    y = np.array([row["source"]["label"] == "fake" for row in scored], dtype=float)
    if len(set(y)) != 2 or not np.isfinite(x).all():
        raise ValueError("Для калибровки нужны конечные баллы обоих классов")
    mean, scale = float(x.mean()), max(float(x.std()), 1e-8)
    normalized = (x-mean)/scale

    def objective(parameters):
        slope, intercept = parameters
        logits = slope*normalized + intercept
        residual = expit(logits)-y
        loss = np.mean(np.logaddexp(0., logits)-y*logits) + 1e-4*slope*slope
        gradient = np.array([np.mean(residual*normalized) + 2e-4*slope, np.mean(residual)])
        return loss, gradient

    fit = minimize(objective, [1., 0.], jac=True, method="L-BFGS-B", bounds=[(0., None), (None, None)])
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError(f"Калибровка не сошлась: {fit.message}")
    slope, intercept = float(fit.x[0]/scale), float(fit.x[1]-fit.x[0]*mean/scale)
    threshold, report = choose_threshold(rows)
    return {"slope": slope, "intercept": intercept, "raw_threshold": threshold,
            "threshold_policy": "max_ru_validation_balanced_accuracy_then_lower_fpr",
            "validation": report, "fit_count": len(scored), "validation_count": len(rows)}


class BaselineEngine:
    def __init__(self, device: str):
        from .custom_model import load_bundle
        self.model, self.calibration, identity = load_bundle(CUSTOM_BUNDLE, device=device)
        self.bundle = type("BaselineIdentity", (), {"model_id": "baseline_cnn", "model_sha256": identity})()
        self.specification = {"baseline": "current_CNN_original_file_aggregation", "version": 1,
                              "model_code_sha256": digest_file(Path(__file__).with_name("custom_model.py")),
                              "benchmark_code_sha256": digest_file(Path(__file__))}
        self.preprocess_sha256 = hashlib.sha256(json.dumps(self.specification, sort_keys=True).encode()).hexdigest()

    def score(self, samples: np.ndarray) -> dict:
        from .custom_model import custom_decision, waveform_scores
        rows = waveform_scores(self.model, samples)
        scores = [row["raw_score"] for row in rows if row["raw_score"] is not None]
        raw = custom_decision(max(scores), median(scores), len(samples)/16000, self.calibration)[0] if scores else None
        return {"raw_score": raw, "status": "ok" if scores else "insufficient_audio", "segments": rows}

    def close(self):
        import gc
        import torch
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _engine(model_id: str, root: Path, device: str):
    return BaselineEngine(device) if model_id == "baseline_cnn" else SpeechEngine(model_id, root=root, device=device)


def _score_rows(engine, rows: list[dict], manifest: Path, output: Path, *, transform: str = "original") -> list[dict]:
    fingerprint = {"model_sha256": engine.bundle.model_sha256, "preprocess_sha256": engine.preprocess_sha256,
                   "manifest_sha256": digest_file(manifest), "transform": transform,
                   "benchmark_code_sha256": digest_file(Path(__file__))}
    cache_key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    cache = output / "scores" / engine.bundle.model_id / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    scored = []
    for index, row in enumerate(rows):
        path = cache / f"{row['sha256']}.json"
        if path.is_file():
            prediction = json.loads(path.read_text(encoding="utf-8"))
        else:
            samples = np.load(manifest.parent / row["path"], allow_pickle=False).astype(np.float32)/32768
            if transform != "original":
                samples = transform_audio(samples, transform, row["sha256"])
            start = time.perf_counter()
            prediction = engine.score(samples)
            prediction["elapsed_seconds"] = time.perf_counter()-start
            prediction["identity"] = fingerprint
            write_json(path, prediction)
        if prediction.get("identity") != fingerprint:
            raise ValueError("Кэш оценок относится к другой модели или протоколу")
        scored.append({**row, **prediction})
        if (index+1) % 100 == 0:
            print(f"{engine.bundle.model_id}/{transform}: {index+1}/{len(rows)}", flush=True)
    return scored


def calibrate_speech(manifest: Path, *, root: Path = ROOT, device: str = "auto", output: Path) -> dict:
    protocol = read_protocol(manifest)
    identity = digest_file(manifest)
    freeze = json.loads((manifest.parent / "freeze.json").read_text(encoding="utf-8"))
    if freeze["manifest_sha256"] != identity:
        raise ValueError("Зафиксированный манифест изменён")
    calibrations = {}
    for key in (*MODEL_IDS, "baseline_cnn"):
        engine = _engine(key, root, device)
        try:
            rows = _score_rows(engine, protocol_rows(protocol, "validation"), manifest, output)
            calibration = {"version": 1, "model_id": key, "model_sha256": engine.bundle.model_sha256,
                "preprocess_sha256": engine.preprocess_sha256, "preprocessing": engine.specification,
                "manifest_sha256": identity, **fit_platt(rows)}
            write_json(root / key / "calibration.json", calibration)
            calibrations[key] = calibration
        finally:
            engine.close()
    winner = max(MODEL_IDS, key=lambda key: (calibrations[key]["validation"]["balanced_accuracy"],
                   -(calibrations[key]["validation"]["fpr"] or 0.), key == "tcm_add"))
    selection = {"version": 1, "model_id": winner, "manifest_sha256": identity,
                 "model_sha256": calibrations[winner]["model_sha256"],
                 "preprocess_sha256": calibrations[winner]["preprocess_sha256"],
                 "calibration_sha256": digest_file(root / winner / "calibration.json"),
                 "selection_partition": "validation", "test_used_for_selection": False,
                 "candidates": {key: {"model_sha256": value["model_sha256"],
                    "calibration_sha256": digest_file(root / key / "calibration.json"),
                    "validation": value["validation"]} for key, value in calibrations.items()}}
    write_json(root / "selection.json", selection)
    write_json(output / "validation.json", selection)
    return selection


def transform_audio(samples: np.ndarray, transform: str, identity: str) -> np.ndarray:
    if transform in {"mp3", "aac", "opus"}:
        from .custom_augmentation import reencode_audio
        return reencode_audio(samples, transform)
    if transform == "telephone_8khz":
        from scipy.signal import resample_poly
        return resample_poly(resample_poly(samples, 1, 2), 2, 1)[:len(samples)].astype(np.float32)
    if transform == "noise_20db":
        rng = np.random.default_rng(stable_key(identity))
        noise = rng.standard_normal(len(samples))
        noise *= np.sqrt(np.mean(samples.astype(float)**2) / (100*np.mean(noise**2)))
        return (samples+noise).astype(np.float32)
    raise ValueError("Неизвестное преобразование речи")


def grouped_metrics(rows: list[dict], threshold: float, field) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[str(field(row))].append(row)
    return {name: metrics(group, threshold) for name, group in sorted(groups.items())}


def golos_metrics(rows: list[dict], threshold: float) -> dict:
    def summary(group):
        measured = metrics(group, threshold)
        return {key: measured[key] for key in ("count", "scored_count", "coverage", "fpr", "confusion")}
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['source']['condition']}/{duration_bin(row['duration_seconds'])}"].append(row)
    return {"overall": summary(rows), "groups": {key: summary(group) for key, group in sorted(groups.items())},
            "speaker_disjoint": False, "included_in_main_accuracy": False}


def benchmark_speech(manifest: Path, *, root: Path = ROOT, device: str = "auto", output: Path) -> dict:
    protocol = read_protocol(manifest)
    identity = digest_file(manifest)
    selection_path = root / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["manifest_sha256"] != identity or selection.get("test_used_for_selection") is not False:
        raise ValueError("Выбор модели не привязан к зафиксированному протоколу")
    selection_sha = digest_file(selection_path)
    report = {"version": 1, "manifest_sha256": identity, "selection_sha256": selection_sha,
              "winner": selection["model_id"], "target_accuracy": .75, "models": {},
              "limitations": protocol["limitations"], "metadata_coverage": protocol["metadata_coverage"]}
    test = protocol_rows(protocol, "ru_test")
    stress = [row for label in ("real", "fake") for row in sorted(
        (r for r in test if r["source"]["label"] == label), key=lambda r: stable_key(r["sha256"]))[:50]]
    report["stress_recording_sha256"] = [row["sha256"] for row in stress]
    for key in (*MODEL_IDS, "baseline_cnn"):
        engine = _engine(key, root, device)
        try:
            path = root / key / "calibration.json"
            expected = selection["candidates"][key]
            if digest_file(path) != expected["calibration_sha256"] or engine.bundle.model_sha256 != expected["model_sha256"]:
                raise ValueError("Веса или калибровка изменились после выбора победителя")
            calibration, cal_sha = load_matching_calibration(path, model_id=key,
                model_sha256=engine.bundle.model_sha256, preprocess_sha256=engine.preprocess_sha256)
            if calibration is None or calibration["manifest_sha256"] != identity:
                raise ValueError("Нет совместимой калибровки для теста")
            threshold = calibration["raw_threshold"]
            partitions = {part: _score_rows(engine, protocol_rows(protocol, part), manifest, output)
                          for part in ("ru_test", "en_control", "golos_control")}
            ru = partitions["ru_test"]
            model_report = {"model_sha256": engine.bundle.model_sha256, "calibration_sha256": cal_sha,
                "preprocess_sha256": engine.preprocess_sha256, "raw_threshold": threshold,
                "ru_test": metrics(ru, threshold), "en_control": metrics(partitions["en_control"], threshold),
                "golos_control": golos_metrics(partitions["golos_control"], threshold),
                "by_source": grouped_metrics(ru, threshold, lambda r: r["source"]["name"]),
                "by_duration": grouped_metrics(ru, threshold, lambda r: duration_bin(r["duration_seconds"]) or "other"),
                "stress": {}}
            clean = {row["sha256"]: row for row in ru}
            model_report["stress"]["original"] = metrics([clean[row["sha256"]] for row in stress], threshold)
            for variant in ("mp3", "aac", "opus", "telephone_8khz", "noise_20db"):
                rows = _score_rows(engine, stress, manifest, output, transform=variant)
                model_report["stress"][variant] = metrics(rows, threshold)
            report["models"][key] = model_report
            write_json(output / "benchmark-progress.json", report)
        finally:
            engine.close()
    if digest_file(selection_path) != selection_sha:
        raise ValueError("Победитель изменён во время теста")
    main = report["models"][report["winner"]]["ru_test"]
    report["acceptance"] = {"correct": main["confusion"]["tn"]+main["confusion"]["tp"], "total": main["count"],
        "required_correct": 450, "meets_75_percent": main["count"] == 600 and main["accuracy"] >= .75,
        "test_threshold_tuning": False}
    write_json(output / "benchmark.json", report)
    return report
