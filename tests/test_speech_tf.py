import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from filelock import FileLock

from media_verify import cli, speech_tf, speech_tf_evaluation as evaluation
from media_verify import speech_tf_training as training
from media_verify.speech_tf_data import freeze_rows, read_samples, rows
from media_verify.speech_tf_evaluation import diagnostic_sample, summarize_scores
from media_verify.speech_tf_training import fit_threshold, training_variants


def _candidate(identity, partition, *, label="real", language="ru", corpus="dataset", pcm=None,
               speaker=None, original=None, text=None):
    source = {"id": f"{corpus}/{language}/{label}", "language": language, "label": label, "corpus": corpus,
              "name": corpus, "generator": corpus if label == "fake" else None}
    recording = {"id": identity, "source_id": source["id"], "pcm_sha256": pcm or identity,
                 "original_id": original, "speaker_id": speaker, "text_sha256": text, "duration_seconds": 4.}
    return recording, source, partition


def _score(language, label, value):
    return {"source": {"language": language, "label": label}, "raw_score": value}


def test_feature_cache_reuses_saved_compatible_identity(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(training, "extraction_device", lambda requested: requested)
    monkeypatch.setattr(training, "extraction_identity", lambda sha, device: {"encoder": sha, "device": device})
    current = training.FeatureCache(tmp_path, manifest, "cpu", sha="encoder")
    previous = {**current.identity, "cache_code_sha256": training.PREVIOUS_CACHE_CODE_SHA256,
                "augmentation_code_sha256": {**current.identity["augmentation_code_sha256"],
                                             "custom_augmentation.py": training.PREVIOUS_AUGMENTATION_SHA256}}
    training.write_json(tmp_path / "bundle/selection.json", {"feature_cache_identity": previous})
    reused = training.FeatureCache(tmp_path, manifest, "cpu", sha="encoder")
    assert reused.identity == previous
    assert reused.directory.name == training.identity_hash(previous)
    assert training.FeatureCache(tmp_path, manifest, "cpu", sha="other").identity != previous


def test_protocol_excludes_known_leakage_and_conflicting_labels():
    dataset = freeze_rows([
        _candidate("train-pcm", "train", pcm="same"),
        _candidate("test", "test", pcm="same", speaker="alice", original="prompt", text="words"),
        _candidate("train-speaker", "train", speaker="alice"),
        _candidate("dev-original", "validation", original="prompt"),
        _candidate("dev-text", "validation", text="words"),
        _candidate("holdout-copy", "test", pcm="same"),
        _candidate("valid", "train", speaker="alice", corpus="other"),
        _candidate("unknown", "validation"),
        _candidate("real-conflict", "diagnostic", pcm="conflict"),
        _candidate("fake-conflict", "diagnostic", pcm="conflict", label="fake"),
    ])
    assert [row["id"] for row in rows(dataset, "train", "validation", "test", "diagnostic")] == ["test", "valid", "unknown"]
    assert dataset["audit"]["exclusions_by_reason"] == {
        "train/pcm_sha256": 1, "train/speaker_id": 1, "validation/original_id": 1,
        "validation/text_sha256": 1, "test/duplicate_pcm_within_partition": 1, "diagnostic/conflicting_labels": 2}
    assert dataset["audit"]["missing_metadata"]["validation/speaker_id"] == 1


def test_bilingual_threshold_keeps_tied_scores_and_refusals_in_recall():
    scored = [_score(language, "real", -1.) for language in ("ru", "en") for _ in range(19)]
    scored.extend([_score("ru", "real", 1.), _score("en", "real", 0.),
                   _score("ru", "real", None), _score("ru", "fake", 1.), _score("ru", "fake", None),
                   _score("en", "fake", 1.), _score("en", "fake", 0.)])
    result = fit_threshold(scored)
    assert result["threshold"] == 0.
    assert result["mean_fake_recall"] == .75
    assert result["by_language"]["ru"]["fpr"] == .05
    assert result["by_language"]["en"]["fpr"] == .05
    assert result["by_language"]["ru"]["coverage"] == 21 / 23
    scored.append(_score("en", "real", 0.))
    result = fit_threshold(scored)
    assert result["threshold"] == 1.
    assert result["mean_fake_recall"] == .50


def test_all_tied_requires_threshold_above_all_scores():
    scored = [_score(language, label, .5) for language in ("ru", "en") for label in ("real", "fake")]
    result = fit_threshold(scored)
    assert result["threshold"] > .5
    assert (result["mean_fpr"], result["mean_fake_recall"]) == (0., 0.)
    with pytest.raises(ValueError, match="en"):
        fit_threshold(scored[:2])


def test_sample_loading_checks_pcm_and_float_cache(tmp_path):
    pcm = np.array([-32768, 32767], dtype="<i2")
    path = tmp_path / "voice.npy"
    np.save(path, pcm)
    row = {"path": "voice.npy", "duration_seconds": 2 / 16000, "pcm_sha256": hashlib.sha256(pcm.tobytes()).hexdigest()}
    np.testing.assert_array_equal(read_samples(tmp_path / "manifest.json", row), [-1., 32767 / 32768])
    np.save(path, pcm[::-1])
    with pytest.raises(ValueError, match="SHA-256"):
        read_samples(tmp_path / "manifest.json", row)
    audio = np.array([.23, -.18], dtype="<f4")
    np.save(path, audio)
    row["npy_sha256"] = speech_tf.digest_file(path)
    np.testing.assert_array_equal(read_samples(tmp_path / "manifest.json", row), audio)


def test_window_gate_reuses_voiced_windows_and_keeps_refusals(monkeypatch):
    monkeypatch.setattr("media_verify.speech_inference.speech_intervals", lambda samples: [(0, len(samples))])
    windows, refused = speech_tf.windows_for(np.ones(15999, dtype=np.float32))
    assert windows == []
    assert refused["status"] == "insufficient_audio"
    windows, accepted = speech_tf.windows_for(np.ones(16000, dtype=np.float32))
    assert windows[0].shape == (64600,)
    assert accepted["segments"][0]["end_seconds"] == 1.
    monkeypatch.setattr("media_verify.speech_inference.speech_intervals", lambda samples: [])
    assert speech_tf.windows_for(np.zeros(32000, dtype=np.float32))[1]["raw_score"] is None


def test_training_augmentation_dependency_excludes_language_and_label():
    cases = [{"id": str(i)} for i in range(100)]
    extra = [variant for row in cases for variant in training_variants(row)[1:]]
    assert set(extra) == {"telephone_8khz", "noise_20db", "opus"}
    assert [training_variants(dict(row, source={"label": "fake", "language": "en"})) for row in cases] == [
        training_variants(dict(row, source={"label": "real", "language": "ru"})) for row in cases]


def test_diagnostics_are_reproducible_and_real_only_has_no_accuracy():
    candidates = [_candidate(f"real{i}", "diagnostic", language="und") for i in range(120)]
    scored = [{**row, "raw_score": -1.0} for row in rows(freeze_rows(candidates), "diagnostic")]
    sample = diagnostic_sample(scored)
    assert len(sample) == 100
    assert sample == diagnostic_sample(list(reversed(scored)))
    report = summarize_scores(sample, 0.)["diagnostic"]["overall"]
    assert report["accuracy"] is None
    assert report["fpr"] == 0.


def test_keras_restore_and_reject_incompatible_metadata(tmp_path, monkeypatch):
    tf = pytest.importorskip("tensorflow")
    model = tf.keras.Sequential([tf.keras.Input((speech_tf.FEATURE_COUNT,)), tf.keras.layers.Dense(1)])
    inputs = np.ones((2, speech_tf.FEATURE_COUNT), dtype=np.float32)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    path = bundle / "mlp.keras"
    model.save(path)
    extraction = {"encoder_sha256": "encoder", "precision": "fp32"}
    selection = {"version": 1, "model": "mlp", "model_sha256": speech_tf.digest_file(path),
                 "threshold": 1., "extraction": extraction}
    speech_tf.write_json(bundle / "selection.json", selection)
    monkeypatch.setattr(speech_tf, "encoder_sha", lambda root: "encoder")
    monkeypatch.setattr(speech_tf, "extraction_identity", lambda sha, device: extraction)
    _, _, restored = speech_tf.load_bundle(tmp_path, "cpu")
    np.testing.assert_allclose(speech_tf.window_logits(model, inputs), speech_tf.window_logits(restored, inputs))
    with path.open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="Контрольная сумма модели"):
        speech_tf.load_bundle(tmp_path, "cpu")


@pytest.mark.parametrize("explicit_root", [False, True])
def test_cli_uses_active_or_explicit_tensorflow_root(tmp_path, monkeypatch, capsys, explicit_root):
    path = tmp_path / "voice.MP4"
    args = ["media-verify", "analyze-speech-tf", str(path)]
    if explicit_root:
        args += ["--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(speech_tf, "analyze_file", lambda file, root, device: {
        "file": file.name, "root": root.name, "threshold": 1.0, "segments": [],
    })
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert (result["file"], result["root"]) == (path.name, tmp_path.name if explicit_root else "speech-tf-v2")
    assert result.get("model_version") == (None if explicit_root else "v2")
    assert result["speech_localization"]["status"] == "insufficient_speech"


@pytest.mark.parametrize("command", ["analyze", "analyze-speech-tf"])
@pytest.mark.parametrize("filename", ["voice.flac", "voice.m4a", "voice.webm", "voice"])
def test_speech_cli_rejects_unsupported_extensions(tmp_path, monkeypatch, capsys, command, filename):
    path = tmp_path / filename
    path.touch()
    monkeypatch.setattr(sys, "argv", ["media-verify", command, str(path)])
    monkeypatch.setattr(speech_tf, "analyze_file", lambda *_args, **_kwargs: pytest.fail("Запущена речевая модель"))

    with pytest.raises(SystemExit) as failure:
        cli.main()

    assert failure.value.code == 2
    assert "только WAV, MP3, MP4, AVI, MOV" in capsys.readouterr().err


def test_train_cli_uses_v2_cohorts_from_manifest(tmp_path, monkeypatch, capsys):
    from media_verify import speech_tf_data, speech_tf_training

    monkeypatch.setattr(speech_tf_data, "load_manifest", lambda path: {"audit": {"v2": {}}})
    monkeypatch.setattr(speech_tf_training, "train", lambda root, *, device, separate_validation_cohorts: {
        "root": str(root), "device": device, "separate_validation_cohorts": separate_validation_cohorts,
    })
    monkeypatch.setattr(sys, "argv", ["media-verify", "train-speech-tf", "--root", str(tmp_path), "--device", "cuda"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"root": str(tmp_path), "device": "cuda",
                                                "separate_validation_cohorts": True}


def test_cli_refuses_concurrent_experiment_write(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["media-verify", "train-speech-tf", "--root", str(tmp_path)])
    with FileLock(tmp_path / "experiment.lock"), pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2
    assert "experiment.lock" in capsys.readouterr().err


def test_evaluation_freezes_mlp_threshold_before_holdout(tmp_path, monkeypatch):
    candidates = [_candidate(f"{partition}/{language}/{label}", partition, language=language, label=label)
                  for partition in ("validation", "test") for language in ("ru", "en") for label in ("real", "fake")]
    candidates.append(_candidate("external", "external"))
    data = freeze_rows(candidates)
    root, output = tmp_path / "experiment", tmp_path / "reports"
    bundle = root / "bundle"
    bundle.mkdir(parents=True)
    selection = {"threshold": 1., "model": "mlp", "model_sha256": "model", "extraction": {},
                 "target_fpr": .05, "detects_synthesis_at_target": True}
    def scored(items):
        return [{**item, "raw_score": 1. if item["source"]["label"] == "fake" else -1.} for item in items]

    calibration = {**fit_threshold(scored(rows(data, "validation"))), "model_sha256": "model"}
    speech_tf.write_json(bundle / "validation.json", {"candidates": {"mlp": calibration}})
    selection["validation_sha256"] = speech_tf.digest_file(bundle / "validation.json")
    speech_tf.write_json(bundle / "selection.json", selection)

    def require_frozen_mlp(items):
        assert all(row["partition"] != "validation" for row in items)
        assert (output / "evaluation.freeze.json").is_file()

    monkeypatch.setattr(evaluation, "load_manifest", lambda manifest: data)
    monkeypatch.setattr(evaluation, "load_bundle", lambda *args, **kwargs: (selection, {}, None))
    monkeypatch.setattr(evaluation, "FeatureCache", lambda *args: SimpleNamespace(
        device="cpu", manifest_sha="manifest", materialize=require_frozen_mlp))
    monkeypatch.setattr(evaluation, "ScoredFeatures", lambda cache, items: SimpleNamespace(score=lambda model: scored(items)))
    result = evaluation.evaluate(root, output=output, device="cpu")
    assert result["test"]["accuracy"] == 1.
    report = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
    assert set(report["models"]) == {"mlp"}
    freeze_path = output / "evaluation.freeze.json"
    tampered = json.loads(freeze_path.read_text(encoding="utf-8"))
    tampered["threshold"] = 0.
    speech_tf.write_json(freeze_path, tampered)
    with pytest.raises(ValueError, match="Порог или состав теста изменились"):
        evaluation.evaluate(root, output=output, device="cpu")


def test_cli_defaults_to_speech_tf_and_preserves_device(tmp_path, monkeypatch, capsys):
    path = tmp_path / "voice.wav"
    monkeypatch.setattr(sys, "argv", ["media-verify", "analyze", str(path), "--device", "cpu"])
    monkeypatch.setattr(cli, "analyze_file", lambda file, mode, *, device: {"mode": mode, "device": device})
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"mode": "speech_tf", "device": "cpu"}
