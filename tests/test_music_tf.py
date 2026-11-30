import csv
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from media_verify import music_tf as music
from media_verify import music_tf_runtime as runtime
from media_verify.media import AudioData, MediaError
from media_verify import music_tf_external as external
from media_verify.music_tf_evaluation import summarize
from media_verify.music_tf_external import artifact_ids, artist_key
from media_verify.music_tf_training import audit_rows, build_model, fit_threshold, pcm_hash
from scripts import download_music_tests as download


def test_windows_anchor_tail_and_reject_silence():
    assert music.window_starts(music.WINDOW - 1) == []
    assert music.window_starts(music.WINDOW) == [0]
    assert music.window_starts(music.WINDOW + music.HOP) == [0, music.HOP]
    assert music.window_starts(music.WINDOW + music.HOP + 1) == [0, music.HOP, music.HOP + 1]
    silent = np.zeros(music.WINDOW, dtype=np.int16)
    assert music.spectral_features(silent) is None
    wave = (np.sin(np.arange(music.WINDOW) * .067) * 9000).astype(np.int16)
    assert pcm_hash(wave) == pcm_hash(music.normalized(wave))
    assert music.spectral_features(wave).shape == music.SHAPE


def test_tied_scores_abstentions_and_source_metrics():
    rows = [{"label": "real", "raw_score": value, "source": "FMA", "duration_seconds": 20}
            for value in [0.] * 18 + [1., 1., None]]
    rows += [{"label": "fake", "raw_score": value, "source": "Echoes:brev", "duration_seconds": 20}
             for value in [1., 2., None]]
    fit = fit_threshold(rows)
    assert fit["threshold"] == 2 and fit["fpr"] == 0
    assert fit["recall"] == 1 / 3
    assert music.verdict(2, 2) == "suspected_fake"
    assert summarize(rows, 2)["by_generator"]["brev"]["recall"] == 1 / 3
    unavailable = summarize(rows, 2, operational=False)["overall"]
    assert unavailable["coverage"] == 0 and unavailable["accuracy"] == 0 and unavailable["fpr"] is None
    assert fit_threshold(rows[:-2])["recall"] == 0


def test_audit_groups_and_cross_split_pcm(tmp_path):
    wave = np.zeros(3, dtype=np.int16)
    np.save(tmp_path / "a.npy", wave)
    np.save(tmp_path / "b.npy", wave)
    rows = [
        dict(path="a.npy", label="real", domain="music", split="train", group="artist", source="FMA"),
        dict(path="b.npy", label="real", domain="music", split="test", group="artist", source="FMA"),
    ]

    def write():
        with (tmp_path / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    write()
    with pytest.raises(ValueError, match="нескольких выборках"):
        audit_rows(tmp_path)
    rows[1]["group"] = "different"
    write()
    selected, excluded = audit_rows(tmp_path)
    assert selected[0]["split"] == "test"
    assert excluded[0]["reason"] == "duplicate_pcm" and excluded[0]["split"] == "train"


def test_cuda_routing_and_cpu_fallback_stops_before_audio(monkeypatch, tmp_path):
    path = tmp_path / "track.mp3"
    path.touch()
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle/selection.json").touch()
    monkeypatch.setattr(runtime, "windows_host", lambda: True)
    calls = []

    def launch(*args, **kwargs):
        calls.append(args[0])
        raise ValueError("Docker недоступен")

    monkeypatch.setattr(runtime, "container", launch)
    monkeypatch.setattr(music, "analyze", lambda path, root, device: device)
    assert runtime.analyze(path, tmp_path, "cpu") == "cpu"
    assert not calls
    assert runtime.analyze(path, tmp_path, "auto") == "cpu"
    assert calls == [["check-music-gpu"]]
    with pytest.raises(ValueError, match="Docker недоступен"):
        runtime.analyze(path, tmp_path, "cuda")

    def corrupt(command, *_args, **_kwargs):
        if command == ["check-music-gpu"]:
            return {"device": "cuda"}
        raise MediaError("Не удалось декодировать файл")

    monkeypatch.setattr(runtime, "container", corrupt)
    with pytest.raises(MediaError, match="декодировать"):
        runtime.analyze(path, tmp_path, "auto")


def test_music_cli_and_web_use_v4_by_default(monkeypatch, capsys):
    from media_verify import cli, pipeline

    def analyze(path, root, device):
        return {"file": path.name, "version": root.name, "device": device}

    monkeypatch.setattr(runtime, "analyze", analyze)
    expected = {"file": "track.wav", "version": "music-tf-v4", "device": "cpu"}
    assert pipeline.analyze_file("track.wav", "music_tf", device="cpu") == expected
    monkeypatch.setattr("sys.argv", ["media-verify", "analyze-music-tf", "track.wav", "--device", "cpu"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == expected
    monkeypatch.setattr("sys.argv", ["media-verify", "analyze-music-tf", "track.wav", "--root", "custom", "--device", "cpu"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == {**expected, "version": "custom"}


def test_active_preparation_requires_the_frozen_v4_protocol(monkeypatch, tmp_path):
    from media_verify import cli

    root, source = tmp_path / "music-tf-v4", tmp_path / "music-expanded-v4"
    monkeypatch.setattr(cli, "MUSIC_TF_ACTIVE_ROOT", root)
    monkeypatch.setattr(cli, "MUSIC_TF_ACTIVE_SOURCE", source)
    args = SimpleNamespace(command="prepare-music-tf", root=root, source=source, device="cpu")
    with pytest.raises(ValueError, match="scripts.prepare_music_round4"):
        cli.run_music_experiment(args)


def test_cuda_job_keeps_v4_pcm_and_parent_cache_mounted(monkeypatch, tmp_path):
    for folder in ("music-expanded-v4", "music-expanded", "music-expanded-v3", "music-tf-v3"):
        (tmp_path / folder).mkdir()
    monkeypatch.setattr(runtime, "container", lambda args, mounts, **_: (args, mounts))
    args, mounts = runtime.run_gpu_job("evaluate-music-tf", tmp_path / "music-tf-v4", tmp_path / "music-expanded-v4",
                                       tmp_path / "reports", None, None, 0, False)
    assert [args[args.index(flag) + 1] for flag in ("--source", "--root", "--output")] == [
        "/app/data/_music_source", "/app/data/_music_root", "/app/reports/music-tf",
    ]
    assert any(entry.endswith("target=/app/data/music-expanded,readonly") for entry in mounts)
    assert any(entry.endswith("target=/app/data/music-tf-v3,readonly") for entry in mounts)


def test_portable_keras_roundtrip_and_weight_hash(tmp_path):
    tf = pytest.importorskip("tensorflow")
    rng = np.random.default_rng(42)
    cube = rng.random((3, *music.SHAPE), dtype=np.float32)
    train = music.model_inputs(cube, "logistic")
    with tf.device("/CPU:0"):
        model = build_model(tf, "logistic", train)
        model.train_on_batch(train, np.array([[0.], [0.], [1.]], dtype=np.float32))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    path = bundle / "model.keras"
    model.save(path)
    music.write_json(bundle / "selection.json", {"version": 1, "model": "logistic", "threshold": 0.,
                                                 "preprocessing": music.FEATURE_SPEC, "model_sha256": music.file_hash(path)})
    _, loaded = music.load_bundle(tmp_path, tf, "/CPU:0")
    np.testing.assert_allclose(music.predict(tf, "/CPU:0", model, cube, "logistic"),
                               music.predict(tf, "/CPU:0", loaded, cube, "logistic"))
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="контрольная сумма"):
        music.verify_bundle(tmp_path)


def test_artifact_ids_are_qualified_and_artists_normalized():
    row = {"label": "ai", "source": "mom_yue", "bench_origin": "test", "track_id": "0123456789abcdef_01234"}
    assert artifact_ids({"tracks": [row, {**row, "bench_origin": "val"}]}) == {"0123456789abcdef": row}
    with pytest.raises(ValueError, match="Неоднозначный"):
        artifact_ids({"tracks": [row, row]})
    assert artist_key(" Ａ   RTist  ") == "a rtist"


def test_external_sample_joins_shards_and_filters_local_artists(monkeypatch, tmp_path):
    dataset = tmp_path / "ArtifactBench-Music"
    key = "0123456789abcdef"
    shard = dataset / "ai_tracks/shard_000.parquet"
    shard.parent.mkdir(parents=True)
    pq.write_table(pa.table({"track_id": [key], "audio_bytes": [b"fake"], "format": ["wav"]}), shard)
    manifest = dataset / download.MANIFEST
    music.write_json(manifest, {"tracks": [
        {"label": "ai", "source": "mom_yue", "bench_origin": "test", "track_id": key + "_01234", "generator": "Yue"},
    ]})
    music.write_json(dataset / "download-manifest.json", {"revision": download.REVISION, "files": {
        p.relative_to(dataset).as_posix(): {"bytes": p.stat().st_size} for p in (shard, manifest)
    }})
    with zipfile.ZipFile(tmp_path / "fma_metadata.zip", "w") as archive:
        archive.writestr("fma_metadata/tracks.csv", ",artist,track\n,name,genre_top\n, , \n1,Known artist,Rock\n2,New artist,Jazz\n")
    with zipfile.ZipFile(tmp_path / "fma_small.zip", "w") as archive:
        archive.writestr("000/000001.mp3", "rejected")
        archive.writestr("000/000002.mp3", "real")

    def decode(path, sample_rate):
        content = path.read_bytes()
        assert content in {b"real", b"fake"}
        samples = np.full(music.WINDOW, .1 if content == b"real" else .2, dtype=np.float32)
        return AudioData(samples, sample_rate, 12., "audio")

    monkeypatch.setattr(external, "decode_media", decode)
    rows, read, audit = external.prepare_external(tmp_path, tmp_path, tmp_path / "run", {
        "recordings": [{"group": "archive-artist:Known artist", "pcm16_sha256": "known"}], "excluded": [],
    })
    assert [(r["label"], r["generator"], r["group"]) for r in rows] == [
        ("fake", "Yue", "Yue"), ("real", None, "new artist"),
    ]
    assert audit["missing_fake"] == [] and audit["counts"] == {"mom_yue": 1, "FMA": 1}
    assert all(pcm_hash(read(row)) == row["pcm16_sha256"] for row in rows)
