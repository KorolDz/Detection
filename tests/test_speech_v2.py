import hashlib
import io
from collections import Counter
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from media_verify.speech_models import write_json
from media_verify.speech_tf_training import fit_threshold
from scripts.download_speech_v2 import CODEC, XMAD
from scripts.evaluate_speech_v2 import Evaluation, measures, paired_rows, reusable_comparison
from scripts.speech_v2_data import (STRATA, candidate, freeze_benchmarks, keys, parquet_records,
                                   split_candidates, stage, xmad_records)


def wave(seconds, value=100):
    buffer = io.BytesIO()
    sf.write(buffer, np.full(round(seconds * 16000), value, dtype=np.int16), 16000, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_xmad_reads_only_paired_common_voice_train(tmp_path):
    path = tmp_path / "ru.zip"
    root = "ru/commonvoice-ru/"
    with ZipFile(path, "w") as archive:
        archive.writestr(root + "meta.csv", "sample_name,is_fake,split,speaker_id,meta\n"
                         "common_voice_ru_123.wav,0,train,s1,real\n"
                         "model_common_voice_ru_123.wav,1,train,s1,xtts\n"
                         "unavailable.wav,1,val,s2,xtts\n")
        archive.writestr(root + "real/common_voice_ru_123.wav", wave(1))
        archive.writestr(root + "fake/model_common_voice_ru_123.wav", wave(1))
        archive.writestr("ru/m-ailabs-ru/meta.csv", "")
    records = [row for row, _ in xmad_records(path)]
    assert [row["source"]["label"] for row in records] == ["real", "fake"]
    assert len({row["id"] for row in records}) == 2
    assert {row["original_id"] for row in records} == {"commonvoice_ru_123"}


def test_codec_shards_exclude_eval_and_preserve_reference(tmp_path):
    path = tmp_path / "codec.parquet"
    shared = {"attacker": "CosyVoice2", "label": "spoof", "speaker": "T_1779", "audio": {"bytes": b"sample"}}
    pq.write_table(pa.Table.from_pylist([
        {**shared, "origin_ds": "ASVSpoof5-train", "utt_id": "CT1_T_0000000006"},
        {**shared, "origin_ds": "ASVSpoof5-eval", "utt_id": "CT1_E_0000000006"},
    ]), path)
    [(row, audio)] = list(parquet_records(CODEC, [path]))
    assert row["original_id"] == "asvspoof5/t_0000000006"
    assert row["speaker_id"] == "t_1779"
    assert audio == b"sample"


def test_codec_versions_use_unique_ids_and_share_original_id(tmp_path):
    path = tmp_path / "real.parquet"
    shared = {"origin_ds": "ASVSpoof5-train", "utt_id": "T_0000068861", "label": "bonafide",
              "speaker": "T_0213", "audio": {"bytes": b"sample"}}
    pq.write_table(pa.Table.from_pylist([dict(shared, attacker=name) for name in ("EnCodecVocos", "Mimi")]), path)
    rows = [row for row, _ in parquet_records(CODEC, [path])]
    assert len({row["id"] for row in rows}) == 2
    assert {row["original_id"] for row in rows} == {"asvspoof5/t_0000068861"}
    assert {row["codec"] for row in rows} == {"EnCodecVocos", "Mimi"}
    assert all(row["source"]["generator"] is None for row in rows)


def test_pcm_overlap_short_audio_and_matching_related_rows():
    def record(identity, ref, speaker):
        return candidate(XMAD, "CommonVoice-RU", "ru", "real", identity, ref, speaker, None)

    pcm = np.full(16000, 7, dtype="<i2").tobytes()
    protected = {("pcm_sha256", hashlib.sha256(pcm).hexdigest())}
    audit = Counter()
    items = stage([(record("1", "ref", "s1"), wave(1, 7)), (record("2", "ref", "s1"), wave(1, 8)),
                   (record("3", "short", "s2"), wave(.5))], io.BytesIO(), protected, audit)
    assert audit == {"pcm_sha256": 1, "shorter_than_one_second": 1}
    with pytest.raises(ValueError, match="v2 train"):
        split_candidates(items, audit)
    assert audit["related_to_protected"] == 1


def test_existing_training_speaker_can_add_distinct_recording():
    previous = {("speaker_id", ("commonvoice-ru", "s1")), ("original_id", "ref")}
    records = [
        (candidate(XMAD, "CommonVoice-RU", "ru", "real", "1", "ref", "s1", None), wave(1, 7)),
        (candidate(XMAD, "CommonVoice-RU", "ru", "real", "2", "other", "s1", None), wave(1, 8)),
    ]
    first, second = stage(records, io.BytesIO(), set(), Counter(), train_keys=previous)
    assert first["_duplicate_train"]
    assert "_offset" in second and second["_old_train"]


def test_new_train_validation_are_balanced_and_group_disjoint():
    records = []
    for language in ("ru", "en"):
        for index in range(10):
            for label in ("real", "fake"):
                identity = f"{language}/{index}/{label}"
                row = candidate(XMAD, f"corpus-{language}", language, label, identity,
                                f"{language}/ref/{index}", f"speaker-{index}", None)
                records.append({**row, "pcm_sha256": identity, "duration_seconds": index + 1})
    selected = split_candidates(records, Counter(), train_quota=5, validation_quota=2)
    assert selected == split_candidates(records[::-1], Counter(), train_quota=5, validation_quota=2)
    train = [row for row, item in selected if item == "train"]
    validation = [row for row, item in selected if item == "validation"]
    assert Counter((row["source"]["language"], row["source"]["label"]) for row in train) == dict.fromkeys(STRATA, 5)
    assert Counter((row["source"]["language"], row["source"]["label"]) for row in validation) == dict.fromkeys(STRATA, 2)
    assert {key for row in train for key in keys(row)}.isdisjoint(key for row in validation for key in keys(row))


def test_threshold_checks_each_language_in_each_cohort():
    items, cohorts = [], {}
    for language in ("ru", "en"):
        for cohort, count in (("old", 50), ("new", 10)):
            for i, score in enumerate([0.] * (count - 1) + [1.] + [1., 2., None]):
                identity = f"{language}/{cohort}/{i}"
                cohorts[identity] = cohort
                items.append({"id": identity, "source": {"language": language, "label": "real" if i < count else "fake"},
                              "raw_score": score})
    assert fit_threshold(items)["threshold"] == 1.
    fit = fit_threshold(items, cohorts)
    assert fit["threshold"] == 2.
    assert fit["mean_fake_recall"] == pytest.approx(1 / 3)
    assert all(group["fpr"] <= .05 for group in fit["by_language_cohort"].values())


def test_freeze_detects_modified_reference(tmp_path):
    baseline, root, reports = (tmp_path / name for name in ("old", "new", "reports"))
    write_json(baseline / "manifest.json", {"recordings": []})
    write_json(baseline / "bundle/selection.json", {"threshold": 1})
    report = reports / "speech-tf/benchmark.json"
    write_json(report, {"original": True})
    assert freeze_benchmarks(root, baseline, reports)["references"]["speech-tf/benchmark.json"]
    write_json(report, {"original": False})
    with pytest.raises(ValueError, match="Изменился состав"):
        freeze_benchmarks(root, baseline, reports)


def test_pairing_requires_matching_ids_labels_and_pcm():
    item = {"id": "clip", "label": "fake", "pcm16_sha256": "digest"}
    old = {**item, "raw_score": ""}
    new = {**item, "raw_score": 2.25}
    result = paired_rows([item], [old], [new], verify=("label", "pcm16_sha256"))
    summary = measures(result, {"v1": 1., "v2": 2.25})
    assert summary["delta_pp"]["fake_recall"] == 100.
    assert summary["delta_pp"]["fpr"] is None
    with pytest.raises(ValueError, match="ID"):
        paired_rows([item], [old], [{**new, "id": "different"}])
    with pytest.raises(ValueError, match="pcm16_sha256"):
        paired_rows([item], [{**old, "pcm16_sha256": "different"}], [new], verify=("pcm16_sha256",))


@pytest.mark.parametrize("nested", [False, True])
def test_pyara_accepts_both_published_parquet_layouts(tmp_path, monkeypatch, nested):
    downloads = tmp_path / "Downloads"
    data = downloads / "PyAra"
    if nested:
        data /= "data"
    data.mkdir(parents=True)
    labels_path = data / "labels.parquet"
    pq.write_table(pa.table({"utterance_id": ["real_1"], "label": [0]}), labels_path)
    pq.write_table(pa.Table.from_pylist([{"path": "Real/real_1.wav", "label": 0,
                                        "notes": '{"utterance_id":"real_1"}', "audio": {"bytes": wave(.4)}}]),
                   data / "test-00000.parquet")
    reference = tmp_path / "reports" / "speech-tf-pyara"
    write_json(reference / "benchmark.json", {})
    pcm_sha = hashlib.sha256(np.full(6400, 100, dtype="<i2").tobytes()).hexdigest()
    write_json(reference / "sample.json", {"labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
                                           "recordings": [{"id": "real_1", "path": "Real/real_1.wav", "label": "real",
                                                           "group": "real", "pcm16_sha256": pcm_sha}]})
    (reference / "predictions.csv").write_text(f"id,label,pcm16_sha256,raw_score\nreal_1,real,{pcm_sha},\n",
                                                 encoding="utf-8")
    study = Evaluation(tmp_path, tmp_path, reference.parent, tmp_path, downloads, None, {}, {}, None, None)
    monkeypatch.setattr(study, "verify_report", lambda report, sample: None)
    [row] = study.pyara()
    assert row["language"] == "ru"
    assert row["v1"] is None and row["v2"] is None


def test_finished_comparison_survives_a_runner_update():
    protocol, thresholds = {"references": []}, {"v1": 1., "v2": 2.}
    identity = {"weights_sha256": "same", "runner_sha256": "updated"}
    old = {"protocol": protocol, "thresholds": thresholds, "unavailable": {},
           "v2": {**identity, "runner_sha256": "previous"}}
    assert reusable_comparison(old, protocol, identity, thresholds)
    with pytest.raises(ValueError, match="другого эксперимента"):
        reusable_comparison(old, protocol, {**identity, "weights_sha256": "different"}, thresholds)
    old["unavailable"]["PyAra"] = "missing"
    with pytest.raises(ValueError, match="контрольных точек"):
        reusable_comparison(old, protocol, identity, thresholds)
    assert not reusable_comparison(old, protocol, old["v2"], thresholds)
