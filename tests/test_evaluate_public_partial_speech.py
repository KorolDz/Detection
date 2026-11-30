import io
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import evaluate_public_partial_speech as public


def test_frame_regions_merge_consecutive_labels_and_keep_end():
    assert public.frame_regions([1, 1, 0, 1], 50) == ((0.0, .04), (.06, .08))
    with pytest.raises(ValueError, match="частичная подмена"):
        public.frame_regions([1, 1], 50)
    assert public.clip_regions(((.06, .08),), .08, .073) == [(.06, .073)]
    with pytest.raises(ValueError, match="Длительность"):
        public.clip_regions(((.06, .08),), .08, 2)


def test_llama_keeps_only_spoof_segments_and_validates_timing():
    line = "id 4.0 spoof 0-1-bonafide 1-2-spoof 2-3-bonafide 3-4-spoof"
    assert public.parse_llama(line) == ("id", 4, "spoof", ((1, 2), (3, 4)), 2)
    with pytest.raises(ValueError, match="Непоследовательная"):
        public.parse_llama(line.replace("1-2-spoof", "1.5-2-spoof"))


def test_llama_pairs_balance_generators_and_read_a_plain_tar(tmp_path):
    labels, files = [], {}
    for index in range(6):
        real = f"dev-clean_{index}"
        edited = f"dev01-model{index}-partial-cf_{index}"
        labels.extend((f"{real} 3 bonafide 0-3-bonafide", f"{edited} 3 spoof 0-2-bonafide 2-3-spoof"))
        files.update({real: b"original", edited: b"edited"})
    (tmp_path / "label_R01TTS.0.a.txt").write_text("\n".join(labels), encoding="utf-8")
    with tarfile.open(tmp_path / "R01TTS.0.a.tgz", "w") as archive:
        for key, audio in list(files.items()) + [("other", b"not selected")]:
            member = tarfile.TarInfo(f"corpus/{key}.wav")
            member.size = len(audio)
            archive.addfile(member, io.BytesIO(audio))
    pairs, payload = public.llama_pairs(tmp_path, 6)
    assert [pair.original for pair in pairs] == [f"dev-clean_{i}" for i in range(6)]
    assert [pair.group for pair in pairs] == [f"model{i}" for i in range(6)]
    assert all(pair.regions == ((2, 3),) for pair in pairs)
    assert payload == files


def test_spade_joins_by_id_and_reads_native_labels(tmp_path):
    original = [{"id": key, "audio": {"bytes": b"original"}} for key in ("a", "b")]
    edited = [{"id": key, "mode": "edit", "audio": {"bytes": b"modified"},
               "original_labels": {"labels": [0, 1, 1], "frame_rate": 50.}}
              for key in ("b", "a")]
    for subset, rows in (("russian-original", original), ("russian-xtts-edited", edited)):
        destination = tmp_path / "data" / subset / "testing-00000.parquet"
        destination.parent.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), destination)
    pairs, payload = public.spade_pairs(tmp_path, 2)
    assert {pair.original: pair.edited for pair in pairs} == {"a": "a_edited", "b": "b_edited"}
    assert all(pair.regions == ((.02, .06),) for pair in pairs)
    assert payload["a"] == b"original" and payload["a_edited"] == b"modified"


def test_natural_control_replaces_two_seconds_using_the_same_recording():
    rate = public.SAMPLE_RATE
    source = np.zeros(8 * rate, dtype=np.float32)
    source[6 * rate:] = .2
    splice, span = public.natural_edit(source)
    assert span == (2, 4)
    np.testing.assert_array_equal(splice[:2 * rate], source[:2 * rate])
    np.testing.assert_array_equal(splice[4 * rate:], source[4 * rate:])
    assert splice[3 * rate] == source[7 * rate] and source[3 * rate] == 0


def test_summary_uses_union_iou_and_tracks_paired_control_alerts():
    rows = [
        dict(label="original", raw_score=-1, predicted=[(1, 2)], pair_id="a"),
        dict(label="natural_splice", raw_score=None, predicted=[], pair_id="a"),
        dict(label="partial", raw_score=1, truth=[(1, 2), (3, 4)], predicted=[(1, 3.5)], pair_id="a"),
        dict(label="partial", raw_score=-1, truth=[(1, 3)], predicted=[], pair_id="b"),
    ]
    result = public.summarize(rows, 1)
    assert result["natural_splice"]["matched_original_alerts"] == 1
    assert result["natural_splice"]["refused"] == 1
    assert result["partial"]["files_intersecting_truth"] == 1
    assert result["partial"]["files_with_event_iou_at_least_half"] == 0
    assert result["partial"]["mean_union_iou"] == .25
    assert result["partial"]["events"]["1–2"]["overlap"] == 2
