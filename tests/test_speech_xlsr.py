"""Shared speech preparation, audio windows, and Silero VAD."""

import hashlib
import io
import json
import tarfile
from unittest.mock import Mock, patch

import numpy as np
import pytest

from media_verify.golos_sources import extract_golos_test, verify_golos
from media_verify.speech_benchmark import transform_audio
from media_verify.speech_inference import HOP, WINDOW, repeat_window, score_waveform, speech_intervals, window_starts
from media_verify.speech_models import digest_file
from media_verify.speech_protocol import duration_bin, round_robin, text_identity, validate_protocol


@pytest.mark.parametrize("length", [0, 1, 16000, WINDOW, WINDOW+1, WINDOW+HOP+13, 16000*60])
def test_windows_cover_tail_and_preserve_source_bounds(length):
    starts = window_starts(length)
    if not length:
        assert starts == []
        return
    assert starts[0] == 0
    assert starts == sorted(set(starts))
    assert all(0 < b-a <= HOP for a, b in zip(starts, starts[1:]))
    assert starts[-1]+WINDOW >= length
    if length > WINDOW:
        assert starts[-1]+WINDOW == length


def test_short_audio_is_repeated_without_normalizing_amplitude():
    samples = np.array([.2, -.1, .3], dtype=np.float32)
    padded = repeat_window(samples)
    assert padded.shape == (WINDOW,)
    np.testing.assert_array_equal(padded[:9], np.tile(samples, 3))
    with pytest.raises(ValueError, match="Пустое"):
        repeat_window(np.array([]))


def test_gate_counts_original_speech_and_keeps_absolute_timestamps():
    samples = np.zeros(16000*12, dtype=np.float32)
    scorer = Mock(return_value=-5.)
    result = score_waveform(samples, scorer, intervals=[(16000*8, 16000*10)])
    assert result["speech_duration_seconds"] == 2.
    assert result["raw_score"] == -5.
    assert result["segments"][0]["status"] == "insufficient_speech"
    assert result["segments"][-1]["end_seconds"] == 12.
    assert all(row["start_seconds"] > 4 for row in result["segments"] if row["raw_score"] is not None)
    assert all(call.args[0].shape == (WINDOW,) for call in scorer.call_args_list)


def test_short_speech_refusal_and_nonfinite_output():
    scorer = Mock(return_value=3.)
    result = score_waveform(np.ones(15999), scorer, intervals=[(0, 15999)])
    assert result["status"] == "insufficient_audio"
    scorer.assert_not_called()
    with pytest.raises(ValueError, match="нечисловую"):
        score_waveform(np.ones(16000), lambda _: float("nan"), intervals=[(0, 16000)])
    with pytest.raises(ValueError, match="конечный"):
        score_waveform(np.array([np.nan]), scorer)


def test_real_silero_vad_rejects_silence_offline():
    assert speech_intervals(np.zeros(16000*3, dtype=np.float32)) == []


def test_file_aggregation_is_median_not_peak():
    scores = iter([-9., -8., 9.])
    result = score_waveform(np.ones(WINDOW+2*HOP), lambda _: next(scores), intervals=[(0, WINDOW+2*HOP)])
    assert result["raw_score"] == -8.


def minimal_protocol():
    return {"version": 1, "seed": 42, "sources": [
        {"id": "a", "name": "a", "label": "real", "language": "ru", "corpus": "corpus", "condition": "original"},
        {"id": "b", "name": "b", "label": "fake", "language": "ru", "corpus": "corpus", "condition": "original"}],
        "recordings": [
            {"sha256": "1", "path": "a.npy", "source_id": "a", "duration_seconds": 2.,
             "original_id": "one", "speaker_id": None, "text_sha256": None},
            {"sha256": "2", "path": "b.npy", "source_id": "b", "duration_seconds": 2.,
             "original_id": "two", "speaker_id": None, "text_sha256": None}],
        "memberships": [{"recording_sha256": "1", "partition": "validation"},
                        {"recording_sha256": "2", "partition": "ru_test"}]}


@pytest.mark.parametrize("field", ["speaker_id", "original_id", "text_sha256"])
def test_protocol_rejects_group_leakage(field):
    protocol = minimal_protocol()
    for row in protocol["recordings"]:
        row[field] = "shared"
    with pytest.raises(ValueError, match="Пересечение"):
        validate_protocol(protocol, complete=False)


def test_protocol_rejects_duplicates_and_old_test_but_accepts_unknown_metadata():
    protocol = minimal_protocol()
    validate_protocol(protocol, complete=False)
    protocol["excluded_historical_hashes"] = ["2"]
    with pytest.raises(ValueError, match="историческими"):
        validate_protocol(protocol, complete=False)
    protocol = minimal_protocol()
    protocol["memberships"].append(protocol["memberships"][0])
    with pytest.raises(ValueError, match="принадлежность"):
        validate_protocol(protocol, complete=False)


@pytest.mark.parametrize("seconds,band", [(.999, None), (1., "1-2"), (1.999, "1-2"),
    (2., "2-4"), (3.999, "2-4"), (4., "4-8"), (8., "4-8"), (8.001, None)])
def test_golos_duration_boundaries(seconds, band):
    assert duration_bin(seconds) == band


def test_golos_extraction_does_not_trust_tar_paths_or_links(tmp_path):
    archive = tmp_path / "test.tar"
    with tarfile.open(archive, "w") as tar:
        member = tarfile.TarInfo("test/crowd/../../outside.wav")
        member.size = 4
        tar.addfile(member, io.BytesIO(b"wave"))
        link = tarfile.TarInfo("test/crowd/symlink.wav")
        link.type = tarfile.SYMTYPE
        link.linkname = str(tmp_path / "elsewhere")
        tar.addfile(link)
    files, metadata = extract_golos_test(archive, tmp_path / "cache")
    assert len(files) == 1
    assert files[0].parent == tmp_path / "cache"
    assert metadata[files[0].name]["domain"] == "crowd"
    assert not (tmp_path / "outside.wav").exists()
    with pytest.raises(ValueError, match="Контрольная сумма"):
        verify_golos(archive)
    assert verify_golos(archive, hashlib.md5(archive.read_bytes()).hexdigest())["archive_sha256"] == digest_file(archive)


def test_round_robin_is_reproducible_and_retains_sources():
    rows = [{"source": source, "id": index} for source in ("a", "b", "c") for index in range(10)]
    first = round_robin(rows, lambda r: r["source"], 6)
    assert first == round_robin(list(reversed(rows)), lambda r: r["source"], 6)
    assert {r["source"] for r in first} == {"a", "b", "c"}
    assert text_identity("Всё, хорошо!") == text_identity("все хорошо")


def test_noise_is_paired_reproducible_and_has_20db_snr():
    samples = np.sin(np.arange(32000)*.13).astype(np.float32)*.1
    noisy = transform_audio(samples, "noise_20db", "fixed-id")
    np.testing.assert_array_equal(noisy, transform_audio(samples, "noise_20db", "fixed-id"))
    snr = 10*np.log10(np.mean(samples**2)/np.mean((noisy-samples)**2))
    assert snr == pytest.approx(20., abs=1e-4)
    assert transform_audio(samples, "telephone_8khz", "fixed-id").shape == samples.shape


def test_historical_golos_metadata_is_recovered_from_48khz_pcm(tmp_path):
    import wave
    from media_verify.custom_data import decode_training_audio
    from media_verify.speech_protocol import RUASD_REVISION, _historical_metadata
    folder = tmp_path / f"ruasd-{RUASD_REVISION[:12]}"
    folder.mkdir()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes((np.sin(np.arange(4800)*.03)*10000).astype("<i2").tobytes())
    payload = buffer.getvalue()
    identity = hashlib.sha256(decode_training_audio(payload)).hexdigest()
    metadata = {"label": "real", "subset": "GOLOS", "group": "raw", "filename": "original_id_suffix.wav"}
    with tarfile.open(folder / "fixture.tar", "w") as tar:
        for name, content in (("raw_real_GOLOS_id_x.wav", payload), ("raw_real_GOLOS_id_x.json", json.dumps(metadata).encode())):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            tar.addfile(member, io.BytesIO(content))
    assert _historical_metadata(tmp_path, {identity})[identity] == metadata
    with patch("media_verify.speech_protocol.decode_training_audio", side_effect=AssertionError("cache was not reused")):
        assert _historical_metadata(tmp_path, {identity})[identity] == metadata


def test_protocol_rejects_duplicate_source_entities_and_golos_calibration():
    protocol = minimal_protocol()
    protocol["sources"].append({**protocol["sources"][0], "id": "alias"})
    with pytest.raises(ValueError, match="несколькими сущностями"):
        validate_protocol(protocol, complete=False)
    protocol = minimal_protocol()
    protocol["sources"][0]["corpus"] = "GOLOS"
    with pytest.raises(ValueError, match="без GOLOS"):
        validate_protocol(protocol, complete=False)
