"""External selection, refusal denominators, label isolation, integrity and frozen inference."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from media_verify.media import decode_media
from media_verify.speech_external_data import balanced_sample, duration_group, prepare_external, read_external


def test_selection_is_seeded_order_independent_and_covers_short_and_speakers():
    rows = [dict(relative_path=f"{d}/{s}/{i}.wav", duration_seconds=d, group_id=s)
            for d in [.2, 1., 2., 4., 8.] for s in ["speaker1", "speaker2"] for i in range(10)]
    selected = balanced_sample(rows, 20)
    assert selected == balanced_sample(list(reversed(rows)), 20)
    assert len({row["relative_path"] for row in selected}) == 20
    for d in [.2, 1., 2., 4., 8.]:
        group = [r for r in selected if r["duration_seconds"] == d]
        assert len(group) == 4
        assert sum(r["group_id"] == "speaker1" for r in group) == 2
    assert balanced_sample(rows, 0) == sorted(rows, key=lambda row: row["relative_path"])
    assert duration_group(None) == "unknown"


@pytest.mark.parametrize("extension,codec", [("wav", "pcm_f32le"), ("mp3", "libmp3lame"),
    ("flac", "flac"), ("m4a", "aac"), ("aac", "aac"), ("ogg", "libopus"), ("opus", "libopus"), ("webm", "libopus")])
def test_all_voice_message_and_dfbench_formats_decode_locally(tmp_path, extension, codec):
    path = tmp_path / ("voice." + extension)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=330:duration=1.5",
                    "-ar", "48000", "-ac", "2", "-c:a", codec, str(path)], check=True)
    audio = decode_media(path)
    assert audio.sample_rate == 16000 and audio.samples.ndim == 1
    assert 1.4 <= audio.duration <= 1.6 and np.isfinite(audio.samples).all()


def small_protocol(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    # Float WAV is deliberately used: wave.open cannot read its format-3 headers.
    sf.write(raw / "one.wav", np.sin(np.arange(20000) / 20).astype(np.float32) * .1, 16000, subtype="FLOAT")
    (raw / "copy.wav").write_bytes((raw / "one.wav").read_bytes())
    (raw / "broken.wav").write_bytes(b"not an audio file")
    source = dict(id="provided", cohort="Provided", root=str(raw), label=None, language="und", limit=0,
                  group_kind=None, generator=None, provenance="test fixture")
    monkeypatch.setattr("media_verify.speech_external_data.historical_hashes", lambda *a: (set(), set()))
    return prepare_external(tmp_path, tmp_path, tmp_path / "prepared", sources=[source], workers=2)


def test_preparation_preserves_float_waveform_duplicates_and_corrupt_observations(tmp_path, monkeypatch):
    path = small_protocol(tmp_path, monkeypatch)
    protocol = read_external(path)
    assert len(protocol["observations"]) == 3 and len(protocol["assets"]) == 1
    asset = protocol["assets"][0]
    values = np.load(path.parent / asset["path"], allow_pickle=False)
    expected = sf.read(tmp_path / "raw/one.wav", dtype="float32")[0]
    np.testing.assert_array_equal(values, expected)
    assert any(row["error"] for row in protocol["observations"])
    assert sum(row["asset_id"] is not None for row in protocol["observations"]) == 2
    assert json.loads((path.parent / "freeze.json").read_text())["predictions_used"] is False
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest changed"):
        read_external(path)


def test_duplicate_asset_is_published_once_when_windows_forbids_replacing_open_files(tmp_path, monkeypatch):
    original_replace = Path.replace

    def windows_replace(path, target):
        if str(target).endswith(".npy") and Path(target).exists():
            raise PermissionError("Windows sharing violation")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", windows_replace)
    protocol = read_external(small_protocol(tmp_path, monkeypatch))
    assert sum(row["asset_id"] is not None for row in protocol["observations"]) == 2


