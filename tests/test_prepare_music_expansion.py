import io
import json
import tarfile

import numpy as np

from media_verify import music_tf as music
from scripts import prepare_music_expansion as prepare


def test_udio_tar_reader_links_json_and_audio_and_groups_extensions(tmp_path):
    path = tmp_path / "data/0000.tar"
    path.parent.mkdir()
    payloads = {
        "0000.json": json.dumps({"id": "one", "title": "Название ext v1.1"}).encode(),
        "0000.mp3": b"first track",
        "0001.json": json.dumps({"id": "two", "title": "Название"}).encode(),
        "0001.mp3": b"second track",
        "0002.json": json.dumps({"id": "missing", "title": "missing"}).encode(),
    }
    with tarfile.open(path, "w") as archive:
        for name, content in payloads.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    rows = list(prepare.udio_tracks(tmp_path, {"files": {"data/0000.tar": {}}}))
    assert [row.key for row in rows] == ["one", "two"]
    assert rows[0].group == rows[1].group and rows[0].split == rows[1].split
    with path.open("rb") as stream:
        stream.seek(rows[1].offset)
        assert stream.read(rows[1].size) == payloads["0001.mp3"]


def test_stage_records_crop_and_excludes_known_audio(monkeypatch, tmp_path):
    tau = np.arange(prepare.CLIP_SAMPLES + music.RATE, dtype=np.float32)
    samples = {
        "twin": .12 * np.sin(.021 * tau),
        "new": .10 * np.sin(.031 * tau),
    }
    monkeypatch.setattr(prepare, "read_track", lambda row, *_: samples[row.key])
    candidates = [prepare.Track(key, f"udio:{key}", "Udio", tmp_path / key) for key in samples]
    rows, excluded = prepare.stage(candidates, "fake", tmp_path, tmp_path,
                                   (set(), {prepare.pcm_hash(samples["twin"][:music.WINDOW])}, set()))
    assert excluded == {"duplicate_pcm": 1}
    row, = rows
    assert row["track_id"] == "new" and row["original_pcm16_sha256"] == prepare.pcm_hash(samples["new"])
    stored = np.load(tmp_path / row["path"], allow_pickle=False)
    assert len(stored) == prepare.CLIP_SAMPLES and stored.dtype == np.int16
    assert 0 <= row["start_sample"] <= music.RATE
    assert row["sha256"] == prepare.pcm_hash(stored)


def test_crop_accepts_exact_window_and_filters_short_or_silent(tmp_path):
    track = prepare.Track("song", "artist", "FMA", tmp_path / "song.mp3")
    audio = .2 * np.sin(.025 * np.arange(music.WINDOW))
    assert prepare.crop(audio[:-1], track, "real") is None
    assert prepare.crop(np.zeros(music.WINDOW), track, "real") is None
    window, start = prepare.crop(audio, track, "real")
    assert start == 0 and len(window) == music.WINDOW
