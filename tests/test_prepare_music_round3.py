import zipfile
from collections import Counter

import numpy as np

from media_verify import music_tf as music
from media_verify.media import AudioData
from scripts import prepare_music_round3 as v3


def test_song_describer_joins_archive_and_excludes_known_artists(tmp_path, monkeypatch):
    folder = tmp_path / v3.SONG_FOLDER
    folder.mkdir()
    (folder / "audio_metadata.tsv").write_text(
        "track_0000001\tartist_000001\talbum_1\tTrack\tKnown Name\n"
        "track_0000002\tartist_000002\talbum_1\tTrack\tNew Name\n"
        "track_0000003\tartist_000003\talbum_1\tTrack\tOther Name\n", encoding="utf-8")
    (folder / "song_describer.csv").write_text(
        "track_id,artist_id\n1,1\n2,2\n2,2\n3,3\n", encoding="utf-8")
    with zipfile.ZipFile(folder / "audio.zip", "w") as archive:
        for i in (1, 2, 3, 4):
            archive.writestr(f"audio/{i:02d}/{i}.2min.mp3", f"audio{i}")
    monkeypatch.setattr(v3, "matches_zenodo_file", lambda *_: True)
    counts = Counter()
    (track, path, payload), = v3.song_describer_rows(tmp_path, {"haim:artist_000003"}, {"known name"}, counts)
    assert track["track_id"] == "jamendo:2" and track["group"] == "haim:artist_000002"
    assert path == "audio/02/2.2min.mp3" and payload == b"audio2"
    assert counts == {"known_artist": 2, "missing_track_or_artist": 1}


def test_stage_protects_original_signal_and_crops_real_track(tmp_path, monkeypatch):
    a = np.arange(v3.CLIP_SAMPLES + 100, dtype=np.float32)
    known, new = .1 * np.sin(a * .015), .2 * np.sin(a * .023)

    def decode(path, *, sample_rate):
        samples = known if path.read_bytes() == b"duplicate" else new
        return AudioData(samples, sample_rate, len(samples) / sample_rate, "audio")

    monkeypatch.setattr(v3, "decode_media", decode)
    candidates = [({"track_id": name, "group": "artist", "source": "test", "label": "real"}, name + ".mp3", name.encode())
                  for name in ("duplicate", "new")]
    new_path = tmp_path / "new.mp3"
    new_path.write_bytes(b"new")
    meta, name, _ = candidates[1]
    candidates[1] = ({**meta, "split": "test"}, name, new_path)
    skipped = Counter()
    (row,) = v3.stage(candidates, tmp_path, tmp_path, set(), {v3.pcm_hash(known[:music.WINDOW])}, set(), skipped)
    assert skipped == {"repeat_id_or_pcm": 1}
    assert row["original_pcm16_sha256"] == v3.pcm_hash(new) and row["duration_seconds"] == 30
    assert row["split"] == "test" and new_path.read_bytes() == b"new"
    assert 0 <= row["start_sample"] <= 100
    assert v3.pcm_hash(np.load(tmp_path / row["path"], allow_pickle=False)) == row["sha256"]


def test_new_features_balance_codecs_and_keep_validation(monkeypatch, tmp_path):
    source = tmp_path / "source"
    root = tmp_path / "root"
    wave = (.1 * np.sin(np.arange(music.WINDOW) * .029)).astype(np.float32)
    monkeypatch.setattr(v3, "waveform", lambda *_: wave)
    monkeypatch.setattr(v3, "reencode", lambda samples, _: samples)
    monkeypatch.setattr(music, "spectral_features", lambda _: np.ones(music.SHAPE, dtype=np.float16))
    rows = [{"source": label, "label": label, "split": split, "pcm16_sha256": f"{label}-{split}-{i}"}
            for label in ("real", "fake") for split, count in (("train", 4), ("validation", 2)) for i in range(count)]
    added, excluded = v3.add_features(rows, source, root, subset="next")
    train = Counter((r["label"], r["codec"]) for r in added if r["split"] == "train")
    assert train == {(label, i): 1 for label in ("real", "fake") for i in range(3)}
    assert len(excluded) == 2 and len([r for r in added if r["split"] == "validation"]) == 4
    assert all((root / r["features"]).is_file() for r in added)
    assert all(r["features"].startswith("features/next/") for r in added)
