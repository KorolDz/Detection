import json
import tarfile
import zipfile
from collections import Counter
from io import BytesIO

import pytest

from scripts import prepare_music_round4 as v4


def test_arena_groups_identical_prompts_and_excludes_heldout_generators(tmp_path):
    items = ["audio_files/one.mp3", "audio_files/two.mp3", "audio_files/three.mp3", "audio_files/four.mp3"]
    (tmp_path / "battle_data").mkdir()
    for index, prompt in enumerate(("Piano   solo", "piano solo")):
        path = f"battle_data/{index}.json"
        (tmp_path / path).write_text(json.dumps({"battle_uuid": str(index), "prompt": prompt, "is_instrumental": True,
                                               "audio_a": items[index], "audio_b": items[index + 2],
                                               "system_a": "musicgen-medium", "system_b": "lyria-3-pro-preview"}))
        items.append(path)
    skipped = Counter()
    rows = [r for r, _, _ in v4.arena_assets(tmp_path, items, skipped)]
    assert [r["track_id"] for r in rows] == ["arena:0:a", "arena:1:a"]
    assert rows[0]["group"] == rows[1]["group"]
    assert skipped == {"arena_held_out_or_unverified_generator": 2}


def test_guitar_holdout_and_composition_split_guard(tmp_path):
    with zipfile.ZipFile(tmp_path / "audio_mono-mic.zip", "w") as archive:
        for player in ("00", "04", "05"):
            archive.writestr(f"{player}_Jazz_mic.wav", b"audio")
    items = [r for r, _, _ in v4.guitar_assets(tmp_path, [], Counter())]
    assert [r["split"] for r in items] == ["train", "validation", "test"]
    v4.check_new_splits(items)
    with pytest.raises(ValueError, match="несовместимые разбиения"):
        v4.check_new_splits(items + [{**items[0], "split": "validation"}])


def test_sonauto_requires_an_instrumental_nonupload(tmp_path):
    name = "sonauto.tar"
    with tarfile.open(tmp_path / name, "w") as archive:
        for index, upload, tags in ((1, False, ["Instrumental"]), (2, True, ["instrumental"]), (3, False, ["rock"])):
            meta = json.dumps({"id": str(index), "artist_id": "one", "user_upload": upload,
                               "tags": tags, "version": "v2"}).encode()
            for suffix, payload in (("json", meta), ("ogg", b"audio")):
                item = tarfile.TarInfo(f"{index}.{suffix}")
                item.size = len(payload)
                archive.addfile(item, BytesIO(payload))
    skipped = Counter()
    (row, path, payload), = v4.sonauto_assets(tmp_path, [name], skipped)
    assert row["track_id"] == "sonauto:1" and row["group"] == "sonauto:artist:one"
    assert path == "1.ogg" and payload == b"audio"
    assert skipped == {"sonauto_user_upload_or_unknown": 1, "sonauto_no_instrumental_tag": 1}


def test_inherit_reuses_cached_features_and_preserves_external_pcm_path(tmp_path):
    source = tmp_path / "source-v3"
    root = tmp_path / "root-v3"
    root.mkdir()
    (root / "cached.npy").touch()
    rows = [{"path": "audio/a.npy", "features": "cached.npy"}, {"path": "../old/audio/b.npy"}]
    assert v4.inherit(rows, source, root) == [
        {"path": "../source-v3/audio/a.npy", "features": "../root-v3/cached.npy"}, rows[1],
    ]


def test_parent_protocol_uses_frozen_report_without_weights(tmp_path, monkeypatch):
    data = {"identity": {"manifest_sha256": "manifest"}, "recordings": []}
    protocol = tmp_path / "prepared.json"
    benchmark = tmp_path / "benchmark.json"
    v4.music.write_json(protocol, data)
    sha = v4.music.file_hash(protocol)
    v4.music.write_json(benchmark, {"prepared_sha256": sha})
    monkeypatch.setattr(v4, "provenance", lambda _: data["identity"])
    assert v4.load_parent_protocol(tmp_path, tmp_path, benchmark) == (data, sha)
    v4.music.write_json(protocol, {**data, "recordings": ["changed"]})
    with pytest.raises(ValueError, match="Изменился протокол"):
        v4.load_parent_protocol(tmp_path, tmp_path, benchmark)
