import pytest

from scripts import evaluate_music_round4 as v4


def test_check_holdouts_checks_original_pcm_and_source_ids():
    train = [{"track_id": "train", "pcm16_sha256": "clip", "original_pcm16_sha256": "original"}]
    v4.check_holdouts(train, [{"track_id": "unique", "pcm16_sha256": "new"}])
    for row in ({"track_id": "different", "pcm16_sha256": "original"},
                {"track_id": "train", "pcm16_sha256": "changed"}):
        with pytest.raises(ValueError, match="Пересечение"):
            v4.check_holdouts(train, [row])


def test_v4_evaluates_without_older_bundle_and_preserves_comparison(monkeypatch, tmp_path):
    music = v4.music
    monkeypatch.setattr(music, "ROOT", tmp_path / "music-tf")
    monkeypatch.setattr(music, "SOURCE", tmp_path / "music-expanded")
    monkeypatch.setattr(music, "REPORTS", tmp_path / "reports/music-tf")
    sample = music.REPORTS / "external/sample.json"
    music.write_json(sample, {"recordings": []})
    root = music.ROOT.with_name("music-tf-v4")
    protocol = root / "prepared.json"
    music.write_json(protocol, {"identity": {}, "recordings": [], "excluded": [],
                                "audit": {"artifactbench_sample_sha256": music.file_hash(sample)}})
    history = music.REPORTS.with_name("music-tf-v4") / "holdouts.json"
    music.write_json(history, {"original": True})

    def load(selected_root, *_args):
        assert selected_root == root
        return {"threshold": 1, "model_sha256": "sha", "prepared_sha256": music.file_hash(protocol),
                "operational": True}, object()

    monkeypatch.setattr(music, "load_bundle", load)
    monkeypatch.setattr(music, "tensorflow", lambda _: (None, "/CPU:0", "cpu", "CPU"))
    monkeypatch.setattr(v4, "provenance", lambda _: {})
    assert set(v4.evaluate("cpu")) == {"v4"}
    assert music.read_json(history) == {"original": True}
    assert set(music.read_json(history.with_name("holdouts-v4.json"))["models"]) == {"v4"}
