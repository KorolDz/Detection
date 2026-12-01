import json
from hashlib import sha256

import huggingface_hub
import pytest

from scripts import download_weights as installer
from scripts.video import download_models


def encoder_destination(root, payload):
    folder = root / "encoder"
    folder.mkdir(parents=True)
    url = "https://example.test/xlsr.pth"
    (folder / "provenance.json").write_text(json.dumps({
        "url": url, "size": len(payload), "sha256": sha256(payload).hexdigest(),
    }), encoding="utf-8")
    return url, folder / "xlsr.pth"


def test_install_all_weights_and_reuse_without_network(tmp_path, monkeypatch):
    speech_root = tmp_path / "data" / "speech"
    url, encoder = encoder_destination(speech_root, b"xlsr")
    files = {"b0.pth": b"small", "b4.pth": b"large"}
    local_weights = tmp_path / "data/video/weights"
    local_weights.mkdir(parents=True)
    for name, payload in files.items():
        (local_weights / name).write_bytes(payload)
    cache = tmp_path / "hf-cache"
    requests = []

    def download_xlsr(source, path, *, size):
        assert source == url and size == 4
        requests.append("xlsr")
        path.write_bytes(b"xlsr")

    def from_cache(_model_id, name, *, cache_dir):
        path = cache_dir / name
        return str(path) if path.is_file() else None

    def snapshot(*, repo_id, cache_dir, allow_patterns, max_workers):
        assert repo_id == "fabar1/vit-detection-celebdf-deepfake"
        assert cache_dir == cache and max_workers == 2
        requests.append("vit")
        cache.mkdir()
        for name in allow_patterns:
            (cache / name).write_bytes(b"hf")
        return str(cache)

    monkeypatch.setattr(installer, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(installer, "SPEECH_TF_ACTIVE_ROOT", speech_root)
    monkeypatch.setattr(installer, "VIDEO_WEIGHTS", {
        name: (len(data), sha256(data).hexdigest()) for name, data in files.items()
    })
    monkeypatch.setattr(installer, "download", download_xlsr)
    monkeypatch.setattr(download_models, "HF_CACHE_DIR", cache)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", from_cache)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)

    assert installer.main([]) == 0
    assert encoder.read_bytes() == b"xlsr"
    assert all((local_weights / name).read_bytes() == data for name, data in files.items())
    assert installer.main([]) == 0
    assert requests == ["xlsr", "vit"]


def test_bad_encoder_download_preserves_existing_weight(tmp_path, monkeypatch):
    _, target = encoder_destination(tmp_path, b"new")
    target.write_bytes(b"old")
    monkeypatch.setattr(installer, "download", lambda _url, path, *, size: path.write_bytes(b"bad"))

    with pytest.raises(ValueError, match="контрольная сумма"):
        installer.install_xlsr(tmp_path)

    assert target.read_bytes() == b"old"
    assert not target.with_suffix(".pth.download").exists()


@pytest.mark.parametrize("existing_payload", [None, b"bad"])
def test_missing_or_damaged_git_weight_reports_error(tmp_path, monkeypatch, capsys, existing_payload):
    prepared = []
    path = "data/video/weights/b0.pth"
    if existing_payload is not None:
        target = tmp_path / path
        target.parent.mkdir(parents=True)
        target.write_bytes(existing_payload)
    monkeypatch.setattr(installer, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(installer, "VIDEO_WEIGHTS", {"b0.pth": (3, sha256(b"new").hexdigest())})
    monkeypatch.setattr(installer, "install_xlsr", lambda _root: prepared.append("xlsr"))
    monkeypatch.setattr(installer, "install_vit", lambda: prepared.append("vit"))

    assert installer.main([]) == 1
    assert prepared == ["xlsr", "vit"]
    assert f"git restore -- {path}" in capsys.readouterr().err
    if existing_payload is not None:
        assert target.read_bytes() == existing_payload
