import zipfile

import numpy as np
import pytest

from media_verify.media import AudioData, MediaError
from scripts import check_unlabelled_music as check


@pytest.mark.parametrize("missing", ("generated", "original"))
def test_evaluate_names_folder_with_missing_manifest(tmp_path, missing):
    generated, original = tmp_path / "generated", tmp_path / "original"
    for folder in (generated, original):
        if folder.name != missing:
            folder.mkdir()
            (folder / "download-manifest.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "output"

    with pytest.raises(ValueError, match=r"download-manifest\.json") as error:
        check.evaluate(generated, original, tmp_path / "model", tmp_path / "external.json", output, "cpu")

    assert str(tmp_path / missing) in str(error.value)
    assert not output.exists()


def test_original_paths_are_read_inside_the_zip_not_extracted(tmp_path):
    file = tmp_path / "netBloc-51.zip"
    with zipfile.ZipFile(file, "w") as archive:
        archive.writestr("../track.mp3", b"audio")
        archive.writestr("booklet.pdf", b"booklet")
    manifest = tmp_path / "download-manifest.json"
    check.music.write_json(manifest, {"files": {file.name: {"sha256": check.music.file_hash(file),
                                                           "bytes": file.stat().st_size}}})
    temporary = tmp_path / "copy.mp3"
    assert list(check.original_tracks(tmp_path, temporary)) == [("netBloc-51.zip/../track.mp3", "netBloc-51", temporary)]
    assert temporary.read_bytes() == b"audio"
    file.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Проверка файла"):
        list(check.original_tracks(tmp_path, temporary))


def test_local_netbloc_snapshot_accepts_verified_archives_without_download_manifest(tmp_path):
    archive_path = tmp_path / "netBloc-47.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("song.mp3", b"audio")
    (tmp_path / "netBloc-47.zip.part").touch()
    (tmp_path / "netBloc-56.zip").touch()
    snapshot = check.available_netbloc(tmp_path)
    assert snapshot["files"] == {archive_path.name: {"sha256": check.music.file_hash(archive_path),
                                                   "bytes": archive_path.stat().st_size}}
    temporary = tmp_path / "copy.mp3"
    assert list(check.original_tracks(tmp_path, temporary, snapshot)) == [("netBloc-47.zip/song.mp3", "netBloc-47", temporary)]
    archive_path.write_bytes(b"damaged")
    with pytest.raises(zipfile.BadZipFile):
        check.available_netbloc(tmp_path)


def test_scoring_keeps_refusals_and_reports_exact_pcm_duplicates(tmp_path, monkeypatch):
    tracks = []
    for name in ("repeat", "positive", "other", "broken"):
        path = tmp_path / f"{name}.mp3"
        path.write_bytes(name.encode())
        tracks.append((name, "group", path))

    def decode(path, *, sample_rate):
        if path.stem == "broken":
            raise MediaError("ошибка декодирования")
        sample = {"repeat": .1, "positive": .2, "other": .3}[path.stem]
        return AudioData(np.array([sample], dtype=np.float32), sample_rate, 12, "audio")

    monkeypatch.setattr(check, "decode_media", decode)
    monkeypatch.setattr(check.music, "extract_track", lambda samples: [(0, samples)])
    known = {check.pcm_hash(np.array([.1], dtype=np.float32))}
    result = check.score_tracks(tracks, known, {"threshold": 1., "operational": True},
                               lambda windows: [1.] if windows[0][0] < .25 else [-1.])
    assert result["overall"] == {"files": 3, "suspected_fake": 1, "no_signs_found": 1, "inconclusive": 1,
                                 "coverage": 2 / 3, "median_score": 0.}
    assert result["exact_pcm_duplicates_skipped"] == 1
