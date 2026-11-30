"""Verified official GOLOS downloads and bounded extraction of its test partition."""

import gzip
import hashlib
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import requests

from .custom_sources import download
from .speech_models import digest_file, write_json

GOLOS = "https://github.com/salute-developers/golos/blob/master/golos/README.md"
TEST_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/golos/test.tar"
OPUS_URL = "https://www.openslr.org/resources/114/golos_opus.tar.gz"
OPUS_MIRRORS = ("https://openslr.elda.org/resources/114/golos_opus.tar.gz",
                "https://openslr.trmal.net/resources/114/golos_opus.tar.gz")
# Publisher checksums differ between the original and relocated official release.
TEST_MD5 = {"4eab0c65dcdf88d111b4494032c09e75", "284a6e54ca7bf0dd599db1bea030775c"}
OPUS_TAR_MD5 = {"3d782afc1a17755e2e1bd93baea1e35a", "453d4f8ef1d8adcc9d87020712f973c3"}
CHECKSUM_SOURCES = ["https://github.com/sberdevices/golos/blob/master/md5sum.txt",
                   "https://github.com/salute-developers/golos/blob/master/golos/md5sum.txt"]


def ranged_download(url: str, target: Path) -> Path:
    """Bound requests to 16 MiB and resume only contiguous verified byte ranges."""
    if target.is_file():
        return target
    partial = target.with_suffix(target.suffix + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    with requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=(20, 45)) as response:
        response.raise_for_status()
        import re
        match = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not match:
            raise OSError("Источник GOLOS не поддерживает проверяемые диапазоны")
        total = int(match[1])
    if offset > total:
        raise ValueError("Частичный архив GOLOS длиннее оригинала")
    block = 16*1024*1024

    def fetch(bounds):
        start, end = bounds
        for attempt in range(3):
            try:
                with requests.get(url, headers={"Range": f"bytes={start}-{end-1}"}, timeout=(20, 60), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end-1}/{total}":
                        raise OSError("Источник GOLOS вернул другой диапазон")
                    payload = response.content
                    if len(payload) != end-start:
                        raise OSError("Неполный диапазон GOLOS")
                    return payload
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise

    with partial.open("ab") as handle, ThreadPoolExecutor(max_workers=4) as pool:
        while offset < total:
            bounds = [(start, min(start+block, total)) for start in range(offset, min(offset+4*block, total), block)]
            for payload in pool.map(fetch, bounds):
                handle.write(payload)
                offset += len(payload)
            handle.flush()
            print(f"GOLOS: {offset//(1024*1024)}/{total//(1024*1024)} MiB", flush=True)
    partial.replace(target)
    return target


def verify_golos(path: Path, expected_md5: str | None = None) -> dict:
    compressed = path.name.endswith((".gz", ".tgz"))
    opener = gzip.open if compressed else open
    digest = hashlib.md5()
    with opener(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    identity = digest.hexdigest()
    allowed = {expected_md5.lower()} if expected_md5 else OPUS_TAR_MD5 if compressed else TEST_MD5
    if identity not in allowed:
        raise ValueError(f"Контрольная сумма GOLOS не совпадает с официальной версией: {identity}")
    return {"archive_sha256": digest_file(path), "archive_bytes": path.stat().st_size, "uncompressed_tar_md5": identity,
            "checksum_sources": CHECKSUM_SOURCES, "source": GOLOS,
            "speaker_disjoint": False, "license": "GOLOS publisher ShareAlike license"}


def acquire_golos(cache: Path, archive: Path | None = None, expected_md5: str | None = None) -> tuple[Path, dict]:
    from filelock import FileLock
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "download.lock", timeout=60*60*4):
        return _acquire_golos(cache, archive, expected_md5)


def _acquire_golos(cache: Path, archive: Path | None = None, expected_md5: str | None = None) -> tuple[Path, dict]:
    cache.mkdir(parents=True, exist_ok=True)
    if archive is not None:
        meta = verify_golos(archive, expected_md5)
        meta["imported_from"] = str(archive.resolve())
        return archive, meta
    errors = []
    # The publisher CDN also serves this public archive over HTTP. Accept its bytes
    # only after checking the checksum obtained from the publisher's HTTPS GitHub.
    # No credentials, private media or executable model files use this fallback.
    candidates = [(TEST_URL, "test.tar"), (TEST_URL.replace("https://", "http://", 1), "test.tar"),
                  *((url, "golos_opus.tar.gz") for url in (OPUS_URL, *OPUS_MIRRORS))]
    for url, filename in candidates:
        target = cache / filename
        try:
            print(f"GOLOS: {url}", flush=True)
            meta_path = target.with_suffix(target.suffix + ".provenance.json")
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
            ranged_download(url, target)
            meta = verify_golos(target)
            meta["download_url"] = cached_meta.get("download_url", url) if cached_meta.get("archive_sha256") == meta["archive_sha256"] else url
            write_json(meta_path, meta)
            license_path = cache / "LICENSE.pdf"
            if not license_path.is_file():
                download("https://raw.githubusercontent.com/sberdevices/golos/master/license/en_us.pdf", license_path)
            return target, meta
        except (requests.RequestException, OSError, ValueError) as exc:
            errors.append(f"{url}: {exc}")
    raise OSError("GOLOS недоступен из официальных источников: " + "; ".join(errors))


def test_member(name: str) -> bool:
    return "test" in {part.lower() for part in PurePosixPath(name.replace("\\", "/")).parts}


def golos_domain(name: str) -> str | None:
    parts = {part.lower() for part in PurePosixPath(name.replace("\\", "/")).parts}
    if any("farfield" in part for part in parts):
        return "farfield"
    if any("crowd" in part for part in parts):
        return "crowd"
    return None


def extract_golos_test(archive: Path, folder: Path) -> tuple[list[Path], dict[str, dict]]:
    """Never extract archive paths; copy regular test audio into a flat hash-named cache."""
    folder.mkdir(parents=True, exist_ok=True)
    index = folder / "index.json"
    if index.is_file():
        saved = json.loads(index.read_text(encoding="utf-8"))
        if saved.get("archive_sha256") == digest_file(archive) and all((folder / row["file"]).is_file() for row in saved["audio"]):
            return [folder / row["file"] for row in saved["audio"]], saved["metadata"]
    audio = []
    metadata = {}
    compressed = archive.name.endswith((".gz", ".tgz"))
    with tarfile.open(archive, "r|gz" if compressed else "r|") as handle:
        for member in handle:
            if not member.isfile() or member.issym() or member.islnk():
                continue
            name = member.name
            if not test_member(name):
                continue
            suffix = PurePosixPath(name).suffix.lower()
            if suffix in {".json", ".jsonl"}:
                if member.size > 32 * 1024 * 1024:
                    raise ValueError("Слишком большой манифест GOLOS")
                for line in handle.extractfile(member).read().decode("utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    original = str(row.get("audio_filepath", row.get("audio_path", "")))
                    if original:
                        metadata[PurePosixPath(original).stem] = {"text": row.get("text", ""),
                            "domain": golos_domain(name) or golos_domain(original), "original_path": original}
            elif suffix in {".wav", ".opus", ".flac"}:
                if member.size > 32 * 1024 * 1024:
                    raise ValueError("Слишком большой тестовый файл GOLOS")
                identifier = hashlib.sha256(name.encode()).hexdigest()
                filename = identifier + suffix
                target = folder / filename
                if not target.is_file():
                    target.write_bytes(handle.extractfile(member).read())
                audio.append({"file": filename, "member": name, "stem": PurePosixPath(name).stem,
                              "domain": golos_domain(name)})
    if not audio:
        raise ValueError("В архиве GOLOS не найден официальный test")
    for row in audio:
        text_meta = metadata.get(row["stem"], {})
        metadata[row["file"]] = {**text_meta, "domain": row["domain"] or text_meta.get("domain"),
                                 "original_path": row["member"], "original_id": row["stem"]}
    write_json(index, {"archive_sha256": digest_file(archive), "audio": audio, "metadata": metadata})
    return [folder / row["file"] for row in audio], metadata
