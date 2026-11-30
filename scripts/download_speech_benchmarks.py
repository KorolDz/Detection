"""Download three speech evaluation datasets into separate folders."""

import argparse
import hashlib
import sys
from pathlib import Path

from filelock import FileLock, Timeout
from huggingface_hub import HfApi, snapshot_download

from media_verify.custom_sources import download


DOWNLOADS = Path("D:/Downloads")
DATASETS = ("In-The-Wild", "ASVspoof5", "HIR-SDD")
GB = 1_000_000_000
LIMIT_BYTES = 80 * GB
HUB = {
    "In-The-Wild": ("mueller91/In-The-Wild", "eee168f92c367f8c82ff2cf42b6f61e362fd6211"),
    "HIR-SDD": ("marsianin500/HIR-SDD", "ab5510b600d1efc98a7b6ec70f775f6560489aad"),
}
ASVSPOOF5_URL = "https://zenodo.org/records/14498691/files"
# Published MD5 and exact byte count for each selected Zenodo file.
ASVSPOOF5_FILES = {
    "README.txt": ("784002b8449ba1eeecc042bfad285de7", 12_131),
    "LICENSE.txt": ("9cbefc63251e8cbc8eb22e62cd6fe584", 19_940),
    "ASVspoof5_protocols.tar.gz": ("865d0e894ea9f686f0f37e5ae3ae3616", 20_669_392),
    "flac_E_aa.tar": ("a8c800766f3d4ef87971e2b4f29663e2", 8_449_781_760),
    "flac_E_ab.tar": ("c35064188f54f07c87aba58de22534a0", 8_459_868_160),
    "flac_E_ad.tar": ("626a080e994b05df49c577d7b3dede8d", 8_467_200_000),
    "flac_E_ae.tar": ("05f19a5e64fa556714ae1b38eb2ea70b", 8_456_785_920),
    "flac_E_af.tar": ("2ca2f52a3bbf827f7ec155ecb47e85d6", 8_457_410_560),
    "flac_E_ah.tar": ("eaf885b1299a61eb07f71e82e96dba37", 8_455_321_600),
    "flac_E_aj.tar": ("c50281c8233af6f3b0899604d21ade44", 8_623_206_400),
}


def payload_bytes(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*")
               if ".cache" not in path.relative_to(folder).parts
               and path.suffix not in {".part", ".download", ".lock"} and path.is_file())


def total_payload_bytes(root: Path) -> int:
    return sum(payload_bytes(root / name) for name in DATASETS)


def check_budget(destination: Path, sizes: dict[str, int]) -> None:
    used = total_payload_bytes(destination.parent)
    added = 0
    for name, size in sizes.items():
        target = destination / name
        existing = target.stat().st_size if target.is_file() else 0
        added += max(0, size - existing)
    if used + added > LIMIT_BYTES:
        raise ValueError(f"Общий объём превысит 80 ГБ. Сейчас {used / GB:.2f} ГБ, "
                         f"с этим набором потребуется до {(used + added) / GB:.2f} ГБ.")


def matches_zenodo_file(path: Path, expected: str, size: int) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest() == expected


def download_zenodo_file(target: Path, expected: str, size: int) -> None:
    if matches_zenodo_file(target, expected, size):
        return
    staging = target.with_name(target.name + ".download")
    print(f"ASVspoof5: {target.name}", flush=True)
    download(f"{ASVSPOOF5_URL}/{target.name}?download=1", staging, size=size)
    if not matches_zenodo_file(staging, expected, size):
        staging.unlink(missing_ok=True)
        raise OSError(f"Размер или MD5 не совпали для {target.name}. Повторите команду загрузки ASVspoof5.")
    staging.replace(target)


def download_hub(name: str, destination: Path) -> None:
    repo, revision = HUB[name]
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True, timeout=60)
    if not info.sha or not info.siblings:
        raise OSError(f"Hugging Face не вернул список файлов для {name}")
    sizes = {}
    for item in info.siblings:
        if item.size is None:
            raise OSError(f"Hugging Face не указал размер {item.rfilename} для проверки лимита.")
        sizes[item.rfilename] = item.size
    check_budget(destination, sizes)
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=destination, revision=info.sha)
    for filename, size in sizes.items():
        path = destination / filename
        if not path.is_file() or path.stat().st_size != size:
            raise OSError(f"Загрузка неполная. Проверьте {filename} и повторите команду.")


def download_dataset(name: str, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if name == "ASVspoof5":
        check_budget(destination, {name: size for name, (_, size) in ASVSPOOF5_FILES.items()})
        for filename, (expected, size) in ASVSPOOF5_FILES.items():
            download_zenodo_file(destination / filename, expected, size)
    else:
        download_hub(name, destination)


def download_selected(names) -> int:
    failed = False
    for name in dict.fromkeys(names):
        destination = DOWNLOADS / name
        print(f"Загрузка {name} в {destination}", flush=True)
        try:
            download_dataset(name, destination)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Не удалось скачать {name}. {exc}", file=sys.stderr)
            failed = True
        else:
            print(f"{name} сохранён в {destination}", flush=True)
    print(f"Общий объём файлов в трёх папках: {total_payload_bytes(DOWNLOADS) / GB:.2f} ГБ из 80 ГБ.")
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Скачать размеченные наборы для проверки детектора речи в пределах 80 ГБ")
    parser.add_argument("--dataset", choices=DATASETS, action="append",
                        help="Имя набора. Можно указать несколько раз. По умолчанию скачиваются все три.")
    args = parser.parse_args(argv)
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(DOWNLOADS / ".speech-benchmarks.lock", timeout=0):
            return download_selected(args.dataset or DATASETS)
    except Timeout:
        print("Другая копия скрипта уже скачивает наборы в Downloads.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
