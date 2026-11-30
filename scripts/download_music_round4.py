"""Download selected Music Arena, Sonauto, GuitarSet and MAESTRO releases."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

from scripts.download_music_expansion import DOWNLOADS, GIGABYTE, Dataset, build_plan, download as download_hub

BATTLE_ID = r"0[0-9a-f]{7}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
ARENA_FILES = (rf"README\.md|metadata/[^/]+\.md|audio_files/[^/]+/[^/]+-{BATTLE_ID}-[ab]\.mp3"
               rf"|battle_data/[^/]+/{BATTLE_ID}\.json")
HUB = {
    "arena": Dataset("Music-Arena-Music", "music-arena/music-arena-dataset",
                     "4dbe538410a1c14eb65270839c6fcd150c65c9fe", ARENA_FILES, 1442, 1_689_659_583),
    "sonauto": Dataset("Sonauto-Music", "ai-music/ai-music-deduplicated",
                       "3cded89823b6d33bf016510fe5b9237384039fba", r"README\.md|sonauto/sonauto_000001\.tar",
                       2, 4_751_300_664),
    "guitarset": Dataset("GuitarSet-Music", "Emulated-Inc/guitar-tablature-transcription",
                         "e1afc7b196ef9731b3dfca6a5af10377afc3f56d", r"audio_mono-mic\.zip|annotation\.zip",
                         2, 696_060_555),
    "maestro": Dataset("MAESTRO-Music", "ddPn08/maestro-v3.0.0",
                       "67e586b1dcf5925c94a6729fcd5eb7f23d504fac", r"2017/[^/]+\.wav|maestro-v3\.0\.0\.csv|LICENSE",
                       142, 11_161_536_289),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", action="append", choices=HUB, help="Можно указать несколько раз")
    parser.add_argument("--output", type=Path, default=DOWNLOADS)
    parser.add_argument("--plan", action="store_true", help="Показать состав и объём без сети и записи")
    args = parser.parse_args()
    selected = {key: HUB[key] for key in dict.fromkeys(args.dataset or HUB)}
    for dataset in selected.values():
        print(f"{args.output / dataset.folder} | {dataset.total_bytes / GIGABYTE:.3f} ГБ", flush=True)
    print(f"Всего {sum(dataset.total_bytes for dataset in selected.values()) / GIGABYTE:.3f} ГБ", flush=True)
    if args.plan:
        return
    api = HfApi()
    plans = {key: build_plan(dataset, api) for key, dataset in selected.items()}
    for key, dataset in selected.items():
        workers = 6 if key in {"arena", "maestro"} else 1
        download_hub(dataset, args.output / dataset.folder, plans[key], workers=workers)


if __name__ == "__main__":
    main()
