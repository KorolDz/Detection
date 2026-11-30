"""Download a fixed revision of the PyAra dataset for local evaluation."""

from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "SpeechAntiSpoofingBenchmarks/PyAra"
REVISION = "d902f30c86074cdc56ccf174a6f769ccb518e599"
DESTINATION = Path("D:/Downloads/PyAra")


def download_pyara(destination: Path = DESTINATION) -> Path:
    return Path(snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=destination,
    ))


if __name__ == "__main__":
    print(f"Скачиваю PyAra в {DESTINATION}", flush=True)
    print(f"PyAra сохранён в {download_pyara()}")
