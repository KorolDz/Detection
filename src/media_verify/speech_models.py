"""Frozen author checkpoints, strict fairseq-to-Torchaudio conversion and provenance."""

import gc
import hashlib
import importlib.util
import json
import pickle
import re
import shutil
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from safetensors import SafetensorError
from torchaudio.models import wav2vec2_model
from torchaudio.models.wav2vec2.utils.import_fairseq import _convert_state_dict

from .config import PROJECT_ROOT

ROOT = PROJECT_ROOT / "models/speech-xlsr"
VENDOR = PROJECT_ROOT / "vendor/speech_xlsr"
MODEL_IDS = ("tcm_add", "xlsr_aasist_df")
NAMES = {"tcm_add": "TCM-ADD · XLS-R", "xlsr_aasist_df": "XLS-R + AASIST DF"}
TCM_FOLDER = "https://entuedu-my.sharepoint.com/:f:/g/personal/truongdu001_e_ntu_edu_sg/El7AV62BKkdKhOYCyB3s2EkBLr-aVdj0doH0HNj9mTIsGA?e=aOlRCB"
DF_FOLDER = "https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB"
DF_FILE_ID = "1JHBClArVdM-Cr1b8In1iakTV_TvC3HvG"


def digest_file(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def vendor_module(name: str):
    package = "_media_verify_speech_vendor"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(VENDOR)]
        sys.modules[package] = module
    key = f"{package}.{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, VENDOR / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def xlsr_config() -> dict:
    # Bare model: the bundle wrapper normalizes the waveform, unlike the authors.
    return dict(extractor_mode="layer_norm", extractor_conv_layer_config=[
        (512, 10, 5), (512, 3, 2), (512, 3, 2), (512, 3, 2),
        (512, 3, 2), (512, 2, 2), (512, 2, 2)], extractor_conv_bias=True,
        encoder_embed_dim=1024, encoder_projection_dropout=0., encoder_pos_conv_kernel=128,
        encoder_pos_conv_groups=16, encoder_num_layers=24, encoder_num_heads=16,
        encoder_attention_dropout=0., encoder_ff_interm_features=4096,
        encoder_ff_interm_dropout=0., encoder_dropout=0., encoder_layer_norm_first=True,
        encoder_layer_drop=0., aux_num_out=None)


def checkpoint_state(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(9)
        if len(prefix) == 9 and prefix[8:9] == b"{" and 0 < int.from_bytes(prefix[:8], "little") < 16*1024*1024:
            from safetensors.torch import load_file
            payload = load_file(str(path), device="cpu")
        else:
            try:
                payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            except RuntimeError as exc:
                if "mmap can only be used" not in str(exc):
                    raise
                payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict):
            for key in ("state_dict", "model"):
                if key in payload and isinstance(payload[key], dict):
                    payload = payload[key]
                    break
        if not isinstance(payload, dict) or not payload:
            raise ValueError("Checkpoint не содержит state_dict")
        state = {key.removeprefix("module."): value for key, value in payload.items()}
        if len(state) != len(payload):
            raise ValueError("Повторные ключи параметров после удаления module. префикса")
        if not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
            raise ValueError("Ожидаются только тензоры параметров")
        if not any(key.startswith("ssl_model.model.") for key in state):
            raise ValueError("Нет обученного энкодера ssl_model.model; базовый XLS-R не подходит")
        return {key: value.float() if value.is_floating_point() else value for key, value in state.items()}
    except (OSError, RuntimeError, EOFError, ValueError, TypeError, pickle.UnpicklingError, SafetensorError) as exc:
        raise ValueError(f"Несовместимый или повреждённый checkpoint {path.name}: {exc}") from exc


def split_state(state: dict) -> tuple[dict, dict]:
    prefix = "ssl_model.model."
    encoder = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    head = {k: v for k, v in state.items() if not k.startswith(prefix)}
    return _convert_state_dict(encoder), head


class NativeSSL(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.out_dim = 1024

    def extract_feat(self, samples: torch.Tensor) -> torch.Tensor:
        if samples.ndim == 3:
            samples = samples[:, :, 0]
        return self.model(samples)[0]


def build_head(model_id: str, ssl: nn.Module, state: dict, device: str = "cpu") -> nn.Module:
    if model_id == "tcm_add":
        width = state["LL.weight"].shape[0]
        layers = {int(key.split(".")[2]) for key in state if key.startswith("conformer.encoder_blocks.")}
        heads = state["conformer.encoder_blocks.0.attn.fn.pos_embed"].shape[1]
        kernel = state["conformer.encoder_blocks.0.conv.net.4.conv.weight"].shape[-1]
        args = SimpleNamespace(emb_size=width, num_encoders=len(layers), heads=heads, kernel_size=kernel)
        return vendor_module("tcm_model").Model(args, device, ssl)
    if model_id == "xlsr_aasist_df":
        return vendor_module("aasist_model").Model(None, device, ssl)
    raise ValueError(f"Неизвестная речевая модель: {model_id}")


def build_model(model_id: str, state: dict) -> nn.Module:
    encoder_state, head_state = split_state(state)
    # Meta avoids keeping two randomly initialized 300M encoders in RAM.
    with torch.device("meta"):
        encoder = wav2vec2_model(**xlsr_config())
    encoder.load_state_dict(encoder_state, strict=True, assign=True)
    head = build_head(model_id, NativeSSL(encoder), head_state)
    expected = {k for k in head.state_dict() if not k.startswith("ssl_model.model.")}
    if set(head_state) != expected:
        raise ValueError(f"Параметры классификатора не совпадают: missing={sorted(expected-set(head_state))}, unexpected={sorted(set(head_state)-expected)}")
    # Encoder already loaded strictly; preserve its native names while loading the head.
    head.load_state_dict({**head.state_dict(), **head_state}, strict=True)
    head.requires_grad_(False)
    return head.eval()


def resolve_model(model_id: str, root: Path = ROOT) -> str:
    if model_id == "auto":
        selection = root / "selection.json"
        if not selection.is_file():
            raise FileNotFoundError("Победитель ещё не выбран. Выполните calibrate-speech или выберите модель явно.")
        model_id = json.loads(selection.read_text(encoding="utf-8"))["model_id"]
    if model_id not in MODEL_IDS:
        raise ValueError(f"speech_model: auto, {', '.join(MODEL_IDS)}")
    return model_id


@dataclass
class SpeechModel:
    model_id: str
    model: nn.Module
    model_sha256: str
    device: str
    provenance: dict

    def score(self, samples: np.ndarray) -> float:
        with torch.inference_mode():
            output = self.model(torch.from_numpy(np.asarray(samples, dtype=np.float32)[None]).to(self.device))
            logits = output[0] if isinstance(output, tuple) else output
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError("Модель вернула некорректные или нечисловые логиты")
            return -float(logits[0, 1].cpu())

    def close(self):
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_speech_model(model_id: str, *, root: Path = ROOT, device: str = "auto") -> SpeechModel:
    model_id = resolve_model(model_id, root)
    path = root / model_id / "checkpoint.pth"
    meta_path = path.with_name("provenance.json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Нет проверенных весов {model_id}. Выполните download-speech-models; доступен --checkpoint для локального импорта.")
    provenance = json.loads(meta_path.read_text(encoding="utf-8"))
    identity = digest_file(path)
    if provenance.get("sha256") != identity or provenance.get("model_id") != model_id or provenance.get("track") != "DF":
        raise ValueError("Происхождение или SHA-256 речевого checkpoint не совпадает")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Запрошенное вычислительное устройство недоступно")
    try:
        model = build_model(model_id, checkpoint_state(path))
    except (KeyError, RuntimeError) as exc:
        raise ValueError(f"Несовместимые веса {model_id}: {str(exc)[:500]}") from exc
    model = model.to(device).eval()
    return SpeechModel(model_id, model, identity, device, provenance)


def _tcm_download(target: Path) -> str:
    import requests

    session = requests.Session()
    response = session.get(TCM_FOLDER, timeout=45)
    response.raise_for_status()
    # Resolve the anonymous sharing link first; its cookies authorize the public folder API.
    text = response.text.replace("\\u002f", "/")
    refs = re.findall(r'"FileRef"\s*:\s*"([^"\n]+)"', text)
    df = [p for p in refs if re.search(r'(?i)(?:/DF/|DF[^/]*\.pth$)', p) and p.endswith((".pth", ".pt"))]
    declared_size = None
    if not df:
        base = "https://entuedu-my.sharepoint.com/personal/truongdu001_e_ntu_edu_sg"
        folder = "/personal/truongdu001_e_ntu_edu_sg/Documents/model_checkpoints/interspeech24_tcm/DF/fixed_length"
        pending, items = [folder], []
        for _ in range(24):
            if not pending:
                break
            current = pending.pop(0)
            endpoint = base + "/_api/web/GetFolderByServerRelativeUrl('" + current + "')/"
            listing = session.get(endpoint + "Files?$select=Name,Length,ServerRelativeUrl",
                                  headers={"Accept": "application/json"}, timeout=45)
            listing.raise_for_status()
            items.extend(item for item in listing.json().get("value", []) if item["Name"].endswith((".pth", ".pt")))
            subfolders = session.get(endpoint + "Folders?$select=Name,ServerRelativeUrl",
                                     headers={"Accept": "application/json"}, timeout=45)
            subfolders.raise_for_status()
            pending.extend(item["ServerRelativeUrl"] for item in subfolders.json().get("value", [])
                           if item["ServerRelativeUrl"].startswith(folder + "/"))
        averaged = [item for item in items if "avg_5_best" in item["Name"]]
        items = averaged or items
        df = [item["ServerRelativeUrl"] for item in items]
        if len(df) == 1:
            declared_size = int(items[0]["Length"])
    if len(df) != 1:
        raise ValueError("Публичная папка TCM-ADD требует выбора DF checkpoint. Скачайте DF из авторской папки и импортируйте через --model tcm_add --checkpoint PATH --source-url URL.")
    from urllib.parse import quote
    print(f"TCM-ADD DF: {df[0].rsplit('/', 1)[-1]}", flush=True)
    url = "https://entuedu-my.sharepoint.com" + quote(df[0], safe="/") + "?download=1"
    offset = target.stat().st_size if target.is_file() else 0
    total = declared_size
    if total is not None and offset > total:
        raise ValueError("Частичный checkpoint длиннее авторского файла")
    with target.open("ab") as handle:
        while total is None or offset < total:
            end = offset + 16*1024*1024-1
            with session.get(url, headers={"Range": f"bytes={offset}-{end}"}, stream=True, timeout=(30, 90)) as response:
                response.raise_for_status()
                content_range = response.headers.get("Content-Range", "")
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if response.status_code != 206 or not match or int(match[1]) != offset:
                    raise ValueError("SharePoint не вернул запрошенный диапазон DF checkpoint")
                total = int(match[3])
                expected_end = int(match[2])+1
                for chunk in response.iter_content(256*1024):
                    handle.write(chunk)
                    offset += len(chunk)
                handle.flush()
                if offset != expected_end:
                    raise ValueError("Получен неполный диапазон checkpoint")
                if offset % (256*1024*1024) == 0 or offset == total:
                    print(f"TCM-ADD: {offset//(1024*1024)}/{total//(1024*1024)} MiB", flush=True)
    return url


def acquire_models(*, root: Path = ROOT, model_id: str = "all", checkpoint: Path | None = None,
                   source_url: str | None = None, expected_sha256: str | None = None) -> dict:
    if checkpoint is not None and (model_id not in MODEL_IDS or not source_url):
        raise ValueError("Локальный импорт требует --model и --source-url официального DF checkpoint")
    result = {}
    for key in MODEL_IDS if model_id == "all" else (model_id,):
        if key not in MODEL_IDS:
            raise ValueError("Неизвестная модель")
        folder = root / key
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "checkpoint.pth"
        partial = folder / "checkpoint.pth.part"
        try:
            if checkpoint is None and target.is_file() and (folder / "provenance.json").is_file():
                meta = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
                if digest_file(target) != meta["sha256"]:
                    raise ValueError("SHA-256 существующего checkpoint не совпадает")
                if expected_sha256 and meta["sha256"].lower() != expected_sha256.lower():
                    raise ValueError("SHA-256 существующего checkpoint не соответствует --sha256")
                result[key] = meta
                continue
            if checkpoint is not None:
                shutil.copyfile(checkpoint, partial)
                url = source_url
            elif key == "xlsr_aasist_df":
                import gdown
                url = f"https://drive.google.com/file/d/{DF_FILE_ID}/view"
                if gdown.download(id=DF_FILE_ID, output=str(partial), quiet=True, resume=True) is None:
                    raise OSError("Google Drive не вернул DF checkpoint")
            else:
                url = _tcm_download(partial)
            identity = digest_file(partial)
            if expected_sha256 and identity.lower() != expected_sha256.lower():
                raise ValueError("SHA-256 импортируемого checkpoint не совпадает")
            model = build_model(key, checkpoint_state(partial))
            del model
            gc.collect()
            partial.replace(target)
            upstream = json.loads((VENDOR / "SOURCES.json").read_text(encoding="utf-8"))[key]
            meta = {"model_id": key, "track": "DF", "sha256": identity, "source_url": url,
                    "author_folder": TCM_FOLDER if key == "tcm_add" else DF_FOLDER,
                    "upstream": upstream, "conversion": "torchaudio-2.5.1-strict", "parity": "pending"}
            write_json(folder / "provenance.json", meta)
            result[key] = meta
        except Exception as exc:
            result[key] = {"status": "unavailable", "error": str(exc)}
    return result
