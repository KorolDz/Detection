import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MUSIC_TF_ACTIVE_ROOT = PROJECT_ROOT / "data/music-tf-v4"
MUSIC_TF_ACTIVE_SOURCE = PROJECT_ROOT / "data/music-expanded-v4"
MUSIC_TF_ACTIVE_REPORTS = PROJECT_ROOT / "reports/music-tf-v4"
SPEECH_TF_ACTIVE_VERSION = "v2"
SPEECH_TF_ACTIVE_ROOT = PROJECT_ROOT / "data/speech-tf-v2"
SPEECH_TF_ACTIVE_REPORTS = PROJECT_ROOT / "reports/speech-tf-v2/local"
SPEECH_TF_REPORTS = PROJECT_ROOT / "reports/speech-tf-mlp"
AASIST_CONFIG = PROJECT_ROOT / "vendor" / "aasist" / "AASIST.conf"
AASIST_CODE = PROJECT_ROOT / "vendor" / "aasist" / "AASIST.py"
AASIST_WEIGHTS = PROJECT_ROOT / "models" / "aasist" / "AASIST.pth"
SONICS_CODE = PROJECT_ROOT / "vendor" / "sonics"
MUSIC_VARIANT = os.getenv("MEDIA_VERIFY_MUSIC_VARIANT", "beta-120s")
SONICS_WEIGHTS = PROJECT_ROOT / "models" / "sonics" / MUSIC_VARIANT
SONICS_MODEL_ID = f"awsaf49/sonics-spectttra-{MUSIC_VARIANT}"
CALIBRATION_FILE = PROJECT_ROOT / "calibration.json"
CUSTOM_BUNDLE = Path(os.getenv("MEDIA_VERIFY_CUSTOM_BUNDLE") or PROJECT_ROOT / "models" / "custom").expanduser()
DEFAULT_MUSIC_WIDEBAND_BUNDLE = PROJECT_ROOT / "models" / "music-wideband"
MUSIC_WIDEBAND_BUNDLE = Path(os.getenv("MEDIA_VERIFY_MUSIC_BUNDLE") or DEFAULT_MUSIC_WIDEBAND_BUNDLE).expanduser()
DB_FILE = PROJECT_ROOT / "analysis.sqlite3"
SAMPLE_RATE = 16_000
MUSIC_WIDEBAND_RATE = 44_100
MUSIC_DATA_LIMITS = (3000, 450, 450)
SPEECH_SAMPLES = 64_600
MUSIC_SECONDS = 120
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
ANALYSIS_INPUT_EXTENSIONS = (".wav", ".mp3", *VIDEO_EXTENSIONS)
SUPPORTED_EXTENSIONS = {*ANALYSIS_INPUT_EXTENSIONS, ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm"}

