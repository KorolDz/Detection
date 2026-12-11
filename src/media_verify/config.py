import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPEECH_TF_ACTIVE_VERSION = "v2"
SPEECH_TF_ACTIVE_ROOT = PROJECT_ROOT / "data/speech-tf-v2"
SPEECH_TF_ACTIVE_REPORTS = PROJECT_ROOT / "reports/speech-tf-v2/local"
SPEECH_TF_REPORTS = PROJECT_ROOT / "reports/speech-tf-mlp"
AASIST_CONFIG = PROJECT_ROOT / "vendor" / "aasist" / "AASIST.conf"
AASIST_CODE = PROJECT_ROOT / "vendor" / "aasist" / "AASIST.py"
AASIST_WEIGHTS = PROJECT_ROOT / "models" / "aasist" / "AASIST.pth"
CALIBRATION_FILE = PROJECT_ROOT / "calibration.json"
CUSTOM_BUNDLE = Path(os.getenv("MEDIA_VERIFY_CUSTOM_BUNDLE") or PROJECT_ROOT / "models" / "custom").expanduser()
DB_FILE = PROJECT_ROOT / "analysis.sqlite3"
SAMPLE_RATE = 16_000
SPEECH_SAMPLES = 64_600
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
ANALYSIS_INPUT_EXTENSIONS = (".wav", ".mp3", *VIDEO_EXTENSIONS)
SUPPORTED_EXTENSIONS = {*ANALYSIS_INPUT_EXTENSIONS, ".flac", ".ogg", ".opus", ".m4a", ".aac", ".webm"}

