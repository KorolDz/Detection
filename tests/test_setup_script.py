import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


POWERSHELL = shutil.which("powershell.exe")
SETUP = Path(__file__).resolve().parents[1] / "scripts" / "setup.ps1"


@pytest.fixture
def setup_workspace():
    # Keep Windows PowerShell's native executable path short.
    parent = SETUP.parents[1] / "data" / "test-temp"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="setup-test-", dir=parent) as folder:
        yield Path(folder)


@pytest.mark.skipif(os.name != "nt" or not POWERSHELL, reason="Windows PowerShell is required")
@pytest.mark.parametrize("failed_step", [0, 1, 2, 3])
def test_setup_runs_from_project_root_and_stops_on_failure(setup_workspace, failed_step):
    root = setup_workspace / "project with spaces"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    script = scripts / SETUP.name
    shutil.copyfile(SETUP, script)
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")], check=True, timeout=30)

    log = setup_workspace / "calls.jsonl"
    (setup_workspace / "sitecustomize.py").write_text(
        'import json, os, sys\n'
        'from pathlib import Path\n'
        'log = Path(os.environ["DETECTION_SETUP_TEST_LOG"])\n'
        'step = len(log.read_text().splitlines()) + 1 if log.exists() else 1\n'
        'with log.open("a", encoding="utf-8") as file:\n'
        '    file.write(json.dumps({"cwd": os.getcwd(), "args": sys.orig_argv[1:]}) + "\\n")\n'
        'os._exit(9 if step == int(os.environ["DETECTION_SETUP_TEST_FAIL"]) else 0)\n',
        encoding="utf-8",
    )
    result = subprocess.run(
        [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        cwd=setup_workspace,
        env={**os.environ, "PYTHONPATH": str(setup_workspace), "DETECTION_SETUP_TEST_LOG": str(log),
             "DETECTION_SETUP_TEST_FAIL": str(failed_step)},
        capture_output=True,
        text=True,
        errors="replace",
        timeout=30,
    )
    assert log.is_file(), (result.stdout, result.stderr)
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    expected = [
        ["-m", "pip", "install", "torch==2.5.1+cu121", "torchaudio==2.5.1+cu121",
         "torchvision==0.20.1+cu121", "--index-url", "https://download.pytorch.org/whl/cu121", "--timeout", "90"],
        ["-m", "pip", "install", "-r", "requirements.txt", "--timeout", "90"],
        ["-X", "utf8", "-m", "scripts.download_weights"],
    ]
    assert (result.returncode != 0) == bool(failed_step), result.stderr
    assert [call["args"] for call in calls] == expected[:failed_step or len(expected)]
    assert all(Path(call["cwd"]) == root for call in calls)
