$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$detectionPython = Join-Path $projectRoot '.venv\Scripts\python.exe'

Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath $detectionPython -PathType Leaf)) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.12 environment.' }
    }

    & $detectionPython -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121 --timeout 90
    if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }

    & $detectionPython -m pip install -r requirements.txt --timeout 90
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }

    & $detectionPython -X utf8 -m scripts.download_weights
    if ($LASTEXITCODE -ne 0) { throw 'Model weight installation failed.' }
}
finally {
    Pop-Location
}
