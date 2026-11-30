# Detection

Локальная проверка речи и музыки в аудио и видео. В режиме речи XLS-R-300M извлекает признаки, а MLP на TensorFlow оценивает синтез. Требуется хотя бы одна секунда речи по Silero VAD в одном окне. Режим музыки проверяет полную генерацию трека и требует хотя бы одно пригодное 12-секундное окно.

## Установка

Нужны Python 3.12, Git и FFmpeg. Команды ниже предназначены для Windows PowerShell.

1. Скачайте готовую сборку FFmpeg из раздела **Windows EXE Files** и распакуйте архив. [Скачать FFmpeg](https://ffmpeg.org/download.html#build-windows)
2. Откройте в Windows **Переменные среды**. В пользовательскую переменную `Path` добавьте папку `bin`, в которой находятся `ffmpeg.exe` и `ffprobe.exe`, например `C:\ffmpeg\bin`.
3. Откройте новое окно PowerShell и убедитесь, что обе команды показывают версию.

```powershell
ffmpeg -version
ffprobe -version
```

Затем клонируйте репозиторий и установите зависимости Python.

```powershell
git clone https://github.com/KorolDz/Detection.git
Set-Location Detection
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -e ".[speech-tf,music-tf]"
```

Для режима речи один раз скачайте энкодер XLS‑R‑300M размером 1,26 ГБ с сервера PyTorch. Команда сохраняет его в `data/speech-tf-v2/encoder/` и сверяет SHA‑256 с [provenance.json](data/speech-tf-v2/encoder/provenance.json). [Лицензия энкодера](data/speech-tf-v2/encoder/LICENSE)

```powershell
.\.venv\Scripts\python.exe -c "from media_verify.config import SPEECH_TF_ACTIVE_ROOT; from media_verify.speech_tf import acquire_encoder; print(acquire_encoder(SPEECH_TF_ACTIVE_ROOT))"
```

Установите указанные сборки PyTorch и Torchaudio и для запуска на CPU. Речевой комплект сверяет эти версии при загрузке. Веса классификаторов Keras и пороги входят в репозиторий. Для анализа музыки достаточно музыкального комплекта. Датасеты понадобятся для повторного обучения и пакетной оценки.

## Запуск

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m media_verify.cli analyze-speech-tf "D:\media\voice.wav" --device cpu
.\.venv\Scripts\python.exe -m media_verify.cli analyze-music-tf "D:\media\song.wav" --device cpu
```

В Streamlit выберите «Речь» или «Музыка». Поддерживаются WAV, MP3, MP4, AVI и MOV. У видео анализируется первая звуковая дорожка. Веб-интерфейс сохраняет историю в SQLite и экспортирует JSON. Речевой режим показывает подозрительные фрагменты с таймкодами, музыкальный — оценки окон.

CLI по умолчанию использует `--device auto`, который выбирает доступное GPU-окружение или CPU. Для речи `--device cuda` запускает XLS‑R через PyTorch на совместимой NVIDIA GPU. Классификатор Keras в речевом режиме работает на CPU.

Для GPU-анализа музыки на Windows запустите Docker Desktop с WSL2 и соберите образ. Затем используйте `--device cuda` в CLI или задайте `$env:MEDIA_VERIFY_MUSIC_DEVICE = "cuda"` перед запуском Streamlit.

```powershell
docker --context desktop-linux build -f Dockerfile.music-gpu -t detection-music-tf:2.21 .
.\.venv\Scripts\python.exe -m media_verify.cli analyze-music-tf "D:\media\song.wav" --device cuda
```

[Результаты обеих моделей](MODEL_RESULTS.md)

## Подготовка, обучение и проверка

```powershell
.\.venv\Scripts\python.exe -m media_verify.cli prepare-speech-tf --device cuda
.\.venv\Scripts\python.exe -m media_verify.cli train-speech-tf --device cuda
.\.venv\Scripts\python.exe -m media_verify.cli evaluate-speech-tf --device cuda
```

Подготовка использует зафиксированный манифест v2, локальные записи и кэш признаков. Веса `mlp.keras` и порог лежат в `data/speech-tf-v2/bundle`. Оценка по умолчанию пишет отчёт в `reports/speech-tf-v2/local`. Для отдельного эксперимента можно указать `--root` и `--output`.

Скрипты подготовки и оценки речевых и музыкальных наборов находятся в `scripts`. Активный музыкальный комплект лежит в `data/music-tf-v4/bundle`.
