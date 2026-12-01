# Detection

Локальная проверка речи, музыки и лицевых подмен в видео. В режиме речи XLS-R-300M извлекает признаки, а MLP на TensorFlow оценивает синтез. Требуется хотя бы одна секунда речи по Silero VAD в одном окне. Режим музыки проверяет полную генерацию трека и требует хотя бы одно пригодное 12-секундное окно. Режим видео проверяет кадры ансамблем ViT и двух EfficientNet и одновременно анализирует речь на первой звуковой дорожке.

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
.\.venv\Scripts\python.exe -m pip install torch==2.5.1+cu121 torchaudio==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -e ".[speech-tf,music-tf,video]"
```

Установите веса для речи и видео одной командой из корня проекта.

```powershell
.\.venv\Scripts\python.exe -m scripts.download_weights
```

Скрипт загружает **XLS‑R‑300M** (1,26 ГБ) с сервера PyTorch и **ViT** с Hugging Face. Два чекпойнта **EfficientNet** входят в репозиторий и появляются в `data/video/weights/` при клонировании. Установщик сверяет их контрольные суммы.

При повторном запуске скрипт использует локальный кэш ViT и проверяет контрольные суммы XLS‑R и EfficientNet. [Происхождение XLS‑R](data/speech-tf-v2/encoder/provenance.json) · [Лицензия XLS‑R](data/speech-tf-v2/encoder/LICENSE) · [Реестр видеомоделей](config/models.yaml)

Установите указанные сборки PyTorch и Torchaudio и для запуска на CPU. Речевой комплект сверяет эти версии при загрузке. Веса классификаторов Keras и пороги входят в репозиторий. Для анализа музыки достаточно музыкального комплекта. Датасеты понадобятся для повторного обучения и пакетной оценки.

## Запуск

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m media_verify.cli analyze-speech-tf "D:\media\voice.wav" --device cpu
.\.venv\Scripts\python.exe -m media_verify.cli analyze-music-tf "D:\media\song.wav" --device cpu
.\.venv\Scripts\media-verify.exe analyze "D:\media\clip.mp4" --mode video --device cpu --save
```

В Streamlit выберите «Речь», «Музыка» или «Видео». Для проверки речи в Streamlit и CLI поддерживаются WAV, MP3, MP4, AVI и MOV. У видео проверяется первая звуковая дорожка. Речевой отчёт показывает подозрительные фрагменты с таймкодами, музыкальный — оценки окон. Режим «Видео» принимает MP4, AVI и MOV и показывает общий вердикт, выводы по изображению и звуку и до двух кадров с таймкодами. Для файла без звуковой дорожки вердикт определяет видеомодель. Видеомодель рассчитана на лицевые подмены и лицевые манипуляции. Если лица не найдены или все видеодетекторы недоступны, визуальный вывод будет неоднозначным.

Streamlit сохраняет одну запись о проверке в SQLite и экспортирует JSON. CLI выводит тот же отчёт в stdout и сохраняет запись по `--save`. Видеооценка находится в `video.probability`, речевой логит — в `audio.raw_score`. Кадры отчёта сохраняются локально в `data/video/evidence/`, их пути в JSON указаны относительно корня проекта. Параметр `--device` в видеорежиме управляет речевой веткой, а видеомодели работают на CPU.

CLI по умолчанию использует `--device auto`, который выбирает доступное GPU-окружение или CPU. Для речи `--device cuda` запускает XLS‑R через PyTorch на совместимой NVIDIA GPU. Классификатор Keras в речевом режиме работает на CPU.

Для GPU-анализа музыки на Windows запустите Docker Desktop с WSL2 и соберите образ. Затем используйте `--device cuda` в CLI или задайте `$env:MEDIA_VERIFY_MUSIC_DEVICE = "cuda"` перед запуском Streamlit.

```powershell
docker --context desktop-linux build -f Dockerfile.music-gpu -t detection-music-tf:2.21 .
.\.venv\Scripts\python.exe -m media_verify.cli analyze-music-tf "D:\media\song.wav" --device cuda
```

[Результаты аудиомоделей](MODEL_RESULTS.md) · [Обучение и оценка видеомоделей](scripts/video/README.md)

## Подготовка, обучение и проверка

```powershell
.\.venv\Scripts\python.exe -m media_verify.cli prepare-speech-tf --device cuda
.\.venv\Scripts\python.exe -m media_verify.cli train-speech-tf --device cuda
.\.venv\Scripts\python.exe -m media_verify.cli evaluate-speech-tf --device cuda
```

Подготовка использует зафиксированный манифест v2, локальные записи и кэш признаков. Веса `mlp.keras` и порог лежат в `data/speech-tf-v2/bundle`. Оценка по умолчанию пишет отчёт в `reports/speech-tf-v2/local`. Для отдельного эксперимента можно указать `--root` и `--output`.

Скрипты подготовки и оценки речевых и музыкальных наборов находятся в `scripts`. Активный музыкальный комплект лежит в `data/music-tf-v4/bundle`.
