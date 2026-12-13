# Detection

- **Автор** — Король Денис Андреевич, Лобан Виктория Александровна
- **Специальность** — 6-05-0533-12 «Кибербезопасность», 6-05-0611-03 «Искусственный интеллект»
- **Группа** — СДП-КБ-231, СДП-ИИ-231

Detection — система локальной проверки речи и видео на признаки подделки. XLS‑R‑300M и MLP на TensorFlow выявляют синтез речи и отмечают подозрительные фрагменты. Ансамбль EfficientNet‑B4 и ViT проверяет лицевые подмены в видео. Результаты можно сохранить в истории проверок и выгрузить в JSON.

## Требования

Команды ниже предназначены для Windows PowerShell.

- Python 3.12 (64 бита) с `pip` и командой `py -3.12`.
- Git для клонирования репозитория.
- Microsoft Visual C++ Redistributable (x64) для TensorFlow. [Системные требования TensorFlow](https://www.tensorflow.org/install/pip#software-requirements)
- FFmpeg и FFprobe в `Path`.
- Интернет для установки библиотек и первой загрузки весов. Анализ файлов выполняется локально.

### Настройка FFmpeg

1. Скачайте готовую сборку из раздела **Windows EXE Files** и распакуйте архив. [Загрузки FFmpeg](https://ffmpeg.org/download.html#build-windows)
2. Откройте в Windows **Переменные среды**. Добавьте в пользовательскую переменную `Path` папку `bin` с файлами `ffmpeg.exe` и `ffprobe.exe`.
3. Откройте новое окно PowerShell и убедитесь, что обе команды показывают версию.

```powershell
ffmpeg -version
ffprobe -version
```

## Как запустить

### 1. Клонируйте репозиторий

```powershell
git clone https://github.com/KorolDz/Detection.git
Set-Location Detection
```

### 2. Установите зависимости и загрузите веса

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

Скрипт создаёт `.venv`, если окружения ещё нет, и устанавливает нужные сборки PyTorch, Torchaudio и Torchvision. Эти сборки подходят и для запуска на CPU. Остальные зависимости устанавливаются из `requirements.txt`. [Сборки PyTorch](https://pytorch.org/get-started/previous-versions/#v251)

Скрипт загружает **XLS‑R‑300M** (1,26 ГБ) с сервера PyTorch и **ViT** с Hugging Face. Чекпойнт **EfficientNet‑B4** входит в репозиторий и появляется в `data/video/weights/` при клонировании. Установщик сверяет его размер и SHA‑256.

При повторном запуске скрипт использует локальный кэш ViT и проверяет контрольные суммы XLS‑R и EfficientNet. [Происхождение XLS‑R](data/speech-tf-v2/encoder/provenance.json) · [Лицензия XLS‑R](data/speech-tf-v2/encoder/LICENSE) · [Реестр видеомоделей](config/models.yaml)

Веса речевого классификатора Keras и его порог входят в репозиторий. Датасеты понадобятся для повторного обучения и пакетной оценки.

### 3. Запустите интерфейс

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Откройте [веб-интерфейс](http://127.0.0.1:8501) и выберите режим «Речь» или «Видео».

## Использование

Для проверки из командной строки подставьте путь к своему файлу.

```powershell
.\.venv\Scripts\python.exe -m media_verify.cli analyze-speech-tf "D:\media\voice.wav" --device cpu
.\.venv\Scripts\media-verify.exe analyze "D:\media\clip.mp4" --mode video --device cpu --save
```

Для проверки речи в Streamlit и CLI поддерживаются WAV, MP3, MP4, AVI и MOV. У видео проверяется первая звуковая дорожка. Для решения нужна хотя бы одна секунда речи по Silero VAD в одном окне. Речевой отчёт показывает подозрительные фрагменты с таймкодами. Режим «Видео» принимает MP4, AVI и MOV и показывает общий вердикт, выводы по изображению и звуку и до двух кадров с таймкодами. Для файла без звуковой дорожки вердикт определяет видеомодель. Видеомодель рассчитана на лицевые подмены и лицевые манипуляции. Если лица не найдены или все видеодетекторы недоступны, визуальный вывод будет неоднозначным.

Streamlit сохраняет одну запись о проверке в SQLite и экспортирует JSON. CLI выводит тот же отчёт в stdout и сохраняет запись по `--save`. Видеооценка находится в `video.probability`, речевой логит — в `audio.raw_score`. Кадры отчёта сохраняются локально в `data/video/evidence/`, их пути в JSON указаны относительно корня проекта. Параметр `--device` в видеорежиме управляет речевой веткой, а видеомодели работают на CPU.

CLI по умолчанию использует `--device auto`, который выбирает доступное GPU-окружение или CPU. Для речи `--device cuda` запускает XLS‑R через PyTorch на совместимой NVIDIA GPU. Классификатор Keras в речевом режиме работает на CPU.

[Результаты моделей](MODEL_RESULTS.md) · [Обучение и оценка видеомоделей](scripts/video/README.md)

## Подготовка, обучение и проверка

```powershell
.\.venv\Scripts\python.exe -m media_verify.cli prepare-speech-tf --device cuda
.\.venv\Scripts\python.exe -m media_verify.cli train-speech-tf --device cuda
.\.venv\Scripts\python.exe -m media_verify.cli evaluate-speech-tf --device cuda
```

Подготовка использует зафиксированный манифест v2, локальные записи и кэш признаков. Веса `mlp.keras` и порог лежат в `data/speech-tf-v2/bundle`. Оценка по умолчанию пишет отчёт в `reports/speech-tf-v2/local`. Для отдельного эксперимента можно указать `--root` и `--output`.

Скрипты подготовки и оценки речевых наборов находятся в `scripts`.
