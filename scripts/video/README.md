# Обучение собственных моделей-детекторов (Kaggle GPU)

Собственные модели — это timm-классификаторы лиц, обученные на крупных открытых
датасетах. На выходе получается `.pth` (state_dict), который сразу читает
`../../src/media_verify/video/detectors/timm_classifier.py`. Локальный GPU не требуется: обучение
выполняется в облаке, а инференс — локально на CPU.

## Быстрый старт: готовый Kaggle-ноутбук

Всё описано в [kaggle_deepfake_training.ipynb](kaggle_deepfake_training.ipynb):
подключение датасета, извлечение лиц, обучение, экспорт `.pth` и упаковка
результата в `kaggle_artifacts.zip`. Достаточно включить GPU, указать путь к
датасету и дать ноутбуку код проекта (`REPO_URL` для GitHub или `CODE_DATASET`
для Kaggle-датасета с папкой проекта). Действия ниже — ручной вариант того же.

## Что даёт своя модель в ансамбле

Готовые HF-модели обучены на FF++ и Celeb-DF. Свои модели обучаются на **другом**
датасете (например, DFDC) — за счёт этого ансамбль устойчивее к кросс-датасетным
атакам, что напрямую повышает итоговую точность голосования.

## Датасеты

| Датасет | Лицензия/доступ | Примечание |
|---|---|---|
| **140k Real and Fake Faces** | публичный (Kaggle) | проще всего, изображения готовы |
| **Celeb-DF v2** | по запросу / Kaggle-зеркала | видео, нужен этап extract_faces |
| **DFDC** | Kaggle (facebook) | очень большой, видео |
| **FaceForensics++** | по запросу | эталон для сравнения |

## Порядок работы на Kaggle

1. Создайте Notebook, включите GPU (`Settings → Accelerator → GPU T4 x2`).
2. Добавьте датасет через `Add Input → Datasets`.
3. В первой ячейке склонируйте проект (или загрузите папку проекта как
   Kaggle Dataset):

   ```bash
   !git clone https://github.com/<ваш-логин>/<репозиторий>.git
   %cd <репозиторий>
   !pip install -q timm scikit-learn opencv-python-headless 'mtcnn[tensorflow]==1.0.0'
   %env PYTHONPATH=./src
   ```

4. Если датасет — **изображения** (например, 140k faces), они уже лежат в формате
   `real/` и `fake/`. Если **видео** — сначала извлеките кропы лиц:

   ```bash
   !python scripts/video/extract_faces.py \
       --src /kaggle/input/celeb-df-v2 \
       --out /kaggle/working/faces_celebdf \
       --per-video 8 --size 256
   ```

5. Запустите обучение:

   ```bash
   !python scripts/video/train.py \
       --data /kaggle/working/faces_celebdf \
       --arch efficientnet_b4 \
       --image-size 224 --epochs 15 --batch-size 32 \
       --out /kaggle/working/effnet_b4_celebd_fake.pth \
       --metrics-out /kaggle/working/metrics.json
   ```

6. Скачайте `.pth` из `/kaggle/working` и положите в `data/video/weights/` проекта.

## Подключение обученной модели к ансамблю

В `config/models.yaml` включите соответствующую запись (или добавьте новую):

```yaml
  - id: own_effnet_celebdf
    name: "EfficientNet-B4 (Celeb-DF, своя)"
    type: timm_classifier
    dataset: "Celeb-DF"
    enabled: true
    params:
      arch: efficientnet_b4          # должна совпадать с --arch при обучении
      weights_path: data/video/weights/effnet_b4_celebd_fake.pth
      image_size: 224
      fake_index: 0                  # см. вывод train.py (class_to_idx)
```

`fake_index` берите из строки `Индекс класса fake: ...` в логе обучения.

## Проверка

```bash
media-verify analyze example.mp4 --mode video --device cpu
```

## Замечания

- `--val-frac` делит данные случайно по кадрам. Если возможно, делите по
  субъектам/видео (без пересечения людей), иначе метрики завышены.
- Для честной оценки кросс-датасетной устойчивости обучайте на одном датасете,
  а в `src/media_verify/video/evaluation` проверяйте на другом.

## Полный пайплайн: обучение → оценка → подключение

1. **Обучение** (Kaggle GPU, ноутбук или вручную) → получаете `data/video/weights/*.pth`
   и `metrics.json` с полем `fake_index`.
2. **Подключение**: в `config/models.yaml` включите запись своей модели
   (`enabled: true`) и укажите `weights_path` и `fake_index`. Проверьте, что
   модель загрузилась:

   ```powershell
   media-verify analyze example.mp4 --mode video --device cpu
   ```

   В JSON проверьте, что у модели в `video.detectors` есть значение `prob_fake`.

3. **Оценка** на размеченном наборе (структура `real/` + `fake/`):

   ```powershell
   python scripts/video/evaluate.py --data data\test_celebdf --json-out reports\eval.json
   ```

   Скрипт печатает Accuracy / ROC-AUC / EER для **ансамбля** и **каждой модели**
   отдельно; `reports\eval.json` — готовые числа для отчёта. Чтобы получить
   честную метрику, берите датасет, который модели не видели при обучении.

4. **Сравнение стратегий голосования** — тот же запуск с разным `--method`:

   ```powershell
   python scripts/video/evaluate.py --data data\test_celebdf --method soft_voting
   python scripts/video/evaluate.py --data data\test_celebdf --method hard_voting
   ```

5. **Stacking** (опционально, повышает точность, если модели ошибаются
   по-разному):

   ```powershell
   python scripts/video/train_meta.py --data data\val --out data\video\weights\meta_stacking.joblib
   ```

   Затем в `config/models.yaml`: `fusion.method: stacking`,
   `fusion.stacking_model: data/video/weights/meta_stacking.joblib`.
   При отсутствии мета-модели или признаков ансамбль автоматически
   откатывается на `soft_voting` (без падения).


## Локальные веса

Чекпойнт EfficientNet‑B4 в `data/video/weights/` входит в Git.
Штатный ансамбль использует B4 и ViT с весами `6:1` и порогом 0,5.
Единый установщик проверяет размер и SHA‑256 чекпойнта B4 и скачивает ViT.
Для дополнительной обученной модели скопируйте чекпойнт из Kaggle Output.
Команда приведена в [инструкции по установке](../../README.md#установка).
