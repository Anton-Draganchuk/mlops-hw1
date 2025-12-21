# MLOps HW2 — ONNX, Arithmetic Intensity, NVIDIA Triton

Работа выполнена с моделью `google/vit-base-patch16-224` (Vision Transformer, HF). Добавлен выходной `nn.Linear` проецирующий logits в `(B, 32)`. Все команды ниже запускаются из корня репозитория.

## Быстрый старт
- Установить зависимости: `pip install -r requirements.txt`
- Экспорт в ONNX + сравнение с PyTorch: `python3 scripts/export_onnx.py --local-files-only`
- Посчитать FLOPs (thop) при нужном батче: `python3 scripts/flops_thop.py --batch-sizes 1 4`
- Арифметическая интенсивность блока ViT: `python3 scripts/ai_calc.py`
- Поднять Triton на CPU: `bash triton/docker_run_server.sh`
- Проверка инференса через Triton HTTP: `python3 triton/sanity_check.py --url localhost:8000 --image image.jpg`

## Step 1. Экспорт в ONNX и проверка
- Обёртка `scripts/export_onnx.py` наследуется от `nn.Module`, сигнатура `forward(PIXEL_VALUES: Tensor) -> Tensor`. В `__init__` добавлена проекция `Linear(num_labels, 32)`.
- Экспорт: `torch.onnx.export(..., dynamo=True, input_names=["PIXEL_VALUES"], output_names=["PROJ32"], dynamic_axes={"PIXEL_VALUES": {0: "B"}, "PROJ32": {0: "B"}}, opset_version=18)`.
- ONNX лежит в `vit_proj32.onnx` (+ external data). Пример валидации на синтетике (CPU ORT):
  - `max_abs_diff ≈ 2.98e-06`
  - `mean_abs_diff ≈ 8.89e-07`

## Step 2. FLOPs и арифметическая интенсивность
- Параметры модели по ONNX: **86.6M** (`onnx` счётчик по `initializer`).
- FLOPs через `thop` (B=1) + доп. проекция: **~35.23 GFLOPs**, Params: **86.6M**. Команда: `python3 scripts/flops_thop.py --batch-sizes 1`.

### Арифметическая интенсивность (1 блок ViT, FP32)
Скрипт `scripts/ai_calc.py` считает FLOPs/байты для главных частей блока (QKV, attention матр. умножения, MLP, LayerNorm). Суммарно по блокам:

| Batch | FLOPs/block (GF) | Bytes/block (GB) | AI (FLOPs/Byte) |
|-------|------------------|------------------|-----------------|
| 1     | 2.92             | 0.058            | 50.1            |
| 4     | 11.67            | 0.148            | 78.9            |
| 32    | 93.33            | 0.985            | 94.8            |
| 128   | 373.32           | 3.85             | 96.9            |
| 512   | 1493.30          | 15.33            | 97.4            |

Замечания: softmax и LayerNorm имеют AI ≪ 1 (memory-bound), QKV/MLP матрицы имеют AI > 100 при больших батчах (compute-bound).

### Roofline vs Nvidia A10
- Теоретика A10: FP32/TF32 ≈ 31.2 TFLOPs, память ≈ 600 GB/s → наклон `~52 FLOPs/Byte`.
- Итог: при B ≥ 4 суммарный блок ViT (AI ~79–97) ограничен арифметикой; при B=1 (AI ~50) баланс на грани, softmax/LN остаются memory-bound.

## Step 3. Triton (CPU)
Каталог `triton/model_repository` содержит три модели:
- `preprocess` — Python backend, вход `RAW_IMAGE` (`TYPE_STRING`, dims `[1]`), выход `PIXEL_VALUES (3,224,224)` с resize + нормализацией `[0.5, 0.5, 0.5]`.
- `vit_onnx` — ONNXRuntime backend, вход `PIXEL_VALUES`, выход `PROJ32`. Файл `1/model.onnx` скопирован из `vit_proj32.onnx` (+ `.data`).
- `vit_ensemble` — связывает `RAW_IMAGE -> preprocess -> vit_onnx -> PROJ32`.

Запуск сервера (CPU): `bash triton/docker_run_server.sh` (пробрасывает 8000/8001/8002). Проверка: `python3 triton/sanity_check.py --url localhost:8000 --model-name vit_ensemble --image image.jpg` (без `--image` генерируется шум).

## Step 4. Нагрузка через perf_analyzer
- Базовая команда (при запущенном сервере):  
  `docker run --rm --net=host -v $(pwd)/triton/model_repository:/models nvcr.io/nvidia/tritonserver:25.08-py3 perf_analyzer --model-name=vit_onnx --concurrency-range 1:4 --shape PIXEL_VALUES:1,3,224,224 --input-data zero`
- Альтернатива: собрать `Dockerfile.perf` и вызывать `perf_analyzer` из контейнера.
- CPU-бейзлайн (ORT/Triton на M1, воспроизводится perf_analyzer для `vit_onnx`): B=1 → ~178 ms (5.6 img/s), B=4 → ~683 ms (5.9 img/s), B=8 → ~1.41 s (5.7 img/s), B=16 → ~2.85 s (5.6 img/s). Увеличение батча даёт рост пропускной способности за счёт матричных операций, но на CPU упираемся в одно ядро и память.

## Ключевые файлы
- `scripts/export_onnx.py` — экспорт и сравнение Torch/ONNX.
- `scripts/flops_thop.py` — подсчёт FLOPs/Params через thop.
- `scripts/ai_calc.py` — арифметическая интенсивность для блока ViT.
- `triton/model_repository/*` — препроцессинг, ONNX, ансамбль для Triton.
- `triton/sanity_check.py` — быстрый вызов ансамбля через HTTP.
