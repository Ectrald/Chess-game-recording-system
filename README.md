# Chess Game Recording System

**Гибридная интеллектуальная система автоматической регистрации шахматных партий по видеопотоку**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![CUDA 12](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Stockfish](https://img.shields.io/badge/Stockfish-16+-black.svg)](https://stockfishchess.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

---

## 1. Описание проекта

**Chess Game Recording System** — программный комплекс для автономной оцифровки, протоколирования и анализа шахматных партий по видеопотоку (в реальном времени с камеры или по длинной видеозаписи) со стандартной физической доски (наборы Стаунтон) без использования электронных сенсоров (DGT) или модифицированных фигур.

Система построена на принципах **нейросимволического искусственного интеллекта (Neuro-Symbolic AI)**: вероятностные визуальные наблюдения согласуются со строгими символьными правилами Международной шахматной федерации (FIDE) и онтологической базой знаний. Это исключает появление невозможных по правилам ходов, сбои при перекрытиях доски руками, параллаксе и накоплении ошибок распознавания на длинных партиях.

---

## 2. Ключевые возможности

* **3-слойное планарное сопровождение доски (`PlanarBoardTracker`):** локальный оптический трекинг углов $\to$ релокализация по опорным точкам $\to$ полный редетект (YOLO / YOLO11-Pose / Canny / Hough / RANSAC) с непрерывной оценкой геометрического качества $S_g$, перспективной гомографией ($640 \times 640$) и защитной блокировкой `camera_moving` при сдвиге камеры.
* **Калибровка ориентации полей:** автоматическое определение стороны игрока ($a1 \leftrightarrow h8$) по цветности правого нижнего поля (правило FIDE) и начальному материальному балансу.
* **Адаптивная 2D-компенсация параллакса и видимости клеток:** оценка вектора наклона фигур (`estimate_lean_vector`), двойные патчи клетки (основание + верхняя зона), расчёт видимости клетки (`compute_square_visibility`) и защита `LOW_SQUARE_VISIBILITY`.
* **Изоляция динамических помех и рук:** отслеживание рук игрока (MediaPipe Hand Landmarker / Color YCrCb Silhouette, сырая маска руки `build_raw_hand_mask`) и дебаунсинг затухания теней ($\Delta t_{\text{settle}} \in [0{,}5; 1{,}0]$ с).
* **Гетерогенный инференс CPU/GPU (`ORTSessionFactory`):** пакетная классификация 64 клеток через ONNX Runtime по 13 классам (`empty`, `wP`..`bK`) с автоматическим выбором устройства (`CHESS_DEVICE=auto|cuda|cpu`), поддержкой FP16 на NVIDIA CUDA (с контролем лимита VRAM 2600 МБ для ноутбучных GPU), а также опциональных бэкендов YOLO11-Seg + ByteTrack и DINOv2/DINOv3.
* **Временная фузия и логико-символьный решатель:** накопитель убеждений `TemporalBeliefAccumulator` (инвариант `OCCLUDED != EMPTY`), явная гипотеза `NO_MOVE`, пост-коммитная верификация с автооткатом (`PostCommitVerifier`), сопоставление с пространством легальных ходов $M(B_t)$ (`python-chess`, включая рокировки, взятие на проходе и превращение пешки) и многофакторная целевая функция $S(m)$ с зазором уверенности $\Delta$.
* **Оптимизация обработки длинных видео (>1 часа):** 2-проходный сканер `AdaptiveVideoTimelineScanner` на базе FFmpeg I-frame — быстрое индексирование окон активности (с кэшированием в `activity_windows.json`) и пропуск длительных пауз между ходами.
* **Тайминги ходов и 6-слойная диагностика:** фиксация временных меток каждого хода (`move_start_sec`, `move_end_sec`, `think_duration_sec`, `video_frame_id`) и генерация диагностических пакетов (`DiagnosticBundleWriter`) для быстрого разбора спорных моментов.
* **Транзакционный журнал и аудит:** атомарная запись каждого хода в JSONL с криптографическим SHA-256 хеш-связыванием и защитой от внезапного обесточивания.
* **Асинхронный шахматный анализ:** фоновая оценка ходов и позиций движком Stockfish 16 UCI без блокировки основного видеоконвейера.
* **Три интерфейса эксплуатации:** браузерный Web UI (FastAPI + WebSocket + MJPEG), десктопный HighGUI HUD (OpenCV) и консольный Headless CLI.

---

## 3. Архитектура системы

Система разделена на три взаимодействующих контура:

1. **Контур визуального восприятия (Vision & ML):** адаптер видеопотока / `AdaptiveVideoTimelineScanner` $\to$ локализатор и планарный трекер доски $\to$ проективная гомография ($S_g$) $\to$ детектор рук и оптического движения $\to$ адаптивный экстрактор ROI и видимости $\to$ классификатор клеток (`ORTSessionFactory` CPU/GPU) $\to$ контракт `BoardObservation`.
2. **Контур логико-символьного вывода (Reasoning):** конечный автомат FSM $\to$ временная фузия `TemporalBeliefAccumulator` $\to$ генератор легальных ходов $M(B_t)$ и гипотеза `NO_MOVE` $\to$ целевая функция $S(m)$ $\to$ шлюз решений `DecisionGate` $\to$ авторитетный `GameStateManager` + `PostCommitVerifier` $\to$ событие `MoveEvent` с таймингами хода.
3. **Контур анализа, диагностики и персистентности (Persistence & Analysis):** транзакционный репозиторий `JSONLEventRepository` $\to$ фотоартефакты `EvidenceWriter` и 6-слойный `DiagnosticBundleWriter` $\to$ асинхронная очередь `AsyncEngineService` (Stockfish 16 UCI) $\to$ PGN-экспорт, Web UI и бенчмарк-алигнер `GroundTruthTimelineAligner`.

---

## 4. Стек технологий

| Компонент | Технология | Назначение |
| :--- | :--- | :--- |
| **Язык разработки** | Python 3.10+ | Базовая реализация конвейера и строгая типизация (Pydantic v2) |
| **Компьютерное зрение** | OpenCV 4.9+, FFmpeg | Перспективные преобразования, планарный трекинг, I-frame индексация видео |
| **Машинное обучение** | ONNX Runtime (CPU / CUDA 12), PyTorch | Пакетная классификация 64 клеток (13 классов), FP16 на GPU / INT8 на CPU |
| **Отслеживание рук** | MediaPipe / Color YCrCb | Построение маски окклюзии кисти и расчёт перекрытия клеток |
| **Шахматная логика** | python-chess 1.10+ | Верификация правил FIDE, генератор легальных ходов, экспорт FEN/PGN |
| **Шахматный анализ** | Stockfish 16 (UCI) | Неблокирующий фоновый расчёт оценок позиции ($\pm cp$) и поиск ошибок |
| **Пользовательский интерфейс** | FastAPI + WebSocket / OpenCV HighGUI / CLI | Веб-дашборд в браузере, десктопный HUD, консольные утилиты |
| **Контейнеризация** | Docker / Docker Compose (CPU & GPU профили) | Воспроизводимое развёртывание на CPU и NVIDIA GPU |

---

## 5. Структура проекта

```text
Chess-game-recording-system/
├── Dockerfile                          # CPU-образ (Python 3.11 + Stockfish + OpenCV + FFmpeg)
├── Dockerfile.gpu                      # GPU-образ (NVIDIA CUDA 12 + cuDNN 9 + ONNX Runtime GPU)
├── docker-compose.yml                  # Сервисы: Web CPU, Web GPU (--profile gpu), Headless CLI, GUI
├── main.py                             # Главная консольная точка входа (CLI)
├── README.md                           # Описание системы и руководство по запуску
├── ROADMAP.md                          # Архитектура, физические нюансы и WBS
├── requirements.txt                    # Зависимости Python (CPU)
├── requirements-gpu.txt                # Зависимости Python с onnxruntime-gpu (CUDA 12)
├── pytest.ini                          # Конфигурация pytest
├── configs/
│   └── default_config.yaml             # Конфигурация по умолчанию (Vision, ML, FSM, Decision, UI)
├── docs/chess_game_recording_docs/     # Проектная и исследовательская документация
├── data/
│   ├── benchmark_videos/               # Тестовые видеозаписи партий (в т.ч. эталонная 1-часовая запись)
│   ├── ground_truth/                   # Эталонные PGN, primary_benchmark.json и кэш activity_windows.json
│   └── test_frames/                    # Тестовые статичные кадры
├── src/
│   ├── core/                           # Контракты (Pydantic), конфиги, benchmark-алигнер, исключения
│   ├── vision/                         # Локализация, planar_tracker, гомография, руки, ROI, video_timeline, diagnostics
│   ├── ml/                             # ort_runtime (CPU/GPU), piece_classifier, piece_segmenter, export, обучение
│   ├── reasoning/                      # FSM, temporal_fusion, генератор ходов, скорер S(m), DecisionGate, GameStateManager
│   ├── persistence/                    # JSONL-репозиторий (SHA-256), EvidenceWriter, diagnostic_bundle, Recovery
│   ├── analysis/                       # Асинхронный сервис Stockfish UCI, оценка качества ходов
│   ├── ui/                             # Web UI (FastAPI + SPA), HighGUI HUD, CLI
│   └── orchestrator.py                 # Сквозной контроллер системы (SystemOrchestrator)
└── tests/                              # Автоматизированный набор тестов (308 тестов)
```

---

## 6. Установка и варианты запуска

### Системные требования
* **ОС:** Linux (Ubuntu 20.04+, Arch Linux, Debian), macOS (12+), Windows 10/11 (WSL2).
* **Python:** $\ge 3.10$ (для локального запуска).
* **Stockfish:** [Stockfish 16+](https://stockfishchess.org/download/) в `PATH` (в Docker-образах уже установлен).
* **FFmpeg (`ffmpeg`, `ffprobe`):** рекомендуется для быстрого 2-проходного сканирования длинных видео (>1 ч).
* **NVIDIA GPU (опционально):** видеокарта NVIDIA с актуальным драйвером и `nvidia-container-toolkit` для запуска GPU-профиля в Docker.
* **Видеоисточник:** USB-камера (`/dev/video0`), RTSP-поток или видеофайл (MP4, AVI, MKV).

---

### Вариант 1. Запуск в Docker (Рекомендуемый способ)

Контейнеризация избавляет от ручной установки OpenCV, FFmpeg, Stockfish и CUDA-библиотек. В [`docker-compose.yml`](docker-compose.yml) настроены 4 сервиса:

| Сервис | Профиль | Назначение |
| :--- | :---: | :--- |
| `chess-recorder-web` | default (CPU) | Веб-интерфейс оператора на CPU (`http://localhost:8000`) |
| `chess-recorder-web-gpu` | `gpu` (CUDA 12) | Веб-интерфейс оператора с ускорением на NVIDIA GPU (`http://localhost:8000`) |
| `chess-recorder` | default (CPU) | Headless CLI / бенчмарки без накладных расходов на веб-сервер |
| `chess-recorder-gui` | default (CPU) | Десктопный OpenCV HighGUI с пробросом X11 |

#### А. Веб-интерфейс на CPU
```bash
docker compose up --build chess-recorder-web
```
После запуска откройте браузер: **http://localhost:8000**

#### Б. Веб-интерфейс на NVIDIA GPU (`--profile gpu`)

1. **Одноразовая настройка NVIDIA Container Toolkit на хосте:**
   ```bash
   # Arch Linux:
   sudo pacman -S nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker

   # Ubuntu / Debian:
   # https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
   sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```
   Проверка, что Docker видит видеокарту:
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
   ```

2. **Сборка и запуск GPU-веб-версии:**
   > Если ранее был запущен CPU-контейнер на порту `8000`, сначала остановите его (`docker compose down`).

   ```bash
   # Сборка образа chess-recorder:gpu и запуск в фоне:
   docker compose --profile gpu up --build -d chess-recorder-web-gpu

   # Просмотр логов (убедитесь, что активен CUDAExecutionProvider):
   docker compose --profile gpu logs -f chess-recorder-web-gpu
   ```
   После запуска откройте браузер: **http://localhost:8000**.

   Для остановки:
   ```bash
   docker compose --profile gpu down
   ```

   **Примечания по GPU-профилю:**
   * В контейнере автоматически задана переменная `CHESS_DEVICE=auto`: при наличии CUDA используется `CUDAExecutionProvider` (с ограничением VRAM 2600 МБ для ноутбучных GPU), а при недоступности GPU выполняется безопасный откат на `CPUExecutionProvider`.
   * Для принудительного переключения устройства можно передать `CHESS_DEVICE=cuda` или `CHESS_DEVICE=cpu`.
   * Для максимальной скорости на GPU используйте FP32/FP16 ONNX-модели (конвертер `convert_onnx_to_fp16` в `src/ml/export.py`), поскольку динамическое INT8-квантование оптимизировано под CPU и на GPU может работать медленнее FP16.

3. **Запуск видео-бенчмарка или CLI-записи внутри GPU-контейнера:**
   ```bash
   docker compose --profile gpu run --rm chess-recorder-web-gpu \
     benchmark \
     --pgn-ref data/ground_truth/2026-11-30_12-38-18.pgn \
     --video "data/benchmark_videos/2026-11-30 12-38-18.mp4" \
     --activity-cache data/ground_truth/2026-11-30_12-38-18_activity_windows.json \
     --no-stockfish
   ```

#### В. Headless CLI и десктопный GUI в Docker
```bash
# Headless бенчмарк (CPU, потребление ОЗУ <150 МБ):
docker compose run --rm chess-recorder

# Интерактивный GUI-режим с камерой (Linux, требуется локальный X-сервер):
xhost +local:root
docker compose run --rm chess-recorder-gui
```

#### Г. Прямой запуск через `docker run`
```bash
# Сборка CPU-образа:
docker build -t chess-recorder:latest .

# Запуск Web UI с USB-камерой (CPU):
docker run --rm -p 8000:8000 --device /dev/video0:/dev/video0 \
  -v "$(pwd)/data:/app/data" \
  chess-recorder:latest web --source 0 --host 0.0.0.0 --port 8000

# Запуск Web UI с видеофайлом на NVIDIA GPU:
docker run --rm --gpus all -p 8000:8000 \
  -e CHESS_DEVICE=auto \
  -v "$(pwd)/data:/app/data" \
  chess-recorder:gpu web --source "data/benchmark_videos/2026-11-30 12-38-18.mp4" --host 0.0.0.0 --port 8000

# Обработка локального видеофайла в Headless-режиме с адаптивным сканированием:
docker run --rm -v "$(pwd)/data:/app/data" \
  chess-recorder:latest record \
  --source data/benchmark_videos/game.mp4 \
  --headless --adaptive-scan --out-dir data/sessions/docker_run
```

---

### Вариант 2. Локальный запуск (Python Virtualenv)

#### 1. Клонирование репозитория и установка зависимостей
```bash
git clone https://github.com/Ectrald/Chess-game-recording-system.git
cd Chess-game-recording-system

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Для CPU:
pip install -r requirements.txt

# Для NVIDIA GPU (CUDA 12):
pip install -r requirements-gpu.txt
```

#### 2. Установка Stockfish и FFmpeg
```bash
# Ubuntu / Debian:
sudo apt-get install stockfish ffmpeg

# Arch Linux:
sudo pacman -S stockfish ffmpeg

# macOS (Homebrew):
brew install stockfish ffmpeg
```

#### 3. Запуск веб-интерфейса оператора (FastAPI + WebSocket)
```bash
# Подключение к USB-камере (http://localhost:8000):
python main.py web --source 0 --host 0.0.0.0 --port 8000

# Запуск с видеофайлом (с принудительным использованием GPU, если установлен onnxruntime-gpu):
CHESS_DEVICE=auto python main.py web --source data/benchmark_videos/game.mp4 --port 8000
```

#### 4. Запись с камеры и обработка видеофайлов (`record`)
```bash
# Веб-камера с десктопным окном HUD:
python main.py record --source 0 --display

# Headless-обработка видеофайла:
python main.py record --source data/benchmark_videos/game.mp4 --headless --out-dir data/sessions/batch1

# Длинное видео (>1 часа) с 2-проходным сканером активности (пропуск пауз) и 6-слойной диагностикой:
python main.py record \
  --source "data/benchmark_videos/2026-11-30 12-38-18.mp4" \
  --headless --adaptive-scan --diagnostics \
  --out-dir data/sessions/long_game

# Точечный разбор временного фрагмента видео (например, с 120-й по 240-ю секунду):
python main.py record \
  --source "data/benchmark_videos/2026-11-30 12-38-18.mp4" \
  --headless --start-sec 120 --end-sec 240 --diagnostics \
  --out-dir data/sessions/slice_debug
```

#### 5. Бенчмарки, аудит и воспроизведение (`benchmark`, `audit`, `replay`)
```bash
# Быстрый синтетический бенчмарк по эталонному PGN:
python main.py benchmark --pgn-ref data/ground_truth/test_short_game.pgn

# Бенчмарк на реальной длинной видеозаписи с кэшем окон активности:
python main.py benchmark \
  --pgn-ref data/ground_truth/2026-11-30_12-38-18.pgn \
  --video "data/benchmark_videos/2026-11-30 12-38-18.mp4" \
  --activity-cache data/ground_truth/2026-11-30_12-38-18_activity_windows.json \
  --no-stockfish

# Проверка криптографической целостности SHA-256 журнала партии:
python main.py audit data/sessions/batch1/events.jsonl

# Пошаговое воспроизведение записанной сессии:
python main.py replay data/sessions/batch1/events.jsonl
```

#### 6. Запуск автоматизированных тестов (308 тестов)
```bash
pytest tests/ -q
```

---

## 7. Пользовательские интерфейсы и управление

### 1. Веб-интерфейс оператора (`python main.py web`)
Кроссплатформенное SPA-приложение (`http://localhost:8000`), работающее в браузере на ПК, планшете или смартфоне без проброса X11:
* **Видеоканал (MJPEG):** живой поток с камеры или видеофайла с наложением контура доски, сетки полей, маски окклюзии рук и статуса FSM.
* **Интерактивная 2D-доска:** SVG-отрисовка фигур, подсветка последнего хода и шаха.
* **Аналитика Stockfish:** шкала преимущества ($\pm cp$ / $M$) и лучший рекомендуемый ход.
* **Протокол ходов с таймингами:** таблица нотации FIDE SAN с временными метками хода в видео (`[MM:SS]` / `[HH:MM:SS]`), временем обдумывания и бейджами качества (`[BEST]`, `[GOOD]`, `[BLUNDER]`).
* **Управление и загрузка видео:** переключение источников (камера / видеофайл), пауза, откат хода (Undo), рекалибровка доски, экспорт PGN.
* **Разрешение `UNCERTAIN`:** модальное окно с карточками кандидатов и ручным вводом UCI.
* **Диагностический API:** ручной захват 6-слойного диагностического пакета (`POST /api/diagnostics/capture`) и список сохранённых пакетов (`GET /api/diagnostics/bundles`).

### 2. Десктопный HighGUI HUD (`python main.py record --display`)
Нативное окно OpenCV $1280 \times 720$ с горячими клавишами:

| Клавиша | Действие |
| :---: | :--- |
| `Space` | **Пауза** / Возобновление записи |
| `R` | **Принудительная рекалибровка** доски |
| `Z` | **Откат последнего хода** (Undo) |
| `U` | **Принять** наиболее вероятный ход при статусе `UNCERTAIN` |
| `1` .. `5` | **Выбрать конкретного кандидата** при `UNCERTAIN` |
| `P` | Экспортировать текущую партию в **PGN** |
| `Q` / `Esc` | Штатно завершить сеанс, сохранить манифест и выйти |

### 3. Консольный режим (Headless CLI)
Предназначен для серверов, мини-ПК, CI-проверок и пакетной оцифровки длинных видеозаписей. Полностью отключает GUI и веб-сервер, обеспечивая максимальную пропускную способность и минимальное потребление ОЗУ (<150 МБ на CPU).
