# 13. Техническое проектирование: верификация `analyze.md`, непрерывное сопровождение доски, адаптивные ROI, временной вывод и диагностика

> **Статус документа:** Утверждаемая техническая спецификация (Technical Design Document / RFC)  
> **Дата:** 2026-12-01  
> **Базовая ветка анализа:** `feat/6-agent-audit-fixes-and-explanatory-note`  
> **Связанные документы:** [analyze.md](../../analyze.md), [02_ARCHITECTURE.md](02_ARCHITECTURE.md), [03_DATA_CONTRACTS.md](03_DATA_CONTRACTS.md), [04_VISION_PIPELINE.md](04_VISION_PIPELINE.md), [05_REASONING_AND_ANALYSIS.md](05_REASONING_AND_ANALYSIS.md), [11_AUDIT_AND_REMEDIATION_DESIGN.md](11_AUDIT_AND_REMEDIATION_DESIGN.md), [12_FULL_AUDIT_REPORT_6_AGENTS.md](12_FULL_AUDIT_REPORT_6_AGENTS.md)

---

## 1. Назначение документа и инженерные инварианты

Настоящий документ выполняет две задачи:
1. **Фактическая верификация анализа** из [analyze.md](../../analyze.md) по актуальной кодовой базе (`src/`) и открытым техническим источникам: подтверждение реальных архитектурных дефектов, фиксация уже реализованных механизмов, которые `analyze.md` не учёл, и выявление скрытых инженерных рисков.
2. **Полное техническое проектирование** модернизации системы восприятия, сопровождения геометрии, временного вывода и диагностики: точные модули, классы, контракты данных, сигнатуры методов, точки интеграции в существующий код, конфигурация, бюджеты CPU-производительности и поэтапный план внедрения.

### Жёсткие проектные инварианты
- **Гетерогенная архитектура `CPU-compatible + GPU-accelerated`:** базовый контур (`chess-recorder-web`) обязан сохранять полную работоспособность на CPU без GPU (покадровый цикл $\le 19\text{ мс}$, тяжёлые модели `INT8` — событийно), но при наличии дискретного GPU (`NVIDIA GeForce GTX 1650 Ti Mobile`, 4 ГБ VRAM, Compute Capability 7.5) все тяжёлые нейросетевые модели автоматически выносятся на **`ONNX Runtime CUDAExecutionProvider` в точности `FP16`**, освобождая 12 потоков CPU для планарного трекинга, MediaPipe, FastAPI/MJPEG и `Stockfish 16`.
- **Строгий контроль 4 ГБ VRAM:** запрещается одновременно держать неактивные ML-бэкенды в памяти видеокарты и использовать нелимитированное расширение CUDA-арены.
- **Сохранение ядра ФИДЕ и персистентности:** авторитетная позиция меняется исключительно через `GameStateManager`, журнал `events.jsonl` сохраняет SHA-256 целостность (`move`, `rollback`, `illegal_attempt`).
- **Главный приёмочный эталон проекта (Primary Acceptance Gate):** реальная часовая партия [`data/benchmark_videos/2026-11-30 12-38-18.mp4`](../../data/benchmark_videos/2026-11-30%2012-38-18.mp4) (`1920×1080@60fps`, `233 309` кадров, `01:04:48`, `5.09 ГБ`) и её эталонная нотация [`data/ground_truth/2026-11-30_12-38-18.pgn`](../../data/ground_truth/2026-11-30_12-38-18.pgn) (**53 хода / 106 полуходов**, рокировки `5... O-O` и `24. O-O-O`, мат `53... Rec7# 0-1`, манифест [`primary_benchmark.json`](../../data/ground_truth/primary_benchmark.json)). Проект признаётся готовым при **100% корректной обработке этого видео (`106/106` полуходов, `0%` ложных коммитов, точное совпадение финального FEN)**. **Наивный просмотр или покадровый прогон всех 233 309 кадров при 60 FPS запрещён** — обработка длинных видео обязана работать через адаптивный 2-проходный сканер активности и тайминги ходов (Блок 7).
- **Обратная совместимость контрактов:** все расширения Pydantic-моделей (`BoardGeometry`, `CellROI`, `CellObservation`, `BoardObservation`, `MotionMetrics`, `PipelineState`, `MoveEvent`) вводятся с безопасными значениями `default`, чтобы существующие 285 автоматических тестов и сериализованные журналы не ломались.
- **Управляемость через Feature Flags:** каждый новый механизм включается/отключается в `AppConfig` для воспроизводимого абляционного тестирования (V0 → V1 → V2 → V3 → V4).

---

## 2. Верификация анализа `analyze.md` по кодовой базе и веб-источникам

### 2.1. Сводная матрица верификации утверждений `analyze.md`

| Раздел `analyze.md` | Утверждение / гипотеза | Фактическое состояние в текущей кодовой базе | Вердикт | Принятое решение |
|---|---|---|---|---|
| **§1.1** Блокировка трекинга при движении | Обновление геометрии разрешено только в `STABLE`/`UNCERTAIN`, без руки, при низком `smoothed_motion_score` и раз в 10 кадров; `warp_board` выполняется до `MotionDetector` | **Точно соответствует коду:** `src/orchestrator.py:432-444` (условия `check_drift`), `src/orchestrator.py:507-522` (`warp_board` $\to$ `MotionDetector`). Дополнительно в строке `437` трекинг отключён и для `detection_method="manual"`. | **ПОДТВЕРЖДЕНО (Критично)** | Перестроить `process_frame()` и вынести `PlanarBoardTracker` **до** `warp_board()` и `MotionDetector`, работающий в том числе при движении камеры и после ручной калибровки. |
| **§1.2** Одноосевой ROI и реплицированный паддинг | `get_extended_coordinates()` расширяет только `y_min`, не трогая `x_min`/`x_max`; `warp_padded_board()` использует `padding=80` + `BORDER_REPLICATE` без знания реальных границ кадра | **Точно соответствует коду:** `src/vision/roi_extractor.py:83-115` (`x_min`, `x_max` неизменны); `src/vision/homography.py:231-253` (`padding=80`, `cv2.BORDER_REPLICATE`, маска видимости не возвращается). | **ПОДТВЕРЖДЕНО (Высокий)** | Добавить 2D-расширение ROI с учётом наклона/ориентации и `warp_padded_board_with_mask()`, вычисляющий реальную `valid_mask` и `visibility_ratio` каждой клетки. |
| **§1.2** Бинарный `geometry_quality` | `geometry_quality` в `build_board_geometry()` равен `1.0` или `0.0` и не отражает реальную точность углов | **Точно соответствует коду:** `src/vision/homography.py:327-328` (`confidence=1.0 if is_valid else 0.0`, `geometry_quality=1.0 if is_valid else 0.0`) и `src/orchestrator.py:1405` (`geometry_confidence=1.0 if board_detected else 0.0`). | **ПОДТВЕРЖДЕНО (Высокий)** | Реализовать непрерывную метрику $S_g \in [0, 1]$ на базе $e_{\text{reproj}}$, $\kappa(H_{\text{norm}})$, `inlier_ratio`, $C_{\text{spatial}}$ и `checkerboard_score`. |
| **§2.1–2.2** Continuous Board Tracking (LK + RANSAC + AKAZE/ORB + YOLO fallback) | `BoardGeometryTracker` не отслеживает плоскость непрерывно; нужен LK Optical Flow + RANSAC Homography + AKAZE/ORB для скачков и YOLO как релокализатор | **Точно соответствует коду:** `src/vision/board_localizer.py:389-513` реализует только периодический запуск `CornerRefiner.find_board_corners` с медианой по 5 кадрам и порогом `9.5 px`. | **ПОДТВЕРЖДЕНО (Приоритет №1)** | Спроектировать `PlanarBoardTracker` с 3 слоями: **LK + FB-error + USAC_MAGSAC** (каждый кадр) + **Keyframe AKAZE/ORB Anchor** (анти-дрейф) + **CornerRefiner/YOLO11-pose** (релокализация). |
| **§3** Распознавание фигур (64 ROI vs YOLO11-seg + ByteTrack / Dual-ROI) | Предполагается, что проект использует только поклеточный 13-классовый классификатор 64 вырезок; предлагается `YOLO11-seg + ByteTrack` или `Dual-ROI (Base + Context)` | **Частично устарело:** в `src/ml/piece_classifier.py:442-678` и `src/orchestrator.py:619-625, 1092-1388` уже активен целостный трансформер **`WholeBoardChessQClassifier` (`chessq_vit_int8.onnx`)** + **`DINOv2PatchChangeDetector`** + **`Base-Core`**. Поклеточный `ONNXPieceClassifier` — резервный путь. Однако проблема 3D-параллакса, обрезки краёв и доменного сдвига на нестандартных фигурах остаётся актуальной. | **ЧАСТИЧНО УСТАРЕЛО / АКТУАЛЬНО КАК ОПЦИЯ** | Сохранить `ChessQ + DINOv2 + Base-Core` как основной CPU-бэкенд; ввести единый интерфейс `BasePiecePerceptionBackend` и спроектировать два подключаемых бэкенда: **Dual-ROI** (малая цена) и **`YOLO11n-seg + ByteTrack + Base Centroid`** (высокая устойчивость к параллаксу и движению камеры). |
| **§5.1–5.3** Временная модель (`OCCLUDED != EMPTY`, log-likelihood, `NO_MOVE`/`UNKNOWN`) | Нужны явные статусы `EMPTY`/`OCCLUDED`/`TRUNCATED`/`UNKNOWN`, накопление $L_t(s,c)$, единая MAP-оценка хода с `NO_MOVE`/`UNKNOWN` | **Точно подтверждено:** `CellObservation` (`src/core/datatypes.py:333-372`) не имеет статуса `TRUNCATED`/`OUT_OF_FRAME`/`UNKNOWN`; `GameFSM._verify_buffer` (`src/reasoning/fsm.py:57, 251-270`) копит 5 кадров, но использует **только последний**; `orchestrator.py:570-578` классифицирует только последний кадр окна; `MoveScorer` (`src/reasoning/scorer.py`) не оценивает явную гипотезу `NO_MOVE`. | **ПОДТВЕРЖДЕНО (Высокий)** | Ввести `SquareVisibilityState`, `TemporalBeliefAccumulator`, многокадровый отбор/агрегацию в `VERIFYING` и явные гипотезы `NO_MOVE`/`UNKNOWN` в `MoveScorer`. |
| **§6.1** Идеи `samegardner/chess-vision` (2-ply, Auto-Undo, Freeze, Overshoot) | Предлагается перенести 2-ply, Auto-Undo, Occlusion Freeze, Overshoot Rescue | **Частично уже реализовано:** 2..5-ply beam search (`orchestrator.py:1201-1323`), `_pending_rapid_queue` (`orchestrator.py:764-826`), физический takeback (`_check_physical_takeback`, `orchestrator.py:906-932`), заморозка при руке в FSM уже есть. **Не хватает:** (а) **Auto-Undo при ошибочном коммите** (откат без физического возврата, если следующие чистые кадры опровергают коммит); (б) **Selective Freeze** (замораживать только состояние закрытых клеток, не останавливая трекинг доски). | **ЧАСТИЧНО РЕАЛИЗОВАНО** | Допроектировать `PostCommitVerifier` (Auto-Undo по противоречию последующих кадров) и разделить `Selective Freeze` для клеток и трекинга камеры. |
| **§8** Диагностическая система (6 слоёв + trace) | Отсутствует многослойный дамп проблемных кадров и автосбор случаев `UNCERTAIN` / ручных правок | **Точно соответствует коду:** `src/vision/diagnostics.py:18-202` рисует только один сводный оверлей; `EvidenceWriter` (`src/persistence/evidence_writer.py:46-117`) сохраняет только итоговый warped-кадр после коммита (не при `UNCERTAIN` и без слоёв трекинга/видимости/top-3). | **ПОДТВЕРЖДЕНО (Приоритет №1 перед доработками)** | Создать `DiagnosticBundleWriter` (6 PNG-слоёв + `trace.json`) с автосбором на `UNCERTAIN`, `illegal_attempt`, ручном подтверждении и потере трекинга. |
| **§9.1** 10 метрик оценки и абляция V0–V3 | В `BenchmarkResult` недостаточно метрик (нет `False Commit Rate`, `Uncertain Rate`, `Tracking Inlier Ratio`, `Corner Error`, `Per-class F1`) | **Точно соответствует коду:** `src/core/benchmark.py:33-61` считает только `move_accuracy`, `matched_plies`, `first_error_ply`, `mean_fen_distance`, `mean_latency_sec`. | **ПОДТВЕРЖДЕНО (Средний)** | Расширить `BenchmarkResult` и `BenchmarkEvaluator` в `src/core/benchmark.py` и добавить CLI-режим абляционного прогона. |

### 2.2. Результаты независимой веб-верификации ссылок из `analyze.md`

По результатам веб-поиска подтверждены следующие источники и технические параметры:
1. **OpenCV Planar Tracking (`tutorial_akaze_tracking`, `calcOpticalFlowPyrLK`, `USAC_MAGSAC`):**
   - Подтверждён классический стек: детектирование признаков (AKAZE/ORB), `BFMatcher(NORM_HAMMING)` + тест отношения Лоу, робастная гомография через `cv2.findHomography(..., cv2.USAC_MAGSAC, 3.0)` (MAGSAC++ маргинализирует порог инлаеров и заметно стабильнее базового RANSAC при зашумлённых соответствиях).
   - Подтверждён стандарт фильтрации оптического потока Лукаса–Канаде: **Forward-Backward (FB) Error** ($x_{t-1} \to x_t \to \hat{x}_{t-1}$, отброс точек с $\|x_{t-1} - \hat{x}_{t-1}\|_2 > 1.5\text{ px}$), отсекающий ложные треки на окклюзиях и смазе движения.
2. **`ROBERT-ADDO-ASANTE-DARKO/chessnut-vision-tracker`:**
   - Публичный GitHub-репозиторий подтверждён: использует `YOLO11-seg` + `ByteTrack` + `Stockfish` для трекинга фигур в реальном времени; критическое ограничение (фиксированная камера, при смещении нужна рекалибровка) подтверждает вывод `analyze.md`: этот подход решает задачу *распознавания и привязки оснований фигур*, но не заменяет *непрерывный планарный трекинг камеры*.
3. **`samegardner/chess-vision`:**
   - Публичный GitHub-репозиторий подтверждён (YOLO-регистрация OTB-партий с USB-камеры с временной фильтрацией и механизмами восстановления после быстрых ходов/окклюзий).
4. **CPU-профили `YOLO11n-seg` и `YOLO11n-pose` в ONNX Runtime (640×640, batch=1):**
   - `yolo11n-pose.onnx` (~2.6M params, ~6.3B FLOPs): **~40–50 мс** на стандартном x86 CPU (FP32), **~20–30 мс** при INT8/480×480; один выходной тензор с координатами и уверенностью 4 ключевых углов.
   - `yolo11n-seg.onnx` (~2.6M params, ~6.5B FLOPs): **~50–60 мс** на CPU (FP32); два выходных тензора (`output0` — боксы/классы/коэффициенты масок, `output1` — 32 прототипа `160×160`), требующие матричного умножения коэффициентов на прототипы и расчёта центроида нижней части маски (нижние 15–20% по $y$ устойчивее к шуму, чем одиночный пиксель `y_max`).
5. **Примечание по непроиндексированным ссылкам:**
   - Точные пути `github.com/dscape/argus` и `github.com/Kyouku/chess-move-recognition` в ходе веб-поиска не найдены в публичном индексе. Инженерные идеи, упомянутые в связи с ними (**маскирование пространства легальных ходов** и **строгое абляционное сравнение single-frame vs EMA vs multi-frame**), технически корректны и используются напрямую без зависимости от стороннего кода.

### 2.3. Критические инженерные риски в предложениях `analyze.md` и способы их нейтрализации

| Риск при буквальной реализации `analyze.md` | Физическая причина | Архитектурная мера защиты в данном проекте |
|---|---|---|
| **Накопление дрейфа (Random-Walk Drift) в цепочке $H_t = H_{t-1} G_{t-1\to t}^{-1}$** | Ошибка даже в `0.15 px` на кадр за 300 кадров (10 с) накапливается в смещение `5–15 px`, незаметно сдвигая сетку клеток. | **Keyframe-Anchored Hybrid Tracking:** быстрый LK вычисляет $H_t^{\text{LK}}$, но каждые $N_{\text{anchor}}$ кадров (или при накопленном сдвиге $> \delta_{\text{anchor}}$) выполняется сопоставление **AKAZE/ORB текущего кадра с эталонным ключевым кадром** (без цепочного накопления ошибок!), а в спокойной фазе `STABLE` — лёгкая проверка субпиксельной сетки. |
| **Загрязнение планарной гомографии точками на 3D-фигурах ($z > 0$)** | `goodFeaturesToTrack` охотно ставит точки на контрастных верхушках коней/ферзей. При повороте камеры точки на высоте $z>0$ движутся быстрее плоскости доски $z=0$ (параллакс), искажая $G_{t-1\to t}$. | **Board-Plane Feature Masking:** при отборе точек LK/AKAZE формируется маска допустимой области `plane_mask`, которая: (1) исключает `hand_mask` (с расширением 20 px), (2) понижает приоритет / маскирует внутренние зоны занятых клеток (по авторитетному `chess.Board`), (3) приоритетно отбирает углы сетки, пустые клетки и внешний борт доски ($z = 0$), распределённые по бакетам $4 \times 4$. |
| **Ложное срабатывание `MotionDetector` от остаточного параллакса при движении камеры** | Даже при идеальном $H_t$ плоскости доски, при повороте камеры 3D-фигуры визуально «наклоняются» на выпрямленном изображении, создавая разницу пикселей. | **Разделение движения камеры и движения фигур:** `PlanarBoardTracker` возвращает `camera_motion_px`. Если `camera_motion_px > tau_cam_move`, `MotionMetrics.camera_moving = True`, и `GameFSM` удерживает состояние стабилизации/движения (не допуская коммита), пока камера не остановится; `MotionDetector` дополнительно игнорирует пиксели вне `valid_mask`. |
| **Падение FPS при наивном запуске `ChessQ-Lite` на всех 5 кадрах `VERIFYING`** | `ChessQ-Lite ViT INT8` занимает ~911 мс на CPU; 5 запусков подряд дадут задержку 4.5 секунды на каждый ход. | **Двухтемповая агрегация (Best-K + Fast-Delta):** в окне `VERIFYING` (5 кадров) на каждом кадре выполняются дешёвые оценки (`Base-Core` + `geometry_quality` + `visibility_ratio` ~3 мс), выбираются **1–2 наиболее информативных кадра** (максимальный $S_g$, минимальный `motion_level` и `camera_motion_px`) для запуска `ChessQ-Lite` + `DINOv2` (или `YOLO11n-seg` на 3 кадрах за ~150 мс суммарно), после чего вероятности сливаются в `TemporalBeliefAccumulator`. |

---

## 3. Целевая архитектура покадрового конвейера

### 3.1. Поток данных одного кадра `SystemOrchestrator.process_frame()`

```mermaid
flowchart TD
    A["Raw Frame (BGR, timestamp)"] --> B["Stage 1: Raw Hand Detector<br/>(MediaPipe / YCrCb -> raw_hand_mask)"]
    B --> C{"Board Geometry<br/>Locked?"}
    C -- "Нет / LOST" --> D["Relocalizer<br/>(YOLO11-pose / CoarseToFine + CornerRefiner)"]
    D --> E["Init PlanarBoardTracker Keyframe<br/>& Compute Continuous S_g"]
    C -- "Да (включая manual)" --> F["Stage 2: PlanarBoardTracker.update()<br/>(LK + FB-Err + USAC_MAGSAC<br/>+ Keyframe AKAZE Anti-Drift)"]
    F --> G{"q_track >= tau_lost?"}
    G -- "Нет" --> D
    G -- "Да" --> H["Update H_t, S_g, camera_motion_px<br/>(Selective Reproject Reference)"]
    E --> I
    H --> I["Stage 3: Warp + Real Visibility Mask<br/>warp_padded_board_with_mask() -> (800x800, valid_mask)"]
    I --> J["Stage 4: MotionDetector<br/>(masked by valid_mask + camera_motion_px)"]
    J --> K["Stage 5: Adaptive 2D ROI + Visibility<br/>(VISIBLE / OCCLUDED / TRUNCATED / OUT_OF_FRAME)"]
    K --> L["Stage 6: GameFSM.update() &<br/>Informative Frame Selection"]
    L --> M{"VERIFYING /<br/>Post-Commit Audit?"}
    M -- "Да" --> N["Stage 7: Perception Backend<br/>(ChessQ+DINOv2 / Dual-ROI / YOLO11-seg+ByteTrack)"]
    N --> O["Stage 8: TemporalBeliefAccumulator<br/>L_t(s,c) = lambda*L_{t-1} + w_{t,s}*log(p)"]
    O --> P["Stage 9: Whole-Board MAP MoveScorer<br/>(Legal Moves + NO_MOVE + UNKNOWN)"]
    P --> Q["Stage 10: DecisionGate &<br/>PostCommitVerifier (Auto-Undo / Takeback)"]
    Q --> R["GameStateManager + JSONLEventRepository<br/>+ AsyncEngineService (Stockfish)"]
    Q -. "UNCERTAIN / illegal / manual / lost" .-> S["Stage 11: DiagnosticBundleWriter<br/>(6 PNG Layers + trace.json)"]
```

### 3.2. Целевой бюджет времени выполнения на CPU (Docker, 4 ядра)

| Компонент | Частота запуска | Целевая задержка (CPU) | Примечание |
|---|---|---|---|
| `HandDetector` (MediaPipe Tasks) | Каждый кадр (или шаг 3 в полном покое) | 6–10 мс | Работает на raw-кадре; маска передаётся в `PlanarBoardTracker` |
| `PlanarBoardTracker` — Слой A (LK + FB + USAC_MAGSAC) | Каждый кадр (на даунскейле до ширины ≤ 960 px) | **2–5 мс** | 120–180 точек в сетке $4\times 4$ |
| `PlanarBoardTracker` — Слой B (AKAZE/ORB Keyframe Anchor) | Раз в 15–30 кадров или при накопленном сдвиге > 6 px | **10–18 мс** (амортиз. < 1 мс) | Снимает накопление дрейфа LK |
| `warp_padded_board_with_mask()` + `MotionDetector` | Каждый кадр | **2–4 мс** | Единый warp 800×800; 640×640 берётся срезом `[80:720, 80:720]` (экономия 1 `warpPerspective`!) |
| `CellRoiExtractor` + `compute_square_visibility` | При изменении $H_t$ или в `VERIFYING` | **< 1 мс** | Векторизованный расчёт по `valid_mask` и `hand_mask` |
| **Итого постоянный цикл (STABLE / MOVING / SETTLING)** | Каждый кадр | **10–19 мс (50+ FPS cap)** | Полностью укладывается в бюджет реального времени 30 FPS ($\le 33$ мс) |
| `WholeBoardChessQClassifier` + `DINOv2` (событийно) | 1–2 лучших кадра в `VERIFYING` | ~1050 мс (событийно) | Не блокирует трекинг видео; вызывается только при завершении хода |
| `YOLO11n-seg` + `ByteTrack` (альтернативный бэкенд) | 3–5 кадров в `VERIFYING` или 5–8 Гц | ~50–60 мс / кадр (FP32), ~25–30 мс (INT8) | Опциональный бэкенд (Фаза 5) |
| `DiagnosticBundleWriter` (6 PNG + JSON) | Только при аномалии / `UNCERTAIN` / `illegal_attempt` / вручную | 15–30 мс (в фоновом потоке) | Не блокирует основной цикл `process_frame()` |

> **Важная оптимизация, выявленная при чтении `src/orchestrator.py:507, 608`:** сейчас оркестратор вызывает `warp_board()` (640×640) на каждом кадре, а затем повторно вызывает `warp_padded_board()` (800×800) в `VERIFYING` и при ориентации. При переходе на единый `warp_padded_board_with_mask(padding=80)` центральная область `warped_640 = padded[80:720, 80:720]` извлекается за $O(1)$ (NumPy view без копирования), экономя один `cv2.warpPerspective`!

---

## 4. Детальное проектирование подсистем

---

### Блок 1. Непрерывное качество геометрии, маска видимости и адаптивные 2D ROI

#### 1.1. Расширение контрактов данных (`src/core/datatypes.py`)

Добавить новые типы и опциональные поля (все со значениями по умолчанию для обратной совместимости):

```python
class SquareVisibilityState(str, Enum):
    VISIBLE = "visible"          # visibility_ratio >= 0.85 и occlusion_ratio < 0.15
    OCCLUDED = "occluded"        # перекрыта рукой (occlusion_ratio >= 0.15)
    TRUNCATED = "truncated"      # часть ROI вышла за границы кадра (0.25 <= visibility_ratio < 0.85)
    OUT_OF_FRAME = "out_of_frame"# клетка фактически вне поля зрения (visibility_ratio < 0.25)
    UNKNOWN = "unknown"          # геометрия невалидна или наблюдение недоступно


class GeometryQualityMetrics(BaseModel):
    reprojection_error_px: float = Field(default=0.0, ge=0.0)
    condition_number: float = Field(default=1.0, ge=1.0)
    inlier_count: int = Field(default=0, ge=0)
    inlier_ratio: float = Field(default=1.0, ge=0.0, le=1.0)
    spatial_coverage: float = Field(default=1.0, ge=0.0, le=1.0)  # доля заполненных ячеек 4x4
    checkerboard_score: float = Field(default=1.0, ge=0.0, le=1.0)
    composite_quality: float = Field(default=1.0, ge=0.0, le=1.0)


class TrackingMetrics(BaseModel):
    tracking_state: Literal["locked", "tracking_lk", "anchored_akaze", "degraded", "lost", "relocalized"] = "locked"
    camera_motion_px: float = Field(default=0.0, ge=0.0)   # макс. смещение 4 углов между t-1 и t
    mean_corner_shift_px: float = Field(default=0.0, ge=0.0)
    lk_tracked_points: int = Field(default=0, ge=0)
    lk_inliers: int = Field(default=0, ge=0)
    lk_inlier_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    fb_median_error_px: float = Field(default=0.0, ge=0.0)
    reprojection_error_px: float = Field(default=0.0, ge=0.0)
    spatial_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    frames_since_anchor: int = Field(default=0, ge=0)
    drift_from_keyframe_px: float = Field(default=0.0, ge=0.0)
    quality_score: float = Field(default=1.0, ge=0.0, le=1.0)
```

Расширение существующих моделей:
- **`BoardGeometry`** (`src/core/datatypes.py`):
  - `quality_metrics: Optional[GeometryQualityMetrics] = None`
  - `tracking_metrics: Optional[TrackingMetrics] = None`
  - Расширить `detection_method` допустимыми значениями: `"planar_lk"`, `"planar_akaze"`, `"yolo_pose"`.
- **`CellROI`** (`src/core/datatypes.py:307-330`):
  - `base_core_bbox: Optional[Tuple[int, int, int, int]] = None`
  - `context_bbox: Optional[Tuple[int, int, int, int]] = None` (двумерно расширенный ROI с горизонтальным и вертикальным контекстом)
  - `visibility_ratio: float = Field(default=1.0, ge=0.0, le=1.0)`
  - `base_visibility_ratio: float = Field(default=1.0, ge=0.0, le=1.0)`
- **`CellObservation`** (`src/core/datatypes.py:333-372`):
  - `visibility_state: SquareVisibilityState = Field(default=SquareVisibilityState.VISIBLE)`
  - `visibility_ratio: float = Field(default=1.0, ge=0.0, le=1.0)` (доля реальных не-реплицированных пикселей в ROI)
  - `temporal_weight: float = Field(default=1.0, ge=0.0)` (накопленный вес наблюдений в `TemporalBeliefAccumulator`)
  - `source_backend: str = Field(default="unknown")`
- **`MotionMetrics`** (`src/core/datatypes.py:427-451`):
  - `camera_motion_px: float = Field(default=0.0, ge=0.0)`
  - `is_camera_moving: bool = Field(default=False)`
- **`BoardObservation`** (`src/core/datatypes.py:465-506`):
  - `tracking_metrics: Optional[TrackingMetrics] = None`
  - `camera_moving: bool = Field(default=False)`
- **`PipelineState`**:
  - `tracking_state: str = "idle"`
  - `camera_motion_px: float = 0.0`
  - `truncated_squares_count: int = 0`

#### 1.2. Непрерывная оценка качества геометрии и маска реальных пикселей (`src/vision/homography.py`)

**Новые и изменяемые методы класса `GeometryTransformer`:**

1. **`compute_geometry_quality(...) -> GeometryQualityMetrics`** (новый `@classmethod`):
   Вычисляет непрерывную оценку $S_g \in [0, 1]$ вместо бинарной `1.0 / 0.0`:
   $$S_g = \text{clip}\Big(0.30\, q_{\text{reproj}} + 0.20\, q_{\text{cond}} + 0.25\, q_{\text{inliers}} + 0.15\, q_{\text{spatial}} + 0.10\, q_{\text{cb}},\; 0,\; 1\Big)$$
   где:
   - $q_{\text{reproj}} = \exp\!\left(-\left(\frac{e_{\text{reproj}}}{3.5}\right)^2\right)$ (при `0 px` $\to 1.0$, при `2 px` $\to 0.72$, при `5 px` $\to 0.13$);
   - $q_{\text{cond}} = \frac{1}{1 + \max(0, \log_{10}(\kappa(H_{\text{norm}})) - 1.5)}$ (при $\kappa \le 30 \to 1.0$, при сильной перспективе $\kappa = 300 \to 0.50$, при вырожденной $\kappa > 10^4 \to < 0.28$);
   - $q_{\text{inliers}} = \min\!\left(1.0,\; \frac{N_{\text{inliers}}}{40.0}\right) \cdot \min\!\left(1.0,\; \frac{r_{\text{inliers}}}{0.60}\right)$ (для разовой локализации без трекера — из оценки уверенности локализатора / по умолчанию `0.95`);
   - $q_{\text{spatial}} = C_{\text{spatial}} \in [0, 1]$ (доля непустых бакетов сетки $4 \times 4$);
   - $q_{\text{cb}} \in [0, 1]$ — нормированная оценка чередования контраста доски (из `_checkerboard_border_score` или `1.0` для ручной/ArUco калибровки).
   - **Жёсткий потолок:** если `not is_valid`, `composite_quality = 0.0`. Если $C_{\text{spatial}} < 0.25$ или $e_{\text{reproj}} > 6.0$, `composite_quality = min(composite_quality, 0.45)` (автоматически блокирует `DecisionGate`, где порог `0.50`).

2. **`build_board_geometry(...)`** (`src/vision/homography.py:290-330` — изменение):
   - Добавить опциональный параметр `quality_metrics: Optional[GeometryQualityMetrics] = None` и `tracking_metrics: Optional[TrackingMetrics] = None`.
   - Если `quality_metrics` не передан, рассчитывать автоматически через `cls.compute_geometry_quality(condition_number=metrics["condition_number"], reprojection_error_px=reprojection_error_px, ...)`.
   - Проставлять `confidence = q.composite_quality` и `geometry_quality = q.composite_quality` вместо `1.0 if is_valid else 0.0`.
   - В `src/orchestrator.py:1405` (`_build_pipeline_state`) заменить `geometry_confidence=1.0 if board_detected else 0.0` на `float(self._board_geometry.geometry_quality) if self._board_geometry else 0.0`.

3. **`warp_padded_board_with_mask(...) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`** (новый `@staticmethod`):
   ```python
   @staticmethod
   def warp_padded_board_with_mask(
       image: np.ndarray,
       homography_matrix: np.ndarray,
       target_size: int = 640,
       padding: int = 80,
       interpolation: int = cv2.INTER_LINEAR,
   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
       """Returns (padded_image, valid_mask_uint8, padded_H).
       valid_mask_uint8 has 255 where pixels originate inside source frame [0..W, 0..H]
       and 0 where BORDER_REPLICATE synthesized artificial border pixels.
       """
   ```
   - Реализация: строит `padded_H = shift @ H`, выполняет `warpPerspective` для `image` с `BORDER_REPLICATE`, и **второй быстрый `warpPerspective`** для одноканальной маски `ones = np.full(image.shape[:2], 255, dtype=np.uint8)` с `flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0` (< 0.4 мс на CPU!).
   - Существующий метод `warp_padded_board()` остаётся как тонкая обёртка, возвращающая `padded_image` (обратная совместимость).

#### 1.3. Адаптивные двумерные ROI и оценка видимости клеток (`src/vision/roi_extractor.py`)

**Изменения и новые методы класса `CellRoiExtractor`:**

1. **`estimate_lean_vector(square, orientation, homography_matrix=None, inverse_homography=None) -> Tuple[float, float]`** (новый метод):
   - Для камеры, смотрящей под углом (в т.ч. при боковых ориентациях `WHITE_RIGHT`/`WHITE_LEFT` и на крайних вертикалях `a`/`h`), 3D-фигуры наклоняются не строго вверх `(0, -1)`, а вдоль радиального направления от оптического центра / схода перспективных лучей.
   - Если передана `homography_matrix`, вычисляет локальное перспективное сжатие (якобиан отображения `board -> image` в центре клетки) или положение точки схода вертикалей доски, определяя направление смещения $(\Delta x_{\text{dir}}, \Delta y_{\text{dir}})$ в координатах выпрямленной доски:
     - В центре столбцов (`d`, `e`): преимущественно вертикальное расширение.
     - На крайних столбцах (`a`, `b` и `g`, `h`): добавляется горизонтальное расширение наружу/в сторону перспективного сдвига $\beta_x \in [0.15, 0.35] \cdot \text{cell\_size}$!
     - При `WHITE_RIGHT` / `WHITE_LEFT` направление адаптации автоматически поворачивается вместе с ориентацией доски.

2. **`get_extended_coordinates(square, orientation, horizontal_margin_ratio: float = 0.20, homography_matrix: Optional[np.ndarray] = None) -> Tuple[int, int, int, int]`** (модификация `src/vision/roi_extractor.py:83-115`):
   - Сохраняет обратную совместимость при `horizontal_margin_ratio=0.0` (для старых unit-тестов при необходимости через `VisionConfig.roi_horizontal_expansion`, но по умолчанию в конфиге для нового режима `0.20`).
   - Расширяет `y_min` вверх на `delta_h`, `y_max` вниз на малый допуск базы `0.08 * cell_size`, а `x_min` и `x_max` — на `delta_x_left`, `delta_x_right` с асимметричным сдвигом по `estimate_lean_vector(...)`.
   - Так как `extract_cell_patch()` уже сдвигает координаты на `pad_x, pad_y` (`80 px`) при работе с `padded_warped` (`800×800`), крайние клетки `a1..a8`, `h1..h8`, `a8..h8` получают **реальный контекст исходного кадра** со всех четырёх сторон.

3. **`compute_square_visibility(valid_mask: np.ndarray, bbox: Tuple[int, int, int, int], pad_x: int, pad_y: int) -> float`** (новый метод):
   - Считает долю реальных пикселей (`valid_mask > 0`) внутри `bbox` (отдельно для `base_core_bbox` $\to$ `base_visibility_ratio` и для `extended_bbox` $\to$ `visibility_ratio`).
   - Классифицирует статус видимости:
     - `base_visibility_ratio < 0.25` $\to$ `SquareVisibilityState.OUT_OF_FRAME`;
     - `occlusion_ratio >= config.vision.hand_detector.occlusion_threshold` $\to$ `SquareVisibilityState.OCCLUDED`;
     - `visibility_ratio < 0.85` или `base_visibility_ratio < 0.75` $\to$ `SquareVisibilityState.TRUNCATED`;
     - иначе $\to$ `SquareVisibilityState.VISIBLE`.

4. **`extract_dual_roi_patches(padded_board, valid_mask, orientation, ...) -> Dict[str, DualROIPatch]`** (новый метод для Блока 5A и диагностики):
   - Возвращает для каждой клетки: `roi: CellROI`, `base_patch` (вырез по `get_base_core_bbox`), `context_patch` (вырез по 2D `extended_bbox`), `visibility_ratio`, `base_visibility_ratio`, `visibility_state`.

---

### Блок 2. Непрерывное сопровождение плоскости доски (Continuous Planar Board Tracker)

#### 2.1. Новый модуль `src/vision/planar_tracker.py`

Создаётся выделенный модуль `src/vision/planar_tracker.py` с классом `PlanarBoardTracker` (совместимым с `BoardGeometryTracker` и интегрируемым в `SystemOrchestrator`).

##### Внутреннее состояние `PlanarBoardTracker`
```python
class PlanarBoardTracker:
    def __init__(self, config: TrackingConfig, refiner: Optional[CornerRefiner] = None) -> None: ...
    # Состояние межкадрового LK (Слой A)
    _prev_gray_small: Optional[np.ndarray]          # grayscale кадра t-1 (даунскейл <= 960px)
    _prev_pts: Optional[np.ndarray]                 # (N, 1, 2) float32 в координатах small frame
    _scale_factor: float                            # small_w / orig_w
    _current_H: Optional[np.ndarray]                # 3x3 float64 (orig_image -> canonical 640x640)
    _current_corners: Optional[np.ndarray]          # (4, 2) float64 в координатах orig_image

    # Состояние ключевого кадра (Слой B — анти-дрейф)
    _keyframe_gray_small: Optional[np.ndarray]
    _keyframe_H: Optional[np.ndarray]
    _keyframe_corners: Optional[np.ndarray]
    _keyframe_kp: List[cv2.KeyPoint]
    _keyframe_desc: Optional[np.ndarray]
    _descriptor_extractor: cv2.Feature2D            # ORB(nfeatures=1000) или AKAZE()
    _matcher: cv2.BFMatcher                         # NORM_HAMMING

    # Счётчики и телеметрия для диагностики
    _frames_since_anchor: int
    _accumulated_shift_px: float
    _consecutive_degraded: int
    _last_debug_data: Optional[PlanarTrackerDebugData]  # точки prev/curr, inlier_mask для слоя 06 диагностики
```

##### Алгоритм ключевых методов `PlanarBoardTracker`

1. **`initialize(frame: Frame, geometry: BoardGeometry, hand_mask_raw: Optional[np.ndarray] = None, occupied_squares: Optional[Set[str]] = None) -> None`**:
   - Вызывается сразу после успешной первичной локализации (`locate`), ручной установки углов оператором (`set_manual_corners`) или релокализации.
   - Фиксирует `_current_H`, `_current_corners`, сохраняет `_keyframe_gray_small`, `_keyframe_H`, `_keyframe_corners`.
   - Вычисляет маску плоскости доски `_build_board_plane_mask(...)`:
     - Берёт выпуклый полигон доски, расширенный на +10% (захватывает устойчивый внешний обод/рамку доски на плоскости $z = 0$!).
     - Вычитает `hand_mask_raw` (с дилатацией `20 px`).
     - Если известен `occupied_squares` (из `chess.Board`), строит **два приоритетных региона**: приоритет 1 — пустые клетки, границы клеток и внешний обод; приоритет 2 (если точек < 60) — периферия занятых клеток, избегая верхних половин фигур (где максимален 3D-параллакс).
   - Заполняет `_prev_pts` через **пространственно стратифицированный отбор** `_detect_stratified_features(gray, plane_mask, grid=(4, 4), max_per_cell=12)` (`cv2.goodFeaturesToTrack` внутри каждой из 16 ячеек полигона $\to$ гарантирует равномерное покрытие доски!).
   - Извлекает дескрипторы ключевого кадра (`_keyframe_kp`, `_keyframe_desc`) в пределах `plane_mask` для Слоя B.

2. **`update(frame: Frame, current_geometry: BoardGeometry, hand_mask_raw: Optional[np.ndarray] = None, occupied_squares: Optional[Set[str]] = None, is_calm: bool = False) -> Tuple[Optional[BoardGeometry], TrackingMetrics]`**:
   Выполняется **на каждом кадре** в начале `process_frame()` (до `warp_board()`!):

   - **Шаг 2.1 — Слой A: Forward-Backward Lucas–Kanade Optical Flow (`_track_step_lk`):**
     1. Если `_prev_pts is None` или `len(_prev_pts) < config.min_replenish_points` (например, `< 50`), добирает недостающие точки в пустых бакетах $4 \times 4$ на `_prev_gray_small` (с исключением `hand_mask_raw`).
     2. Forward pass: `pts_next, st_fwd, _ = cv2.calcOpticalFlowPyrLK(_prev_gray_small, curr_gray_small, _prev_pts, None, winSize=(21, 21), maxLevel=3)`.
     3. Backward pass: `pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray_small, _prev_gray_small, pts_next, None, winSize=(21, 21), maxLevel=3)`.
     4. Фильтрация по `st_fwd == 1`, `st_bwd == 1`, нахождению внутри кадра, отсутствию в `hand_mask_raw` и **Forward-Backward ошибке**:
        $$e_{\text{FB}, i} = \|p_{t-1, i} - \hat{p}_{t-1, i}\|_2 \le \tau_{\text{FB}} \quad (\tau_{\text{FB}} = 1.5\text{ px})$$
     5. Если выжило $\ge 12$ точек, оценивает межкадровую гомографию $G_{t-1 \to t}$:
        ```python
        G, inlier_mask = cv2.findHomography(
            good_prev_orig, good_next_orig,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=config.magsac_reproj_threshold_px,  # 2.5 px
            confidence=0.995,
            maxIters=1000,
        )
        ```
     6. Вычисляет кандидатную матрицу:
        $$H_t^{\text{LK}} = H_{t-1} \cdot G_{t-1 \to t}^{-1}$$
        и новые углы `corners_t = perspectiveTransform(corners_{t-1}, G)`.
     7. Валидирует `corners_t`: выпуклость, площадь, условие сохранения масштаба (`0.65 <= area_t / area_{t-1} <= 1.55`), число инлаеров $N_{\text{inliers}}$, долю инлаеров $r_{\text{inliers}}$, ошибку репроекции $e_{\text{reproj}}$ и пространственное покрытие $C_{\text{spatial}}$ (доля бакетов сетки $4 \times 4$ в каноническом пространстве $640 \times 640$, содержащих $\ge 1$ инлаер).
     8. Рассчитывает `camera_motion_px = max(hypot(c_t - c_{t-1}))` и `q_track = GeometryTransformer.compute_geometry_quality(...)`.

   - **Шаг 2.2 — Слой B: Keyframe AKAZE/ORB Anti-Drift Anchor (`_verify_with_keyframe`):**
     Запускается автоматически в одном из трёх случаев:
     - Слой A потерпел неудачу или дал `q_track < config.anchor_trigger_quality` (`0.65`) (например, резкий рывок камеры, где LK не схватил большой сдвиг);
     - `_accumulated_shift_px >= config.anchor_shift_threshold_px` (`8.0 px`);
     - `_frames_since_anchor >= config.anchor_interval_frames` (`20` кадров) и `camera_motion_px < 15.0`.
     
     Алгоритм:
     1. Извлекает дескрипторы на `curr_gray_small` внутри расширенной области прогнозируемого полигона (или по всему кадру при потере LK).
     2. Сопоставляет с `_keyframe_desc` через `knnMatch(..., k=2)` + Lowe ratio test (`m.distance < 0.75 * n.distance`).
     3. Оценивает прямую гомографию $G_{\text{key} \to t}$ методом `cv2.USAC_MAGSAC`.
     4. Вычисляет не-дрейфующую матрицу $H_t^{\text{anchor}} = H_{\text{key}} \cdot G_{\text{key} \to t}^{-1}$ и расхождение `drift_from_keyframe_px` относительно $H_t^{\text{LK}}$.
     5. Если якорь валиден ($N_{\text{inliers}} \ge 18$, $C_{\text{spatial}} \ge 0.375$, $e_{\text{reproj}} \le 3.0\text{ px}$):
        - При сбое LK — напрямую принимает $H_t^{\text{anchor}}$ (`tracking_state="anchored_akaze"`).
        - При успешном LK и умеренном расхождении (`drift <= 12 px`) — мягко подтягивает углы к якорю (`alpha=0.6` к якорю, `0.4` к LK) для плавности без дрейфа.
        - Если камера сместилась далеко от старого keyframe (например, ракурс изменился > 20%, но якорь всё ещё уверенный) — **обновляет keyframe** (`refresh_keyframe()`), чтобы дескрипторы оставались актуальными при большом круговом облёте камеры вокруг доски!

   - **Шаг 2.3 — Слой C: Degraded / Lost / Relocalization Policy:**
     | Условие | `tracking_state` | Действие в `SystemOrchestrator` |
     |---|---|---|
     | $q_{\text{track}} \ge 0.65$ и $C_{\text{spatial}} \ge 0.35$ | `tracking_lk` / `anchored_akaze` | Обновить `_board_geometry` ($H_t$, $S_g = q_{\text{track}}$). Работает даже при движении камеры и частичном перекрытии рукой! |
     | $0.45 \le q_{\text{track}} < 0.65$ | `degraded` | Сохранить лучшую оценку геометрии, но понизить `geometry_confidence = q_track` (блокирует коммит ходов при $< 0.50$). На спокойном кадре запустить `CornerRefiner` для доуточнения. |
     | $q_{\text{track}} < 0.45$ в течение `max_lost_frames` (например, 4 кадра подряд) или доска вне кадра | `lost` | Вызвать релокализатор (`YOLO11PoseBoardLocalizer` / `CoarseToFineLocalizer.locate()`). До восстановления — перевести `GameFSM` в `BOARD_LOST`, **не модифицируя** `chess.Board`. |

#### 2.2. Точная интеграция `PlanarBoardTracker` в `src/orchestrator.py`

**Куда именно встраивается в `SystemOrchestrator`:**
1. **`__init__()` (`src/orchestrator.py:194`):**
   - Добавить `self.planar_tracker = PlanarBoardTracker(config=self.config.vision.tracking, refiner=getattr(self.board_localizer, "refiner", None))` (сохраняя `self.geometry_tracker` для режима `tracking.mode == "legacy_hough"`).
   - Добавить буферы `_last_valid_mask: Optional[np.ndarray] = None`, `_last_tracking_metrics: Optional[TrackingMetrics] = None`.
2. **`process_frame()` (`src/orchestrator.py:423-523`) — новая последовательность шагов:**
   - **Шаг 1 (Raw Hand Mask ДО трекинга):** вызывать `self.hand_detector.detect(frame, geometry=self._board_geometry)` (или `detect_raw_mask(frame)` — новый лёгкий хелпер в `HandDetector`, возвращающий бинарную маску руки в координатах исходного кадра, даже если углы чуть сместились!).
   - **Шаг 2 (Continuous Board Tracking ДО `warp_board`):**
     - Если `self._board_geometry is None`: запустить `self.board_localizer.locate(frame)` и при успехе вызвать `self.planar_tracker.initialize(frame, geom, hand_mask_raw, occupied_squares)`.
     - Иначе (если `self.config.vision.tracking.enabled` и `detection_method not in ("aruco", "synthetic")`): **на каждом кадре** (независимо от `fsm_state`, включая `MOVING`, `SETTLING`, `VERIFYING` и `manual`!) вызвать `new_geom, track_metrics = self.planar_tracker.update(frame, self._board_geometry, hand_mask_raw=raw_hand_mask, occupied_squares=...)`.
     - Если `track_metrics.tracking_state == "lost"`: сбросить `_board_geometry = None` и запустить релокализацию (очистить буферы верификации, но **НЕ сбрасывать `state_manager`**!).
     - Если `new_geom is not None`: обновить `self._board_geometry` с актуальным `geometry_quality = track_metrics.quality_score` и `tracking_metrics = track_metrics`.
     - **Важно про `_stable_warped_board` при плавном трекинге:** так как выпрямленная доска в канонической системе $640 \times 640$ уже выровнена новой гомографией $H_t$, старые эталонные кадры `_stable_warped_board` (`640×640`) **остаются геометрически совмещёнными** с новым `warped` (`640×640`)! Не нужно вызывать `_reproject_reference_boards()` (который переинтерполирует и размывает эталон) при плавном LK-обновлении, так как обе картинки живут в канонической системе $[0..640]^2$! Репроекция нужна только при скачкообразной смене опорных углов (например, ручном перетаскивании углов оператором).
   - **Шаг 3 (Единый Warp + Valid Mask):**
     - Вызвать `padded_warped, valid_mask, padded_h = GeometryTransformer.warp_padded_board_with_mask(frame.image, h_mat, target_size=640, padding=80)`.
     - Извлечь `warped = padded_warped[80:720, 80:720]` и `valid_mask_640 = valid_mask[80:720, 80:720]` без повторного вызова `warpPerspective`.
     - Пересчитать `occluded_squares` и `occlusion_ratios` по актуальному `H_t` (быстрая проекция полигона руки в $640 \times 640$).
   - **Шаг 4 (MotionDetector с учётом `valid_mask_640` и `camera_motion_px`):**
     - Передать в `self.motion_detector.process_board_image(..., valid_mask=valid_mask_640, camera_motion_px=track_metrics.camera_motion_px)`:
       - В `src/vision/motion_detector.py:118-155` умножать `binary` на `valid_mask_640 > 0`, чтобы реплицированные края при выходе доски за кадр не создавали ложного движения.
       - Выставлять `is_camera_moving = camera_motion_px >= self.config.vision.tracking.camera_motion_threshold_px` (`2.5 px`).
       - Если `is_camera_moving`: обновлять `prev_gray`, выставлять `MotionMetrics.is_camera_moving = True`, но **не** загрязнять `smoothed_motion_score` от артефактов параллакса или явно передавать `camera_moving=True` в `BoardObservation` $\to$ `GameFSM`.
3. **`set_manual_corners()` (`src/orchestrator.py`):**
   - После ручной установки углов оператором вызывать `self.planar_tracker.initialize(self._last_raw_frame, self._board_geometry)` — теперь даже вручную выставленные углы автоматически сопровождаются при случайном смещении камеры!
4. **`GameFSM.update()` (`src/reasoning/fsm.py:189-250`):**
   - Добавить проверку `camera_moving = bool(observation.camera_moving)`.
   - В `STABLE`: при `camera_moving` оставаться в `STABLE` (если доска сама по себе не менялась — не запускать ложный цикл поиска хода после лёгкого сдвига штатива!), но очищать `verify_buffer`.
   - В `SETTLING` / `VERIFYING`: если `camera_moving`, сбросить таймер дебаунсинга `_settle_start_time = None` и дождаться стабилизации камеры, прежде чем фиксировать ход.

---

### Блок 3. Временное накопление вероятностей, MAP-оценка и Tentative Commit / Auto-Undo

#### 3.1. Новый модуль `src/reasoning/temporal_fusion.py`

Создаётся модуль `src/reasoning/temporal_fusion.py` с двумя классами: `TemporalBeliefAccumulator` и `PostCommitVerifier`.

##### Класс `TemporalBeliefAccumulator`

Накапливает лог-правдоподобия классов по 64 клеткам в окне верификации (и между кадрами при движущейся камере):

$$L_t(s, c) = \lambda \cdot L_{t-1}(s, c) + w_{t, s} \cdot \log\!\big(p_t(s, c) + \varepsilon\big), \qquad W_t(s) = \lambda \cdot W_{t-1}(s) + w_{t, s}$$

где вес достоверности наблюдения клетки $s$ на кадре $t$:

$$w_{t, s} = \begin{cases} 0, & \text{если } \text{state}(t, s) \in \{\text{OCCLUDED}, \text{OUT\_OF\_FRAME}, \text{UNKNOWN}\} \\ S_g(t) \cdot v_{t, s} \cdot (1 - o_{t, s}) \cdot \max(0.2,\; 1 - m_{t, s}) \cdot \alpha_{\text{trunc}}, & \text{иначе} \end{cases}$$

где $v_{t, s} = \text{visibility\_ratio}$, $o_{t, s} = \text{occlusion\_ratio}$, $m_{t, s} = \text{motion\_level}$, а $\alpha_{\text{trunc}} = 0.45$ для `TRUNCATED` и `1.0` для `VISIBLE`.

**Точные сигнатуры методов `TemporalBeliefAccumulator`:**
```python
class TemporalBeliefAccumulator:
    def __init__(
        self,
        decay_lambda: float = 0.75,
        eps: float = 1e-4,
        min_effective_weight: float = 0.60,
        truncation_weight_factor: float = 0.45,
    ) -> None: ...

    def reset(self) -> None:
        """Сбрасывает накопленные log-likelihoods L(s, c) и веса W(s) (при коммите, откате или новой сессии)."""

    def update(self, observation: BoardObservation) -> None:
        """Добавляет кадр в аккумулятор. Для OCCLUDED/OUT_OF_FRAME вес w_{t,s}=0 (отсутствие данных != EMPTY)."""

    def get_fused_probabilities(self, square: str) -> Tuple[Dict[str, float], float, SquareVisibilityState]:
        """Возвращает (softmax(L(s, :) / max(W(s), 1e-6)), W(s), aggregated_visibility_state)."""

    def build_fused_observation(self, base_observation: BoardObservation) -> BoardObservation:
        """Собирает итоговый BoardObservation по всем 64 клеткам:
        если W(s) < min_effective_weight -> visibility_state = UNKNOWN / OCCLUDED (не превращается в EMPTY!).
        """
```

**Ключевая гарантия (`OCCLUDED != EMPTY`):**
- Если на кадрах 1–5 клетка `e4` была закрыта рукой (`OCCLUDED`), $w_{t, e4} = 0$, $W(e4) = 0$.
- `build_fused_observation()` помечает `e4` как `visibility_state=OCCLUDED` (или `UNKNOWN` при отсутствии наблюдений), сохраняя `is_occluded=True` и нейтральные/априорные вероятности, а **не** предсказывая `"empty"`.

#### 3.2. Интеграция многокадрового окна в `GameFSM` и `SystemOrchestrator`

1. **Проблема в текущем коде:** `src/orchestrator.py:570-578` запускает классификацию только при `(len(self.fsm._verify_buffer) + 1) >= verifying_stable_frames`, а `src/reasoning/fsm.py:251-270` передаёт в `scorer` только последний кадр.
2. **Новая схема (CPU-адаптивный отбор информативных кадров):**
   - В состоянии `VERIFYING` (например, 5 кадров буфера):
     - На каждом кадре буфера вычисляются быстрые метрики: `geometry_quality` ($S_g$), `motion_level`, `camera_motion_px`, `visibility_ratios` и `Base-Core` дельты (~3 мс).
     - Кадры сохраняются в лёгкий кольцевой буфер `self._verify_frames_cache` (хранит `(padded_warped, valid_mask, observation_meta)`).
     - Когда буфер набирает `verifying_stable_frames` кадров, выбираются **Top-$K$ наиболее информативных кадров** ($K = \text{config.temporal.verify\_eval\_frames}$: по умолчанию $K = 2$ для `ChessQ-Lite` на CPU или $K = 3$ для `YOLO11n-seg`/`Dual-ROI`), отсортированные по убыванию качества $Q_{\text{frame}} = S_g \cdot \overline{v} - 2.0 \cdot \text{motion\_level} - 0.1 \cdot \text{camera\_motion\_px}$.
     - Для каждого из Top-$K$ кадров выполняется инференс активного perception-бэкенда, результат подаётся в `self.belief_accumulator.update(obs_k)`.
     - Итоговый `fused_obs = self.belief_accumulator.build_fused_observation(best_obs)` передаётся в `GameFSM` / `MoveScorer` / `DecisionGate`.
   - При использовании потокового трекера `YOLO11n-seg + ByteTrack` (Блок 5B) `belief_accumulator` обновляется непрерывно на каждом обработанном кадре (при `not camera_moving`), а при завершении `SETTLING -> VERIFYING` сразу содержит накопленную многоракурсную статистику!

#### 3.3. Расширение `MoveScorer` (`src/reasoning/scorer.py`) и `DecisionGate` (`src/reasoning/decision_gate.py`)

**В `src/reasoning/scorer.py`:**
1. Добавить режим `scoring_mode: Literal["weighted_v1", "map_loglik_v2"] = "map_loglik_v2"` в `DecisionConfig`.
2. Реализовать метод **`score_no_move_hypothesis(board: chess.Board, observation: BoardObservation) -> MoveHypothesis`**:
   - Вычисляет оценку гипотезы $m = \text{NO\_MOVE}$ (`move_uci="0000"`, `move_san="NO_MOVE"`, `is_legal=True`) по тем же 64 клеткам относительно текущей позиции $B_{t-1}$.
   - В режиме `map_loglik_v2` для каждого легального кандидата $m \in M(B_{t-1}) \cup \{\text{NO\_MOVE}\}$ вычисляется взвешенное лог-правдоподобие всей доски:
     $$\mathcal{L}(m) = \frac{\sum_{s=1}^{64} w_s \log\!\big(P(c_s^{(m)} \mid I_{1:T}) + \varepsilon\big)}{\max(\sum_{s=1}^{64} w_s,\; 10^{-6})} + \log P_{\text{prior}}(m \mid B_{t-1})$$
     где вес клетки $w_s = 0$ для `OCCLUDED` / `OUT_OF_FRAME` / `UNKNOWN`, $w_s = 0.45 \cdot v_s$ для `TRUNCATED`, и $w_s = v_s$ для `VISIBLE`, а для изменившихся клеток $s \in A(m)$ вводится повышенный фокусный коэффициент $\beta_{\text{aff}} = 4.0$ (чтобы 62 неизменившиеся клетки не «заглушали» различие между `e2e4` и `NO_MOVE`).
   - Лог-вероятности преобразуются в нормированный `total_score` через softmax по множеству $M(B_{t-1}) \cup \{\text{NO\_MOVE}\}$ (в паре с проверкой абсолютного среднего лог-правдоподобия на $A(m)$, чтобы нелегальный телепорт не выигрывал просто потому, что все легальные ходы плохи!).
   - **Исправление ослабления различения фигур (`scorer.py:83-96`):** убрать безусловную ветку `elif color_prob >= 0.60: prob = max(prob, 0.88 * color_prob)` в режиме `map_loglik_v2` (оставив только мягкое сглаживание при высокой энтропии внутри одного цвета `max_within <= 0.45 * color_prob`, чтобы модель, уверенная на 95% в пешке, не оценивала слона как `0.84`).

**В `src/reasoning/decision_gate.py`:**
1. Добавить проверку **`visibility_state` на затронутых клетках $A(m)$** (шаг 2b после проверки окклюзии рукой):
   - Если хотя бы одна клетка $s \in A(m)$ имеет `visibility_state in (OUT_OF_FRAME, UNKNOWN)` или `base_visibility_ratio < 0.50` $\to$ `DecisionStatus.UNCERTAIN` с причиной `LOW_SQUARE_VISIBILITY` (`uncertain_squares=[...]`).
2. Обработка победы `NO_MOVE`:
   - Если лучший кандидат — `NO_MOVE` с достаточным запасом над лучшим реальным ходом $\to$ возвращать `DecisionStatus.NO_CHANGE` (новый статус в `DecisionStatus`), после чего `GameFSM` спокойно возвращается в `STABLE` без ложного коммита и без модального окна `UNCERTAIN`.
   - Если `NO_MOVE` и лучший легальный ход близки (`margin < min_confidence_margin`) $\to$ `UNCERTAIN` (запрос добора кадров или подтверждения).

#### 3.4. Механизм Tentative Commit и Auto-Undo (`PostCommitVerifier`)

В `src/reasoning/temporal_fusion.py` проектируется класс **`PostCommitVerifier`**, интегрируемый в `SystemOrchestrator` рядом с `_check_physical_takeback()`:

```python
@dataclass
class TentativeCommitRecord:
    event_id: str
    ply: int
    move_uci: str
    board_before: chess.Board
    board_after: chess.Board
    commit_timestamp: float
    confirm_count: int = 0
    contradict_count: int = 0
    best_alt_move: Optional[str] = None
```

**Логика работы (интеграция в `SystemOrchestrator._on_move_committed` и `process_frame`):**
1. При автоматическом коммите хода (только если `confidence < config.decision.high_confidence_skip_audit`, например `< 0.88`, или всегда при `post_commit_audit_enabled=True`) создаётся `TentativeCommitRecord` с окном `audit_window_sec = 2.0` с.
2. В течение 2.0 с на спокойных кадрах (`STABLE`, `not hand_present`, `not camera_moving`, `S_g >= 0.70`) выполняется лёгкая проверка (`Base-Core` + `DINOv2` или `ByteTrack` occupancy):
   - Сравнивается правдоподобие текущего кадра относительно `board_after` vs `board_before` (и лучших альтернатив из `board_before.legal_moves`).
   - Если 2 спокойных кадра подряд подтверждают `board_after` (или прошло `audit_window_sec`) $\to$ запись снимается, ход финализирован.
   - Если 3 спокойных кадра подряд **опровергают `board_after`** и уверенно соответствуют `board_before` (или альтернативному ходу $m' \in M(B_{t-1})$ с перевесом $> \tau_{\text{undo}}$), и при этом физического движения руки после коммита **не было**:
     1. Вызывается `self.rollback_move(reason="auto_undo_contradiction")` (атомарная запись компенсирующего события `rollback` в `events.jsonl`, отмена устаревшей задачи Stockfish через `engine_service.clear_pending()`).
     2. Если найдена уверенная альтернатива $m'$, она прогоняется через `DecisionGate` (а не коммитится в обход него!); иначе система возвращается в `STABLE` на позиции $B_{t-1}$ (или `UNCERTAIN` при неоднозначности).
     3. Автоматически сохраняется диагностический пакет (`trigger="auto_undo"`).

---

### Блок 4. Многослойная система диагностики и автосбора сложных случаев

#### 4.1. Новый модуль `src/persistence/diagnostic_bundle.py` + расширение `src/vision/diagnostics.py`

Назначение: обеспечить **полную воспроизводимость причины любой ошибки** по одному проблемному кадру без гадания, сломался ли YOLO, гомография, ROI, рука или классификатор.

##### Структура директории пакета
```text
data/sessions/<session_id>/diagnostics/
└── frame_001842_uncertain/
    ├── 01_raw_yolo_corners.png       # Исходный кадр + YOLO bbox + 8% margin + 4 угла + бейдж трекера
    ├── 02_warped_valid_mask.png      # Склейка [640x640 | 800x800 padded] + красная штриховка valid_mask == 0
    ├── 03_roi_grid_base.png          # Сетка 8x8 + 2D extended_bbox + эллипсы base_core + точки оснований (seg)
    ├── 04_classification_top3.png    # 8x8 heatmap уверенности + текст top-3 вероятностей на изменённых/спорных клетках
    ├── 05_occlusion_visibility.png   # Маска MediaPipe + цветовая карта VISIBLE/TRUNCATED/OCCLUDED/OUT_OF_FRAME
    ├── 06_geometry_tracking.png      # Точки LK/AKAZE: зелёные inliers, красные outliers, вектора потока, траектория углов
    └── trace.json                    # Машиночитаемый полный срез состояния кадра
```

##### Схема `trace.json`
```json
{
  "schema_version": "1.0",
  "trigger": "uncertain",
  "session_id": "session_20261201_232500_ab12cd",
  "frame_id": 1842,
  "timestamp": 61.40,
  "fsm_state": "verifying",
  "board_fen_before": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
  "geometry": {
    "detection_method": "planar_lk",
    "corners": [[575.5, 161.0], [1345.1, 164.1], [1650.8, 949.1], [267.1, 950.0]],
    "quality_metrics": {
      "reprojection_error_px": 1.12,
      "condition_number": 18.4,
      "inlier_count": 94,
      "inlier_ratio": 0.89,
      "spatial_coverage": 0.875,
      "composite_quality": 0.91
    },
    "tracking_metrics": {
      "tracking_state": "tracking_lk",
      "camera_motion_px": 0.42,
      "fb_median_error_px": 0.21,
      "frames_since_anchor": 7
    }
  },
  "hand_detected": false,
  "motion_level": 0.004,
  "squares": {
    "a1": {
      "visibility_state": "truncated",
      "visibility_ratio": 0.72,
      "base_visibility_ratio": 0.88,
      "occlusion_ratio": 0.0,
      "predicted_piece": "wR",
      "confidence": 0.61,
      "top3": [["wR", 0.61], ["wB", 0.24], ["empty", 0.09]],
      "temporal_weight": 1.45,
      "base_core_delta": 0.031,
      "dino_delta": 0.044
    }
  },
  "candidate_moves": [
    {"move_uci": "e7e5", "move_san": "e5", "total_score": 0.51, "score_visual": 0.58, "score_geometry": 0.91},
    {"move_uci": "e7e6", "move_san": "e6", "total_score": 0.46, "score_visual": 0.52, "score_geometry": 0.91},
    {"move_uci": "0000", "move_san": "NO_MOVE", "total_score": 0.12}
  ],
  "decision": {
    "status": "uncertain",
    "reason": "Confidence margin 0.050 < 0.150",
    "uncertain_squares": ["e5", "e6", "e7"]
  }
}
```

##### Классы и методы интеграции
1. **В `src/vision/diagnostics.py`** добавить чистые статические рендеры (каждый возвращает `np.ndarray` BGR):
   - `BoardDiagnosticVisualizer.render_raw_yolo_corners(frame, geometry, yolo_bbox=None, track_metrics=None)`
   - `BoardDiagnosticVisualizer.render_warped_valid_mask(warped_640, padded_800, valid_mask_800)`
   - `BoardDiagnosticVisualizer.render_roi_grid_base(padded_800, rois, base_points=None)`
   - `BoardDiagnosticVisualizer.render_classification_top3(warped_640, observation, orientation, roi_extractor, highlight_squares=None)`
   - `BoardDiagnosticVisualizer.render_occlusion_visibility(warped_640, observation, hand_detection, orientation, roi_extractor)`
   - `BoardDiagnosticVisualizer.render_geometry_tracking(frame, debug_data: PlanarTrackerDebugData, corners_history)`
2. **В `src/persistence/diagnostic_bundle.py`** создать класс `DiagnosticBundleWriter`:
   - `capture_async(trigger: str, snapshot: DiagnosticSnapshot) -> Optional[str]` — отправляет копию легковесного снимка в однопоточный `ThreadPoolExecutor(max_workers=1)` (или ограниченную очередь `maxsize=4`), чтобы дисковая запись PNG никогда не тормозила `process_frame()`.
   - Контролирует лимит `max_bundles_per_session` (удаляя самые старые пакеты при переполнении диска).
3. **Точки автоматического вызова в `src/orchestrator.py`:**
   - `_on_move_decision()` при `decision.status in (UNCERTAIN, REJECTED, NO_CANDIDATE)` $\to$ `trigger="uncertain"` / `"illegal_attempt"`.
   - `resolve_uncertainty()` и `manual_move()` $\to$ `trigger="manual_override"` (сохраняет **ground-truth ход оператора** прямо в `trace.json` — идеальная база для дообучения!).
   - `process_frame()` при переходе трекера в `lost` $\to$ `trigger="tracking_lost"`.
   - `auto_undo` в `PostCommitVerifier` $\to$ `trigger="auto_undo"`.
4. **Интеграция в Web API и CLI:**
   - `src/ui/web/app.py`: добавить `POST /api/diagnostics/capture` (ручной снимок текущего кадра оператором) и `GET /api/diagnostics/bundles` (список сохранённых диагностических пакетов текущей сессии).
   - `src/ui/cli.py`: добавить флаг `--diagnostics` в подкоманды `record`, `web` и `benchmark`.

---

### Блок 5. Эволюция распознавания фигур и детекции углов

В системе вводится единая абстракция восприятия фигур **`BasePiecePerceptionBackend`** (в `src/ml/piece_classifier.py`), возвращающая стандартный `Dict[str, CellObservation]` (+ опциональные метаданные объектов/оснований для диагностики):

```python
class BasePiecePerceptionBackend(ABC):
    @abstractmethod
    def perceive(
        self,
        raw_frame: Frame,
        padded_warped: np.ndarray,
        valid_mask: np.ndarray,
        geometry: BoardGeometry,
        orientation: BoardOrientation,
        roi_extractor: CellRoiExtractor,
        hand_mask_raw: Optional[np.ndarray] = None,
    ) -> PerceptionResult:
        """Возвращает PerceptionResult(cells: Dict[str, CellObservation], piece_detections: List[TrackedPieceDetection], latency_ms: float)."""
```

Три взаимозаменяемых бэкенда (выбираются через `ClassifierConfig.perception_backend`):

#### 5.1. Бэкенд A (Текущий основной, улучшенный): `ChessQHybridBackend` + апгрейд `DINOv2` → `DINOv3`
- Оборачивает уже работающие `WholeBoardChessQClassifier` (`chessq_vit_int8.onnx`), `BoardOccupancyTracker` (`Base-Core`) и обобщённый детектор семантических изменений **`DenseFeatureChangeDetector`** (эволюция `DINOv2PatchChangeDetector` в `src/ml/piece_classifier.py`).
- **Апгрейд на DINOv3 (Meta AI):**
  - Вместо жёсткой привязки к `dinov2_small_int8.onnx` класс `DenseFeatureChangeDetector` поддерживает выбор бэкбона через конфиг: `dinov2_small_int8` (текущий), **`dinov3_vits16_int8`** и **`dinov3_convnext_tiny_int8`** (дистиллирован из DINOv3 ViT-7B с механизмом **Gram Anchoring**, обеспечивающим существенно более чистые локальные dense-признаки без деградации пространственной привязки, с поддержкой экспорта из `timm` / Hugging Face `onnx-community`).
  - Для `DINOv3 ConvNeXt-Tiny` (свёрточная иерархическая карта признаков без квадратичного attention) ожидается более предсказуемая задержка на CPU и более чёткая локализация границ оснований на 64 клетках; точное сравнение `DINOv2-Small` vs `DINOv3-ViT-S/16` vs `DINOv3-ConvNeXt-Tiny` включается в абляцию Фазы 5–6.
- **Прочие улучшения Бэкенда A:**
  - Учитывает `valid_mask` и `SquareVisibilityState`: клетки с `OUT_OF_FRAME`/`OCCLUDED` не участвуют в `active_changed` и не провоцируют ложную аномалию.
  - В `BoardOccupancyTracker` (`src/vision/occupancy_tracker.py`) добавлена фильтрация по `valid_mask_640` при вычислении `struct_deltas`.

#### 5.2. Бэкенд B (Малозатратное улучшение поклеточного классификатора через `timm`): `DualROIPieceClassifier`
- **Файлы:** `src/ml/models.py` (новый класс `DualROIPieceNet` на базе `timm.create_model(...)`), `src/ml/piece_classifier.py` (класс `ONNXDualROIPieceClassifier`), `src/ml/auto_labeller.py` (сохранение пар `(base_crop, context_crop)`), `src/ml/export.py` (экспорт двухвходного ONNX + INT8-квантование).
- **Архитектура:**
  - Вход 1: `base_tensor` `[B, 3, 96, 96]` (вырез `get_base_core_bbox` — отвечает за факт занятости и контакт с клеткой).
  - Вход 2: `context_tensor` `[B, 3, 128, 128]` (вырез 2D `extended_bbox` с горизонтальным и вертикальным расширением — отвечает за полный силуэт фигуры).
  - Энкодеры выбираются из реестра **`timm`** (`mobilenetv4_conv_small`, `convnext_atto`, `efficientnet_b0`, либо замороженный `dinov3_convnext_tiny` с линейным адаптером): $f_b = F_{\text{base}}(I_b)$, $f_c = F_{\text{ctx}}(I_c)$, $z = \text{Concat}(f_b, f_c)$, головы `occupancy_head(f_b)` и `piece_head(z)` (13 классов).
  - **Разделение train/runtime:** `timm` и `PyTorch` используются **строго в офлайн-обучении и экспорте** (`src/ml/trainer.py`, `src/ml/export.py`); в runtime-контейнере выполняется только экспортированный граф `ONNX Runtime`.
- **Критическое требование (подтверждено в `analyze.md` §3.4):** `AutoLabeller` обязан сохранять пары кропов ровно тем же `CellRoiExtractor.extract_dual_roi_patches()`, который используется на инференсе; запрещено подавать расширенные кропы в старые веса `chesscog`.

#### 5.3. Бэкенд C (Объектный трекинг без 2D-нарезки — Ultralytics train/export + ONNX Runtime): `YOLO11SegByteTrackBackend` (`src/ml/piece_segmenter.py` — новый модуль)

Реализует архитектуру `YOLO11n-seg` / экспериментальный `YOLO26n-seg` (экспорт через **Ultralytics** `.export(format="onnx")`, инференс строго через **`ONNX Runtime`** без зависимости runtime от пакета `ultralytics`) + `ByteTrack` + `Mask Base Centroid` + `Homography Back-Projection`:

```python
class TrackedPieceDetection(BaseModel):
    track_id: int
    piece_class: str                         # 'wP'..'bK'
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    base_point_image: Tuple[float, float]    # (x_base, y_base) в raw-кадре
    base_point_board: Tuple[float, float]    # H_t * base_point_image в 640x640
    assigned_square: Optional[str]           # 'a1'..'h8'
    square_margin_ratio: float               # близость к центру клетки (0 на границе, 1 в центре)
    is_base_reliable: bool                   # False, если база касается hand_mask или края кадра
    track_age: int
    smoothed_class_probs: Dict[str, float]   # многоракурсный EMA/Bayes по track_id
```

**Ключевые алгоритмические детали реализации:**
1. **Инференс на raw-кадре (`YOLO11nSegONNX`):**
   - Вход: letterbox `640×640` (или `480×480` для ускорения на CPU) исходного неискажённого кадра.
   - Парсинг двух выходов ONNX (`output0`: боксы, 12 классов фигур, 32 коэффициента масок; `output1`: `[1, 32, 160, 160]` прототипы): NMS по боксам $\to$ матричное произведение $\sigma(\text{coeff} \cdot \text{proto})$ только для выживших детекций ($\le 32$ фигур) $\to$ апскейл масок в область бокса.
2. **Вычисление точки контакта основания (`compute_mask_base_centroid`):**
   - Для бинарной маски фигуры $M_i$ вычисляются $y_{\min}, y_{\max}$, высота $h_i = y_{\max} - y_{\min}$.
   - Берётся **нижняя полоса маски** $y \ge y_{\max} - \max(2,\; 0.20 \cdot h_i)$ и вычисляется её центроид $(x_i^{\text{base}}, y_i^{\text{base}})$ (устойчив к 1-пиксельным выбросам контура маски).
   - **Проверка надёжности основания (`is_base_reliable`):** становится `False`, если нижняя полоса касается границ кадра (отступ `< 4 px`) или пересекается с `hand_mask_raw` более чем на `15%`.
3. **Проекция на доску и мягкое сопоставление клетке:**
   - $p_i^{\text{board}} = H_t \, p_i^{\text{base}}$ через `GeometryTransformer.project_image_to_board()`.
   - Вычисляется клетка $(r, c)$ с учётом `orientation` и `square_margin_ratio` (расстояние до ближайшей границы клетки, нормированное на `cell_size / 2`). Если точка лежит на самой границе (`square_margin_ratio < 0.15`), распределение уверенности снижается.
4. **Многоракурсный трекинг экземпляров (`ByteTrack`):**
   - Интегрируется через лёгкую обёртку `PieceByteTracker` (использует `supervision.ByteTrack` при наличии пакета либо встроенный Kalman+Hungarian фолбэк с `lost_track_buffer=45`, `track_activation_threshold=0.35`).
   - Для каждого `track_id` поддерживается **многоракурсное накопление класса** $P(c \mid \text{track\_id}, I_{1:T})$ по формуле лог-правдоподобия, взвешенного по `is_base_reliable` и отсутствию обрезки. При движении камеры вокруг доски фигура, временно перекрытая в кадре $t$, сохраняет уверенный класс из кадров $t-3..t-1$.
   - **Фолбэк при потере ID после длинной окклюзии рукой:** если `track_id` сбросился, `convert_tracks_to_cell_observations()` формирует `Dict[str, CellObservation]` по текущим маскам и объединяет результат с `Base-Core` занятостью пустых клеток (чтобы пустые клетки с отсутствующими детекциями проверялись на физическую пустоту и не страдали от false negative детектора!).

#### 5.4. Опциональный релокализатор углов: `YOLO11PoseBoardLocalizer` (`src/vision/board_localizer.py`)
- Новый класс `YOLO11PoseBoardLocalizer(BaseBoardLocalizer)` для режима `localizer.mode = "yolo_pose"` (и как Слой C внутри `PlanarBoardTracker`):
  - Загружает `data/weights/yolo11n_board_pose.onnx` (4 семантические ключевые точки `[a1, h1, h8, a8]` с `(x, y, conf)`).
  - Если все 4 ключевые точки имеют `conf >= 0.45`:
    - Приводит к каноническому порядку `[TL, TR, BR, BL]` и сразу определяет **`BoardOrientation`** без яркостной эвристики (по тому, какая вершина является `a1` и `h1`!).
    - Доуточняет координаты `refine_subpixel_corners(..., max_shift=3.0)`.
    - Оценивает `GeometryQualityMetrics` и возвращает `BoardGeometry(detection_method="yolo_pose", orientation_calibrated=True)`.
  - Если `< 4` точек уверены — автоматически откатывается на `CoarseToFineLocalizer` (Hough + 1D projective cross-ratio).

---

### Блок 6. Расширенный бенчмарк и протокол абляционных экспериментов

#### 6.1. Расширение `src/core/benchmark.py`

Добавить в `BenchmarkResult` (со значениями по умолчанию для обратной совместимости):
```python
class ExtendedBenchmarkMetrics(BaseModel):
    board_corner_error_px: Optional[float] = None           # RMSE 4 углов против GT / ArUco
    homography_reprojection_error_px: Optional[float] = None# Средняя e_reproj трекера
    tracking_inlier_ratio: Optional[float] = None           # Средний r_inliers LK/AKAZE
    square_classification_accuracy: Optional[float] = None  # Точность по 64 клеткам
    per_class_f1: Dict[str, float] = Field(default_factory=dict)  # F1 по 13 классам
    false_commit_rate: float = 0.0                          # Доля ошибочных автокоммитов
    uncertain_rate: float = 0.0                             # Доля ходов, ушедших в UNCERTAIN
    recovery_success_rate: Optional[float] = None           # Доля успешных восстановлений после lost
    auto_undo_count: int = 0                                # Число срабатываний Auto-Undo
    end_to_end_latency_ms: float = 0.0                      # Задержка от завершения движения до коммита
```

Добавить в `BenchmarkResult`: `extended: ExtendedBenchmarkMetrics = Field(default_factory=ExtendedBenchmarkMetrics)` и обновить `to_markdown_report()`.

#### 6.2. Протокол воспроизводимой абляции (4+1 конфигурации на едином наборе записей)

Для объективной проверки каждой фазы фиксируется набор контрольных видеозаписей (включая: статичная камера, плавный поворот/наклон камеры во время партии, резкий сдвиг камеры, крайние фигуры у границы кадра `a`/`h`, полупрозрачные фигуры, длительное перекрытие рукой, нелегальные телепорты):

| Конфигурация | Состав включённых флагов | Проверяемая гипотеза |
|---|---|---|
| **V0 (Baseline)** | `tracking.mode="legacy_hough"`, `roi_horizontal_expansion=0.0`, `scoring_mode="weighted_v1"`, `temporal_fusion.enabled=False` | Текущая базовая точка отсчёта |
| **V1 (+Continuous Tracking)** | V0 + `tracking.mode="hybrid_planar"`, `continuous_geometry_quality=True` | Снижение срывов при движении камеры и рост `Recovery Success Rate` |
| **V2 (+Adaptive 2D ROI & Visibility)** | V1 + `roi_horizontal_expansion=0.20`, `visibility_mask_enabled=True` | Снижение ошибок на вертикалях `a`/`h` и при частичной обрезке фигур |
| **V3 (+Temporal MAP & Auto-Undo)** | V2 + `temporal_fusion.enabled=True`, `scoring_mode="map_loglik_v2"`, `post_commit_audit_enabled=True` | Снижение `False Commit Rate` к ~0% при контролируемом `Uncertain Rate` |
| **V4 (Perception Backend A/B)** | V3 с `perception_backend="chessq_hybrid"` vs `"dual_roi_cnn"` vs `"yolo11_seg_bytetrack"` | Выбор оптимального бэкенда распознавания по точности позиции и CPU-бюджету |

---

### Блок 7. Отслеживание таймингов ходов (Move Timing), UI-таймлайн и оптимизация обработки длинных видео (>1 часа)

#### 7.1. Постановка проблемы на главном тестовом видео (`01:04:48`, 60 FPS, 233 309 кадров)
В реальной шахматной партии длиной **3888.5 с** на **106 полуходов** среднее время на полуход составляет **~36.7 с**, из которых **85–90% времени** доска полностью статична (игроки думают).
- Наивный прогон всех `233 309` кадров на 60 FPS займёт ~30–60 минут и сожжёт лимиты.
- При ошибке модели на ходе №32 без таймингов невозможно понять, в какую секунду из 3888 с произошёл сбой.

#### 7.2. Расширение контрактов тайминга хода (`src/core/datatypes.py`, `src/orchestrator.py`)
В модель **`MoveEvent`** добавить опциональные поля тайминга (со значениями по умолчанию `None` / `0.0` для обратной совместимости):
```python
move_start_sec: Optional[float] = Field(default=None, ge=0.0, description="Момент начала движения (STABLE -> MOVING) в секундах видео")
move_end_sec: Optional[float] = Field(default=None, ge=0.0, description="Момент стабилизации/фиксации хода в секундах видео")
think_duration_sec: Optional[float] = Field(default=None, ge=0.0, description="Время раздумья с момента предыдущего хода (с)")
video_frame_id: Optional[int] = Field(default=None, ge=0, description="Точный индекс кадра исходного видео")
```
- В `GameFSM` (`src/reasoning/fsm.py`) фиксировать `_last_move_onset_sec` при переходе `STABLE -> MOVING` и передавать в `GameStateManager.commit()`.
- Аналогичные метки `[move_start_sec, move_end_sec]` записываются в события `illegal_attempt` и в `DiagnosticBundle` (`trace.json`), чтобы любой сбой сразу имел точный временной интервал `[MM:SS .. MM:SS]`.

#### 7.3. Отображение таймингов и таймлайна в Web UI (`src/ui/web/app.py`, `templates/index.html`, `static/js/app.js`)
- **Таблица ходов (Move List):** рядом с каждым ходом отображается отформатированный таймкод видео `[HH:MM:SS]` (или `[MM:SS]`) и время раздумья (`+00:42`), а в JSON-ответе `/api/state` и `/api/video/transcribe` передаётся массив `move_timings` и `anomaly_windows`.
- **Компактная полоса таймлайна видео (в режиме обработки видеофайла):**
  - отображает маркеры зафиксированных ходов (зелёные/нейтральные точки), маркеры `UNCERTAIN` / `illegal_attempt` (оранжевые/красные сегменты `[t_start .. t_end]`);
  - клик по ходу или проблемному интервалу показывает точную карточку тайминга и (при наличии `DiagnosticBundle`) ссылку на сохранённый пакет диагностики этого интервала.

#### 7.4. Новый модуль `src/vision/video_timeline.py` — 2-проходная оптимизация обработки длинных видео (`AdaptiveVideoTimelineScanner`)

Вместо покадрового декодирования 233 309 кадров при 60 FPS вводится двухпроходный режим обработки видеофайлов (интегрируется в `VideoTranscriptionManager` в `src/ui/web/video_services.py` и в `cmd_benchmark` в `src/ui/cli.py`):

```python
class ActivityWindow(BaseModel):
    window_id: int
    start_sec: float
    end_sec: float
    start_frame: int
    end_frame: int
    peak_motion_score: float
    board_delta_score: float


class AdaptiveVideoTimelineScanner:
    """Быстрый 2-проходный сканер длинных видео: пропускает статичные паузы раздумья."""

    def build_activity_index(
        self,
        video_path: Path,
        geometry: BoardGeometry,
        coarse_fps: float = 1.5,            # ~5800 кадров на 65-минутное видео (~20–40 с!)
        pre_pad_sec: float = 1.5,
        post_pad_sec: float = 2.5,
        merge_gap_sec: float = 2.0,
        cache_path: Optional[Path] = None,  # кешируется в <video>.activity_windows.json!
    ) -> List[ActivityWindow]:
        """Pass 1: быстрый проход с шагом (src_fps / coarse_fps) через cap.grab() / CAP_PROP_POS_FRAMES.
        Сравнивает лёгкий даунскейл 320x320 warped-доски (межкадровый diff + Base-Core delta против
        последнего спокойного кадра). Выделяет окна активности и объединяет близкие интервалы.
        """

    def iter_windowed_frames(
        self,
        video_path: Path,
        windows: List[ActivityWindow],
        replay_fps: float = 12.0,           # 10–15 FPS внутри активных окон (достаточно для FSM settle=0.8с)
    ) -> Iterator[Frame]:
        """Pass 2: позиционируется через CAP_PROP_POS_FRAMES ровно в начало каждого ActivityWindow
        и выдаёт кадры с оригинальными frame_id и timestamp_sec, полностью пропуская статичные паузы.
        """
```

**Эффект оптимизации на главном видео (`2026-11-30 12-38-18.mp4`):**
- **Pass 1 (1.5 FPS):** проверяет ~5 832 кадра вместо 233 309 (**40× меньше**), выполняется за **~20–45 секунд** один раз и кешируется в `activity_windows.json` (все последующие прогоны тестов начинают сразу с Pass 2!).
- **Pass 2 (12 FPS только в активных окнах):** ~110 активных окон × ~7 с × 12 FPS ≈ **~9 240 кадров** вместо 233 309 (**25× ускорение**; полный прогон 65-минутного матча занимает **~1.5–3 минуты на GTX 1650 Ti** вместо ~58 минут!).

#### 7.5. Локализация ошибок по эталонному PGN (`GroundTruthTimelineAligner` в `src/core/benchmark.py`)
При сравнении прогона с `data/ground_truth/2026-11-30_12-38-18.pgn`:
- Строится таблица соответствия: `ply` | `expected_san` | `predicted_san` | `status (MATCH / MISMATCH / MISSED / UNCERTAIN)` | `time_window [MM:SS .. MM:SS]`.
- Для любого первого или последующего расхождения/пропуска автоматически вычисляется **точный поисковый интервал** `[t_prev_matched_move .. t_next_matched_move]` (или `[t_prev .. t_prev + 90s]`), и отчёт выводит готовую команду для точечной отладки **только этого 10–30-секундного фрагмента** (`--start-sec ... --end-sec ... --diagnostics`), полностью исключая повторный просмотр часового видео.

---

## 5. Аудит современного стека Computer Vision и решения по включению в проект

Проведена техническая оценка современных инструментов и семейств моделей CV применительно к ограничениям проекта (CPU-first Docker без GPU, 64-клеточная геометрия с 3D-параллаксом, подвижная камера, нестандартные наборы фигур):

| Инструмент / Модель | Вердикт | Конкретная роль в проекте | Техническое обоснование |
|---|---|---|---|
| **OpenCV (Core / Calib3d / Video)** | **ОБЯЗАТЕЛЕН (Ядро)** | Планарный трекинг (`calcOpticalFlowPyrLK`, `USAC_MAGSAC`, `ORB`/`AKAZE`), `warp_padded_board_with_mask`, `CornerRefiner`, `MotionDetector`, `Base-Core`. | Незаменимый фундамент реального времени на CPU (2–5 мс/кадр). |
| **OpenCV DNN (`cv2.dnn`)** | **ОТКЛОНИТЬ (в пользу ONNX Runtime)** | Не использовать как основной инференс-движок. | В проекте уже настроен `ONNX Runtime` (`ORT_ENABLE_ALL`, INT8, полная поддержка ViT/Transformer-графов `ChessQ`/`DINOv2`/`DINOv3`), где `cv2.dnn` уступает по скорости и совместимости операторов. `cv2.dnn` оправдан только для чисто C++ встраивания без ORT. |
| **DINOv3 (Meta AI: `ViT-S/16`, `ConvNeXt-Tiny`)** | **ВКЛЮЧИТЬ (Приоритетный апгрейд)** | Drop-in апгрейд `DINOv2PatchChangeDetector` $\to$ `DenseFeatureChangeDetector` (Фаза 4–5) и замороженный энкодер для `DualROIPieceClassifier`. | Технология **Gram Anchoring** резко повышает пространственную чёткость dense-карт; дистиллированный `ConvNeXt-Tiny` даёт отличную локализацию без квадратичного attention на CPU; есть поддержка в `timm`, HF и ONNX. *(Для коммерческого релиза отдельно проверить условия DINOv3 License; для курсовой/исследования подходит полностью.)* |
| **Ultralytics (`YOLO11` / `YOLO26`)** | **ВКЛЮЧИТЬ (Train & Export)** | Обучение и однострочный ONNX-экспорт моделей `yolo11n-pose` (4 угла), `yolo11n-seg` (маски фигур + `ByteTrack`) и проверка `YOLO26` (ускорение CPU за счёт снижения NMS/DFL overhead). | Наиболее активно развиваемый production-стек. **Правило интеграции:** обучение/экспорт — через `ultralytics`, инференс в контейнере — через чистый `ONNX Runtime` (быстрый старт, минимум RAM, отсутствие runtime-зависимости от `ultralytics`). |
| **`timm` (PyTorch Image Models)** | **ВКЛЮЧИТЬ (Offline Training)** | Библиотека бэкбонов (`mobilenetv4_conv_small`, `convnext_atto`, `efficientnet_b0`, `dinov3_convnext_tiny`) для обучения `DualROIPieceNet` в `src/ml/models.py` и `src/ml/trainer.py`. | Единый API для SOTA-архитектур и feature-hooks; в runtime-контейнер не включается (экспорт в ONNX). |
| **Hugging Face (`Hub` + `optimum`)** | **ВКЛЮЧИТЬ (Усилить роль)** | Реестр предобученных весов (`chessqueries`, `dinov2`, `dinov3`/`onnx-community`) и утилита экспорта/INT8-квантования в `scripts/download_model.py` и `src/ml/export.py`. | Уже является источником весов проекта; `transformers` не загружается в runtime видеопотока. |
| **Perception Encoder (Meta: `PE-Spatial`)** | **ТОЛЬКО ОПЦИОНАЛЬНЫЙ R&D** | Кандидат второго плана (`PE-Spatial-T16-512`) для A/B-теста против `DINOv3` в `DenseFeatureChangeDetector` (если уложится в CPU-бюджет после INT8). | Сильные промежуточные пространственные признаки (обученные с SAM 2.1), но базовые чекпоинты (`B/16` 90M, `L/14` 320M, `G/14` 1.88B) и вход 512px избыточно тяжелы на CPU по сравнению с `DINOv3 ViT-S` / `ConvNeXt-Tiny`. |
| **SigLIP 2 (Google, `NaFlex`)** | **НЕ ДЛЯ RUNTIME (Офлайн-курация)** | Исключительно офлайн-поиск/фильтрация аномальных кадров в архивах записей (Фаза 6: «блик», «рука», «упавшая фигура»). | Минимальный размер — `ViT-B` (~86M, ~372 MB FP32 ONNX), архитектура `NaFlex` требует split-graph для динамического ресайза позиционных эмбеддингов, а семантика text↔image избыточна для фиксированных 13 шахматных классов. |
| **Detectron2 (Meta)** | **ОТКЛОНИТЬ** | Не включать в проект. | Стагнирующая research-поддержка, тяжёлые двухстадийные детекторы (Faster/Mask R-CNN), сложный и ломкий экспорт RoIAlign/NMS в ONNX, низкая производительность на CPU. |
| **MMDetection (OpenMMLab)** | **ОТКЛОНИТЬ** | Не включать в проект. | Избыточный исследовательский стек (`mmcv`/`mmengine`/`mmdeploy`), хрупкая C++-сборка под свежие версии PyTorch/Python 3.11–3.14 в Docker при отсутствии преимуществ перед `Ultralytics + ONNX Runtime` в нашей задаче. |

---

## 6. Гетерогенная интеграция CPU + GPU (`NVIDIA GeForce GTX 1650 Ti Mobile`, 4 ГБ VRAM)

### 6.1. Фактический аппаратный профиль целевого хоста
- **Дискретный GPU:** `NVIDIA GeForce GTX 1650 Ti Mobile` (`TU117M`, архитектура Turing, **Compute Capability `7.5`**, **4096 МиБ GDDR6**, TDP 50 Вт, драйвер `620.73.04`, CUDA UMD `13.5`).
- **Важный плюс гибридной графики ноутбука:** вывод экрана обслуживает встроенная графика `AMD Renoir Radeon Vega`, поэтому на GTX 1650 Ti занято всего **~8 МиБ из 4096 МиБ** — под CUDA-вычисления свободно **~3.8 ГБ VRAM**.
- **Процессор и ОЗУ:** 12 логических потоков CPU (6 ядер), 15 ГБ ОЗУ.
- **Статус Docker-инфраструктуры на хосте:** `nvidia-ctk` / `nvidia-container-runtime` пока **не установлены**. Для проброса GPU в Docker на Arch Linux потребуется одноразовая настройка хоста:
  ```bash
  sudo pacman -S nvidia-container-toolkit
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
  ```

### 6.2. Оптимальное разделение нагрузки CPU ↔ GPU

Переносить «всё на видеокарту» нерационально: лёгкие операции OpenCV на CPU занимают 2–5 мс, тогда как копирование кадров по PCIe и кастомная сборка OpenCV с CUDA лишь усложняют стек. Правильная гетерогенная схема делит конвейер строго по характеру вычислений:

| Подсистема | Исполнитель | Почему именно сюда | Ожидаемая задержка (CPU → GPU) |
|---|---|---|---|
| **Захват видео, `FastAPI`, `MJPEG`, `WebSocket`** | **CPU** | I/O-bound и кодирование JPEG | 1–3 мс (без изменений) |
| **`PlanarBoardTracker` (LK + FB-error + `USAC_MAGSAC` + `ORB`/`AKAZE`)** | **CPU** | Разреженные 160 точек; на CPU 2–5 мс без накладных расходов PCIe | 2–5 мс (остаётся на CPU) |
| **`warp_padded_board_with_mask`, `MotionDetector`, `Base-Core`** | **CPU** | Лёгкие растровые операции $800\times 800$ | 2–4 мс (остаётся на CPU) |
| **`MediaPipe HandLandmarker`** | **CPU (XNNPACK)** | Стабильно работает на CPU, не отнимает VRAM и не конфликтует с CUDA-контекстом | 6–10 мс (остаётся на CPU) |
| **`GameFSM`, `TemporalBeliefAccumulator`, `MoveScorer`, `python-chess`, `JSONL`, `DiagnosticBundleWriter`** | **CPU** | Логика, деревья и дисковая запись | < 2 мс (остаётся на CPU) |
| **`Stockfish 16 NNUE`** | **CPU (1–2 выделенных потока)** | Чистый SIMD/AVX2 движок; после выноса нейросетей на GPU перестаёт конкурировать с инференсом за CPU | ~115 мс асинхронно (без просадок FPS!) |
| **`WholeBoardChessQClassifier` (`ViT-S14`)** | **GPU (`CUDAExecutionProvider`, FP16)** | Главный узкий узел CPU (`~911 мс`); на GTX 1650 Ti ускоряется в **20–40×** $\implies$ открывает полноценное многокадровое `VERIFYING` ($K=3..5$) и `PostCommitVerifier`! | ~911 мс (CPU INT8) → **~15–40 мс (GPU FP16)** |
| **`DenseFeatureChangeDetector` (`DINOv2` / `DINOv3 ViT-S` / `DINOv3 ConvNeXt-Tiny`)** | **GPU (`CUDAExecutionProvider`, FP16)** | Тяжёлая матричная свёртка/внимание; на GPU работает практически мгновенно | ~146 мс (CPU INT8) → **~5–15 мс (GPU FP16)** |
| **`YOLO11n-seg` / `YOLO26n-seg` (+ `ByteTrack`)** | **GPU (`CUDAExecutionProvider`, FP16)** | Делает возможным **непрерывный потоковый 20–30 FPS трекинг фигур** вместо разреженных 5–8 Гц | ~50–60 мс (CPU) → **~6–14 мс (GPU FP16)** |
| **`YOLO11n-pose` (4 угла доски)** | **GPU (`CUDAExecutionProvider`, FP16)** | Мгновенная релокализация и опциональная анкерная проверка при движении камеры | ~40–50 мс (CPU) → **~4–9 мс (GPU FP16)** |
| **Офлайн-обучение (`DualROIPieceNet`, fine-tune YOLO)** | **GPU (PyTorch CUDA AMP FP16)** | Ускорение обучения в 10–20× (`batch_size=16..32` с `grad_accum` под 4 ГБ VRAM) | Минуты вместо часов |

### 6.3. Критическое аппаратное правило для Turing GTX 1650 Ti: `FP16` на GPU vs `INT8` на CPU

> **Важно:** `GTX 1650 Ti (TU117M)` — архитектура Turing **без полноценных Tensor Cores**, но с быстрой нативной арифметикой `FP16`. При этом текущие веса `models/chessq_vit_int8.onnx` и `models/dinov2_small_int8.onnx` получены **динамическим квантованием (`quantize_dynamic`) под CPU AVX2/VNNI**.  
> Стандартный `ONNX Runtime CUDAExecutionProvider` **не ускоряет** динамически квантованные INT8-модели — на GPU они выполняют деквантование/CPU-фолбэки и работают **медленнее FP16/FP32**.

**Проектное решение — автоматическая маршрутизация точности (Precision Routing) в новом модуле `src/ml/ort_runtime.py`:**

```python
class ORTSessionFactory:
    """Единая точка создания ONNX Runtime сессий с маршрутизацией CPU(INT8) / CUDA(FP16) и лимитом VRAM."""

    @staticmethod
    def resolve_model_and_providers(
        base_model_path: Path,
        device_cfg: RuntimeDeviceConfig,
        fp16_model_path: Optional[Path] = None,
    ) -> Tuple[Path, List[Union[str, Tuple[str, Dict[str, Any]]]]]:
        """
        Правило выбора:
        1. Если device in ('cuda', 'auto') и 'CUDAExecutionProvider' доступен в ort.get_available_providers():
           - ищем *_fp16.onnx (явный fp16_model_path или подмена '_int8.onnx' -> '_fp16.onnx');
           - если FP16-файл существует -> запускаем на CUDAExecutionProvider с ограничением VRAM;
           - если существует только *_int8.onnx (dynamic CPU quant) и allow_int8_on_cuda=False ->
             оставляем этот граф на CPUExecutionProvider (чтобы не словить деградацию на CUDA) и пишем WARNING в лог!
        2. Иначе -> CPUExecutionProvider с intra_op_num_threads = device_cfg.cpu_intra_op_threads.
        """

    @staticmethod
    def create_session(
        base_model_path: Path,
        device_cfg: RuntimeDeviceConfig,
        fp16_model_path: Optional[Path] = None,
    ) -> Tuple[ort.InferenceSession, str]:
        """Возвращает (session, active_provider_name)."""
```

**Обязательные параметры `CUDAExecutionProvider` для 4 ГБ VRAM:**
```python
cuda_provider_options = {
    "device_id": device_cfg.cuda_device_id,                  # 0
    "arena_extend_strategy": "kSameAsRequested",             # запрещает ORT удваивать арену и съедать все 4 ГБ!
    "gpu_mem_limit": device_cfg.gpu_mem_limit_mb * 1024 * 1024,  # 2600 МБ по умолчанию
    "cudnn_conv_algo_search": "HEURISTIC",                   # быстрый старт без пиков VRAM на EXHAUSTIVE
    "do_copy_in_default_stream": True,
}
```

### 6.4. Бюджет видеопамяти (4096 МиБ VRAM) и управление жизненным циклом

| Ресурс в VRAM | Оценка потребления | Политика загрузки |
|---|---|---|
| CUDA + cuDNN базовый контекст + буферы ORT | ~350–450 МБ | Постоянно при `device=cuda` |
| `ChessQ-Lite ViT-S14 FP16` (`chessq_vit_fp16.onnx`) | ~130 МБ веса + ~250 МБ активации | Загружается только если `perception_backend == "chessq_hybrid"` |
| `DINOv3 ConvNeXt-Tiny / ViT-S FP16` | ~60–100 МБ веса + ~180 МБ активации | Загружается только при `use_dinov2_change_detector=True` |
| `YOLO11n-seg FP16` | ~15 МБ веса + ~180 МБ активации | Загружается только если `perception_backend == "yolo11_seg_bytetrack"` |
| `YOLO11n-pose FP16` (релокализация) | ~15 МБ веса + ~120 МБ активации | Опционально (Слой C) |
| **Итого активный профиль (`chessq_hybrid` + `DINOv3` + `pose`)** | **~1.15–1.35 ГБ** | **Свободный запас > 2.4 ГБ** |
| **Итого альтернативный профиль (`yolo11_seg` + `DINOv3` + `pose`)** | **~0.95–1.15 ГБ** | **Свободный запас > 2.6 ГБ** |

- **Ленивая инициализация (Lazy Backend Loading):** в `SystemOrchestrator.__init__()` (`src/orchestrator.py:145-156`) загружать в VRAM **только активный** `perception_backend` (не инициализировать одновременно `ONNXPieceClassifier`, `WholeBoardChessQClassifier` и `YOLO11SegByteTrackBackend`). При переключении бэкенда старую сессию явно освобождать (`del session; gc.collect()`).
- **Graceful OOM / Driver Fallback:** если при создании CUDA-сессии или на инференсе возникло исключение `CUDA out of memory` / отсутствие `libcuda`, `ORTSessionFactory` логирует ошибку и прозрачно откатывает сессию на `CPUExecutionProvider` (`*_int8.onnx`), не роняя сеанс записи партии.

### 6.5. Docker-инфраструктура для GPU (двойной профиль без поломки CPU-сборки)

- **Существующие `Dockerfile` и `chess-recorder-web` остаются без изменений** (чистый CPU-образ для переноса на любые машины и CI).
- **Новые файлы:**
  - `requirements-gpu.txt` — наследует `requirements.txt`, заменяя `onnxruntime` на `onnxruntime-gpu>=1.19.0` (с CUDA 12 / cuDNN 9 библиотеками).
  - `Dockerfile.gpu` — базируется на `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` (или `python:3.11-slim-bookworm` + `nvidia-cuda-runtime-cu12`, `nvidia-cudnn-cu12`, `nvidia-cublas-cu12` через pip, что сохраняет компактность и совместимость с драйвером 620.xx / CUDA 13.5).
- **Дополнение `docker-compose.yml`:** добавить сервис `chess-recorder-web-gpu` под `profiles: ["gpu"]`:
  ```yaml
  chess-recorder-web-gpu:
    profiles: ["gpu"]
    build:
      context: .
      dockerfile: Dockerfile.gpu
    image: chess-recorder:gpu
    container_name: chess-recorder-web-gpu
    environment:
      - CHESS_DEVICE=auto
      - NVIDIA_VISIBLE_DEVICES=all
      - NVIDIA_DRIVER_CAPABILITIES=compute,utility
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
  ```
- **Обновление `scripts/download_model.py` и `src/ml/export.py`:** добавить аргумент `--precision {int8,fp16,both}` (генерация `*_fp16.onnx` через `onnxconverter_common.float16.convert_float_to_float16(..., keep_io_types=True)` для `ChessQ`/`DINOv2`/`DINOv3` и `model.export(format="onnx", half=True)` для `YOLO11`).
- **Адаптация параметров `TemporalFusionConfig` при активном GPU:** когда `active_provider == "CUDAExecutionProvider"`, `verify_eval_frames` автоматически повышается с `2` (CPU-режим) до `4–5` (все кадры окна `VERIFYING` за ~80–160 мс суммарно!).

---

## 7. Спецификация конфигурации (`src/core/config.py`)

Новые Pydantic-модели конфигурации, встраиваемые в `VisionConfig`, `TemporalConfig`, `DecisionConfig`, `PersistenceConfig` и `ClassifierConfig`:

```python
class RuntimeDeviceConfig(BaseModel):
    device: Literal["auto", "cuda", "cpu"] = "auto"
    cuda_device_id: int = Field(default=0, ge=0)
    gpu_mem_limit_mb: int = Field(default=2600, ge=512, le=32768)
    prefer_fp16_on_cuda: bool = True
    allow_int8_on_cuda: bool = False  # False: CPU-dynamic INT8 не гоняется с замедлением на CUDA EP
    cpu_intra_op_threads: int = Field(default=4, ge=1, le=32)
    fallback_to_cpu_on_oom: bool = True
    gpu_verify_eval_frames: int = Field(default=4, ge=1, le=10)
```

```python
class TrackingConfig(BaseModel):
    enabled: bool = True
    mode: Literal["hybrid_planar", "legacy_hough", "disabled"] = "hybrid_planar"
    track_manual_corners: bool = True
    downscale_max_width: int = Field(default=960, ge=320, le=1920)
    lk_max_points: int = Field(default=160, ge=32, le=500)
    lk_grid_bins: int = Field(default=4, ge=2, le=8)
    lk_fb_error_threshold_px: float = Field(default=1.5, gt=0.1, le=10.0)
    magsac_reproj_threshold_px: float = Field(default=2.5, gt=0.5, le=10.0)
    min_inliers: int = Field(default=14, ge=4)
    min_spatial_coverage: float = Field(default=0.35, ge=0.1, le=1.0)
    anchor_descriptor: Literal["orb", "akaze"] = "orb"
    anchor_interval_frames: int = Field(default=20, ge=1, le=120)
    anchor_shift_threshold_px: float = Field(default=8.0, ge=1.0)
    anchor_trigger_quality: float = Field(default=0.65, ge=0.1, le=1.0)
    degraded_quality_threshold: float = Field(default=0.65, ge=0.1, le=1.0)
    lost_quality_threshold: float = Field(default=0.45, ge=0.05, le=0.9)
    max_lost_frames: int = Field(default=4, ge=1, le=30)
    camera_motion_threshold_px: float = Field(default=2.5, gt=0.1, le=30.0)


class TemporalFusionConfig(BaseModel):
    enabled: bool = True
    decay_lambda: float = Field(default=0.75, gt=0.0, le=1.0)
    verify_eval_frames: int = Field(default=2, ge=1, le=10)
    min_effective_weight: float = Field(default=0.60, ge=0.0, le=5.0)
    truncation_weight_factor: float = Field(default=0.45, ge=0.0, le=1.0)
    post_commit_audit_enabled: bool = True
    post_commit_audit_window_sec: float = Field(default=2.0, ge=0.5, le=10.0)
    post_commit_contradict_frames: int = Field(default=3, ge=2, le=10)
    high_confidence_skip_audit: float = Field(default=0.92, ge=0.5, le=1.0)


class DiagnosticConfig(BaseModel):
    enabled: bool = True
    capture_on_uncertain: bool = True
    capture_on_illegal_attempt: bool = True
    capture_on_manual_override: bool = True
    capture_on_tracking_lost: bool = True
    capture_on_auto_undo: bool = True
    periodic_every_n_frames: int = Field(default=0, ge=0)
    max_bundles_per_session: int = Field(default=100, ge=1, le=1000)
```

Дополнительные поля в существующих классах конфигурации:
- `VisionConfig`: `roi_horizontal_expansion: float = 0.20`, `visibility_mask_enabled: bool = True`, `tracking: TrackingConfig = Field(default_factory=TrackingConfig)`.
- `LocalizerConfig`: `yolo_pose_model_path: str = "data/weights/yolo11n_board_pose.onnx"`.
- `ClassifierConfig`:
  - `runtime: RuntimeDeviceConfig = Field(default_factory=RuntimeDeviceConfig)` (переопределяется переменной `CHESS_DEVICE=auto|cuda|cpu`)
  - `perception_backend: Literal["chessq_hybrid", "dual_roi_cnn", "yolo11_seg_bytetrack", "legacy_cell"] = "chessq_hybrid"`
  - `chessq_fp16_model_path: str = "models/chessq_vit_fp16.onnx"`
  - `dense_change_backend: Literal["dinov2_small", "dinov3_vits16", "dinov3_convnext_tiny", "pe_spatial_t16"] = "dinov2_small"` (с переключением на `dinov3_convnext_tiny` после валидации в Фазе 5)
  - `dense_change_model_path: str = "models/dinov2_small_int8.onnx"` (обратно совместимо с `dinov2_model_path`)
  - `dense_change_fp16_model_path: str = "models/dinov2_small_fp16.onnx"`
  - `yolo_seg_model_path: str = "models/yolo11n_chess_seg.onnx"` (или `*_fp16.onnx` на GPU)
  - `dual_roi_model_path: str = "models/dual_roi_classifier.onnx"`
  - `dual_roi_timm_backbone: str = "mobilenetv4_conv_small"`
- `DecisionConfig`: `scoring_mode: Literal["weighted_v1", "map_loglik_v2"] = "map_loglik_v2"`, `min_base_visibility_ratio: float = 0.50`.
- `TemporalConfig`: `fusion: TemporalFusionConfig = Field(default_factory=TemporalFusionConfig)`.
- `PersistenceConfig`: `diagnostics: DiagnosticConfig = Field(default_factory=DiagnosticConfig)`.

---

## 8. Карта изменений по файлам, Git-регламент и поэтапный план реализации (Roadmap)

### 8.0. Правила управления Git-ветками и коммитами
- **Ветки по фазам:** каждая фаза реализуется в отдельной тематической ветке от актуальной базы (`feat/phase-0-gpu-runtime`, `feat/phase-1-diagnostics-timing-scanner`, `feat/phase-2-planar-tracking`, `feat/phase-3-adaptive-roi-visibility`, `feat/phase-4-temporal-map-auto-undo`, `feat/phase-5-perception-backends`, `feat/phase-6-ablation-and-acceptance`).
- **Стиль коммитов:** строго **Conventional Commits** (`feat(vision): ...`, `fix(reasoning): ...`, `perf(video): ...`, `feat(ui): ...`, `test(benchmark): ...`, `docs(design): ...`, `chore(docker): ...`) с атомарными логическими коммитами внутри каждой фазы.

### Фаза 0 (Инфраструктурная, параллельно с Фазой 1). GPU-профиль (`GTX 1650 Ti`, `ONNX Runtime CUDA FP16`)
- **Ветка:** `feat/phase-0-gpu-runtime`
- **Файлы:**
  - Создать: `src/ml/ort_runtime.py` (`ORTSessionFactory`), `Dockerfile.gpu`, `requirements-gpu.txt`, `tests/test_ort_runtime.py`.
  - Изменить: `docker-compose.yml` (сервис `chess-recorder-web-gpu`, профиль `gpu`), `src/core/config.py` (`RuntimeDeviceConfig`), `src/ml/piece_classifier.py` (перевод всех сессий ORT на `ORTSessionFactory`), `src/ml/export.py` и `scripts/download_model.py` (`--precision fp16|int8|both`), `src/orchestrator.py` (ленивая загрузка только активного ML-бэкенда).
  - На хосте (Arch Linux): установка и настройка `nvidia-container-toolkit`.
- **Результат и DoD:**
  - Контейнер `chess-recorder-web-gpu` видит `NVIDIA GeForce GTX 1650 Ti`, активен `CUDAExecutionProvider` с лимитом `gpu_mem_limit=2600 MB` и `kSameAsRequested`.
  - `ChessQ-Lite FP16` и `DINOv2/DINOv3 FP16` работают на GPU в **10–30× быстрее CPU** при пиковом потреблении VRAM $\le 1.8\text{ ГБ}$; при отсутствии GPU или OOM система прозрачно откатывается на CPU `INT8`.
  - `Stockfish 16`, `PlanarBoardTracker` и `MediaPipe` остаются на CPU без конкуренции с нейросетями.

### Фаза 1. Диагностическая система, тайминги ходов, UI-таймлайн и быстрый сканер длинных видео
- **Ветка:** `feat/phase-1-diagnostics-timing-scanner`
- **Файлы:**
  - Изменить: `src/core/datatypes.py` (поля тайминга в `MoveEvent`, `GeometryQualityMetrics`), `src/core/config.py`, `src/vision/homography.py`, `src/vision/diagnostics.py`, `src/reasoning/fsm.py` (`_last_move_onset_sec`), `src/orchestrator.py`, `src/ui/web/video_services.py` (интеграция `AdaptiveVideoTimelineScanner` и диапазона `--start-sec/--end-sec`), `src/ui/web/app.py`, `src/ui/web/templates/index.html`, `src/ui/web/static/js/app.js` (отображение `[MM:SS]` / `[HH:MM:SS]`, времени раздумья и проблемных интервалов), `src/ui/cli.py`, `src/core/benchmark.py` (`GroundTruthTimelineAligner`).
  - Создать: `src/persistence/diagnostic_bundle.py`, `src/vision/video_timeline.py`, `tests/test_diagnostic_bundle.py`, `tests/test_video_timeline.py`.
- **Результат и DoD:**
  - `geometry_quality` и `confidence` перестают быть бинарными `1.0/0.0` и отражают $e_{\text{reproj}}$, $\kappa(H)$, $C_{\text{spatial}}$.
  - `warp_padded_board_with_mask()` возвращает точную `valid_mask`.
  - В Web UI и `MoveEvent` фиксируется и отображается точный тайминг каждого хода и проблемных интервалов (`UNCERTAIN`/`illegal_attempt`).
  - `AdaptiveVideoTimelineScanner` индексирует 65-минутное видео `2026-11-30 12-38-18.mp4` (233 309 кадров) за < 1 мин с кешированием `activity_windows.json` и сокращает число обрабатываемых кадров в Pass 2 в **20×+** раз.
  - При `UNCERTAIN`, `illegal_attempt`, ручном подтверждении и `POST /api/diagnostics/capture` асинхронно сохраняется полный пакет из 6 слоёв + `trace.json` без просадки FPS.

### Фаза 2. Непрерывное сопровождение плоскости доски (Continuous Planar Board Tracking)
- **Ветка:** `feat/phase-2-planar-tracking`
- **Файлы:**
  - Создать: `src/vision/planar_tracker.py`, `tests/test_planar_tracker.py`.
  - Изменить: `src/vision/hand_detector.py` (метод `detect_raw_mask`), `src/vision/motion_detector.py` (`valid_mask` + `camera_motion_px`), `src/orchestrator.py` (перенос трекинга **до** `warp_board()`, отказ от блокировки трекинга при движении и `manual`), `src/reasoning/fsm.py` (обработка `camera_moving`).
- **Результат и DoD:**
  - На синтетических и реальных видео с панорамированием/наклоном камеры (сдвиг 2–8 px/кадр, суммарный сдвиг до 150+ px) трекер удерживает RMSE углов $\le 3.0\text{ px}$ со средним временем шага LK $\le 5\text{ мс}$ на CPU.
  - Keyframe AKAZE/ORB обнуляет накопление дрейфа и восстанавливает доску после резкого рывка.
  - Движение руки над доской не срывает трекинг (за счёт `plane_mask` и `USAC_MAGSAC`) и не порождает ложных ходов.

### Фаза 3. Адаптивные 2D ROI и карта видимости клеток
- **Файлы:**
  - Изменить: `src/vision/roi_extractor.py`, `src/vision/occupancy_tracker.py`, `src/orchestrator.py`, `src/reasoning/decision_gate.py`.
  - Расширить: `tests/test_roi_extractor.py`, `tests/test_decision_gate.py`.
- **Результат и DoD:**
  - `get_extended_coordinates()` расширяет ROI по $x$ и $y$ с учётом наклона/ориентации.
  - Каждая `CellObservation` несёт точный `SquareVisibilityState` и `visibility_ratio`/`base_visibility_ratio`.
  - Клетки, ушедшие за край кадра (`OUT_OF_FRAME`), не вызывают ложных срабатываний `EMPTY` или нелегальных ходов; при обрезке целевой клетки `DecisionGate` честно возвращает `UNCERTAIN (LOW_SQUARE_VISIBILITY)`.

### Фаза 4. Многокадровый временной вывод (Temporal MAP Fusion) и Auto-Undo
- **Файлы:**
  - Создать: `src/reasoning/temporal_fusion.py`, `tests/test_temporal_fusion.py`.
  - Изменить: `src/reasoning/fsm.py`, `src/reasoning/scorer.py`, `src/reasoning/decision_gate.py`, `src/orchestrator.py`.
- **Результат и DoD:**
  - `TemporalBeliefAccumulator` корректно агрегирует Top-$K$ информативных кадров в окне `VERIFYING` с инвариантом `OCCLUDED != EMPTY`.
  - `MoveScorer` (`map_loglik_v2`) включает явную конкурирующую гипотезу `NO_MOVE`, устраняя ложные коммиты при шуме/микросдвигах.
  - `PostCommitVerifier` детектирует ошибочный коммит по 3 последующим чистым кадрам и выполняет атомарный `rollback` с валидной SHA-256 цепочкой и отменой устаревшего анализа Stockfish.

### Фаза 5. Подключаемые бэкенды восприятия (`DINOv3`, `timm` Dual-ROI, `Ultralytics -> ONNX` `YOLO11/26-seg + ByteTrack`, `YOLO11-pose`)
- **Файлы:**
  - Создать: `src/ml/piece_segmenter.py`, `tests/test_piece_segmenter.py`.
  - Изменить: `src/ml/models.py` (`DualROIPieceNet` на базе `timm`), `src/ml/piece_classifier.py` (обобщённый `DenseFeatureChangeDetector` с поддержкой `DINOv2` / `DINOv3 ViT-S/16` / `DINOv3 ConvNeXt-Tiny` + `BasePiecePerceptionBackend`), `src/ml/auto_labeller.py`, `src/ml/export.py` (экспорт через `optimum` / `ultralytics.export(format="onnx")` + INT8), `src/vision/board_localizer.py` (`YOLO11PoseBoardLocalizer`), `scripts/download_model.py` (загрузка ONNX-весов с Hugging Face Hub).
- **Результат и DoD:**
  - Единый интерфейс `BasePiecePerceptionBackend` позволяет переключать `chessq_hybrid`, `dual_roi_cnn` и `yolo11_seg_bytetrack` через один флаг конфигурации без изменения `GameFSM`, `MoveScorer`, `DecisionGate` и Web UI.
  - Проведено сравнение `DINOv2-Small INT8` vs `DINOv3-ConvNeXt-Tiny / ViT-S16 INT8` (и опционально `PE-Spatial-T16`) на полупрозрачных фигурах по точности карты изменений и CPU-задержке.
  - `YOLO11SegByteTrackBackend` (инференс строго в `ONNX Runtime`, без runtime-зависимости от `ultralytics`) проецирует нижний центроид маски ($20\%$) через $H_t$ на доску, фильтрует обрезанные/перекрытые основания и накапливает класс по `track_id`.
  - `YOLO11PoseBoardLocalizer` работает как Слой C релокализации (4 угла + ориентация одним вызовом) с автоматическим откатом на `CoarseToFineLocalizer`.

### Фаза 6. Расширенный бенчмарк, абляция V0–V4 и финальная приёмка на главном часовом видео
- **Ветка:** `feat/phase-6-ablation-and-acceptance`
- **Файлы:**
  - Изменить: `src/core/benchmark.py`, `src/ui/cli.py`, `tests/test_benchmark.py`.
- **Результат и DoD (Главный критерий готовности проекта):**
  - Внедрены все 10 метрик (`Board Corner Error`, `Homography Reprojection Error`, `Tracking Inlier Ratio`, `Square Accuracy`, `Per-class F1`, `Move Accuracy`, `False Commit Rate`, `Uncertain Rate`, `Recovery Success Rate`, `End-to-End Latency`).
  - При необходимости для офлайн-курации неразмеченных видеоархивов допускается вспомогательный скрипт кластеризации/поиска аномалий на базе `SigLIP 2` (вне runtime-контейнера).
  - Выполнен воспроизводимый прогон V0 → V1 → V2 → V3 → V4 (включая A/B `DINOv2` vs `DINOv3`) через `AdaptiveVideoTimelineScanner`.
  - **Приёмочный критерий (Release Gate):** полная и безошибочная обработка главного эталонного видео `data/benchmark_videos/2026-11-30 12-38-18.mp4` против `data/ground_truth/2026-11-30_12-38-18.pgn` — **`106/106` полуходов (`100%` Move Accuracy), `0%` False Commit Rate, точное совпадение финального FEN (`8/1rr5/3k4/p3p2P/2K1Pp2/3P1P2/8/8 w - - 4 54`) и валидная SHA-256 цепочка журнала**.

---

## 9. Резюме ключевых архитектурных решений (ADR-сводка)

1. **Порядок внедрения строго последовательный:** **Фаза 0 (GPU-профиль `ORTSessionFactory` + FP16)** параллельно с **Фазой 1 (Диагностика + непрерывный $S_g$)** $\to$ **Фаза 2 (Continuous Planar Board Tracking)** $\to$ **Фаза 3 (2D ROI + Visibility)** $\to$ **Фаза 4 (Temporal MAP + Auto-Undo)** $\to$ **Фаза 5 (`DINOv3`, `timm` Dual-ROI, `YOLO11-seg + ByteTrack`, `YOLO11-pose`)** $\to$ **Фаза 6 (Абляция V0–V4)**.
2. **Никакого «слепого» переписывания работающего `ChessQ + DINOv2 + Base-Core`:** новая архитектура **устраняет слепоту по геометрии и времени вокруг него** и делает объектный `YOLO11-seg + ByteTrack` равноправным подключаемым бэкендом для честного A/B-сравнения на реальных данных.
3. **Честная работа с неполной видимостью:** физически вышедшая из кадра или закрытая фигура никогда не трактуется как пустая клетка; система либо опирается на накопленную историю наблюдений и правила ФИДЕ, либо явно сообщает оператору о причине неопределённости с полным диагностическим дампом.
4. **Гетерогенное разделение CPU + GPU с маршрутизацией точности:** на `GTX 1650 Ti (4 ГБ VRAM)` тяжёлые нейросети (`ChessQ`, `DINOv3`, `YOLO11-seg/pose`) выполняются в **`FP16` на `CUDAExecutionProvider`** (никогда не гоняя CPU-dynamic `INT8` на CUDA!) с жёстким лимитом арены (`2600 МБ`, `kSameAsRequested`), а планарный трекинг (LK/MAGSAC), MediaPipe, FastAPI и `Stockfish 16` работают параллельно на 12 потоках CPU.
