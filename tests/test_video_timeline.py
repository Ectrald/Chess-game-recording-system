"""Unit tests for AdaptiveVideoTimelineScanner and GroundTruthTimelineAligner."""

from __future__ import annotations

from pathlib import Path

import chess
import cv2
import numpy as np

from src.core.benchmark import GroundTruthTimelineAligner
from src.core.datatypes import MoveEvent
from src.vision.video_timeline import AdaptiveVideoTimelineScanner


def _create_synthetic_activity_video(path: Path, fps: float = 10.0, duration_sec: float = 12.0) -> None:
    """Creates a synthetic video: static [0..4s], strong motion [4..6s], static [6..12s]."""
    w, h = 320, 240
    total = int(fps * duration_sec)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened(), "Failed to open OpenCV MJPG writer for synthetic test video"

    base = np.full((h, w, 3), 80, dtype=np.uint8)
    cv2.rectangle(base, (40, 40), (280, 200), (160, 160, 160), -1)

    for i in range(total):
        t = i / fps
        frame = base.copy()
        if 4.0 <= t <= 6.0:
            # Moving bright block simulating a player hand / piece move
            x_shift = int((t - 4.0) * 60)
            cv2.rectangle(frame, (50 + x_shift, 60), (130 + x_shift, 170), (245, 245, 245), -1)
        writer.write(frame)
    writer.release()


def test_adaptive_video_timeline_scanner_detects_window_and_caches(tmp_path: Path) -> None:
    vid_path = tmp_path / "match.avi"
    _create_synthetic_activity_video(vid_path, fps=10.0, duration_sec=12.0)

    cache_path = tmp_path / "activity_windows.json"
    scanner = AdaptiveVideoTimelineScanner(
        coarse_fps=2.0,
        replay_fps=5.0,
        pre_pad_sec=0.5,
        post_pad_sec=0.5,
        merge_gap_sec=1.0,
    )
    windows = scanner.build_activity_index(vid_path, cache_path=cache_path)
    assert cache_path.is_file()
    assert len(windows) >= 1
    # Should cover the calibration head [0..] and the motion window around 4..6s
    assert any(w.start_sec <= 4.5 and w.end_sec >= 5.5 for w in windows)

    # Cached load should return identical windows
    windows_cached = scanner.build_activity_index(vid_path, cache_path=cache_path)
    assert len(windows_cached) == len(windows)

    frames = list(scanner.iter_windowed_frames(vid_path, windows))
    assert len(frames) > 0
    assert all(frames[i].frame_id <= frames[i + 1].frame_id for i in range(len(frames) - 1))

    slice_frames = list(scanner.iter_time_slice(vid_path, start_sec=4.0, end_sec=6.0))
    assert len(slice_frames) >= 5
    assert all(3.8 <= f.timestamp <= 6.2 for f in slice_frames)


def test_ground_truth_timeline_aligner_pinpoints_mismatch_and_missed() -> None:
    pgn = '[Event "Test"]\n\n1. d4 Nf6 2. Nc3 g6 *'
    aligner = GroundTruthTimelineAligner(pgn)

    b = chess.Board()
    events = []
    # Ply 1 correct (d4)
    fen0 = b.fen()
    b.push_uci("d2d4")
    events.append(
        MoveEvent(
            ply=1,
            fen_before=fen0,
            move_uci="d2d4",
            move_san="d4",
            fen_after=b.fen(),
            confidence=0.95,
            timestamp=5.0,
            evidence_frame_id=50,
            move_start_sec=4.0,
            move_end_sec=5.0,
        )
    )
    # Ply 2 wrong (d5 instead of Nf6)
    fen1 = b.fen()
    b.push_uci("d7d5")
    events.append(
        MoveEvent(
            ply=2,
            fen_before=fen1,
            move_uci="d7d5",
            move_san="d5",
            fen_after=b.fen(),
            confidence=0.80,
            timestamp=14.0,
            evidence_frame_id=140,
            move_start_sec=12.5,
            move_end_sec=14.0,
        )
    )

    metrics = aligner.align(events, video_duration_sec=60.0)
    assert metrics.total_gt_plies == 4
    assert metrics.matched_plies == 1
    assert metrics.first_error_ply == 2
    assert metrics.missed_moves == 2
    assert not metrics.final_fen_exact_match
    assert len(metrics.error_windows) == 3
    assert metrics.error_windows[0].error_kind == "mismatch"
    assert metrics.error_windows[0].video_window_start_sec == 5.0
    assert metrics.error_windows[0].video_window_end_sec == 14.0
    assert metrics.error_windows[1].error_kind == "missed"
