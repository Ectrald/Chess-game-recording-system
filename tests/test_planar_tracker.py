"""Unit tests for Phase 2: PlanarBoardTracker (LK + Keyframe ORB + hand exclusion + lost state)."""

from __future__ import annotations

import cv2
import numpy as np

from src.core.config import TrackingConfig
from src.core.datatypes import Frame, HandDetection
from src.vision.hand_detector import build_raw_hand_mask
from src.vision.homography import GeometryTransformer
from src.vision.planar_tracker import PlanarBoardTracker


def _render_textured_chessboard(w: int = 800, h: int = 600, shift_xy: tuple[float, float] = (0.0, 0.0)) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Renders a realistic textured chessboard with subtle wood grain and outer rim."""
    rng = np.random.default_rng(42)
    img = rng.integers(35, 65, size=(h, w, 3), dtype=np.uint8)
    bx0, by0 = int(round(160 + shift_xy[0])), int(round(80 + shift_xy[1]))
    size = 400
    cell = size // 8

    # Outer wooden rim with subtle markers
    cv2.rectangle(img, (bx0 - 20, by0 - 20), (bx0 + size + 20, by0 + size + 20), (95, 70, 50), -1)
    for r in range(8):
        for c in range(8):
            col = (225, 215, 195) if (r + c) % 2 == 0 else (75, 110, 75)
            x1, y1 = bx0 + c * cell, by0 + r * cell
            cv2.rectangle(img, (x1, y1), (x1 + cell, y1 + cell), col, -1)
            # Small coordinate tick inside corner for rich Shi-Tomasi & ORB features
            cv2.circle(img, (x1 + 10, y1 + 10), 2, (140, 140, 140), -1)

    corners = [
        (float(bx0), float(by0)),
        (float(bx0 + size), float(by0)),
        (float(bx0 + size), float(by0 + size)),
        (float(bx0), float(by0 + size)),
    ]
    return img, corners


def test_planar_tracker_follows_camera_pan_and_reports_camera_moving() -> None:
    cfg = TrackingConfig(
        jitter_deadzone_px=0.5,
        camera_moving_thresh_px=2.0,
        corner_ema_alpha=1.0,
    )
    tracker = PlanarBoardTracker(config=cfg)
    img0, corners0 = _render_textured_chessboard(shift_xy=(0.0, 0.0))
    geom = GeometryTransformer.build_board_geometry(
        corners=corners0,
        target_size=640,
        image_shape=img0.shape[:2],
        detection_method="manual",
    )
    tracker.set_keyframe(img0, corners0)

    # Simulate progressive camera pan (+6px X, +4px Y per step over 3 steps -> +18px, +12px total)
    cur_geom = geom
    for step in range(1, 4):
        img_s, gt_corners = _render_textured_chessboard(shift_xy=(6.0 * step, 4.0 * step))
        frame = Frame(frame_id=step, timestamp=step * 0.1, image=img_s, width=800, height=600)
        res = tracker.update(frame, cur_geom)
        assert res.geometry is not None
        assert res.metrics.tracker_state == "locked"
        assert res.metrics.camera_moving is True
        assert res.metrics.lk_inliers >= 16
        cur_geom = res.geometry

        err = np.mean(np.linalg.norm(cur_geom.to_numpy_corners() - np.array(gt_corners, dtype=np.float32), axis=1))
        assert err < 2.0, f"Tracking error too high at step {step}: {err:.2f}px"


def test_planar_tracker_ignores_moving_hand_when_masked() -> None:
    cfg = TrackingConfig(jitter_deadzone_px=1.0, camera_moving_thresh_px=2.5)
    tracker = PlanarBoardTracker(config=cfg)
    img0, corners0 = _render_textured_chessboard(shift_xy=(0.0, 0.0))
    geom = GeometryTransformer.build_board_geometry(
        corners=corners0,
        target_size=640,
        image_shape=img0.shape[:2],
        detection_method="manual",
    )
    tracker.set_keyframe(img0, corners0)

    # Draw a bright synthetic hand moving across the center of the board
    img1 = img0.copy()
    cv2.rectangle(img1, (280, 180), (440, 340), (190, 150, 130), -1)
    hand_det = HandDetection(
        is_hand_present=True,
        confidence=0.95,
        bounding_box=(270, 170, 450, 350),
        occluded_squares=["d4", "e4", "d5", "e5"],
    )
    hand_mask = build_raw_hand_mask(img1.shape[:2], hand_det)
    assert hand_mask is not None

    frame1 = Frame(frame_id=1, timestamp=0.1, image=img1, width=800, height=600)
    res = tracker.update(frame1, geom, hand_mask=hand_mask)
    assert res.geometry is not None
    assert res.metrics.tracker_state == "locked"
    assert res.metrics.camera_moving is False
    err = np.max(np.linalg.norm(res.geometry.to_numpy_corners() - np.array(corners0, dtype=np.float32), axis=1))
    assert err < 1.5


def test_planar_tracker_transitions_to_lost_on_blackout() -> None:
    cfg = TrackingConfig(lost_grace_frames=2)
    tracker = PlanarBoardTracker(config=cfg)
    img0, corners0 = _render_textured_chessboard()
    geom = GeometryTransformer.build_board_geometry(
        corners=corners0,
        target_size=640,
        image_shape=img0.shape[:2],
        detection_method="yolo_hough",
    )
    tracker.set_keyframe(img0, corners0)

    black = np.zeros_like(img0)
    res1 = tracker.update(Frame(frame_id=1, timestamp=0.1, image=black, width=800, height=600), geom)
    assert res1.metrics.tracker_state == "degraded"
    res2 = tracker.update(Frame(frame_id=2, timestamp=0.2, image=black, width=800, height=600), geom)
    assert res2.metrics.tracker_state == "lost"
    assert res2.geometry is None
