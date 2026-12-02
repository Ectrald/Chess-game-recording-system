"""Unit tests for 6-layer DiagnosticBundleWriter, continuous geometry quality, and move timing."""

from __future__ import annotations

import json
from pathlib import Path
import time

import chess
import cv2
import numpy as np

from src.core.config import DiagnosticConfig
from src.core.datatypes import (
    BoardObservation,
    BoardOrientation,
    DecisionResult,
    DecisionStatus,
    MoveHypothesis,
    TrackingMetrics,
)
from src.persistence.diagnostic_bundle import DiagnosticBundleWriter, DiagnosticSnapshot
from src.reasoning.game_state_manager import GameStateManager
from src.vision.homography import GeometryTransformer
from src.vision.roi_extractor import CellRoiExtractor


def test_continuous_geometry_quality_and_padded_valid_mask() -> None:
    corners = [(80.0, 20.0), (560.0, 20.0), (560.0, 500.0), (80.0, 500.0)]
    geom_good = GeometryTransformer.build_board_geometry(
        corners=corners,
        target_size=640,
        image_shape=(600, 640),
        reprojection_error_px=0.5,
        detection_method="planar_lk",
        tracking_metrics=TrackingMetrics(
            tracker_state="locked",
            lk_inliers=60,
            lk_inlier_ratio=0.9,
            spatial_coverage=0.95,
        ),
    )
    assert geom_good.is_valid
    assert 0.85 <= geom_good.geometry_quality <= 1.0
    assert geom_good.quality_metrics is not None

    geom_poor = GeometryTransformer.build_board_geometry(
        corners=corners,
        target_size=640,
        image_shape=(600, 640),
        reprojection_error_px=8.0,
        detection_method="planar_lk",
        tracking_metrics=TrackingMetrics(
            tracker_state="degraded",
            lk_inliers=8,
            lk_inlier_ratio=0.2,
            spatial_coverage=0.2,
        ),
    )
    assert geom_poor.geometry_quality < geom_good.geometry_quality
    assert geom_poor.geometry_quality <= 0.45

    img = np.full((600, 640, 3), 120, dtype=np.uint8)
    h_mat = geom_good.to_numpy_homography()
    assert h_mat is not None
    padded, valid_mask, _ = GeometryTransformer.warp_padded_board_with_mask(
        img, h_mat, target_size=640, padding=80
    )
    assert padded.shape == (800, 800, 3)
    assert valid_mask.shape == (800, 800)
    assert int(valid_mask[400, 400]) == 255
    # Corners near frame boundary (top border at y=60) produce invalid pixels in outer top padding
    assert int(valid_mask[0, 400]) == 0


def test_diagnostic_bundle_writer_creates_six_layers_and_enforces_cap(tmp_path: Path) -> None:
    cfg = DiagnosticConfig(enabled=True, max_bundles_per_session=2)
    writer = DiagnosticBundleWriter(diagnostics_dir=tmp_path / "diagnostics", config=cfg)

    raw = np.full((600, 640, 3), 90, dtype=np.uint8)
    corners = [(80.0, 60.0), (560.0, 60.0), (560.0, 540.0), (80.0, 540.0)]
    geom = GeometryTransformer.build_board_geometry(
        corners=corners,
        target_size=640,
        image_shape=(600, 640),
        detection_method="manual",
    )
    h_mat = geom.to_numpy_homography()
    assert h_mat is not None
    warped = GeometryTransformer.warp_board(raw, h_mat, target_size=640)
    padded, valid_mask, _ = GeometryTransformer.warp_padded_board_with_mask(
        raw, h_mat, target_size=640, padding=80
    )
    rois = {
        sq: item[0]
        for sq, item in CellRoiExtractor().extract_all_rois(padded, BoardOrientation.WHITE_BOTTOM).items()
    }
    obs = BoardObservation.create_default(frame_id=10, timestamp=2.5, geometry=geom)
    decision = DecisionResult(
        status=DecisionStatus.UNCERTAIN,
        margin=0.05,
        rejection_reason="Low margin",
        uncertain_squares=["e2", "e4"],
    )

    paths = []
    for fid in (10, 20, 30):
        snap = DiagnosticSnapshot(
            trigger="uncertain",
            session_id="test_sess",
            frame_id=fid,
            timestamp=float(fid) / 10.0,
            fsm_state="uncertain",
            board_fen_before=chess.STARTING_FEN,
            raw_image=raw,
            warped_640=warped,
            padded_800=padded,
            valid_mask_800=valid_mask,
            geometry=geom,
            orientation=BoardOrientation.WHITE_BOTTOM,
            rois=rois,
            observation=obs,
            decision=decision,
            tracking_metrics=TrackingMetrics(tracker_state="locked", lk_inliers=42, lk_inlier_ratio=0.85),
            tracking_debug={"inliers": [(200, 200)], "outliers": [(100, 100)]},
        )
        out = writer.capture_sync(snap)
        assert out is not None
        paths.append(Path(out))
        time.sleep(0.02)

    writer.close()

    bundles = writer.list_bundles()
    assert len(bundles) == 2

    latest_dir = paths[-1]
    expected_files = [
        "01_raw_yolo_corners.png",
        "02_warped_valid_mask.png",
        "03_roi_grid_base.png",
        "04_classification_top3.png",
        "05_occlusion_visibility.png",
        "06_geometry_tracking.png",
        "trace.json",
    ]
    for fname in expected_files:
        assert (latest_dir / fname).is_file(), f"Missing {fname}"

    trace = json.loads((latest_dir / "trace.json").read_text(encoding="utf-8"))
    assert trace["trigger"] == "uncertain"
    assert trace["frame_id"] == 30
    assert len(trace["squares"]) == 64
    assert trace["decision"]["status"] == "uncertain"


def test_game_state_manager_records_move_timings() -> None:
    gsm = GameStateManager()
    obs1 = BoardObservation.create_default(frame_id=120, timestamp=12.5)
    hypo1 = MoveHypothesis(
        move_uci="e2e4",
        changed_squares=["e2", "e4"],
        score_visual=0.9,
        total_score=0.9,
    )
    ev1 = gsm.commit(hypo1, obs1, move_start_sec=10.0)
    assert ev1.move_start_sec == 10.0
    assert ev1.move_end_sec == 12.5
    assert ev1.think_duration_sec == 12.5
    assert ev1.video_frame_id == 120

    obs2 = BoardObservation.create_default(frame_id=300, timestamp=30.0)
    hypo2 = MoveHypothesis(
        move_uci="e7e5",
        changed_squares=["e7", "e5"],
        score_visual=0.9,
        total_score=0.9,
    )
    ev2 = gsm.commit(hypo2, obs2, move_start_sec=28.0)
    assert ev2.move_start_sec == 28.0
    assert ev2.move_end_sec == 30.0
    assert ev2.think_duration_sec == 17.5
    assert ev2.video_frame_id == 300
