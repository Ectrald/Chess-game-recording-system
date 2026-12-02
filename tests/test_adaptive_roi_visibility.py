"""Unit tests for Phase 3: Adaptive 2D ROI lean, square visibility, and DecisionGate guard."""

from __future__ import annotations

import numpy as np

from src.core.datatypes import (
    BoardObservation,
    BoardOrientation,
    DecisionStatus,
    MoveHypothesis,
    SquareVisibilityState,
)
from src.reasoning.decision_gate import DecisionGate
from src.vision.homography import GeometryTransformer
from src.vision.roi_extractor import CellRoiExtractor


def test_adaptive_2d_lean_vector_follows_oblique_perspective() -> None:
    extractor = CellRoiExtractor(board_size=640, parallax_alpha=1.35)

    # Oblique side-trapezoid: right edge is narrower (farther from camera) -> pieces lean rightward (+x)
    corners_side = [(60.0, 40.0), (580.0, 120.0), (580.0, 480.0), (60.0, 560.0)]
    _, h_inv = GeometryTransformer.compute_homography(corners_side, target_size=640)

    dx, dy = extractor.estimate_lean_vector("e4", BoardOrientation.WHITE_BOTTOM, inverse_homography=h_inv)
    assert abs(dx) > abs(dy), f"Expected horizontal lean component to dominate for side trapezoid, got {(dx, dy)}"

    ext_bbox = extractor.get_extended_coordinates("e4", BoardOrientation.WHITE_BOTTOM, inverse_homography=h_inv)
    base_bbox = extractor.get_square_coordinates("e4", BoardOrientation.WHITE_BOTTOM)
    assert (ext_bbox[2] - ext_bbox[0]) > (base_bbox[2] - base_bbox[0])


def test_square_visibility_and_dual_roi_patches() -> None:
    extractor = CellRoiExtractor(board_size=640, parallax_alpha=1.25)
    padded = np.full((800, 800, 3), 128, dtype=np.uint8)
    valid_mask = np.full((800, 800), 255, dtype=np.uint8)
    # Mark top rank (rank 8 in WHITE_BOTTOM: y in [80..160] of padded 800x800) as out of frame
    valid_mask[0:155, :] = 0

    roi_a8 = extractor.build_cell_roi("a8", BoardOrientation.WHITE_BOTTOM, valid_mask=valid_mask)
    roi_e4 = extractor.build_cell_roi("e4", BoardOrientation.WHITE_BOTTOM, valid_mask=valid_mask)
    assert roi_a8.visibility_state == SquareVisibilityState.OUT_OF_FRAME
    assert roi_a8.visibility_ratio < 0.2
    assert roi_e4.visibility_state == SquareVisibilityState.VISIBLE
    assert roi_e4.visibility_ratio == 1.0
    assert roi_e4.base_bbox is not None

    base_p, ext_p = extractor.extract_dual_roi_patches(padded, roi_e4, base_size=(96, 96), ext_size=(112, 112))
    assert base_p.shape == (96, 96, 3)
    assert ext_p.shape == (112, 112, 3)


def test_decision_gate_blocks_move_on_out_of_frame_square() -> None:
    gate = DecisionGate()
    obs = BoardObservation.create_default(frame_id=5, timestamp=1.0, geometry_confidence=0.95)
    obs.cells["a8"] = obs.cells["a8"].model_copy(
        update={
            "visibility_state": SquareVisibilityState.OUT_OF_FRAME,
            "visibility_ratio": 0.1,
        }
    )
    hypo = MoveHypothesis(
        move_uci="a7a8q",
        move_san="a8=Q",
        changed_squares=["a7", "a8"],
        score_visual=0.95,
        total_score=0.92,
    )
    res = gate.evaluate([hypo], obs)
    assert res.status == DecisionStatus.UNCERTAIN
    assert res.rejection_reason is not None and "LOW_SQUARE_VISIBILITY" in res.rejection_reason
    assert "a8" in res.uncertain_squares
