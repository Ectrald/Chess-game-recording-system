"""Unit tests for Phase 5: YOLO11-Seg base centroid projection, DINOv3 dense change detector, and Dual-ROI."""

from __future__ import annotations

import numpy as np

from src.core.datatypes import BoardOrientation
from src.ml.piece_classifier import DenseFeatureChangeDetector
from src.ml.piece_segmenter import (
    PieceMaskDetection,
    assign_detections_to_squares,
    compute_mask_base_centroid,
)
from src.vision.homography import GeometryTransformer
from src.vision.roi_extractor import CellRoiExtractor


def test_bottom_20_percent_base_centroid_resists_tall_piece_overhang() -> None:
    """Tall piece leaning far upward into neighbor square must still map to its physical base square."""
    mask = np.zeros((640, 640), dtype=np.uint8)
    # Piece base sits on e2 (col 4 -> x in [320..400], row 6 -> y in [480..560]),
    # while its tall head leans upward all the way into e3 (y in [400..480])!
    mask[410:540, 345:375] = 255

    centroid = compute_mask_base_centroid(mask, bottom_fraction=0.20)
    assert centroid is not None
    cx, cy = centroid
    assert 345.0 <= cx <= 375.0
    # Bottom 20% of [410..540] is [514..539], strictly inside e2 ([480..560])!
    assert 480.0 <= cy <= 560.0

    corners = [(0.0, 0.0), (640.0, 0.0), (640.0, 640.0), (0.0, 640.0)]
    h_mat, _ = GeometryTransformer.compute_homography(corners, target_size=640)
    obs = assign_detections_to_squares(
        detections=[PieceMaskDetection(piece_class="wK", confidence=0.95, mask=mask)],
        homography_matrix=h_mat,
        orientation=BoardOrientation.WHITE_BOTTOM,
    )
    assert obs["e2"].predicted_piece == "wK"
    assert obs["e2"].is_occupied is True
    assert obs["e3"].predicted_piece == "empty"
    assert obs["e3"].is_occupied is False


def test_dense_feature_change_detector_supports_dinov3_register_tokens_and_convnext() -> None:
    class _FakeSession:
        def __init__(self, shape_mode: str) -> None:
            self.shape_mode = shape_mode
            self.call_idx = 0

        def run(self, _out, _feed):
            self.call_idx += 1
            if self.shape_mode == "vit_registers":
                # DINOv3 ViT-S/16: 1 CLS + 4 register tokens + 196 patches (14x14) = 201 tokens
                arr = np.ones((1, 201, 64), dtype=np.float32)
                if self.call_idx > 1:
                    for idx in (0, 1, 14, 15):
                        arr[0, 5 + idx, :] = -1.0  # Flip top-left 2x2 patch block
                return [arr]
            else:
                # DINOv3 ConvNeXt-Tiny: (1, 96, 14, 14)
                arr = np.ones((1, 96, 14, 14), dtype=np.float32)
                if self.call_idx > 1:
                    arr[0, :, 0:2, 0:2] = -1.0
                return [arr]

    roi_ext = CellRoiExtractor(board_size=640)
    img_a = np.full((640, 640, 3), 100, dtype=np.uint8)
    img_b = np.full((640, 640, 3), 120, dtype=np.uint8)

    for mode in ("vit_registers", "convnext"):
        det = DenseFeatureChangeDetector(model_path="__nonexistent__.onnx")
        det._session = _FakeSession(mode)
        det._input_name = "pixel_values"
        det._available = True

        deltas = det.compute_square_change_map(img_b, img_a, BoardOrientation.WHITE_BOTTOM, roi_ext)
        assert len(deltas) == 64
        # Top-left square in WHITE_BOTTOM is a8
        assert deltas["a8"] > deltas["h1"]
