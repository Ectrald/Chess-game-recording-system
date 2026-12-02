"""YOLO11-Seg + ByteTrack physical piece segmentation backend with bottom-20% base centroid projection.

Implements Block 2 (Option B) of 13_PERCEPTION_TRACKING_AND_TEMPORAL_DESIGN.md:
- Extracts instance segmentation masks for chess pieces in raw camera space.
- Computes each piece's physical base point using the centroid of the bottom 20%
  of its binary segmentation mask (immune to oblique tall-piece head lean/overhang).
- Projects base points through homography H onto canonical 640x640 board space
  and maps each piece to its exact algebraic square (a1..h8).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.core.config import RuntimeDeviceConfig
from src.core.datatypes import (
    CHESS_SQUARES,
    PIECE_CLASSES,
    BoardOrientation,
    CellObservation,
)
from src.vision.homography import GeometryTransformer
from src.vision.roi_extractor import CellRoiExtractor

logger = logging.getLogger(__name__)

# Canonical 12 non-empty piece classes matching PIECE_CLASSES[1:]
PIECE_DET_CLASSES: List[str] = list(PIECE_CLASSES[1:])


@dataclass
class PieceMaskDetection:
    """Single segmented chess piece instance in raw image coordinates."""
    piece_class: str
    confidence: float
    mask: np.ndarray  # Binary uint8/bool mask (H, W) or cropped mask with bbox offset
    bbox_xyxy: Optional[Tuple[int, int, int, int]] = None
    track_id: Optional[int] = None


def compute_mask_base_centroid(
    mask: np.ndarray,
    bottom_fraction: float = 0.20,
    bbox_offset: Tuple[int, int] = (0, 0),
) -> Optional[Tuple[float, float]]:
    """Computes the (x, y) centroid of the bottom `bottom_fraction` rows of a binary piece mask.

    Why bottom 20%? On oblique cameras, a King or Queen's head leans over the neighbor square,
    while the bottom 20% of its silhouette is anchored strictly on the physical square it stands on.
    """
    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        return None

    y_min = int(np.min(ys))
    y_max = int(np.max(ys))
    height = max(1, y_max - y_min + 1)
    y_cut = y_max - max(1.0, height * float(np.clip(bottom_fraction, 0.05, 0.50))) + 1.0
    sel = ys >= y_cut
    if not np.any(sel):
        sel = ys == y_max

    cx = float(np.mean(xs[sel])) + float(bbox_offset[0])
    cy = float(np.mean(ys[sel])) + float(bbox_offset[1])
    return (cx, cy)


def assign_detections_to_squares(
    detections: Sequence[PieceMaskDetection],
    homography_matrix: np.ndarray,
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
    board_size: int = 640,
    bottom_fraction: float = 0.20,
    occupancy_threshold: float = 0.45,
) -> Dict[str, CellObservation]:
    """Projects segmented piece base centroids through H and produces 64 CellObservations."""
    h_mat = np.asarray(homography_matrix, dtype=np.float64)
    extractor = CellRoiExtractor(board_size=board_size)
    cell_dim = float(board_size) / 8.0

    # Precompute (row, col) -> square mapping for current orientation
    rc_to_sq: Dict[Tuple[int, int], str] = {}
    for sq in CHESS_SQUARES:
        x0, y0, x1, y1 = extractor.get_square_coordinates(sq, orientation)
        r = min(7, max(0, int(((y0 + y1) * 0.5) / cell_dim)))
        c = min(7, max(0, int(((x0 + x1) * 0.5) / cell_dim)))
        rc_to_sq[(r, c)] = sq

    # Accumulate best detection per square
    square_best: Dict[str, Tuple[str, float]] = {}
    for det in detections:
        if det.piece_class not in PIECE_CLASSES or det.piece_class == "empty":
            continue
        offset = (det.bbox_xyxy[0], det.bbox_xyxy[1]) if (
            det.bbox_xyxy is not None and det.mask.shape[0] <= (det.bbox_xyxy[3] - det.bbox_xyxy[1] + 2)
        ) else (0, 0)
        base_pt = compute_mask_base_centroid(det.mask, bottom_fraction=bottom_fraction, bbox_offset=offset)
        if base_pt is None:
            continue
        proj = GeometryTransformer.project_image_to_board(
            np.array([[base_pt[0], base_pt[1]]], dtype=np.float32),
            h_mat,
        )[0]
        bx, by = float(proj[0]), float(proj[1])
        if not (0.0 <= bx <= float(board_size) and 0.0 <= by <= float(board_size)):
            continue
        col = min(7, max(0, int(bx / cell_dim)))
        row = min(7, max(0, int(by / cell_dim)))
        sq = rc_to_sq.get((row, col))
        if sq is None:
            continue
        prev = square_best.get(sq)
        if prev is None or det.confidence > prev[1]:
            square_best[sq] = (det.piece_class, float(np.clip(det.confidence, 0.0, 1.0)))

    observations: Dict[str, CellObservation] = {}
    num_other = max(1, len(PIECE_CLASSES) - 1)
    for sq in CHESS_SQUARES:
        best = square_best.get(sq)
        if best is not None and best[1] >= occupancy_threshold:
            cls_name, conf = best
            rem = max(0.0, 1.0 - conf) / num_other
            probs = {c: rem for c in PIECE_CLASSES}
            probs[cls_name] = conf
            observations[sq] = CellObservation(
                square=sq,
                probabilities=probs,
                predicted_piece=cls_name,
                confidence=conf,
                is_occupied=True,
            )
        else:
            empty_conf = 0.92
            rem = (1.0 - empty_conf) / num_other
            probs = {c: rem for c in PIECE_CLASSES}
            probs["empty"] = empty_conf
            observations[sq] = CellObservation(
                square=sq,
                probabilities=probs,
                predicted_piece="empty",
                confidence=empty_conf,
                is_occupied=False,
            )
    return observations


class YOLO11SegByteTrackBackend:
    """Ultralytics YOLO11-Seg + ByteTrack inference wrapper for oblique-view piece localization."""

    def __init__(
        self,
        model_path: Path | str = "models/yolo11s_chess_seg.onnx",
        conf_threshold: float = 0.35,
        bottom_fraction: float = 0.20,
        runtime_config: Optional[RuntimeDeviceConfig] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.bottom_fraction = float(bottom_fraction)
        self.runtime_config = runtime_config or RuntimeDeviceConfig()
        self._model = None
        self._available = False

        if self.model_path.is_file() and self.model_path.stat().st_size > 1024:
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(self.model_path), task="segment")
                self._available = True
                logger.info("Loaded YOLO11SegByteTrackBackend from %s", self.model_path)
            except Exception as exc:
                logger.warning("Could not load YOLO11SegByteTrackBackend from %s: %s", self.model_path, exc)

    @property
    def is_available(self) -> bool:
        return self._available

    def predict_board(
        self,
        raw_image: np.ndarray,
        homography_matrix: np.ndarray,
        orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
        board_size: int = 640,
        use_tracker: bool = True,
    ) -> Dict[str, CellObservation]:
        """Runs YOLO11-Seg (+ optional ByteTrack) and returns 64 CellObservations."""
        if not self._available or self._model is None:
            raise RuntimeError("YOLO11SegByteTrackBackend is not initialized")

        if use_tracker:
            results = self._model.track(
                raw_image,
                persist=True,
                tracker="bytetrack.yaml",
                conf=self.conf_threshold,
                verbose=False,
            )
        else:
            results = self._model.predict(
                raw_image,
                conf=self.conf_threshold,
                verbose=False,
            )

        detections: List[PieceMaskDetection] = []
        if results and len(results) > 0:
            res = results[0]
            masks = getattr(res, "masks", None)
            boxes = getattr(res, "boxes", None)
            if masks is not None and boxes is not None and masks.data is not None:
                m_data = masks.data.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy().astype(float)
                track_ids = (
                    boxes.id.cpu().numpy().astype(int)
                    if getattr(boxes, "id", None) is not None
                    else [None] * len(cls_ids)
                )
                names = getattr(res, "names", {}) or {}
                h_raw, w_raw = raw_image.shape[:2]

                for i in range(len(cls_ids)):
                    cid = int(cls_ids[i])
                    cls_name = str(names.get(cid, PIECE_DET_CLASSES[cid] if 0 <= cid < len(PIECE_DET_CLASSES) else "empty"))
                    m_bin = (m_data[i] > 0.5).astype(np.uint8)
                    if m_bin.shape[:2] != (h_raw, w_raw):
                        m_bin = cv2.resize(m_bin, (w_raw, h_raw), interpolation=cv2.INTER_NEAREST)
                    tid = int(track_ids[i]) if track_ids[i] is not None else None
                    detections.append(
                        PieceMaskDetection(
                            piece_class=cls_name,
                            confidence=float(confs[i]),
                            mask=m_bin,
                            track_id=tid,
                        )
                    )

        return assign_detections_to_squares(
            detections=detections,
            homography_matrix=homography_matrix,
            orientation=orientation,
            board_size=board_size,
            bottom_fraction=self.bottom_fraction,
        )
