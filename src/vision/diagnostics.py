"""Diagnostic visualizer for chessboard detection, homography grid, and cell ROIs.

Implements visual overlays according to:
- STAGE_1.md, Section 4.6
- Explanatory Note, Section 2.4.1
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.core.datatypes import (
    BoardGeometry,
    BoardObservation,
    BoardOrientation,
    CellROI,
    Frame,
    HandDetection,
    SquareVisibilityState,
    TrackingMetrics,
)
from src.vision.homography import GeometryTransformer


class BoardDiagnosticVisualizer:
    """Renders informative diagnostic overlays for computer vision inspection."""

    @staticmethod
    def draw_board_diagnostics(
        frame: Frame,
        geometry: Optional[BoardGeometry] = None,
        rois: Optional[Dict[str, CellROI]] = None,
        normalized_board: Optional[np.ndarray] = None,
        draw_labels: bool = True,
        draw_grid: bool = True,
        thumbnail_size: Tuple[int, int] = (240, 240),
    ) -> np.ndarray:
        """Renders comprehensive diagnostic overlay onto a copy of the source frame image.
        
        Overlays:
        1. 4 outer subpixel corners with labels [TL, TR, BR, BL] and boundary polygon.
        2. Projected 8x8 grid lines on the source frame.
        3. Algebraic square coordinates at cell centers.
        4. Information badge with orientation, confidence S_g, and reprojection error.
        5. Inset thumbnail of normalized board (if provided).
        
        Returns:
            New BGR image with diagnostic annotations.
        """
        vis = frame.image.copy()
        if vis.ndim == 2:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        h_img, w_img = vis.shape[:2]

        if geometry is not None and geometry.is_valid:
            corners = geometry.to_numpy_corners()
            poly_pts = corners.astype(np.int32).reshape((-1, 1, 2))

            # 1. Outer quadrilateral polygon (bright green)
            cv2.polylines(vis, [poly_pts], isClosed=True, color=(0, 255, 0), thickness=3, lineType=cv2.LINE_AA)

            # 2. 4 corner markers with colored circles and labels
            corner_info = [
                ("TL", (0, 0, 255)),    # Red
                ("TR", (0, 255, 255)),  # Yellow
                ("BR", (255, 0, 0)),    # Blue
                ("BL", (0, 200, 0)),    # Dark Green
            ]
            for (label, col), (x, y) in zip(corner_info, corners):
                ix, iy = int(round(x)), int(round(y))
                cv2.circle(vis, (ix, iy), 6, col, -1, lineType=cv2.LINE_AA)
                cv2.circle(vis, (ix, iy), 8, (255, 255, 255), 1, lineType=cv2.LINE_AA)
                cv2.putText(
                    vis,
                    label,
                    (ix + 10, iy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    vis,
                    label,
                    (ix + 10, iy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    col,
                    1,
                    cv2.LINE_AA,
                )

            # 3. Projected 8x8 grid lines
            h_inv = geometry.to_numpy_inverse_homography()
            if draw_grid and h_inv is not None:
                step = float(geometry.target_size) / 8.0
                grid_points_board: List[Tuple[float, float]] = []

                # Internal horizontal and vertical grid lines (ranks 1..7, files b..h)
                for i in range(1, 8):
                    coord = i * step
                    # Horizontal line (x: 0 -> target_size, y: coord)
                    grid_points_board.extend([(0.0, coord), (float(geometry.target_size), coord)])
                    # Vertical line (x: coord, y: 0 -> target_size)
                    grid_points_board.extend([(coord, 0.0), (coord, float(geometry.target_size))])

                if grid_points_board:
                    pts_np = np.array(grid_points_board, dtype=np.float32)
                    proj = GeometryTransformer.project_board_to_image(pts_np, h_inv)
                    for k in range(0, len(proj), 2):
                        p1 = (int(round(proj[k][0])), int(round(proj[k][1])))
                        p2 = (int(round(proj[k + 1][0])), int(round(proj[k + 1][1])))
                        cv2.line(vis, p1, p2, (0, 220, 100), 1, lineType=cv2.LINE_AA)

            # 4. Square labels
            if draw_labels and rois is not None:
                for sq, roi in rois.items():
                    # Draw text at projected center
                    cx, cy = int(round(roi.center_image[0])), int(round(roi.center_image[1]))
                    if 0 <= cx < w_img and 0 <= cy < h_img:
                        cv2.putText(
                            vis,
                            sq,
                            (cx - 10, cy + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.38,
                            (240, 240, 240),
                            1,
                            cv2.LINE_AA,
                        )

            # 5. Diagnostic Information Badge
            badge_h = 100
            badge_w = 320
            overlay = vis.copy()
            cv2.rectangle(overlay, (20, 20), (20 + badge_w, 20 + badge_h), (25, 25, 25), -1)
            cv2.addWeighted(overlay, 0.75, vis, 0.25, 0, vis)
            cv2.rectangle(vis, (20, 20), (20 + badge_w, 20 + badge_h), (0, 255, 0), 2)

            font = cv2.FONT_HERSHEY_SIMPLEX
            orient_str = geometry.orientation.value.upper()
            method_str = geometry.detection_method.upper()
            cv2.putText(vis, f"METHOD: {method_str}", (30, 45), font, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, f"ORIENT: {orient_str}", (30, 68), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"S_g: {geometry.confidence:.2f} | RMSE: {geometry.reprojection_error_px:.2f}px",
                (30, 92),
                font,
                0.48,
                (0, 255, 120),
                1,
                cv2.LINE_AA,
            )

        # 6. Inset normalized board thumbnail
        if normalized_board is not None and thumbnail_size[0] > 0 and thumbnail_size[1] > 0:
            thumb_src = normalized_board
            if thumb_src.dtype != np.uint8:
                thumb_src = np.clip(thumb_src, 0, 255).astype(np.uint8)
            if thumb_src.ndim == 2:
                thumb_src = cv2.cvtColor(thumb_src, cv2.COLOR_GRAY2BGR)
            elif thumb_src.ndim == 3 and thumb_src.shape[2] == 4:
                thumb_src = cv2.cvtColor(thumb_src, cv2.COLOR_BGRA2BGR)
            thumb_w, thumb_h = thumbnail_size
            thumb = cv2.resize(thumb_src, (thumb_w, thumb_h))
            margin = 20
            x1 = w_img - thumb_w - margin
            y1 = margin
            x2 = x1 + thumb_w
            y2 = y1 + thumb_h

            if x1 >= 0 and y2 <= h_img:
                vis[y1:y2, x1:x2] = thumb
                cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(
                    vis,
                    "NORMALIZED 640x640",
                    (x1 + 8, y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

        return vis

    @staticmethod
    def _ensure_bgr(image: np.ndarray) -> np.ndarray:
        img = image.copy()
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.ndim == 3 and img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    @staticmethod
    def _square_to_row_col(square: str, orientation: BoardOrientation) -> Tuple[int, int]:
        file_idx = ord(square[0]) - ord("a")
        rank_idx = int(square[1]) - 1
        if orientation == BoardOrientation.BLACK_BOTTOM:
            return rank_idx, 7 - file_idx
        if orientation == BoardOrientation.WHITE_RIGHT:
            return 7 - file_idx, 7 - rank_idx
        if orientation == BoardOrientation.WHITE_LEFT:
            return file_idx, rank_idx
        return 7 - rank_idx, file_idx

    @classmethod
    def render_raw_yolo_corners(
        cls,
        frame: Frame,
        geometry: Optional[BoardGeometry] = None,
        yolo_bbox: Optional[Tuple[int, int, int, int]] = None,
        track_metrics: Optional[TrackingMetrics] = None,
    ) -> np.ndarray:
        """Layer 01: Raw frame with YOLO bbox, 4 ordered corners, and geometry/tracker badge."""
        vis = cls.draw_board_diagnostics(
            frame=frame,
            geometry=geometry,
            rois=None,
            normalized_board=None,
            draw_labels=False,
            draw_grid=True,
        )
        if yolo_bbox is not None and len(yolo_bbox) == 4:
            x1, y1, x2, y2 = [int(round(v)) for v in yolo_bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 165, 0), 2, lineType=cv2.LINE_AA)
            cv2.putText(
                vis,
                "YOLO BBOX",
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 165, 0),
                1,
                cv2.LINE_AA,
            )

        if track_metrics is not None:
            text = (
                f"TRACK: {track_metrics.tracker_state.upper()} | "
                f"INLIERS: {track_metrics.lk_inliers} ({track_metrics.lk_inlier_ratio:.0%}) | "
                f"COV: {track_metrics.spatial_coverage:.2f} | "
                f"DELTA: {track_metrics.homography_delta_px:.1f}px"
            )
            cv2.rectangle(vis, (20, 128), (560, 158), (20, 20, 20), -1)
            cv2.rectangle(vis, (20, 128), (560, 158), (255, 200, 0), 1)
            cv2.putText(
                vis,
                text,
                (28, 148),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 80),
                1,
                cv2.LINE_AA,
            )
        return vis

    @classmethod
    def render_warped_valid_mask(
        cls,
        warped_640: Optional[np.ndarray] = None,
        padded_800: Optional[np.ndarray] = None,
        valid_mask_800: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Layer 02: Padded warped board with red-tinted BORDER_REPLICATE invalid zone & 640 border."""
        src = padded_800 if padded_800 is not None else warped_640
        if src is None:
            return np.zeros((640, 640, 3), dtype=np.uint8)

        vis = cls._ensure_bgr(src)
        h, w = vis.shape[:2]

        if valid_mask_800 is not None and valid_mask_800.shape[:2] == (h, w):
            invalid = valid_mask_800 == 0
            if np.any(invalid):
                overlay = vis.copy()
                overlay[invalid] = (0, 0, 220)
                cv2.addWeighted(overlay, 0.45, vis, 0.55, 0.0, vis)

        if padded_800 is not None and h > 640 and w > 640:
            pad = (w - 640) // 2
            cv2.rectangle(vis, (pad, pad), (pad + 640, pad + 640), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"BOARD 640x640 (pad={pad})",
                (pad + 6, max(18, pad - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return vis

    @classmethod
    def render_roi_grid_base(
        cls,
        board_image: np.ndarray,
        rois: Dict[str, CellROI],
    ) -> np.ndarray:
        """Layer 03: Board canvas with canonical square grid, base_bbox (green), and extended_bbox (cyan)."""
        vis = cls._ensure_bgr(board_image)
        h, w = vis.shape[:2]
        pad = max(0, (w - 640) // 2) if w > 640 else 0

        for sq, roi in rois.items():
            bx1, by1, bx2, by2 = roi.board_bbox
            cv2.rectangle(vis, (bx1 + pad, by1 + pad), (bx2 + pad, by2 + pad), (180, 180, 180), 1)

            if roi.base_bbox is not None:
                x1, y1, x2, y2 = roi.base_bbox
                cv2.rectangle(vis, (x1 + pad, y1 + pad), (x2 + pad, y2 + pad), (0, 230, 0), 1)

            ex1, ey1, ex2, ey2 = roi.extended_bbox
            color = (255, 220, 0) if roi.visibility_state == SquareVisibilityState.VISIBLE else (0, 120, 255)
            cv2.rectangle(vis, (ex1 + pad, ey1 + pad), (ex2 + pad, ey2 + pad), color, 1)

            cx = int((bx1 + bx2) / 2) + pad
            cy = int((by1 + by2) / 2) + pad
            cv2.putText(
                vis,
                sq,
                (cx - 10, cy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return vis

    @classmethod
    def render_classification_top3(
        cls,
        warped_640: np.ndarray,
        observation: BoardObservation,
        orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
        highlight_squares: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Layer 04: 640x640 board with per-square top-1/top-2 piece predictions and confidence."""
        vis = cls._ensure_bgr(warped_640)
        if vis.shape[:2] != (640, 640):
            vis = cv2.resize(vis, (640, 640))
        hl = set(highlight_squares or ())
        step = 80

        for sq, cell in observation.cells.items():
            r, c = cls._square_to_row_col(sq, orientation)
            x1, y1 = c * step, r * step
            x2, y2 = x1 + step, y1 + step

            border_col = (0, 0, 255) if sq in hl else (80, 80, 80)
            thickness = 2 if sq in hl else 1
            cv2.rectangle(vis, (x1, y1), (x2, y2), border_col, thickness)

            top = sorted(cell.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:2]
            lbl1 = f"{cell.predicted_piece or 'empty'}:{cell.confidence:.2f}"
            cv2.putText(vis, sq, (x1 + 3, y1 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1, cv2.LINE_AA)
            col1 = (0, 255, 100) if cell.confidence >= 0.7 else (0, 200, 255)
            cv2.putText(vis, lbl1, (x1 + 3, y1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col1, 1, cv2.LINE_AA)
            if len(top) > 1:
                lbl2 = f"{top[1][0]}:{top[1][1]:.2f}"
                cv2.putText(vis, lbl2, (x1 + 3, y1 + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (190, 190, 190), 1, cv2.LINE_AA)
        return vis

    @classmethod
    def render_occlusion_visibility(
        cls,
        warped_640: np.ndarray,
        observation: BoardObservation,
        hand_detection: Optional[HandDetection] = None,
        orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM,
    ) -> np.ndarray:
        """Layer 05: Per-square visibility & hand occlusion color map."""
        vis = cls._ensure_bgr(warped_640)
        if vis.shape[:2] != (640, 640):
            vis = cv2.resize(vis, (640, 640))
        overlay = vis.copy()
        step = 80

        state_colors = {
            SquareVisibilityState.VISIBLE: (40, 180, 40),
            SquareVisibilityState.PARTIAL: (0, 200, 255),
            SquareVisibilityState.OCCLUDED: (0, 80, 255),
            SquareVisibilityState.OUT_OF_FRAME: (200, 0, 180),
            SquareVisibilityState.UNKNOWN: (140, 140, 140),
        }

        for sq, cell in observation.cells.items():
            r, c = cls._square_to_row_col(sq, orientation)
            x1, y1 = c * step, r * step
            x2, y2 = x1 + step, y1 + step
            col = state_colors.get(cell.visibility_state, (128, 128, 128))
            if cell.visibility_state != SquareVisibilityState.VISIBLE or cell.is_occluded:
                cv2.rectangle(overlay, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), col, -1)

        cv2.addWeighted(overlay, 0.40, vis, 0.60, 0.0, vis)

        for sq, cell in observation.cells.items():
            r, c = cls._square_to_row_col(sq, orientation)
            x1, y1 = c * step, r * step
            cv2.rectangle(vis, (x1, y1), (x1 + step, y1 + step), (90, 90, 90), 1)
            cv2.putText(
                vis,
                f"{sq} {cell.visibility_state.value[:3].upper()}",
                (x1 + 3, y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.32,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                f"v:{cell.visibility_ratio:.2f} o:{cell.occlusion_ratio:.2f}",
                (x1 + 3, y1 + 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

        if hand_detection and hand_detection.polygon_board:
            pts = np.array(hand_detection.polygon_board, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (0, 0, 255), 2, lineType=cv2.LINE_AA)
        return vis

    @classmethod
    def render_geometry_tracking(
        cls,
        raw_image: np.ndarray,
        geometry: Optional[BoardGeometry] = None,
        tracking_debug: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Layer 06: Tracking inliers (green), outliers (red), and board corners."""
        vis = cls._ensure_bgr(raw_image)
        if geometry is not None and geometry.is_valid:
            pts = geometry.to_numpy_corners().astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (0, 255, 0), 2, lineType=cv2.LINE_AA)

        if tracking_debug:
            for pt in tracking_debug.get("inliers", []) or []:
                cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 255, 0), -1)
            for pt in tracking_debug.get("outliers", []) or []:
                cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 3, (0, 0, 255), -1)
            for p0, p1 in tracking_debug.get("flow_vectors", []) or []:
                cv2.line(
                    vis,
                    (int(round(p0[0])), int(round(p0[1]))),
                    (int(round(p1[0])), int(round(p1[1]))),
                    (255, 255, 0),
                    1,
                    lineType=cv2.LINE_AA,
                )
        return vis


def draw_board_diagnostics(
    frame: Frame,
    geometry: Optional[BoardGeometry] = None,
    rois: Optional[Dict[str, CellROI]] = None,
    normalized_board: Optional[np.ndarray] = None,
    draw_labels: bool = True,
    draw_grid: bool = True,
) -> np.ndarray:
    """Convenience functional wrapper for BoardDiagnosticVisualizer.draw_board_diagnostics."""
    return BoardDiagnosticVisualizer.draw_board_diagnostics(
        frame=frame,
        geometry=geometry,
        rois=rois,
        normalized_board=normalized_board,
        draw_labels=draw_labels,
        draw_grid=draw_grid,
    )

