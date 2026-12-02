"""Perspective homography computation, projection and quadrilateral validation.

Implements mathematical transformations and geometric validation according to:
- STAGE_1.md, Section 4.3
- Explanatory Note, Section 2.4.1
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.core.datatypes import (
    BoardGeometry,
    BoardOrientation,
    GeometryQualityMetrics,
    Point2D,
    Quadrilateral,
    TrackingMetrics,
)
from src.core.exceptions import BoardGeometryError


class GeometryTransformer:
    """Handles perspective projection, homography computation, and geometry validation."""

    def __init__(self, target_size: int = 640) -> None:
        self.target_size = target_size

    @staticmethod
    def get_canonical_board_corners(target_size: int = 640) -> np.ndarray:
        """Returns canonical square board coordinates [(0,0), (S,0), (S,S), (0,S)] in float32."""
        s = float(target_size)
        return np.array(
            [[0.0, 0.0], [s, 0.0], [s, s], [0.0, s]],
            dtype=np.float32,
        )

    @classmethod
    def compute_homography(
        cls,
        corners: Sequence[Tuple[float, float]],
        target_size: int = 640,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes direct H (image -> board) and inverse H_inv (board -> image).
        
        Args:
            corners: 4 corners [TL, TR, BR, BL] in image coordinates.
            target_size: Target square board resolution (default 640).
            
        Returns:
            Tuple of (H, H_inv) as float64 numpy arrays of shape (3, 3).
        """
        if len(corners) != 4:
            raise BoardGeometryError(f"Expected exactly 4 corners, got {len(corners)}")

        src_pts = np.array(corners, dtype=np.float32)
        dst_pts = cls.get_canonical_board_corners(target_size)

        # cv2.getPerspectiveTransform calculates matrix mapping src -> dst
        h_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts).astype(np.float64)

        try:
            h_inv = np.linalg.inv(h_matrix)
        except np.linalg.LinAlgError as err:
            raise BoardGeometryError(f"Singular homography matrix cannot be inverted: {err}") from err

        return h_matrix, h_inv

    @classmethod
    def compute_condition_number(
        cls,
        src_corners: Sequence[Tuple[float, float]],
        target_size: int = 640,
    ) -> float:
        """Calculates normalized condition number kappa(H_norm) = sigma_max / sigma_min via Hartley normalization.
        
        Properly invariant to image resolution and coordinate translation.
        """
        try:
            pts = np.asarray(src_corners, dtype=np.float64)
            c = np.mean(pts, axis=0)
            d = np.mean(np.sqrt(np.sum((pts - c) ** 2, axis=1)))
            if d < 1e-6:
                return float("inf")
            scale_src = np.sqrt(2.0) / d
            t_src = np.array(
                [
                    [scale_src, 0.0, -scale_src * c[0]],
                    [0.0, scale_src, -scale_src * c[1]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )

            dst = cls.get_canonical_board_corners(target_size).astype(np.float64)
            c_dst = np.mean(dst, axis=0)
            d_dst = np.mean(np.sqrt(np.sum((dst - c_dst) ** 2, axis=1)))
            scale_dst = np.sqrt(2.0) / d_dst
            t_dst = np.array(
                [
                    [scale_dst, 0.0, -scale_dst * c_dst[0]],
                    [0.0, scale_dst, -scale_dst * c_dst[1]],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )

            h_raw = cv2.getPerspectiveTransform(pts.astype(np.float32), dst.astype(np.float32)).astype(np.float64)
            h_norm = t_dst @ h_raw @ np.linalg.inv(t_src)
            if abs(h_norm[2, 2]) > 1e-12:
                h_norm /= h_norm[2, 2]

            _, s, _ = np.linalg.svd(h_norm)
            if s[-1] < 1e-12:
                return float("inf")
            return float(s[0] / s[-1])
        except Exception:
            return float("inf")


    @classmethod
    def validate_quadrilateral(
        cls,
        corners: Sequence[Tuple[float, float]],
        image_shape: Optional[Tuple[int, int]] = None,
        min_area_ratio: float = 0.15,
        max_condition_number: float = 1e5,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Performs rigorous mathematical validation on board quadrilateral.
        
        Checks:
        1. Exactly 4 points.
        2. Strict convexity and non-self-intersection (consecutive edge cross-products).
        3. Minimum polygon area threshold (Shoelace formula).
        4. Condition number of projective homography matrix kappa(H) < 10^5.
        
        Returns:
            Tuple of (is_valid, failure_reason, metrics_dict).
        """
        metrics: Dict[str, Any] = {
            "is_convex": False,
            "polygon_area": 0.0,
            "area_ratio": 0.0,
            "condition_number": float("inf"),
            "cross_products": [],
        }

        if len(corners) != 4:
            return False, f"Expected 4 corners, got {len(corners)}", metrics

        pts = list(corners)

        # 1. Check strict convexity and no self-intersection
        cross_products = []
        for i in range(4):
            p0 = pts[i]
            p1 = pts[(i + 1) % 4]
            p2 = pts[(i + 2) % 4]
            dx1 = p1[0] - p0[0]
            dy1 = p1[1] - p0[1]
            dx2 = p2[0] - p1[0]
            dy2 = p2[1] - p1[1]
            cross = dx1 * dy2 - dy1 * dx2
            cross_products.append(cross)

        metrics["cross_products"] = cross_products
        all_pos = all(cp > 1e-5 for cp in cross_products)
        all_neg = all(cp < -1e-5 for cp in cross_products)

        if not (all_pos or all_neg):
            return (
                False,
                f"Quadrilateral is non-convex or self-intersecting (cross_products={cross_products})",
                metrics,
            )
        metrics["is_convex"] = True

        # 2. Polygon area via Shoelace formula
        area = 0.5 * abs(
            sum(
                pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1]
                for i in range(4)
            )
        )
        metrics["polygon_area"] = float(area)

        if area <= 1.0:
            return False, f"Degenerate polygon area: {area} px^2", metrics

        if image_shape is not None:
            img_h, img_w = image_shape[:2]
            total_img_area = float(img_h * img_w)
            area_ratio = area / max(total_img_area, 1.0)
            metrics["area_ratio"] = float(area_ratio)

            if area_ratio < min_area_ratio:
                return (
                    False,
                    f"Board area ratio {area_ratio:.3f} is below minimum required {min_area_ratio}",
                    metrics,
                )

        # 3. Homography conditioning
        try:
            cond = cls.compute_condition_number(corners, target_size=640)
            metrics["condition_number"] = cond
            if cond > max_condition_number or math.isnan(cond):
                return (
                    False,
                    f"Ill-conditioned homography matrix (condition number = {cond:.2e} > {max_condition_number:.2e})",
                    metrics,
                )
        except Exception as err:
            return False, f"Homography computation failed: {err}", metrics


        return True, "Valid quadrilateral geometry", metrics

    @staticmethod
    def warp_board(
        image: np.ndarray,
        homography_matrix: np.ndarray,
        target_size: int = 640,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        """Warps image using homography matrix to normalized square board of shape (target_size, target_size, C)."""
        return cv2.warpPerspective(
            image,
            homography_matrix,
            (target_size, target_size),
            flags=interpolation,
        )

    @staticmethod
    def warp_padded_board_with_mask(
        image: np.ndarray,
        homography_matrix: np.ndarray,
        target_size: int = 640,
        padding: int = 80,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Warps image preserving surrounding real-frame context and returns real-pixel validity mask.

        Returns:
            Tuple of (padded_image, valid_mask_uint8, padded_homography):
            - padded_image: Warped BGR/gray image of size (target_size + 2*padding)^2.
            - valid_mask_uint8: Binary mask (255 inside real source camera frame, 0 for BORDER_REPLICATE fill).
            - padded_homography: 3x3 float64 homography mapping source image -> padded board space.
        """
        h_mat = np.asarray(homography_matrix, dtype=np.float64)
        pad = max(0, int(padding))
        shift = np.array(
            [[1.0, 0.0, float(pad)], [0.0, 1.0, float(pad)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        padded_h = shift @ h_mat
        out_size = int(target_size + 2 * pad)

        padded_img = cv2.warpPerspective(
            image,
            padded_h,
            (out_size, out_size),
            flags=interpolation,
            borderMode=cv2.BORDER_REPLICATE,
        )
        src_ones = np.full(image.shape[:2], 255, dtype=np.uint8)
        valid_mask = cv2.warpPerspective(
            src_ones,
            padded_h,
            (out_size, out_size),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        return padded_img, valid_mask, padded_h

    @staticmethod
    def warp_padded_board(
        image: np.ndarray,
        homography_matrix: np.ndarray,
        target_size: int = 640,
        padding: int = 80,
        interpolation: int = cv2.INTER_LINEAR,
    ) -> np.ndarray:
        """Warps image preserving surrounding real-frame context outside the [0..target_size] border."""
        if padding <= 0:
            return GeometryTransformer.warp_board(image, homography_matrix, target_size, interpolation)
        padded_img, _, _ = GeometryTransformer.warp_padded_board_with_mask(
            image=image,
            homography_matrix=homography_matrix,
            target_size=target_size,
            padding=padding,
            interpolation=interpolation,
        )
        return padded_img

    @staticmethod
    def project_image_to_board(points: np.ndarray, homography_matrix: np.ndarray) -> np.ndarray:
        """Projects array of 2D points (N, 2) from source frame space to board space."""
        pts_raw = np.asarray(points, dtype=np.float32)
        if pts_raw.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        pts = pts_raw.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, homography_matrix.astype(np.float64))
        return transformed.reshape(-1, 2)

    @staticmethod
    def project_board_to_image(points: np.ndarray, inverse_homography: np.ndarray) -> np.ndarray:
        """Projects array of 2D points (N, 2) from normalized board space back to source frame space."""
        pts_raw = np.asarray(points, dtype=np.float32)
        if pts_raw.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        pts = pts_raw.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, inverse_homography.astype(np.float64))
        return transformed.reshape(-1, 2)

    @classmethod
    def compute_reprojection_error(
        cls,
        src_points: np.ndarray,
        dst_points: np.ndarray,
        homography_matrix: np.ndarray,
    ) -> float:
        """Computes RMSE reprojection error between ground truth dst_points and H * src_points."""
        projected = cls.project_image_to_board(src_points, homography_matrix)
        dst = np.asarray(dst_points, dtype=np.float32).reshape(-1, 2)
        diffs = projected - dst
        mse = np.mean(np.sum(diffs ** 2, axis=1))
        return float(np.sqrt(mse))

    @classmethod
    def compute_geometry_quality(
        cls,
        is_valid: bool,
        condition_number: float = 1.0,
        reprojection_error_px: float = 0.0,
        inlier_count: Optional[int] = None,
        inlier_ratio: float = 1.0,
        spatial_coverage: float = 1.0,
        checkerboard_score: float = 1.0,
    ) -> GeometryQualityMetrics:
        """Computes continuous geometry quality S_g in [0.0, 1.0] replacing binary 1.0/0.0."""
        if not is_valid:
            return GeometryQualityMetrics(
                reprojection_error_px=max(0.0, float(reprojection_error_px)),
                condition_number=max(1.0, float(condition_number) if math.isfinite(condition_number) else 1e6),
                inlier_count=int(inlier_count or 0),
                inlier_ratio=0.0,
                spatial_coverage=0.0,
                checkerboard_score=0.0,
                composite_quality=0.0,
            )

        reproj = max(0.0, float(reprojection_error_px))
        q_reproj = math.exp(-((reproj / 3.5) ** 2))

        cond = float(condition_number) if (math.isfinite(condition_number) and condition_number >= 1.0) else 1e6
        log_cond = math.log10(max(1.0, cond))
        q_cond = 1.0 / (1.0 + max(0.0, log_cond - 1.5))

        if inlier_count is None:
            q_inliers = max(0.0, min(1.0, float(inlier_ratio)))
            inlier_cnt_val = 0
        else:
            inlier_cnt_val = max(0, int(inlier_count))
            q_inliers = min(1.0, inlier_cnt_val / 40.0) * min(1.0, max(0.0, float(inlier_ratio)) / 0.60)

        q_spatial = max(0.0, min(1.0, float(spatial_coverage)))
        q_cb = max(0.0, min(1.0, float(checkerboard_score)))

        composite = (
            0.30 * q_reproj
            + 0.20 * q_cond
            + 0.25 * q_inliers
            + 0.15 * q_spatial
            + 0.10 * q_cb
        )
        composite = max(0.0, min(1.0, composite))
        # Hard safety cap when spatial coverage collapses or reprojection error is excessive
        if q_spatial < 0.25 or reproj > 6.0:
            composite = min(composite, 0.45)

        return GeometryQualityMetrics(
            reprojection_error_px=round(reproj, 4),
            condition_number=round(cond, 4),
            inlier_count=inlier_cnt_val,
            inlier_ratio=round(max(0.0, min(1.0, float(inlier_ratio))), 4),
            spatial_coverage=round(q_spatial, 4),
            checkerboard_score=round(q_cb, 4),
            composite_quality=round(composite, 4),
        )

    @classmethod
    def build_board_geometry(
        cls,
        corners: Sequence[Tuple[float, float]],
        target_size: int = 640,
        image_shape: Optional[Tuple[int, int]] = None,
        min_area_ratio: float = 0.15,
        orientation: BoardOrientation = BoardOrientation.UNKNOWN,
        detection_method: str = "unknown",
        reprojection_error_px: float = 0.0,
        quality_metrics: Optional[GeometryQualityMetrics] = None,
        tracking_metrics: Optional[TrackingMetrics] = None,
        checkerboard_score: float = 1.0,
    ) -> BoardGeometry:
        """Constructs and validates a full BoardGeometry instance with continuous quality S_g."""
        is_valid, reason, metrics = cls.validate_quadrilateral(
            corners=corners,
            image_shape=image_shape,
            min_area_ratio=min_area_ratio,
        )

        h_matrix, h_inv = None, None
        if is_valid:
            try:
                h_mat, h_i = cls.compute_homography(corners, target_size=target_size)
                h_matrix = h_mat.tolist()
                h_inv = h_i.tolist()
            except Exception:
                is_valid = False

        if quality_metrics is None:
            inlier_cnt = tracking_metrics.lk_inliers if tracking_metrics is not None else None
            inlier_rat = tracking_metrics.lk_inlier_ratio if tracking_metrics is not None else 1.0
            spatial_cov = tracking_metrics.spatial_coverage if tracking_metrics is not None else 1.0
            quality_metrics = cls.compute_geometry_quality(
                is_valid=is_valid,
                condition_number=metrics.get("condition_number", 1.0),
                reprojection_error_px=reprojection_error_px,
                inlier_count=inlier_cnt,
                inlier_ratio=inlier_rat,
                spatial_coverage=spatial_cov,
                checkerboard_score=checkerboard_score,
            )

        q_score = quality_metrics.composite_quality if is_valid else 0.0
        corner_list = [(float(c[0]), float(c[1])) for c in corners]
        return BoardGeometry(
            corners=corner_list,
            corners_image=corner_list,
            homography_matrix=h_matrix,
            inverse_homography=h_inv,
            target_size=target_size,
            orientation=orientation,
            detection_method=detection_method,  # type: ignore[arg-type]
            reprojection_error_px=reprojection_error_px,
            polygon_area_px2=metrics.get("polygon_area", 1.0),
            confidence=q_score,
            geometry_quality=q_score,
            quality_metrics=quality_metrics,
            tracking_metrics=tracking_metrics,
            is_valid=is_valid,
        )
