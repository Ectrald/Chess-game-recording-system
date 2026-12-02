"""Three-layer continuous planar chessboard tracker (LK + Keyframe ORB/AKAZE + Relocalize).

Implements Block 1 of 13_PERCEPTION_TRACKING_AND_TEMPORAL_DESIGN.md:
- Layer A (Fast LK): Stratified 4x4 grid goodFeaturesToTrack + Forward-Backward PyrLK + USAC_MAGSAC.
- Layer B (Anti-Drift Keyframe Anchor): Periodic ORB/AKAZE matching against reference keyframe.
- Layer C (Degraded / Lost): Spatial coverage & quality gating with graceful relocalization trigger.
- Runs BEFORE warp_board() on every frame (including manual corners and during hand/piece motion),
  masking out the hand region to prevent moving hands from pulling the board homography.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np

from src.core.config import TrackingConfig
from src.core.datatypes import (
    BoardGeometry,
    BoardOrientation,
    Frame,
    TrackingMetrics,
)
from src.vision.homography import GeometryTransformer

logger = logging.getLogger(__name__)


@dataclass
class PlanarTrackResult:
    """Output of a single PlanarBoardTracker.update() step."""
    geometry: Optional[BoardGeometry]
    metrics: TrackingMetrics
    updated: bool = False
    debug: Dict[str, Any] = field(default_factory=dict)


def _select_robust_method() -> int:
    return getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)


class PlanarBoardTracker:
    """Tracks the 4 chessboard corners continuously across camera pan, tilt, zoom, and occlusion."""

    def __init__(self, config: Optional[TrackingConfig] = None) -> None:
        self.config = config or TrackingConfig()
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_corners: Optional[np.ndarray] = None  # (4, 2) float32
        self._keyframe_gray: Optional[np.ndarray] = None
        self._keyframe_corners: Optional[np.ndarray] = None
        self._keyframe_kp: Optional[List[cv2.KeyPoint]] = None
        self._keyframe_desc: Optional[np.ndarray] = None
        self._frames_since_keyframe: int = 0
        self._consecutive_failures: int = 0
        self._orb = cv2.ORB_create(nfeatures=600)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def reset(self) -> None:
        """Clears all tracking history and keyframe anchors."""
        self._prev_gray = None
        self._prev_corners = None
        self._keyframe_gray = None
        self._keyframe_corners = None
        self._keyframe_kp = None
        self._keyframe_desc = None
        self._frames_since_keyframe = 0
        self._consecutive_failures = 0

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.ndim == 3 and image.shape[2] == 1:
            gray = image[:, :, 0]
        else:
            gray = image
        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        return gray

    def build_board_plane_mask(
        self,
        image_shape: Tuple[int, int],
        corners: np.ndarray,
        hand_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Builds binary mask of the board plane + outer rim, excluding hand occlusion."""
        h, w = image_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        center = np.mean(corners, axis=0)
        scale = 1.0 + float(self.config.rim_margin_ratio)
        expanded = center + (corners - center) * scale
        poly = np.round(expanded).astype(np.int32).reshape((-1, 1, 2))
        cv2.fillConvexPoly(mask, poly, 255)

        if hand_mask is not None and hand_mask.shape[:2] == (h, w):
            mask[hand_mask > 0] = 0
        return mask

    def _detect_stratified_points(
        self,
        gray: np.ndarray,
        plane_mask: np.ndarray,
        corners: np.ndarray,
    ) -> np.ndarray:
        """Samples Shi-Tomasi corners across a stratified NxN grid inside the board plane."""
        h, w = gray.shape[:2]
        xs = corners[:, 0]
        ys = corners[:, 1]
        pad_x = max(8.0, (float(np.max(xs) - np.min(xs))) * self.config.rim_margin_ratio * 0.5)
        pad_y = max(8.0, (float(np.max(ys) - np.min(ys))) * self.config.rim_margin_ratio * 0.5)
        x0 = max(0, int(np.floor(float(np.min(xs)) - pad_x)))
        y0 = max(0, int(np.floor(float(np.min(ys)) - pad_y)))
        x1 = min(w, int(np.ceil(float(np.max(xs)) + pad_x)))
        y1 = min(h, int(np.ceil(float(np.max(ys)) + pad_y)))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return np.empty((0, 1, 2), dtype=np.float32)

        divs = max(2, int(self.config.grid_divisions))
        cell_w = max(8, (x1 - x0) // divs)
        cell_h = max(8, (y1 - y0) // divs)
        pts_list: List[np.ndarray] = []

        for r in range(divs):
            cy0 = y0 + r * cell_h
            cy1 = y1 if r == divs - 1 else min(y1, cy0 + cell_h)
            for c in range(divs):
                cx0 = x0 + c * cell_w
                cx1 = x1 if c == divs - 1 else min(x1, cx0 + cell_w)
                if cx1 - cx0 < 8 or cy1 - cy0 < 8:
                    continue
                sub_mask = plane_mask[cy0:cy1, cx0:cx1]
                if not np.any(sub_mask):
                    continue
                sub_gray = gray[cy0:cy1, cx0:cx1]
                pts = cv2.goodFeaturesToTrack(
                    sub_gray,
                    maxCorners=int(self.config.max_features_per_cell),
                    qualityLevel=0.015,
                    minDistance=7,
                    mask=sub_mask,
                    blockSize=5,
                )
                if pts is not None and len(pts) > 0:
                    pts[:, 0, 0] += float(cx0)
                    pts[:, 0, 1] += float(cy0)
                    pts_list.append(pts.astype(np.float32))

        if not pts_list:
            return np.empty((0, 1, 2), dtype=np.float32)
        return np.vstack(pts_list)

    def _compute_spatial_coverage(self, inlier_pts: np.ndarray, corners: np.ndarray) -> float:
        """Fraction of NxN grid cells over the board bounding box containing >= 1 inlier."""
        if len(inlier_pts) == 0:
            return 0.0
        divs = max(2, int(self.config.grid_divisions))
        x_min, y_min = float(np.min(corners[:, 0])), float(np.min(corners[:, 1]))
        x_max, y_max = float(np.max(corners[:, 0])), float(np.max(corners[:, 1]))
        span_x = max(1.0, x_max - x_min)
        span_y = max(1.0, y_max - y_min)

        occupied_cells = set()
        for pt in inlier_pts:
            cx = int(np.clip((float(pt[0]) - x_min) / span_x * divs, 0, divs - 1))
            cy = int(np.clip((float(pt[1]) - y_min) / span_y * divs, 0, divs - 1))
            occupied_cells.add((cy, cx))
        return float(len(occupied_cells)) / float(divs * divs)

    def set_keyframe(
        self,
        frame_image: np.ndarray,
        corners: Sequence[Tuple[float, float]],
        hand_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Anchors a clean reference keyframe for Layer B anti-drift matching."""
        gray = self._to_gray(frame_image)
        c_arr = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        plane_mask = self.build_board_plane_mask(gray.shape[:2], c_arr, hand_mask=hand_mask)
        kp, desc = self._orb.detectAndCompute(gray, plane_mask)
        self._keyframe_gray = gray.copy()
        self._keyframe_corners = c_arr.copy()
        self._keyframe_kp = list(kp) if kp is not None else []
        self._keyframe_desc = desc.copy() if desc is not None else None
        self._prev_gray = gray.copy()
        self._prev_corners = c_arr.copy()
        self._frames_since_keyframe = 0
        self._consecutive_failures = 0

    def _try_keyframe_reanchor(
        self,
        curr_gray: np.ndarray,
        curr_corners: np.ndarray,
        plane_mask: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Layer B: Matches current frame against reference keyframe via ORB + USAC_MAGSAC."""
        if (
            self._keyframe_desc is None
            or self._keyframe_kp is None
            or self._keyframe_corners is None
            or len(self._keyframe_kp) < 16
        ):
            return None

        kp_cur, desc_cur = self._orb.detectAndCompute(curr_gray, plane_mask)
        if desc_cur is None or kp_cur is None or len(kp_cur) < 16:
            return None

        try:
            matches = self._bf.knnMatch(self._keyframe_desc, desc_cur, k=2)
        except cv2.error:
            return None

        good = [m[0] for m in matches if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < 14:
            return None

        src_pts = np.float32([self._keyframe_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_cur[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        h_kf, mask = cv2.findHomography(
            src_pts,
            dst_pts,
            _select_robust_method(),
            float(self.config.ransac_reproj_thresh_px),
        )
        if h_kf is None or mask is None:
            return None

        inliers = int(np.sum(mask))
        if inliers < max(12, int(self.config.min_lk_inliers * 0.75)):
            return None

        projected = cv2.perspectiveTransform(
            self._keyframe_corners.reshape(-1, 1, 2), h_kf
        ).reshape(4, 2)
        reproj = float(np.median(np.linalg.norm(projected - curr_corners, axis=1)))
        # Reject wild re-anchor jumps (> 40 px) to protect against repetitive chessboard pattern aliasing
        if reproj > 40.0:
            return None
        return projected.astype(np.float32), reproj

    def update(
        self,
        frame: Frame,
        current_geometry: BoardGeometry,
        hand_mask: Optional[np.ndarray] = None,
        allow_keyframe_reanchor: bool = True,
        min_area_ratio: float = 0.03,
    ) -> PlanarTrackResult:
        """Tracks the board from the previous frame to the current frame.

        Returns PlanarTrackResult with updated BoardGeometry (when shifted/re-anchored)
        and continuous TrackingMetrics + debug inlier/outlier points.
        """
        gray = self._to_gray(frame.image)
        cur_corners = current_geometry.to_numpy_corners().reshape(4, 2)

        # First tracked frame: initialize state and keyframe anchor
        if self._prev_gray is None or self._prev_corners is None or self._prev_gray.shape != gray.shape:
            self.set_keyframe(frame.image, current_geometry.corners, hand_mask=hand_mask)
            metrics = TrackingMetrics(
                tracker_state="locked",
                lk_inliers=0,
                lk_inlier_ratio=1.0,
                spatial_coverage=1.0,
                fb_median_error_px=0.0,
                homography_delta_px=0.0,
                keyframe_reanchored=True,
                camera_moving=False,
                frames_since_keyframe=0,
            )
            return PlanarTrackResult(geometry=current_geometry, metrics=metrics, updated=False)

        self._frames_since_keyframe += 1
        plane_mask_prev = self.build_board_plane_mask(self._prev_gray.shape[:2], self._prev_corners, hand_mask=hand_mask)
        pts_prev = self._detect_stratified_points(self._prev_gray, plane_mask_prev, self._prev_corners)

        if len(pts_prev) < self.config.degraded_lk_inliers:
            return self._handle_failure(gray, current_geometry, len(pts_prev))

        # Layer A: Forward-Backward PyrLK optical flow
        lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        pts_next, st_fwd, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, pts_prev, None, **lk_params)
        if pts_next is None or st_fwd is None:
            return self._handle_failure(gray, current_geometry, 0)

        pts_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self._prev_gray, pts_next, None, **lk_params)
        if pts_back is None or st_bwd is None:
            return self._handle_failure(gray, current_geometry, 0)

        fb_err = np.linalg.norm(pts_prev.reshape(-1, 2) - pts_back.reshape(-1, 2), axis=1)
        valid_mask = (
            (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & (fb_err <= float(self.config.fb_max_error_px))
        )

        # Exclude points that landed inside the current hand mask
        if hand_mask is not None and hand_mask.shape[:2] == gray.shape[:2]:
            h_img, w_img = gray.shape[:2]
            nxt_xy = pts_next.reshape(-1, 2)
            for idx in np.where(valid_mask)[0]:
                ix, iy = int(round(nxt_xy[idx, 0])), int(round(nxt_xy[idx, 1]))
                if 0 <= ix < w_img and 0 <= iy < h_img and hand_mask[iy, ix] > 0:
                    valid_mask[idx] = False

        good_prev = pts_prev.reshape(-1, 2)[valid_mask]
        good_next = pts_next.reshape(-1, 2)[valid_mask]
        good_fb = fb_err[valid_mask]

        if len(good_prev) < self.config.degraded_lk_inliers:
            return self._handle_failure(gray, current_geometry, len(good_prev))

        h_step, inlier_mask = cv2.findHomography(
            good_prev.reshape(-1, 1, 2),
            good_next.reshape(-1, 1, 2),
            _select_robust_method(),
            float(self.config.ransac_reproj_thresh_px),
        )
        if h_step is None or inlier_mask is None:
            return self._handle_failure(gray, current_geometry, 0)

        inlier_bool = inlier_mask.reshape(-1).astype(bool)
        inlier_count = int(np.sum(inlier_bool))
        inlier_ratio = float(inlier_count) / float(max(1, len(good_prev)))
        inlier_pts_next = good_next[inlier_bool]
        outlier_pts_next = good_next[~inlier_bool]
        fb_median = float(np.median(good_fb[inlier_bool])) if inlier_count > 0 else 9.9

        if inlier_count < self.config.degraded_lk_inliers:
            return self._handle_failure(gray, current_geometry, inlier_count)

        # Warp previous corners through H_step
        warped_corners = cv2.perspectiveTransform(
            self._prev_corners.reshape(-1, 1, 2), h_step
        ).reshape(4, 2)

        corner_deltas = np.linalg.norm(warped_corners - self._prev_corners, axis=1)
        median_delta = float(np.median(corner_deltas))
        spatial_cov = self._compute_spatial_coverage(inlier_pts_next, warped_corners)
        camera_moving = median_delta >= float(self.config.camera_moving_thresh_px)

        # Layer B: Anti-drift keyframe re-anchor on periodic calm frames
        reanchored = False
        candidate_corners = warped_corners
        if (
            allow_keyframe_reanchor
            and not camera_moving
            and self._frames_since_keyframe >= int(self.config.keyframe_reanchor_interval)
        ):
            plane_mask_cur = self.build_board_plane_mask(gray.shape[:2], warped_corners, hand_mask=hand_mask)
            reanchor_res = self._try_keyframe_reanchor(gray, warped_corners, plane_mask_cur)
            if reanchor_res is not None:
                kf_corners, _ = reanchor_res
                candidate_corners = (0.5 * warped_corners + 0.5 * kf_corners).astype(np.float32)
                reanchored = True
                self._frames_since_keyframe = 0

        # Apply subpixel deadzone & EMA smoothing to suppress micro-jitter on static tripods
        if median_delta < float(self.config.jitter_deadzone_px) and not reanchored:
            final_corners = self._prev_corners.copy()
            updated = False
        else:
            alpha = 1.0 if camera_moving else float(self.config.corner_ema_alpha)
            final_corners = (alpha * candidate_corners + (1.0 - alpha) * self._prev_corners).astype(np.float32)
            updated = True

        # Validate quadrilateral geometry
        corner_tuples = [(float(c[0]), float(c[1])) for c in final_corners]
        is_quad_valid, _, _ = GeometryTransformer.validate_quadrilateral(
            corner_tuples,
            image_shape=gray.shape[:2],
            min_area_ratio=min_area_ratio,
        )
        if not is_quad_valid:
            return self._handle_failure(gray, current_geometry, inlier_count)

        self._consecutive_failures = 0
        self._prev_gray = gray.copy()
        self._prev_corners = final_corners.copy()

        tracker_state = (
            "locked"
            if (inlier_count >= self.config.min_lk_inliers and spatial_cov >= 0.35)
            else "degraded"
        )
        metrics = TrackingMetrics(
            tracker_state=tracker_state,
            lk_inliers=inlier_count,
            lk_inlier_ratio=round(inlier_ratio, 4),
            spatial_coverage=round(spatial_cov, 4),
            fb_median_error_px=round(fb_median, 4),
            homography_delta_px=round(median_delta, 4),
            keyframe_reanchored=reanchored,
            camera_moving=camera_moving,
            frames_since_keyframe=self._frames_since_keyframe,
        )

        # Compute reprojection error on LK inliers
        proj_inliers = cv2.perspectiveTransform(
            good_prev[inlier_bool].reshape(-1, 1, 2), h_step
        ).reshape(-1, 2)
        reproj_rmse = float(np.sqrt(np.mean(np.sum((proj_inliers - inlier_pts_next) ** 2, axis=1))))

        new_geom = GeometryTransformer.build_board_geometry(
            corners=corner_tuples,
            target_size=current_geometry.target_size,
            image_shape=gray.shape[:2],
            min_area_ratio=min_area_ratio,
            orientation=current_geometry.orientation,
            detection_method="planar_akaze" if reanchored else "planar_lk",
            reprojection_error_px=reproj_rmse,
            tracking_metrics=metrics,
        )
        new_geom = new_geom.model_copy(
            update={"orientation_calibrated": current_geometry.orientation_calibrated}
        )

        flow_vecs = [
            (
                (float(good_prev[inlier_bool][i, 0]), float(good_prev[inlier_bool][i, 1])),
                (float(inlier_pts_next[i, 0]), float(inlier_pts_next[i, 1])),
            )
            for i in range(min(40, len(inlier_pts_next)))
        ]
        debug_info = {
            "inliers": [(float(p[0]), float(p[1])) for p in inlier_pts_next[:80]],
            "outliers": [(float(p[0]), float(p[1])) for p in outlier_pts_next[:40]],
            "flow_vectors": flow_vecs,
        }
        return PlanarTrackResult(
            geometry=new_geom,
            metrics=metrics,
            updated=updated,
            debug=debug_info,
        )

    def _handle_failure(
        self,
        curr_gray: np.ndarray,
        current_geometry: BoardGeometry,
        inliers: int,
    ) -> PlanarTrackResult:
        self._consecutive_failures += 1
        self._prev_gray = curr_gray.copy()
        is_lost = self._consecutive_failures >= int(self.config.lost_grace_frames)
        state = "lost" if is_lost else "degraded"
        metrics = TrackingMetrics(
            tracker_state=state,
            lk_inliers=max(0, int(inliers)),
            lk_inlier_ratio=0.0,
            spatial_coverage=0.0,
            fb_median_error_px=0.0,
            homography_delta_px=0.0,
            keyframe_reanchored=False,
            camera_moving=False,
            frames_since_keyframe=self._frames_since_keyframe,
        )
        return PlanarTrackResult(
            geometry=None if is_lost else current_geometry.model_copy(update={"tracking_metrics": metrics}),
            metrics=metrics,
            updated=False,
        )
