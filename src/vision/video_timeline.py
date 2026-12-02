"""Adaptive two-pass video timeline scanner for long chess match recordings (>1 hour).

Implements Block 7 of 13_PERCEPTION_TRACKING_AND_TEMPORAL_DESIGN.md:
- Pass 1 (Coarse Activity Indexer, ~1.5 FPS): rapidly scans a 60+ minute video (~20-45s),
  skips static thinking pauses, detects ActivityWindows, and caches activity_windows.json.
- Pass 2 (Windowed Precision Replay, ~12 FPS): seeks directly to each ActivityWindow via
  CAP_PROP_POS_FRAMES, preserving original frame_id and timestamp_sec (20x-35x fewer frames).
- Time-slice iterator for targeted debugging of failing [start_sec .. end_sec] intervals.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
import shutil
import subprocess
from typing import Callable, Iterator, List, Optional, Tuple
import cv2
import numpy as np
from pydantic import BaseModel, Field

from src.core.datatypes import BoardGeometry, Frame
from src.vision.homography import GeometryTransformer

logger = logging.getLogger(__name__)


class ActivityWindow(BaseModel):
    """Contiguous video time interval containing physical board/hand activity."""
    window_id: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    peak_motion_score: float = Field(default=0.0, ge=0.0)
    board_delta_score: float = Field(default=0.0, ge=0.0)


def _rotate_image(img: np.ndarray, rotate: int) -> np.ndarray:
    if rotate == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rotate == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if rotate == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _safe_video_fps(cap: cv2.VideoCapture) -> float:
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps) or fps <= 0.0 or fps > 120.0:
        return 30.0
    return fps


class AdaptiveVideoTimelineScanner:
    """Two-pass adaptive scanner that skips static thinking pauses in long chess videos."""

    def __init__(
        self,
        coarse_fps: float = 1.5,
        replay_fps: float = 12.0,
        motion_pixel_thresh: int = 20,
        activity_ratio_thresh: float = 0.012,
        anchor_diff_thresh: float = 0.018,
        pre_pad_sec: float = 1.5,
        post_pad_sec: float = 2.5,
        merge_gap_sec: float = 2.0,
        rotate: int = 0,
    ) -> None:
        self.coarse_fps = max(0.25, float(coarse_fps))
        self.replay_fps = max(1.0, float(replay_fps))
        self.motion_pixel_thresh = int(motion_pixel_thresh)
        self.activity_ratio_thresh = float(activity_ratio_thresh)
        self.anchor_diff_thresh = float(anchor_diff_thresh)
        self.pre_pad_sec = max(0.0, float(pre_pad_sec))
        self.post_pad_sec = max(0.0, float(post_pad_sec))
        self.merge_gap_sec = max(0.0, float(merge_gap_sec))
        self.rotate = int(rotate)

    @staticmethod
    def save_windows_cache(windows: List[ActivityWindow], cache_path: Path, video_path: Path, video_fps: float, total_frames: int) -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "video_name": video_path.name,
            "video_size_bytes": video_path.stat().st_size if video_path.is_file() else 0,
            "video_fps": video_fps,
            "total_frames": total_frames,
            "window_count": len(windows),
            "windows": [w.model_dump() for w in windows],
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @staticmethod
    def load_windows_cache(cache_path: Path, video_path: Path) -> Optional[List[ActivityWindow]]:
        if not cache_path.is_file():
            return None
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if video_path.is_file() and data.get("video_size_bytes") != video_path.stat().st_size:
                return None
            return [ActivityWindow.model_validate(item) for item in data.get("windows", [])]
        except Exception as exc:
            logger.debug("Ignoring invalid activity windows cache %s: %s", cache_path, exc)
            return None

    def _preprocess_coarse(self, img: np.ndarray, h_mat: Optional[np.ndarray]) -> np.ndarray:
        if h_mat is not None:
            warped = GeometryTransformer.warp_board(img, h_mat, target_size=320, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
        else:
            small = cv2.resize(img, (320, 180), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        return cv2.GaussianBlur(gray, (5, 5), 1.0)

    def _scan_keyframes_ffmpeg(
        self,
        vpath: Path,
        duration_sec: float,
        geometry: Optional[BoardGeometry] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Optional[List[Tuple[float, float, float, float]]]:
        """Ultra-fast FFmpeg I-frame coarse scanner for long videos (>= 60s).

        Decodes only H.264/HEVC keyframes (~25s for a 1-hour 1080p60 video instead of >5 min).
        Returns list of (span_start_sec, span_end_sec, pair_ratio, anc_ratio) or None on fallback.
        """
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            return None

        # Step A: Read keyframe timestamps from container index via ffprobe (~0.1s)
        kf_times: List[float] = []
        ffprobe_bin = shutil.which("ffprobe")
        if ffprobe_bin:
            try:
                probe = subprocess.run(
                    [
                        ffprobe_bin,
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "packet=pts_time,flags",
                        "-of",
                        "csv=p=0",
                        str(vpath),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if probe.returncode == 0:
                    for line in probe.stdout.splitlines():
                        parts = line.strip().split(",")
                        if len(parts) >= 2 and "K" in parts[1]:
                            try:
                                kf_times.append(float(parts[0]))
                            except ValueError:
                                pass
            except Exception as exc:
                logger.debug("ffprobe keyframe timestamp lookup failed: %s", exc)

        w_out, h_out = 320, 180
        vf_expr = f"scale={w_out}:{h_out}"
        if geometry is not None and geometry.corners and len(geometry.corners) == 4:
            xs = [float(c[0]) for c in geometry.corners]
            ys = [float(c[1]) for c in geometry.corners]
            x0 = max(0, int(math.floor(min(xs))))
            y0 = max(0, int(math.floor(min(ys))))
            cw = max(32, int(math.ceil(max(xs) - min(xs))))
            ch = max(32, int(math.ceil(max(ys) - min(ys))))
            w_out, h_out = 320, 320
            vf_expr = f"crop={cw}:{ch}:{x0}:{y0},scale={w_out}:{h_out}"
        frame_bytes = w_out * h_out
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-skip_frame",
            "nokey",
            "-i",
            str(vpath),
            "-vf",
            vf_expr,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None

        spans: List[Tuple[float, float, float, float]] = []
        prev_gray: Optional[np.ndarray] = None
        anchor_gray: Optional[np.ndarray] = None
        prev_t = 0.0
        idx = 0
        est_count = max(1, len(kf_times))

        try:
            while True:
                if cancel_check is not None and cancel_check():
                    proc.terminate()
                    break
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                raw = np.frombuffer(buf, dtype=np.uint8).reshape((h_out, w_out))
                if self.rotate:
                    raw = _rotate_image(raw, self.rotate)
                gray = cv2.GaussianBlur(raw, (5, 5), 1.0)

                if idx < len(kf_times):
                    t_sec = kf_times[idx]
                else:
                    t_sec = (duration_sec * idx / max(1, est_count)) if duration_sec > 0 else float(idx) * 2.0

                if prev_gray is None:
                    prev_gray = gray
                    anchor_gray = gray
                    prev_t = t_sec
                    idx += 1
                    continue

                p_mean = float(np.mean(prev_gray))
                c_mean = float(np.mean(gray))
                if c_mean > 1e-3 and p_mean > 1e-3:
                    sc = max(0.75, min(1.33, p_mean / c_mean))
                    gray_norm = np.clip(gray.astype(np.float32) * sc, 0.0, 255.0).astype(np.uint8)
                else:
                    gray_norm = gray

                pair_abs = cv2.absdiff(gray_norm, prev_gray)
                pair_bin = (pair_abs > self.motion_pixel_thresh).astype(np.float32)
                pair_ratio = float(np.mean(pair_bin))
                anc_abs = cv2.absdiff(gray_norm, anchor_gray)
                anc_bin = (anc_abs > self.motion_pixel_thresh).astype(np.float32)
                anc_ratio = float(np.mean(anc_bin))

                # 8x8 block-level max diff: catches quiet 1-piece moves & recaptures
                # that complete between two I-frames (only ~0.5% global pixels, but >=12% of a square!)
                bh, bw = pair_bin.shape[0] // 8, pair_bin.shape[1] // 8
                pair_block_max = float(
                    pair_bin[: bh * 8, : bw * 8].reshape(8, bh, 8, bw).mean(axis=(1, 3)).max()
                )
                anc_block_max = float(
                    anc_bin[: bh * 8, : bw * 8].reshape(8, bh, 8, bw).mean(axis=(1, 3)).max()
                )

                is_active = (
                    pair_ratio >= (self.activity_ratio_thresh * 0.5)
                    or anc_ratio >= (self.anchor_diff_thresh * 0.5)
                    or pair_block_max >= 0.10
                    or anc_block_max >= 0.12
                )
                if is_active:
                    spans.append((prev_t, t_sec, max(pair_ratio, pair_block_max * 0.2), max(anc_ratio, anc_block_max * 0.2)))
                    if pair_ratio < self.activity_ratio_thresh * 0.3 and pair_block_max < 0.06:
                        anchor_gray = gray
                else:
                    anchor_gray = gray

                prev_gray = gray
                prev_t = t_sec
                idx += 1
                if progress_cb is not None and duration_sec > 0:
                    progress_cb(min(100.0, 100.0 * t_sec / duration_sec))
        finally:
            proc.stdout.close()
            proc.wait()

        if idx < 2:
            return None
        return spans

    def build_activity_index(
        self,
        video_path: Path,
        geometry: Optional[BoardGeometry] = None,
        cache_path: Optional[Path] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> List[ActivityWindow]:
        """Pass 1: Coarse-stride scan to locate all active move/hand intervals."""
        vpath = Path(video_path)
        if not vpath.is_file():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        if cache_path is not None:
            cached = self.load_windows_cache(cache_path, vpath)
            if cached is not None:
                logger.info("Loaded %d cached activity windows from %s", len(cached), cache_path)
                return cached

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {vpath}")

        try:
            video_fps = _safe_video_fps(cap)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_sec = (total_frames / video_fps) if total_frames > 0 else 0.0
            step = max(1, int(round(video_fps / self.coarse_fps)))

            # Ultra-fast FFmpeg I-frame path for long videos (>= 60s)
            ffmpeg_spans: Optional[List[Tuple[float, float, float, float]]] = None
            if duration_sec >= 60.0:
                ffmpeg_spans = self._scan_keyframes_ffmpeg(
                    vpath,
                    duration_sec=duration_sec,
                    geometry=geometry,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                )

            raw_spans: List[Tuple[float, float, float, float]] = []
            if ffmpeg_spans is not None:
                raw_spans = ffmpeg_spans
            else:
                h_small: Optional[np.ndarray] = None
                if geometry is not None and geometry.homography_matrix is not None:
                    scale_h = np.diag([320.0 / float(geometry.target_size), 320.0 / float(geometry.target_size), 1.0])
                    h_small = scale_h @ np.asarray(geometry.homography_matrix, dtype=np.float64)

                prev_gray: Optional[np.ndarray] = None
                anchor_gray: Optional[np.ndarray] = None
                frame_idx = 0

                while True:
                    if cancel_check is not None and cancel_check():
                        break
                    if total_frames > 0 and frame_idx >= total_frames:
                        break

                    if step >= 15 and total_frames > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                        ok, img = cap.read()
                    else:
                        ok = True
                        img = None
                        if frame_idx > 0:
                            for _ in range(step - 1):
                                if not cap.grab():
                                    ok = False
                                    break
                        if ok:
                            ok, img = cap.read()

                    if not ok or img is None:
                        break

                    img = _rotate_image(img, self.rotate)
                    gray = self._preprocess_coarse(img, h_small)
                    t_sec = float(frame_idx) / video_fps

                    if prev_gray is None:
                        prev_gray = gray
                        anchor_gray = gray
                        frame_idx += step
                        continue

                    # Exposure-normalized pair diff and anchor diff
                    p_mean = float(np.mean(prev_gray))
                    c_mean = float(np.mean(gray))
                    if c_mean > 1e-3 and p_mean > 1e-3:
                        sc = max(0.75, min(1.33, p_mean / c_mean))
                        gray_norm = np.clip(gray.astype(np.float32) * sc, 0.0, 255.0).astype(np.uint8)
                    else:
                        gray_norm = gray

                    pair_abs = cv2.absdiff(gray_norm, prev_gray)
                    pair_ratio = float(np.count_nonzero(pair_abs > self.motion_pixel_thresh)) / float(pair_abs.size)

                    anc_abs = cv2.absdiff(gray_norm, anchor_gray)
                    anc_ratio = float(np.count_nonzero(anc_abs > self.motion_pixel_thresh)) / float(anc_abs.size)

                    if pair_ratio >= self.activity_ratio_thresh or anc_ratio >= self.anchor_diff_thresh:
                        raw_spans.append((t_sec, t_sec, pair_ratio, anc_ratio))
                        if pair_ratio < self.activity_ratio_thresh * 0.5:
                            anchor_gray = gray
                    else:
                        anchor_gray = gray

                    prev_gray = gray
                    if progress_cb is not None and total_frames > 0:
                        progress_cb(min(100.0, 100.0 * frame_idx / total_frames))
                    frame_idx += step

            # Always include an initial calibration window at the start of the video
            windows: List[ActivityWindow] = []
            init_end = min(duration_sec if duration_sec > 0 else 4.0, 4.0)
            intervals: List[List[float]] = [[0.0, init_end, 0.0, 0.0]]

            for span_s, span_e, p_r, a_r in raw_spans:
                s_t = max(0.0, span_s - self.pre_pad_sec)
                e_t = span_e + self.post_pad_sec
                if duration_sec > 0:
                    e_t = min(duration_sec, e_t)
                if intervals and s_t <= intervals[-1][1] + self.merge_gap_sec:
                    intervals[-1][1] = max(intervals[-1][1], e_t)
                    intervals[-1][2] = max(intervals[-1][2], p_r)
                    intervals[-1][3] = max(intervals[-1][3], a_r)
                else:
                    intervals.append([s_t, e_t, p_r, a_r])

            for idx, (s_t, e_t, peak_m, peak_a) in enumerate(intervals):
                s_f = max(0, int(round(s_t * video_fps)))
                e_f = max(s_f, int(round(e_t * video_fps)))
                if total_frames > 0:
                    e_f = min(total_frames - 1, e_f)
                windows.append(
                    ActivityWindow(
                        window_id=idx,
                        start_sec=round(s_t, 3),
                        end_sec=round(e_t, 3),
                        start_frame=s_f,
                        end_frame=e_f,
                        peak_motion_score=round(peak_m, 4),
                        board_delta_score=round(peak_a, 4),
                    )
                )

            if cache_path is not None and (cancel_check is None or not cancel_check()):
                self.save_windows_cache(windows, cache_path, vpath, video_fps, total_frames)

            logger.info(
                "Coarse scan finished for %s: %d activity windows covering %.1fs / %.1fs",
                vpath.name,
                len(windows),
                sum(w.end_sec - w.start_sec for w in windows),
                duration_sec,
            )
            return windows
        finally:
            cap.release()

    def iter_windowed_frames(
        self,
        video_path: Path,
        windows: List[ActivityWindow],
        replay_fps: Optional[float] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Frame]:
        """Pass 2: Yields decimated frames strictly inside the given ActivityWindows."""
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {vpath}")

        try:
            video_fps = _safe_video_fps(cap)
            eff_fps = float(replay_fps or self.replay_fps)
            stride = max(1, int(round(video_fps / max(1.0, eff_fps))))

            for win in windows:
                if cancel_check is not None and cancel_check():
                    break
                cap.set(cv2.CAP_PROP_POS_FRAMES, win.start_frame)
                cur_idx = win.start_frame
                consecutive_failures = 0

                while cur_idx <= win.end_frame:
                    if cancel_check is not None and cancel_check():
                        break
                    ok = cap.grab()
                    if not ok:
                        break
                    if (cur_idx - win.start_frame) % stride == 0:
                        ret, img = cap.retrieve()
                        if not ret or img is None:
                            consecutive_failures += 1
                            if consecutive_failures >= 5:
                                break
                            cur_idx += 1
                            continue
                        consecutive_failures = 0
                        img = _rotate_image(img, self.rotate)
                        h, w = img.shape[:2]
                        yield Frame(
                            frame_id=cur_idx,
                            timestamp=float(cur_idx) / video_fps,
                            image=img,
                            width=w,
                            height=h,
                        )
                    cur_idx += 1
        finally:
            cap.release()

    def iter_time_slice(
        self,
        video_path: Path,
        start_sec: float,
        end_sec: Optional[float] = None,
        replay_fps: Optional[float] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Frame]:
        """Yields frames strictly inside [start_sec, end_sec] for pinpoint error debugging."""
        vpath = Path(video_path)
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {vpath}")
        try:
            video_fps = _safe_video_fps(cap)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        finally:
            cap.release()

        resolved_end = float(end_sec) if end_sec is not None else (total_frames / video_fps if total_frames > 0 else start_sec + 3600.0)
        s_f = max(0, int(round(max(0.0, start_sec) * video_fps)))
        e_f = max(s_f, int(round(max(start_sec, resolved_end) * video_fps)))
        if total_frames > 0:
            e_f = min(total_frames - 1, e_f)
        win = ActivityWindow(
            window_id=0,
            start_sec=max(0.0, start_sec),
            end_sec=max(start_sec, resolved_end),
            start_frame=s_f,
            end_frame=e_f,
        )
        yield from self.iter_windowed_frames(vpath, [win], replay_fps=replay_fps, cancel_check=cancel_check)
