"""Asynchronous 6-layer diagnostic bundle writer for root-cause vision/reasoning debugging.

Implements Block 4 of 13_PERCEPTION_TRACKING_AND_TEMPORAL_DESIGN.md:
Saves structured per-frame bundles under session_dir/diagnostics/frame_<id>_<trigger>/:
  01_raw_yolo_corners.png
  02_warped_valid_mask.png
  03_roi_grid_base.png
  04_classification_top3.png
  05_occlusion_visibility.png
  06_geometry_tracking.png
  trace.json
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import shutil
import threading
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.core.config import DiagnosticConfig
from src.core.datatypes import (
    BoardGeometry,
    BoardObservation,
    BoardOrientation,
    CellROI,
    DecisionResult,
    Frame,
    HandDetection,
    TrackingMetrics,
)
from src.vision.diagnostics import BoardDiagnosticVisualizer

logger = logging.getLogger(__name__)


@dataclass
class DiagnosticSnapshot:
    """Self-contained immutable snapshot passed to background diagnostic writer."""
    trigger: str
    session_id: str
    frame_id: int
    timestamp: float
    fsm_state: str
    board_fen_before: str
    raw_image: Optional[np.ndarray] = None
    warped_640: Optional[np.ndarray] = None
    padded_800: Optional[np.ndarray] = None
    valid_mask_800: Optional[np.ndarray] = None
    geometry: Optional[BoardGeometry] = None
    orientation: BoardOrientation = BoardOrientation.WHITE_BOTTOM
    rois: Optional[Dict[str, CellROI]] = None
    observation: Optional[BoardObservation] = None
    hand_detection: Optional[HandDetection] = None
    decision: Optional[DecisionResult] = None
    tracking_metrics: Optional[TrackingMetrics] = None
    yolo_bbox: Optional[Tuple[int, int, int, int]] = None
    tracking_debug: Optional[Dict[str, Any]] = None
    extra_trace: Dict[str, Any] = field(default_factory=dict)


class DiagnosticBundleWriter:
    """Writes 6-layer PNG + trace.json diagnostic bundles asynchronously with disk cap."""

    def __init__(
        self,
        diagnostics_dir: Path | str,
        config: Optional[DiagnosticConfig] = None,
    ) -> None:
        self.diagnostics_dir = Path(diagnostics_dir)
        self.config = config or DiagnosticConfig()
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="DiagBundle")
        self._pending: List[Future[Optional[str]]] = []
        self._closed = False
        if self.config.enabled:
            self.diagnostics_dir.mkdir(parents=True, exist_ok=True)

    def capture_sync(self, snapshot: DiagnosticSnapshot) -> Optional[str]:
        """Synchronously writes a diagnostic bundle and returns its relative path."""
        if not self.config.enabled:
            return None
        return self._write_bundle(snapshot)

    def capture_async(self, snapshot: DiagnosticSnapshot) -> Optional[Future[Optional[str]]]:
        """Submits a diagnostic snapshot to the background single-worker writer."""
        if not self.config.enabled or self._closed:
            return None
        with self._lock:
            self._pending = [f for f in self._pending if not f.done()]
            if len(self._pending) >= 4:
                logger.debug("Diagnostic bundle queue full; skipping frame %d", snapshot.frame_id)
                return None
            fut = self._executor.submit(self._write_bundle, snapshot)
            self._pending.append(fut)
            return fut

    def list_bundles(self) -> List[Dict[str, Any]]:
        """Lists captured diagnostic bundles in reverse chronological order."""
        if not self.diagnostics_dir.exists():
            return []
        items: List[Dict[str, Any]] = []
        for entry in sorted(self.diagnostics_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not entry.is_dir():
                continue
            trace_p = entry / "trace.json"
            meta: Dict[str, Any] = {"bundle_name": entry.name, "path": str(entry)}
            if trace_p.is_file():
                try:
                    t = json.loads(trace_p.read_text(encoding="utf-8"))
                    meta.update({
                        "trigger": t.get("trigger"),
                        "frame_id": t.get("frame_id"),
                        "timestamp": t.get("timestamp"),
                        "fsm_state": t.get("fsm_state"),
                        "decision": t.get("decision"),
                    })
                except Exception:
                    pass
            items.append(meta)
        return items

    def close(self, wait: bool = True) -> None:
        self._closed = True
        self._executor.shutdown(wait=wait)

    def _enforce_retention_cap(self) -> None:
        cap = max(1, int(self.config.max_bundles_per_session))
        dirs = [p for p in self.diagnostics_dir.iterdir() if p.is_dir()]
        if len(dirs) <= cap:
            return
        dirs.sort(key=lambda p: p.stat().st_mtime)
        for old_dir in dirs[: len(dirs) - cap]:
            shutil.rmtree(old_dir, ignore_errors=True)

    def _write_bundle(self, snap: DiagnosticSnapshot) -> Optional[str]:
        safe_trigger = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in snap.trigger)[:32]
        bundle_dir = self.diagnostics_dir / f"frame_{snap.frame_id:06d}_{safe_trigger}"
        try:
            with self._lock:
                self.diagnostics_dir.mkdir(parents=True, exist_ok=True)
                bundle_dir.mkdir(parents=True, exist_ok=True)

            files_written: List[str] = []

            # Layer 01: Raw Frame + YOLO + Corners + Tracker Badge
            if snap.raw_image is not None and snap.raw_image.size > 0:
                h, w = snap.raw_image.shape[:2]
                frame_obj = Frame(frame_id=snap.frame_id, timestamp=snap.timestamp, image=snap.raw_image, width=w, height=h)
                img01 = BoardDiagnosticVisualizer.render_raw_yolo_corners(
                    frame=frame_obj,
                    geometry=snap.geometry,
                    yolo_bbox=snap.yolo_bbox,
                    track_metrics=snap.tracking_metrics,
                )
                p01 = bundle_dir / "01_raw_yolo_corners.png"
                if cv2.imwrite(str(p01), img01):
                    files_written.append(p01.name)

            # Layer 02: Warped 640 + Padded 800 + Valid Pixel Mask
            if snap.warped_640 is not None or snap.padded_800 is not None:
                img02 = BoardDiagnosticVisualizer.render_warped_valid_mask(
                    warped_640=snap.warped_640,
                    padded_800=snap.padded_800,
                    valid_mask_800=snap.valid_mask_800,
                )
                p02 = bundle_dir / "02_warped_valid_mask.png"
                if cv2.imwrite(str(p02), img02):
                    files_written.append(p02.name)

            # Layer 03: ROI Grid + Base Core
            base_canvas = snap.padded_800 if snap.padded_800 is not None else snap.warped_640
            if base_canvas is not None and snap.rois:
                img03 = BoardDiagnosticVisualizer.render_roi_grid_base(
                    board_image=base_canvas,
                    rois=snap.rois,
                )
                p03 = bundle_dir / "03_roi_grid_base.png"
                if cv2.imwrite(str(p03), img03):
                    files_written.append(p03.name)

            # Layer 04: Classification Top-3 Heatmap
            if snap.warped_640 is not None and snap.observation is not None:
                hl = list(snap.decision.uncertain_squares) if snap.decision else []
                img04 = BoardDiagnosticVisualizer.render_classification_top3(
                    warped_640=snap.warped_640,
                    observation=snap.observation,
                    orientation=snap.orientation,
                    highlight_squares=hl,
                )
                p04 = bundle_dir / "04_classification_top3.png"
                if cv2.imwrite(str(p04), img04):
                    files_written.append(p04.name)

            # Layer 05: Occlusion & Visibility Map
            if snap.warped_640 is not None and snap.observation is not None:
                img05 = BoardDiagnosticVisualizer.render_occlusion_visibility(
                    warped_640=snap.warped_640,
                    observation=snap.observation,
                    hand_detection=snap.hand_detection,
                    orientation=snap.orientation,
                )
                p05 = bundle_dir / "05_occlusion_visibility.png"
                if cv2.imwrite(str(p05), img05):
                    files_written.append(p05.name)

            # Layer 06: Geometry Tracking Inliers / Outliers
            if snap.raw_image is not None and (snap.tracking_debug is not None or snap.geometry is not None):
                img06 = BoardDiagnosticVisualizer.render_geometry_tracking(
                    raw_image=snap.raw_image,
                    geometry=snap.geometry,
                    tracking_debug=snap.tracking_debug,
                )
                p06 = bundle_dir / "06_geometry_tracking.png"
                if cv2.imwrite(str(p06), img06):
                    files_written.append(p06.name)

            # Structured trace.json
            squares_trace: Dict[str, Any] = {}
            if snap.observation is not None:
                for sq, cell in snap.observation.cells.items():
                    top3 = sorted(cell.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:3]
                    squares_trace[sq] = {
                        "visibility_state": cell.visibility_state.value,
                        "visibility_ratio": round(float(cell.visibility_ratio), 4),
                        "occlusion_ratio": round(float(cell.occlusion_ratio), 4),
                        "predicted_piece": cell.predicted_piece,
                        "confidence": round(float(cell.confidence), 4),
                        "temporal_weight": round(float(cell.temporal_weight), 4),
                        "top3": [[k, round(float(v), 4)] for k, v in top3],
                    }

            cand_trace: List[Dict[str, Any]] = []
            dec_trace: Optional[Dict[str, Any]] = None
            if snap.decision is not None:
                for h in snap.decision.top_hypotheses:
                    cand_trace.append({
                        "move_uci": h.move_uci,
                        "move_san": h.move_san,
                        "total_score": h.total_score,
                        "score_visual": h.score_visual,
                        "score_temporal": h.score_temporal,
                        "score_geometry": h.score_geometry,
                        "penalty_occlusion": h.penalty_occlusion,
                    })
                dec_trace = {
                    "status": snap.decision.status.value,
                    "reason": snap.decision.rejection_reason,
                    "margin": snap.decision.margin,
                    "uncertain_squares": list(snap.decision.uncertain_squares),
                    "accepted_uci": snap.decision.accepted_hypothesis.move_uci if snap.decision.accepted_hypothesis else None,
                }

            geom_trace: Optional[Dict[str, Any]] = None
            if snap.geometry is not None:
                geom_trace = {
                    "detection_method": snap.geometry.detection_method,
                    "orientation": snap.geometry.orientation.value,
                    "corners": [list(c) for c in snap.geometry.corners],
                    "geometry_quality": snap.geometry.geometry_quality,
                    "quality_metrics": snap.geometry.quality_metrics.model_dump() if snap.geometry.quality_metrics else None,
                    "tracking_metrics": snap.tracking_metrics.model_dump() if snap.tracking_metrics else (
                        snap.geometry.tracking_metrics.model_dump() if snap.geometry.tracking_metrics else None
                    ),
                }

            trace_payload: Dict[str, Any] = {
                "schema_version": "1.0",
                "trigger": snap.trigger,
                "session_id": snap.session_id,
                "frame_id": snap.frame_id,
                "timestamp": round(float(snap.timestamp), 3),
                "fsm_state": snap.fsm_state,
                "board_fen_before": snap.board_fen_before,
                "geometry": geom_trace,
                "hand_detected": bool(snap.hand_detection.is_hand_present) if snap.hand_detection else False,
                "motion_level": round(float(snap.observation.motion_level), 5) if snap.observation else 0.0,
                "files": files_written,
                "squares": squares_trace,
                "candidate_moves": cand_trace,
                "decision": dec_trace,
            }
            if snap.extra_trace:
                trace_payload["extra"] = snap.extra_trace

            trace_path = bundle_dir / "trace.json"
            trace_path.write_text(json.dumps(trace_payload, indent=2), encoding="utf-8")

            with self._lock:
                self._enforce_retention_cap()

            return str(bundle_dir)
        except Exception as exc:
            logger.warning("Failed to write diagnostic bundle %s: %s", bundle_dir, exc)
            return None
