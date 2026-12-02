"""Multi-frame temporal belief fusion and post-commit Auto-Undo verification.

Implements Block 3 of 13_PERCEPTION_TRACKING_AND_TEMPORAL_DESIGN.md:
- TemporalBeliefAccumulator: Best-K frame selection + weighted log-probability fusion
  strictly preserving the invariant OCCLUDED != EMPTY (zero weight for occluded/out-of-frame cells).
- PostCommitVerifier: Watches clean post-commit frames and triggers audited Auto-Undo
  when >= N consecutive clean frames strongly contradict the committed move and match fen_before.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import Dict, List, Optional, Sequence
import chess

from src.core.datatypes import (
    CHESS_SQUARES,
    PIECE_CLASSES,
    BoardObservation,
    CellObservation,
    MoveEvent,
    SquareVisibilityState,
)
from src.reasoning.candidate_generator import board_square_to_piece_class

logger = logging.getLogger(__name__)


def _frame_quality_score(obs: BoardObservation) -> float:
    """Computes scalar frame quality weight in [0, 1] for Best-K selection."""
    g = max(0.0, min(1.0, float(obs.geometry_confidence)))
    m = max(0.0, min(1.0, 1.0 - float(obs.motion_level) * 5.0))
    occ_cnt = sum(
        1
        for c in obs.cells.values()
        if c.is_occluded or c.visibility_state in (SquareVisibilityState.OCCLUDED, SquareVisibilityState.OUT_OF_FRAME)
    )
    vis_frac = max(0.0, 1.0 - occ_cnt / 64.0)
    return g * m * vis_frac


class TemporalBeliefAccumulator:
    """Fuses K calm BoardObservations using Best-K selection and weighted log-likelihood pooling."""

    def __init__(self, best_k: int = 5, eps: float = 1e-4) -> None:
        self.best_k = max(1, int(best_k))
        self.eps = float(eps)

    def select_best_k(self, observations: Sequence[BoardObservation]) -> List[BoardObservation]:
        """Selects up to best_k highest-quality observations, preserving chronological order."""
        if len(observations) <= self.best_k:
            return list(observations)
        scored = [(idx, _frame_quality_score(obs), obs) for idx, obs in enumerate(observations)]
        scored.sort(key=lambda item: item[1], reverse=True)
        top = sorted(scored[: self.best_k], key=lambda item: item[0])
        return [item[2] for item in top]

    def fuse(self, observations: Sequence[BoardObservation]) -> BoardObservation:
        """Fuses multiple BoardObservations into one consensus BoardObservation.

        Enforces OCCLUDED != EMPTY: any square marked OCCLUDED, OUT_OF_FRAME, UNKNOWN,
        or having temporal_weight <= 0 is excluded from probability pooling so occluded
        frames never bias a square toward 'empty'.
        """
        if not observations:
            raise ValueError("TemporalBeliefAccumulator.fuse requires at least one observation")
        if len(observations) == 1:
            return observations[0]

        selected = self.select_best_k(observations)
        frame_weights = [max(0.05, _frame_quality_score(obs)) for obs in selected]
        latest = selected[-1]

        fused_cells: Dict[str, CellObservation] = {}
        for sq in CHESS_SQUARES:
            log_accum: Dict[str, float] = {cls: 0.0 for cls in PIECE_CLASSES}
            total_w = 0.0
            vis_ratios: List[float] = []
            occ_ratios: List[float] = []
            motions: List[float] = []

            for obs, fw in zip(selected, frame_weights):
                cell = obs.cells.get(sq)
                if cell is None:
                    continue
                vis_ratios.append(float(cell.visibility_ratio))
                occ_ratios.append(float(cell.occlusion_ratio))
                motions.append(float(cell.motion_level))

                # Invariant: OCCLUDED / OUT_OF_FRAME / UNKNOWN never contribute to piece distribution
                if (
                    cell.is_occluded
                    or cell.visibility_state
                    in (
                        SquareVisibilityState.OCCLUDED,
                        SquareVisibilityState.OUT_OF_FRAME,
                        SquareVisibilityState.UNKNOWN,
                    )
                    or float(cell.temporal_weight) <= 0.0
                ):
                    continue

                w = fw * float(cell.temporal_weight)
                total_w += w
                for cls in PIECE_CLASSES:
                    p = max(self.eps, min(1.0, float(cell.probabilities.get(cls, self.eps))))
                    log_accum[cls] += w * math.log(p)

            last_cell = latest.cells[sq]
            if total_w <= 0.0:
                # All K frames had this square occluded/out-of-frame -> keep last cell & mark non-visible
                fused_cells[sq] = last_cell.model_copy(
                    update={
                        "temporal_weight": 0.0,
                        "visibility_ratio": float(sum(vis_ratios) / len(vis_ratios)) if vis_ratios else 0.0,
                        "occlusion_ratio": float(sum(occ_ratios) / len(occ_ratios)) if occ_ratios else 1.0,
                    }
                )
                continue

            # Softmax over weighted average log-probabilities
            avg_logs = {cls: log_accum[cls] / total_w for cls in PIECE_CLASSES}
            max_log = max(avg_logs.values())
            exps = {cls: math.exp(val - max_log) for cls, val in avg_logs.items()}
            z = sum(exps.values()) or 1.0
            probs = {cls: round(val / z, 6) for cls, val in exps.items()}

            best_cls = max(probs, key=probs.get)
            best_conf = float(probs[best_cls])
            avg_vis = float(sum(vis_ratios) / len(vis_ratios)) if vis_ratios else 1.0
            avg_occ = float(sum(occ_ratios) / len(occ_ratios)) if occ_ratios else 0.0
            avg_mot = float(sum(motions) / len(motions)) if motions else 0.0

            vis_state = (
                SquareVisibilityState.VISIBLE
                if avg_vis >= 0.85
                else (SquareVisibilityState.PARTIAL if avg_vis >= 0.35 else SquareVisibilityState.OUT_OF_FRAME)
            )
            fused_cells[sq] = CellObservation(
                square=sq,
                probabilities=probs,
                predicted_piece=best_cls,
                confidence=max(0.0, min(1.0, best_conf)),
                is_occupied=(best_cls != "empty"),
                is_occluded=False,
                occlusion_ratio=max(0.0, min(1.0, avg_occ)),
                motion_level=max(0.0, avg_mot),
                visibility_state=vis_state,
                visibility_ratio=max(0.0, min(1.0, avg_vis)),
                temporal_weight=1.0 if vis_state == SquareVisibilityState.VISIBLE else 0.5,
            )

        avg_geom = float(sum(obs.geometry_confidence for obs in selected) / len(selected))
        avg_motion = float(sum(obs.motion_level for obs in selected) / len(selected))
        truncated = sorted(
            sq
            for sq, c in fused_cells.items()
            if c.visibility_state in (SquareVisibilityState.OUT_OF_FRAME, SquareVisibilityState.PARTIAL)
        )
        return latest.model_copy(
            update={
                "cells": fused_cells,
                "geometry_confidence": max(0.0, min(1.0, avg_geom)),
                "motion_level": max(0.0, avg_motion),
                "truncated_squares": truncated,
            }
        )


@dataclass
class _PendingCommitWatch:
    event: MoveEvent
    affected_squares: List[str]
    board_before: chess.Board
    board_after: chess.Board
    contradiction_streak: int = 0
    frames_watched: int = 0


class PostCommitVerifier:
    """Monitors clean post-commit frames and triggers Auto-Undo if the move was a false commit."""

    def __init__(
        self,
        contradicting_frames_required: int = 3,
        watch_window_frames: int = 20,
        min_contradiction_margin: float = 0.25,
        min_geometry_confidence: float = 0.65,
    ) -> None:
        self.contradicting_frames_required = max(1, int(contradicting_frames_required))
        self.watch_window_frames = max(self.contradicting_frames_required, int(watch_window_frames))
        self.min_contradiction_margin = float(min_contradiction_margin)
        self.min_geometry_confidence = float(min_geometry_confidence)
        self._watch: Optional[_PendingCommitWatch] = None

    def register_commit(self, event: MoveEvent, affected_squares: Sequence[str]) -> None:
        """Starts monitoring a newly committed move for post-commit visual contradiction."""
        self._watch = _PendingCommitWatch(
            event=event,
            affected_squares=list(affected_squares),
            board_before=chess.Board(event.fen_before),
            board_after=chess.Board(event.fen_after),
        )

    def clear(self) -> None:
        self._watch = None

    @property
    def is_watching(self) -> bool:
        return self._watch is not None

    def check_observation(self, observation: BoardObservation) -> bool:
        """Evaluates one clean STABLE observation. Returns True if Auto-Undo should trigger."""
        if self._watch is None:
            return False

        # Ignore noisy/occluded/moving frames during watch
        if (
            observation.hand_present
            or observation.motion_detected
            or observation.geometry_confidence < self.min_geometry_confidence
        ):
            return False

        w = self._watch
        w.frames_watched += 1
        if w.frames_watched > self.watch_window_frames:
            self._watch = None
            return False

        before_scores: List[float] = []
        after_scores: List[float] = []
        for sq in w.affected_squares:
            cell = observation.cells.get(sq)
            if cell is None or cell.is_occluded or cell.visibility_state != SquareVisibilityState.VISIBLE:
                return False
            sq_idx = chess.parse_square(sq)
            cls_before = board_square_to_piece_class(w.board_before, sq_idx)
            cls_after = board_square_to_piece_class(w.board_after, sq_idx)
            before_scores.append(float(cell.probabilities.get(cls_before, 0.0)))
            after_scores.append(float(cell.probabilities.get(cls_after, 0.0)))

        if not before_scores:
            return False

        mean_before = sum(before_scores) / len(before_scores)
        mean_after = sum(after_scores) / len(after_scores)
        if (mean_before - mean_after) >= self.min_contradiction_margin and mean_before >= 0.60:
            w.contradiction_streak += 1
            if w.contradiction_streak >= self.contradicting_frames_required:
                logger.warning(
                    "PostCommitVerifier triggered Auto-Undo for ply=%d (%s): before=%.2f vs after=%.2f over %d frames",
                    w.event.ply,
                    w.event.move_san,
                    mean_before,
                    mean_after,
                    w.contradiction_streak,
                )
                self._watch = None
                return True
        else:
            w.contradiction_streak = 0
        return False
