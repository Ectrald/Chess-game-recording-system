"""Benchmark harness and metric evaluation module for chess game recording.

Compares detected MoveEvent streams against ground-truth PGN records,
calculating Move Accuracy (%), FEN distances, first error ply, and latencies.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import chess
import chess.pgn
from pydantic import BaseModel, Field

from src.core.datatypes import MoveEvent


def compute_fen_distance(fen_a: str, fen_b: str) -> int:
    """Computes square-by-square difference between two FEN positions.
    
    Returns the count of squares (0..64) where pieces or empty states differ.
    """
    board_a = chess.Board(fen_a)
    board_b = chess.Board(fen_b)
    diff_count = 0
    for sq in chess.SQUARES:
        if board_a.piece_at(sq) != board_b.piece_at(sq):
            diff_count += 1
    return diff_count


class BenchmarkResult(BaseModel):
    """Detailed evaluation metrics comparing predicted moves against ground truth."""
    total_plies: int = Field(ge=0, description="Total half-moves in ground truth game")
    predicted_plies: int = Field(ge=0, description="Total half-moves produced by recorder")
    matched_plies: int = Field(ge=0, description="Number of correctly identified moves")
    move_accuracy: float = Field(ge=0.0, le=100.0, description="Accuracy percentage of moves")
    first_error_ply: Optional[int] = Field(
        default=None,
        description="First ply where predicted move differed from ground truth",
    )
    fen_distances: List[int] = Field(
        default_factory=list,
        description="FEN distance (number of mismatched squares) at each matched ply",
    )
    mean_fen_distance: float = Field(
        default=0.0,
        ge=0.0,
        description="Average FEN difference across all evaluated plies",
    )
    mean_latency_sec: float = Field(
        default=0.0,
        ge=0.0,
        description="Average latency in seconds between move event and ground truth",
    )
    game_headers: Dict[str, str] = Field(
        default_factory=dict,
        description="PGN header metadata (Event, Site, White, Black, Result)",
    )

    def to_markdown_report(self) -> str:
        """Formats the evaluation result into a standardized Markdown report."""
        status = "PASSED" if self.move_accuracy >= 95.0 else "FAILED"
        lines = [
            f"# Benchmark Evaluation Report: {status}",
            "",
            f"- **Event:** {self.game_headers.get('Event', 'N/A')}",
            f"- **Players:** {self.game_headers.get('White', 'N/A')} vs {self.game_headers.get('Black', 'N/A')}",
            f"- **Result:** {self.game_headers.get('Result', '*')}",
            "",
            "## Summary Metrics",
            f"| Metric | Value | Target |",
            f"| :--- | :--- | :--- |",
            f"| **Move Accuracy** | `{self.move_accuracy:.2f}%` | $\\ge 95.0\\%$ |",
            f"| **Matched Plies** | `{self.matched_plies} / {self.total_plies}` | `{self.total_plies}` |",
            f"| **First Error Ply** | `{self.first_error_ply if self.first_error_ply is not None else 'None'}` | `None` |",
            f"| **Mean FEN Distance** | `{self.mean_fen_distance:.3f}` | `0.000` |",
            f"| **Mean Latency** | `{self.mean_latency_sec:.3f} s` | $\\le 1.5$ s |",
            "",
        ]
        return "\n".join(lines)


class BenchmarkGroundTruth:
    """Represents reference moves and FEN positions from an official PGN."""

    def __init__(self, pgn_content_or_path: Union[str, Path]) -> None:
        self.game = self._load_game(pgn_content_or_path)
        self.headers: Dict[str, str] = dict(self.game.headers)
        self.moves: List[chess.Move] = list(self.game.mainline_moves())
        self.fens_after: List[str] = []
        self.sans: List[str] = []
        self.ucis: List[str] = []

        board = self.game.board()
        for m in self.moves:
            self.sans.append(board.san(m))
            self.ucis.append(m.uci())
            board.push(m)
            self.fens_after.append(board.fen())

    @staticmethod
    def _load_game(source: Union[str, Path]) -> chess.pgn.Game:
        if isinstance(source, Path) or (isinstance(source, str) and not ("\n" in source or "[" in source)):
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(f"PGN file not found: {path.resolve()}")
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
        else:
            content = source

        game = chess.pgn.read_game(io.StringIO(content))
        if game is None:
            raise ValueError("Failed to parse valid chess game from PGN content")
        return game

    @property
    def total_plies(self) -> int:
        return len(self.moves)


class BenchmarkEvaluator:
    """Evaluates predicted move sequences against ground truth."""

    def __init__(self, ground_truth: Union[BenchmarkGroundTruth, str, Path]) -> None:
        if isinstance(ground_truth, BenchmarkGroundTruth):
            self.gt = ground_truth
        else:
            self.gt = BenchmarkGroundTruth(ground_truth)

    def evaluate(
        self,
        predicted_moves: List[MoveEvent],
        ground_truth_timestamps: Optional[List[float]] = None,
    ) -> BenchmarkResult:
        """Evaluates predicted move events.
        
        Args:
            predicted_moves: Chronological list of MoveEvent instances.
            ground_truth_timestamps: Optional list of timestamps when each ply occurred.
            
        Returns:
            BenchmarkResult with accuracy %, first error, FEN distances, latency.
        """
        matched_plies = 0
        first_error_ply: Optional[int] = None
        fen_distances: List[int] = []
        latencies: List[float] = []

        eval_length = min(len(predicted_moves), self.gt.total_plies)

        for i in range(eval_length):
            pred = predicted_moves[i]
            expected_uci = self.gt.ucis[i]
            expected_fen = self.gt.fens_after[i]

            fen_dist = compute_fen_distance(pred.fen_after, expected_fen)
            fen_distances.append(fen_dist)

            if pred.move_uci == expected_uci and fen_dist == 0:
                matched_plies += 1
            else:
                if first_error_ply is None:
                    first_error_ply = i + 1  # 1-indexed ply

            if ground_truth_timestamps and i < len(ground_truth_timestamps):
                latency = max(0.0, pred.timestamp - ground_truth_timestamps[i])
                latencies.append(latency)

        if first_error_ply is None and len(predicted_moves) < self.gt.total_plies:
            first_error_ply = len(predicted_moves) + 1

        accuracy = (matched_plies / float(self.gt.total_plies) * 100.0) if self.gt.total_plies > 0 else 0.0
        mean_fen = (sum(fen_distances) / float(len(fen_distances))) if fen_distances else 0.0
        mean_lat = (sum(latencies) / float(len(latencies))) if latencies else 0.0

        return BenchmarkResult(
            total_plies=self.gt.total_plies,
            predicted_plies=len(predicted_moves),
            matched_plies=matched_plies,
            move_accuracy=accuracy,
            first_error_ply=first_error_ply,
            fen_distances=fen_distances,
            mean_fen_distance=mean_fen,
            mean_latency_sec=mean_lat,
            game_headers=self.gt.headers,
        )


class AlignmentErrorWindow(BaseModel):
    """Pinpoints a ground-truth mismatch or missed move to a video timestamp interval."""
    ply: int = Field(ge=1)
    expected_san: str
    expected_uci: str
    predicted_san: Optional[str] = None
    predicted_uci: Optional[str] = None
    error_kind: str = Field(description="'mismatch' | 'missed' | 'extra'")
    video_window_start_sec: float = Field(ge=0.0)
    video_window_end_sec: Optional[float] = Field(default=None, ge=0.0)


class ExtendedBenchmarkMetrics(BaseModel):
    """Extended acceptance & diagnostic metrics for real long-form benchmark videos."""
    total_gt_plies: int = Field(ge=0)
    predicted_plies: int = Field(ge=0)
    matched_plies: int = Field(ge=0)
    move_accuracy_pct: float = Field(ge=0.0, le=100.0)
    false_commits: int = Field(default=0, ge=0)
    missed_moves: int = Field(default=0, ge=0)
    first_error_ply: Optional[int] = None
    final_fen_exact_match: bool = False
    error_windows: List[AlignmentErrorWindow] = Field(default_factory=list)


class GroundTruthTimelineAligner:
    """Aligns predicted MoveEvents with timestamps against a ground-truth PGN to isolate error intervals."""

    def __init__(self, ground_truth: Union[BenchmarkGroundTruth, str, Path]) -> None:
        self.gt = ground_truth if isinstance(ground_truth, BenchmarkGroundTruth) else BenchmarkGroundTruth(ground_truth)

    def align(
        self,
        predicted_moves: List[MoveEvent],
        video_duration_sec: Optional[float] = None,
    ) -> ExtendedBenchmarkMetrics:
        matched = 0
        false_commits = 0
        first_err: Optional[int] = None
        windows: List[AlignmentErrorWindow] = []

        n_gt = self.gt.total_plies
        n_pred = len(predicted_moves)
        n_common = min(n_gt, n_pred)

        for i in range(n_common):
            pred = predicted_moves[i]
            exp_uci = self.gt.ucis[i]
            exp_san = self.gt.sans[i]
            exp_fen = self.gt.fens_after[i]
            fen_ok = compute_fen_distance(pred.fen_after, exp_fen) == 0

            if pred.move_uci == exp_uci and fen_ok:
                matched += 1
            else:
                false_commits += 1
                if first_err is None:
                    first_err = i + 1
                t_prev = (
                    (predicted_moves[i - 1].move_end_sec or predicted_moves[i - 1].timestamp)
                    if i > 0
                    else 0.0
                )
                t_cur = pred.move_end_sec if pred.move_end_sec is not None else pred.timestamp
                windows.append(
                    AlignmentErrorWindow(
                        ply=i + 1,
                        expected_san=exp_san,
                        expected_uci=exp_uci,
                        predicted_san=pred.move_san,
                        predicted_uci=pred.move_uci,
                        error_kind="mismatch",
                        video_window_start_sec=round(max(0.0, float(t_prev)), 2),
                        video_window_end_sec=round(max(float(t_prev), float(t_cur)), 2),
                    )
                )

        missed = max(0, n_gt - n_pred)
        if missed > 0:
            if first_err is None:
                first_err = n_pred + 1
            t_last = (
                (predicted_moves[-1].move_end_sec or predicted_moves[-1].timestamp)
                if predicted_moves
                else 0.0
            )
            for j in range(n_pred, n_gt):
                windows.append(
                    AlignmentErrorWindow(
                        ply=j + 1,
                        expected_san=self.gt.sans[j],
                        expected_uci=self.gt.ucis[j],
                        error_kind="missed",
                        video_window_start_sec=round(max(0.0, float(t_last)), 2),
                        video_window_end_sec=round(float(video_duration_sec), 2) if video_duration_sec is not None else None,
                    )
                )

        if n_pred > n_gt:
            false_commits += n_pred - n_gt
            for k in range(n_gt, n_pred):
                pred = predicted_moves[k]
                t_start = pred.move_start_sec if pred.move_start_sec is not None else pred.timestamp
                t_end = pred.move_end_sec if pred.move_end_sec is not None else pred.timestamp
                windows.append(
                    AlignmentErrorWindow(
                        ply=k + 1,
                        expected_san="-",
                        expected_uci="-",
                        predicted_san=pred.move_san,
                        predicted_uci=pred.move_uci,
                        error_kind="extra",
                        video_window_start_sec=round(max(0.0, float(t_start)), 2),
                        video_window_end_sec=round(max(float(t_start), float(t_end)), 2),
                    )
                )

        acc = (100.0 * matched / float(n_gt)) if n_gt > 0 else 0.0
        final_ok = bool(
            n_gt > 0
            and n_pred == n_gt
            and predicted_moves[-1].fen_after == self.gt.fens_after[-1]
        )
        return ExtendedBenchmarkMetrics(
            total_gt_plies=n_gt,
            predicted_plies=n_pred,
            matched_plies=matched,
            move_accuracy_pct=round(acc, 2),
            false_commits=false_commits,
            missed_moves=missed,
            first_error_ply=first_err,
            final_fen_exact_match=final_ok,
            error_windows=windows,
        )
