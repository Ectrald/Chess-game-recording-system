"""Unit tests for Phase 4: TemporalBeliefAccumulator, NO_MOVE hypothesis, and PostCommitVerifier."""

from __future__ import annotations

import chess

from src.core.datatypes import (
    CHESS_SQUARES,
    PIECE_CLASSES,
    BoardObservation,
    CellObservation,
    DecisionStatus,
    MoveEvent,
    SquareVisibilityState,
)
from src.reasoning.candidate_generator import board_square_to_piece_class
from src.reasoning.decision_gate import DecisionGate
from src.reasoning.scorer import MoveScorer
from src.reasoning.temporal_fusion import PostCommitVerifier, TemporalBeliefAccumulator


def _make_obs_from_board(
    board: chess.Board,
    frame_id: int = 1,
    timestamp: float = 1.0,
    geom_conf: float = 0.95,
    overrides: dict[str, dict] | None = None,
) -> BoardObservation:
    cells = {}
    for sq in CHESS_SQUARES:
        cls = board_square_to_piece_class(board, chess.parse_square(sq))
        probs = {c: 0.005 for c in PIECE_CLASSES}
        probs[cls] = 0.94
        cell = CellObservation(
            square=sq,
            probabilities=probs,
            predicted_piece=cls,
            confidence=0.94,
            is_occupied=(cls != "empty"),
            visibility_state=SquareVisibilityState.VISIBLE,
            visibility_ratio=1.0,
            temporal_weight=1.0,
        )
        if overrides and sq in overrides:
            cell = cell.model_copy(update=overrides[sq])
        cells[sq] = cell
    return BoardObservation(
        frame_id=frame_id,
        timestamp=timestamp,
        cells=cells,
        motion_detected=False,
        motion_level=0.0,
        hand_present=False,
        geometry_confidence=geom_conf,
    )


def test_temporal_belief_accumulator_preserves_occluded_neq_empty_invariant() -> None:
    board = chess.Board()
    # Frame 1 & 2: clean e2=wP. Frame 3: e2 is occluded by hand and falsely predicted 'empty'!
    obs1 = _make_obs_from_board(board, frame_id=1, timestamp=1.0)
    obs2 = _make_obs_from_board(board, frame_id=2, timestamp=1.1)
    bad_probs = {c: 0.001 for c in PIECE_CLASSES}
    bad_probs["empty"] = 0.988
    obs3 = _make_obs_from_board(
        board,
        frame_id=3,
        timestamp=1.2,
        overrides={
            "e2": {
                "probabilities": bad_probs,
                "predicted_piece": "empty",
                "is_occupied": False,
                "is_occluded": True,
                "visibility_state": SquareVisibilityState.OCCLUDED,
                "temporal_weight": 0.0,
            }
        },
    )

    acc = TemporalBeliefAccumulator(best_k=3)
    fused = acc.fuse([obs1, obs2, obs3])
    assert fused.cells["e2"].predicted_piece == "wP"
    assert fused.cells["e2"].probabilities["wP"] > 0.90


def test_no_move_hypothesis_wins_when_board_unchanged() -> None:
    board = chess.Board()
    obs = _make_obs_from_board(board, frame_id=10, timestamp=2.0)
    scorer = MoveScorer()
    gate = DecisionGate()

    m_e4 = chess.Move.from_uci("e2e4")
    ranked = scorer.rank_candidates(board, [(m_e4, ["e2", "e4"])], obs, include_no_move=True)
    assert ranked[0].move_uci == "0000"
    assert ranked[0].move_san == "NO_MOVE"

    dec = gate.evaluate(ranked, obs)
    assert dec.status == DecisionStatus.NO_CHANGE


def test_post_commit_verifier_triggers_auto_undo_after_three_contradictions() -> None:
    board_before = chess.Board()
    fen_before = board_before.fen()
    board_after = board_before.copy()
    board_after.push_uci("e2e4")
    fen_after = board_after.fen()

    ev = MoveEvent(
        ply=1,
        fen_before=fen_before,
        move_uci="e2e4",
        move_san="e4",
        fen_after=fen_after,
        confidence=0.80,
        timestamp=5.0,
        evidence_frame_id=50,
    )
    verifier = PostCommitVerifier(contradicting_frames_required=3)
    verifier.register_commit(ev, ["e2", "e4"])

    # Feed 3 clean observations showing the board is actually still in board_before
    obs_contradict = _make_obs_from_board(board_before, frame_id=51, timestamp=5.2)
    assert verifier.check_observation(obs_contradict) is False
    assert verifier.check_observation(obs_contradict) is False
    assert verifier.check_observation(obs_contradict) is True
    assert verifier.is_watching is False
