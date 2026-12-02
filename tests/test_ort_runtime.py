"""Unit tests for Phase 0 heterogeneous CPU/GPU ONNX Runtime session factory."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.core.config import RuntimeDeviceConfig, load_config
from src.ml.ort_runtime import ORTSessionFactory


class TestORTSessionFactoryRouting:
    def test_cpu_mode_forces_cpu_provider(self, tmp_path: Path):
        int8_p = tmp_path / "chessq_vit_int8.onnx"
        fp16_p = tmp_path / "chessq_vit_fp16.onnx"
        int8_p.write_bytes(b"fake")
        fp16_p.write_bytes(b"fake")

        cfg = RuntimeDeviceConfig(device="cpu")
        resolved, providers = ORTSessionFactory.resolve_model_and_providers(
            base_model_path=int8_p,
            device_cfg=cfg,
            fp16_model_path=fp16_p,
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert resolved == int8_p
        assert providers == ["CPUExecutionProvider"]

    def test_cuda_auto_routes_to_fp16_with_vram_limit(self, tmp_path: Path):
        int8_p = tmp_path / "chessq_vit_int8.onnx"
        fp16_p = tmp_path / "chessq_vit_fp16.onnx"
        int8_p.write_bytes(b"fake")
        fp16_p.write_bytes(b"fake")

        cfg = RuntimeDeviceConfig(device="auto", gpu_mem_limit_mb=2400, cuda_device_id=0)
        resolved, providers = ORTSessionFactory.resolve_model_and_providers(
            base_model_path=int8_p,
            device_cfg=cfg,
            fp16_model_path=fp16_p,
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert resolved == fp16_p
        assert isinstance(providers[0], tuple)
        assert providers[0][0] == "CUDAExecutionProvider"
        cuda_opts = providers[0][1]
        assert cuda_opts["arena_extend_strategy"] == "kSameAsRequested"
        assert cuda_opts["gpu_mem_limit"] == 2400 * 1024 * 1024
        assert cuda_opts["cudnn_conv_algo_search"] == "HEURISTIC"
        assert providers[1] == "CPUExecutionProvider"

    def test_dynamic_int8_stays_on_cpu_when_no_fp16_companion(self, tmp_path: Path):
        int8_p = tmp_path / "dinov2_small_int8.onnx"
        int8_p.write_bytes(b"fake")

        cfg = RuntimeDeviceConfig(device="auto", allow_int8_on_cuda=False)
        resolved, providers = ORTSessionFactory.resolve_model_and_providers(
            base_model_path=int8_p,
            device_cfg=cfg,
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert resolved == int8_p
        assert providers == ["CPUExecutionProvider"]

    def test_fp32_model_routes_to_cuda_when_available(self, tmp_path: Path):
        fp32_p = tmp_path / "piece_classifier.onnx"
        fp32_p.write_bytes(b"fake")

        cfg = RuntimeDeviceConfig(device="cuda")
        resolved, providers = ORTSessionFactory.resolve_model_and_providers(
            base_model_path=fp32_p,
            device_cfg=cfg,
            available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        assert resolved == fp32_p
        assert providers[0][0] == "CUDAExecutionProvider"

    def test_cuda_oom_falls_back_to_cpu_gracefully(self, tmp_path: Path):
        import sys
        import types

        int8_p = tmp_path / "chessq_vit_int8.onnx"
        fp16_p = tmp_path / "chessq_vit_fp16.onnx"
        int8_p.write_bytes(b"fake")
        fp16_p.write_bytes(b"fake")

        mock_cpu_sess = MagicMock()
        mock_cpu_sess.get_providers.return_value = ["CPUExecutionProvider"]

        call_count = {"n": 0}

        def fake_inference_session(model_str, sess_options, providers):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("CUDA out of memory")
            return mock_cpu_sess

        fake_ort = types.SimpleNamespace(
            get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            InferenceSession=fake_inference_session,
            SessionOptions=MagicMock,
            GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=99),
        )

        with patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            cfg = RuntimeDeviceConfig(device="cuda", fallback_to_cpu_on_oom=True)
            sess, provider, path = ORTSessionFactory.create_session(int8_p, device_cfg=cfg, fp16_model_path=fp16_p)
            assert sess is mock_cpu_sess
            assert provider == "CPUExecutionProvider"
            assert path == int8_p
            assert call_count["n"] == 2

    def test_env_chess_device_override(self, monkeypatch):
        monkeypatch.setenv("CHESS_DEVICE", "cuda")
        cfg = load_config()
        assert cfg.piece_classifier.runtime.device == "cuda"
        assert cfg.piece_classifier.device == "cuda"

    def test_runtime_summary_structure(self):
        summary = ORTSessionFactory.get_runtime_summary()
        assert "available_providers" in summary
        assert "cuda_available" in summary
