"""Unified ONNX Runtime session factory with heterogeneous CPU/GPU precision routing.

Implements Phase 0 of 13_PERCEPTION_TRACKING_AND_TEMPORAL_DESIGN.md:
- Routes FP16 ONNX models to CUDAExecutionProvider on NVIDIA GPUs (e.g. GTX 1650 Ti 4GB).
- Prevents CPU-oriented dynamic INT8 models (*_int8.onnx) from degrading on CUDA EP.
- Enforces strict VRAM caps (kSameAsRequested + gpu_mem_limit) and graceful CPU fallback.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from src.core.config import RuntimeDeviceConfig

logger = logging.getLogger(__name__)


def _is_dynamic_int8_model(path: Path) -> bool:
    """Heuristic detecting CPU-dynamic quantized INT8 ONNX filenames."""
    return path.stem.lower().endswith("_int8")


def _derive_fp16_candidate(base_path: Path, explicit_fp16_path: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """Finds an FP16 companion ONNX file if present on disk."""
    if explicit_fp16_path is not None:
        explicit = Path(explicit_fp16_path)
        if explicit.is_file():
            return explicit
    stem = base_path.stem
    if stem.lower().endswith("_fp16") and base_path.is_file():
        return base_path
    if stem.lower().endswith("_int8"):
        cand = base_path.with_name(f"{stem[:-5]}_fp16{base_path.suffix}")
        if cand.is_file():
            return cand
    cand2 = base_path.with_name(f"{stem}_fp16{base_path.suffix}")
    if cand2.is_file():
        return cand2
    return None


class ORTSessionFactory:
    """Factory creating configured ONNX Runtime InferenceSession instances."""

    @staticmethod
    def build_cuda_provider_options(device_cfg: RuntimeDeviceConfig) -> Dict[str, Any]:
        """Builds memory-safe CUDAExecutionProvider options suitable for 4GB+ VRAM laptops."""
        return {
            "device_id": int(device_cfg.cuda_device_id),
            "arena_extend_strategy": "kSameAsRequested",
            "gpu_mem_limit": int(device_cfg.gpu_mem_limit_mb) * 1024 * 1024,
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": True,
        }

    @staticmethod
    def resolve_model_and_providers(
        base_model_path: Union[str, Path],
        device_cfg: Optional[RuntimeDeviceConfig] = None,
        fp16_model_path: Optional[Union[str, Path]] = None,
        available_providers: Optional[List[str]] = None,
    ) -> Tuple[Path, List[Union[str, Tuple[str, Dict[str, Any]]]]]:
        """Selects the optimal ONNX file and Execution Providers for current hardware.

        Rules:
        1. If device in ('cuda', 'auto') and CUDAExecutionProvider is available:
           - Prefer FP16 companion model when prefer_fp16_on_cuda=True.
           - If only a CPU dynamic *_int8.onnx exists and allow_int8_on_cuda=False,
             route to CPUExecutionProvider to avoid CUDA dequantization slowdown.
           - Otherwise route to CUDAExecutionProvider (with VRAM limit) + CPU fallback.
        2. Otherwise route directly to CPUExecutionProvider.
        """
        cfg = device_cfg or RuntimeDeviceConfig()
        base_p = Path(base_model_path)

        if available_providers is None:
            try:
                import onnxruntime as ort
                available_providers = list(ort.get_available_providers())
            except Exception:
                available_providers = ["CPUExecutionProvider"]

        want_cuda = cfg.device in ("cuda", "auto") and "CUDAExecutionProvider" in available_providers
        if not want_cuda:
            return base_p, ["CPUExecutionProvider"]

        fp16_cand = _derive_fp16_candidate(base_p, explicit_fp16_path=fp16_model_path)
        if cfg.prefer_fp16_on_cuda and fp16_cand is not None:
            cuda_opts = ORTSessionFactory.build_cuda_provider_options(cfg)
            return fp16_cand, [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]

        if _is_dynamic_int8_model(base_p) and not cfg.allow_int8_on_cuda:
            logger.info(
                "Model %s is CPU-dynamic INT8 and no FP16 companion found; "
                "keeping on CPUExecutionProvider to avoid CUDA dequantization overhead.",
                base_p.name,
            )
            return base_p, ["CPUExecutionProvider"]

        cuda_opts = ORTSessionFactory.build_cuda_provider_options(cfg)
        return base_p, [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]

    @staticmethod
    def create_session(
        base_model_path: Union[str, Path],
        device_cfg: Optional[RuntimeDeviceConfig] = None,
        fp16_model_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[Any, str, Path]:
        """Creates an ONNX Runtime InferenceSession with graceful CPU fallback.

        Returns:
            Tuple of (session, active_provider_name, resolved_model_path).
        """
        import onnxruntime as ort

        cfg = device_cfg or RuntimeDeviceConfig()
        resolved_path, providers = ORTSessionFactory.resolve_model_and_providers(
            base_model_path=base_model_path,
            device_cfg=cfg,
            fp16_model_path=fp16_model_path,
            available_providers=list(ort.get_available_providers()),
        )

        if not resolved_path.is_file():
            raise FileNotFoundError(f"ONNX model file not found: {resolved_path}")

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = int(cfg.cpu_intra_op_threads)

        try:
            session = ort.InferenceSession(str(resolved_path), sess_options, providers=providers)
            active_providers = session.get_providers()
            primary = active_providers[0] if active_providers else "CPUExecutionProvider"
            return session, primary, resolved_path
        except Exception as exc:
            using_cuda = any(
                (p == "CUDAExecutionProvider") or (isinstance(p, tuple) and p[0] == "CUDAExecutionProvider")
                for p in providers
            )
            if using_cuda and cfg.fallback_to_cpu_on_oom:
                fallback_path = Path(base_model_path)
                if not fallback_path.is_file():
                    fallback_path = resolved_path
                logger.warning(
                    "CUDA session creation failed for %s (%s); falling back to CPUExecutionProvider (%s).",
                    resolved_path,
                    exc,
                    fallback_path,
                )
                session = ort.InferenceSession(
                    str(fallback_path),
                    sess_options,
                    providers=["CPUExecutionProvider"],
                )
                return session, "CPUExecutionProvider", fallback_path
            raise

    @staticmethod
    def get_runtime_summary() -> Dict[str, Any]:
        """Returns diagnostics on available ONNX Runtime execution providers."""
        try:
            import onnxruntime as ort
            providers = list(ort.get_available_providers())
            return {
                "onnxruntime_version": getattr(ort, "__version__", "unknown"),
                "available_providers": providers,
                "cuda_available": "CUDAExecutionProvider" in providers,
            }
        except Exception as exc:
            return {
                "onnxruntime_version": None,
                "available_providers": [],
                "cuda_available": False,
                "error": str(exc),
            }
