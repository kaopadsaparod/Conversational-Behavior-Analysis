"""Tests for cross-platform CUDA acceleration, CPU fallbacks, bf16 NLI batching, and MCP cold-start."""

from __future__ import annotations

import json
import logging
import multiprocessing
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any, List, Tuple

import pytest

from dce.extractors.audio_dsp import (
    _WHISPER_MODEL_CACHE,
    clear_whisper_model_cache,
    resolve_asr_backend,
    transcribe_audio,
)
from dce.mcp_server import MCP_TOOLS
from dce.reasoning.claims_ledger import NLIPreFilter
from dce.schemas import ASRResult, HardwareConfig


def test_hardware_config_and_mcp_schema_defaults() -> None:
    """HardwareConfig and MCP_TOOLS default to asr_device='auto' with cpu/cuda/auto enum."""
    cfg = HardwareConfig()
    assert cfg.asr_device == "auto"

    ingest_tool = next(t for t in MCP_TOOLS if t["name"] == "dce_ingest_media")
    asr_prop = ingest_tool["inputSchema"]["properties"]["asr_device"]
    assert asr_prop["default"] == "auto"
    assert asr_prop["enum"] == ["auto", "cpu", "cuda"]


def test_resolve_asr_backend_cpu_and_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU-only simulation: 'auto' falls back cleanly to ('cpu', 'int8'); 'cpu' always returns ('cpu', 'int8')."""
    fake_ct2 = types.ModuleType("ctranslate2")
    fake_ct2.get_cuda_device_count = lambda: 0  # type: ignore[attr-defined]
    fake_ct2.get_supported_compute_types = lambda dev: {"int8", "float32"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)

    assert resolve_asr_backend("cpu") == ("cpu", "int8")
    assert resolve_asr_backend("auto") == ("cpu", "int8")

    # Simulate ctranslate2 missing completely
    monkeypatch.delitem(sys.modules, "ctranslate2", raising=False)
    real_import = __builtins__["__import__"] if isinstance(__builtins__, dict) else __builtins__.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "ctranslate2":
            raise ImportError("no ctranslate2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)
    assert resolve_asr_backend("auto") == ("cpu", "int8")


def test_resolve_asr_backend_cuda_compute_type_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA backend selects float16 -> int8_float16 -> int8 -> float32 in priority order."""
    supported_sets = [
        ({"float32", "int8", "int8_float16", "float16"}, ("cuda", "float16")),
        ({"float32", "int8", "int8_float16"}, ("cuda", "int8_float16")),
        ({"float32", "int8"}, ("cuda", "int8")),
        ({"float32"}, ("cuda", "float32")),
    ]
    for supported, expected in supported_sets:
        fake_ct2 = types.ModuleType("ctranslate2")
        fake_ct2.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]
        fake_ct2.get_supported_compute_types = lambda dev, s=supported: set(s)  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)

        assert resolve_asr_backend("auto") == expected
        assert resolve_asr_backend("cuda") == expected
        assert resolve_asr_backend("cpu") == ("cpu", "int8")


def test_resolve_asr_backend_worker_pool_vram_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Multiprocessing worker pools must never load CUDA ASR models under 'auto'."""
    fake_ct2 = types.ModuleType("ctranslate2")
    fake_ct2.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]
    fake_ct2.get_supported_compute_types = lambda dev: {"float16", "float32"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)
    monkeypatch.setattr(
        multiprocessing,
        "current_process",
        lambda: types.SimpleNamespace(name="SpawnPoolWorker-1"),
    )

    assert resolve_asr_backend("auto") == ("cpu", "int8")


def test_transcribe_audio_missing_dll_runtime_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """When 'auto' resolves to CUDA and raises RuntimeError (missing DLL), evict cache, warn once, and complete on CPU int8."""
    clear_whisper_model_cache()
    fake_ct2 = types.ModuleType("ctranslate2")
    fake_ct2.get_cuda_device_count = lambda: 1  # type: ignore[attr-defined]
    fake_ct2.get_supported_compute_types = lambda dev: {"float16", "int8"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)

    init_attempts: List[Tuple[str, str]] = []

    class FakeWord:
        def __init__(self, word: str, start: float, end: float, probability: float) -> None:
            self.word = word
            self.start = start
            self.end = end
            self.probability = probability

    class FakeSegment:
        def __init__(self, text: str) -> None:
            self.text = text
            self.no_speech_prob = 0.05
            self.avg_logprob = -0.1
            self.compression_ratio = 1.0
            self.words = [FakeWord(" hello", 0.0, 0.4, 0.95)]

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str = "cpu", compute_type: str = "int8") -> None:
            init_attempts.append((device, compute_type))
            if device == "cuda":
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")

        def transcribe(self, audio: Any, **kwargs: Any):
            return [FakeSegment("hello")], types.SimpleNamespace(language="en")

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    with caplog.at_level(logging.WARNING, logger="dce.extractors.audio_dsp"):
        res1 = transcribe_audio([0.1] * 1600, device="auto")
        res2 = transcribe_audio([0.1] * 1600, device="auto")

    assert isinstance(res1, ASRResult)
    assert res1.text == "hello"
    assert res2.text == "hello"
    # CUDA cache entry was evicted; CPU entry was cached
    assert ("small.en", "cuda", "float16", FakeWhisperModel) not in _WHISPER_MODEL_CACHE
    assert ("small.en", "cpu", "int8", FakeWhisperModel) in _WHISPER_MODEL_CACHE
    assert init_attempts.count(("cuda", "float16")) == 1
    assert init_attempts.count(("cpu", "int8")) == 1
    fallback_warnings = [r for r in caplog.records if "falling back to ('cpu', 'int8')" in r.message]
    assert len(fallback_warnings) == 1


def test_nli_device_resolution_and_bf16_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    """NLIPreFilter resolves 'auto' safely, guards worker pools, and gates bf16 on is_bf16_supported()."""
    import torch

    # 1. CPU-only
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    nli_cpu = NLIPreFilter(device="auto", use_hf_model=False)
    assert nli_cpu._resolve_device(torch) == "cpu"

    # 2. CUDA available in MainProcess
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        multiprocessing,
        "current_process",
        lambda: types.SimpleNamespace(name="MainProcess"),
    )
    nli_gpu = NLIPreFilter(device="auto", use_hf_model=False)
    assert nli_gpu._resolve_device(torch) == "cuda"

    # 3. Worker pool forces CPU (8GB VRAM guard)
    monkeypatch.setattr(
        multiprocessing,
        "current_process",
        lambda: types.SimpleNamespace(name="SpawnPoolWorker-1"),
    )
    assert nli_gpu._resolve_device(torch) == "cpu"

    # 4. bf16 gating: enabled ONLY when torch.cuda.is_bf16_supported() is True
    monkeypatch.setattr(
        multiprocessing,
        "current_process",
        lambda: types.SimpleNamespace(name="MainProcess"),
    )

    class FakeTokenizer:
        def __call__(self, p_list: Any, h_list: Any, **kwargs: Any):
            n = len(p_list) if isinstance(p_list, list) else 1
            return {"input_ids": torch.ones((n, 4), dtype=torch.long)}

    class FakeModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(
                label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
                id2label={},
            )

        def to(self, dev: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

        def __call__(self, **inputs: Any):
            bs = int(inputs["input_ids"].shape[0])
            return types.SimpleNamespace(logits=torch.tensor([[1.0, 0.0, 0.0]] * bs, dtype=torch.float32))

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: FakeTokenizer())  # type: ignore[attr-defined]
    fake_transformers.AutoModelForSequenceClassification = types.SimpleNamespace(from_pretrained=lambda name: FakeModel())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    orig_tensor_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, dev, *a, **kw: self if str(dev) == "cuda" else orig_tensor_to(self, dev, *a, **kw),
    )

    autocast_calls: List[Tuple[str, Any]] = []

    class FakeAutocast:
        def __init__(self, device_type: str, dtype: Any = None) -> None:
            autocast_calls.append((device_type, dtype))

        def __enter__(self) -> "FakeAutocast":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(torch.amp, "autocast", FakeAutocast)

    # bf16 unsupported -> _use_bf16=False, no autocast
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    nli_no_bf16 = NLIPreFilter(device="auto", use_hf_model=True)
    assert nli_no_bf16._ensure_hf_model() is True
    assert nli_no_bf16._device == "cuda"
    assert nli_no_bf16._use_bf16 is False
    nli_no_bf16.predict_scores_batch([("a", "b")])
    assert autocast_calls == []

    # bf16 supported -> _use_bf16=True, autocast("cuda", dtype=torch.bfloat16) used
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    nli_bf16 = NLIPreFilter(device="auto", use_hf_model=True)
    assert nli_bf16._ensure_hf_model() is True
    assert nli_bf16._device == "cuda"
    assert nli_bf16._use_bf16 is True
    nli_bf16.predict_scores_batch([("a", "b")])
    assert autocast_calls == [("cuda", torch.bfloat16)]


def test_nli_batch_parity_and_oom_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """predict_scores_batch matches single-pair inference and handles CUDA OOM half-batch + CPU fallback."""
    import torch

    # Heuristic parity
    nli_heur = NLIPreFilter(use_hf_model=False)
    pairs = [
        ("I went to Paris.", "I never went to Paris."),
        ("The meeting is at 9am.", "The meeting is at 10am."),
        ("I like coffee.", "I like coffee."),
    ]
    batch_heur = nli_heur.predict_scores_batch(pairs, batch_size=2)
    single_heur = [nli_heur.predict_scores(p, h) for p, h in pairs]
    assert batch_heur == single_heur
    assert nli_heur.predict_scores_batch([]) == []

    # Mocked HF model: verify parity + OOM half-batch -> CPU fallback
    class FakeTokenizer:
        def __call__(self, p_list: Any, h_list: Any, **kwargs: Any):
            n = len(p_list) if isinstance(p_list, list) else 1
            return {"input_ids": torch.ones((n, 4), dtype=torch.long)}

    class FakeModel:
        def __init__(self) -> None:
            self.device = "cuda"
            self.seen_batch_sizes: List[Tuple[str, int]] = []

        def to(self, dev: str) -> "FakeModel":
            self.device = dev
            return self

        def eval(self) -> "FakeModel":
            return self

        def __call__(self, **inputs: Any):
            bs = int(inputs["input_ids"].shape[0])
            self.seen_batch_sizes.append((self.device, bs))
            if self.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            # Deterministic logits on CPU: contradiction=idx 0, entailment=idx 1
            logits = torch.tensor([[2.0, -1.0, 0.0]] * bs, dtype=torch.float32)
            return types.SimpleNamespace(logits=logits)

    # Monkeypatch Tensor.to so fake "cuda" device works on CPU-only torch
    orig_tensor_to = torch.Tensor.to
    monkeypatch.setattr(
        torch.Tensor,
        "to",
        lambda self, dev, *a, **kw: self if str(dev) == "cuda" else orig_tensor_to(self, dev, *a, **kw),
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    nli_oom = NLIPreFilter(device="cuda", use_hf_model=True)
    fake_model = FakeModel()
    nli_oom._tokenizer = FakeTokenizer()
    nli_oom._model = fake_model
    nli_oom._device = "cuda"
    nli_oom._use_bf16 = False
    nli_oom._hf_load_attempted = True
    nli_oom._contradiction_idx = 0
    nli_oom._entailment_idx = 1

    out = nli_oom.predict_scores_batch(pairs, batch_size=4)
    assert len(out) == 3
    assert nli_oom._device == "cpu"
    # Halved from 3 -> 1 (since chunk len was 3, min(4, 3) // 2 == 1), then fell back to cpu
    assert ("cuda", 3) in fake_model.seen_batch_sizes
    assert ("cuda", 2) not in fake_model.seen_batch_sizes
    assert ("cuda", 1) in fake_model.seen_batch_sizes
    assert ("cpu", 1) in fake_model.seen_batch_sizes
    for c_prob, e_prob in out:
        assert 0.80 < c_prob < 0.90
        assert e_prob is not None and e_prob < 0.10


def test_mcp_stdio_cold_start_under_200ms() -> None:
    """MCP stdio initialize + tools/list must stay fast (<0.2s warm-cache, clean stdout)."""
    repo_root = Path(__file__).resolve().parent.parent
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    stdin_payload = "\n".join(json.dumps(r) for r in requests) + "\n"

    # Measure cold-start in-process / subprocess; warm OS page cache with one run first
    best_elapsed = float("inf")
    for _ in range(2):
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, "-m", "dce.mcp_server"],
            input=stdin_payload,
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            timeout=10,
        )
        elapsed = time.perf_counter() - t0
        assert proc.returncode == 0, f"stderr: {proc.stderr}"
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 2
        best_elapsed = min(best_elapsed, elapsed)

    assert best_elapsed < 0.20, f"MCP stdio cold-start too slow: {best_elapsed:.4f}s"
