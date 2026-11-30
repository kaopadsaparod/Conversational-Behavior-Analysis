"""Regression & hardening tests for technical debt cleanup."""

from __future__ import annotations

import numpy as np

from benchmarks._metrics import compute_binary_metrics
from dce.extractors.vision_face import aggregate_vision_sequence
from dce.math_core import (
    NEUTRAL_FILLER_FEATURES,
    expand_correlation_matrix,
    load_priors_correlation_matrix,
    score_mahalanobis_with_polarity,
)
from dce.mcp_server import DCESessionStore, _IngestJob
from dce.schemas import (
    FEATURE_GROUPS,
    FeatureScore,
    MahalanobisConfig,
    PriorParameter,
    VisionFeatures,
)


def test_session_store_max_jobs_eviction(tmp_path) -> None:
    """DCESessionStore evicts completed/failed jobs when MAX_JOBS is reached."""
    store = DCESessionStore()
    for i in range(store.MAX_JOBS):
        jid = f"job-{i:03d}"
        store._jobs[jid] = _IngestJob(
            job_id=jid,
            session_id=f"sess-{i:03d}",
            status="COMPLETED" if i < 10 else "RUNNING",
            progress=1.0 if i < 10 else 0.1,
            stage="ingested" if i < 10 else "running",
        )

    wav_path = tmp_path / "dummy.wav"
    wav_path.write_bytes(b"RIFF")

    # Trigger async job creation (will fail in background on invalid wav, but eviction happens synchronously)
    res = store.ingest_media(media_path=str(wav_path), async_ingest=True, use_asr=False)
    assert res["status"] == "INGESTING_ASYNC"
    assert len(store._jobs) <= store.MAX_JOBS
    assert "job-000" not in store._jobs


def _make_prior(name: str, polarity: int) -> PriorParameter:
    return PriorParameter(
        feature_name=name,
        pop_median=0.0,
        pop_sigma=1.0,
        sigma_floor=0.1,
        max_anchor_drift=3.0,
        stress_polarity=polarity,
    )


def test_score_mahalanobis_with_polarity_filters_fillers_and_clamps() -> None:
    """Neutral fillers are excluded and directional polarity is clamped before Mahalanobis."""
    order = list(FEATURE_GROUPS.keys())
    corr = np.eye(len(order), dtype=np.float64)
    priors = {
        "f0_semitone_sd": _make_prior("f0_semitone_sd", -1),
        "response_latency_open": _make_prior("response_latency_open", 1),
        "loudness_db": _make_prior("loudness_db", 0),
        "jitter_local_pct": _make_prior("jitter_local_pct", 1),
    }
    scores = {
        "loudness_db": FeatureScore(feature_name="loudness_db", raw_value=5.0, z_score=4.0),
        "au01_inner_brow_raise": FeatureScore(feature_name="au01_inner_brow_raise", raw_value=1.0, z_score=3.0),
        "au25_lips_part": FeatureScore(feature_name="au25_lips_part", raw_value=1.0, z_score=3.0),
        "f0_semitone_sd": FeatureScore(feature_name="f0_semitone_sd", raw_value=2.0, z_score=2.5),
        "response_latency_open": FeatureScore(feature_name="response_latency_open", raw_value=-1.0, z_score=-2.0),
        "jitter_local_pct": FeatureScore(feature_name="jitter_local_pct", raw_value=1.5, z_score=2.0),
    }
    res = score_mahalanobis_with_polarity(
        feature_scores=scores,
        correlation_matrix=corr,
        feature_order=order,
        priors=priors,
        config=MahalanobisConfig(),
    )
    for filler in NEUTRAL_FILLER_FEATURES:
        assert filler not in res.evaluated_features
    assert res.feature_z_scores["f0_semitone_sd"] == 0.0
    assert res.feature_z_scores["response_latency_open"] == 0.0
    assert res.feature_z_scores["jitter_local_pct"] == 2.0


def test_load_and_expand_correlation_matrix() -> None:
    """load_priors_correlation_matrix and expand_correlation_matrix preserve PSD identity for extras."""
    base_order = list(FEATURE_GROUPS.keys())
    corr = load_priors_correlation_matrix(base_order)
    assert corr.shape == (len(base_order), len(base_order))
    priors = {"custom_extra_feat": _make_prior("custom_extra_feat", 0)}
    new_order, expanded = expand_correlation_matrix(base_order, corr, priors)
    assert "custom_extra_feat" in new_order
    assert expanded.shape == (len(base_order) + 1, len(base_order) + 1)
    assert expanded[-1, -1] == 1.0


def test_aggregate_vision_sequence_edge_cases() -> None:
    """aggregate_vision_sequence handles empty, insufficient, extreme pose, and yaw-filtered AUs."""
    assert aggregate_vision_sequence([]).quality_flag == "no_face"
    extreme = [VisionFeatures(face_detected=True, quality_flag="extreme_head_pose")]
    assert aggregate_vision_sequence(extreme).quality_flag == "extreme_head_pose"
    ok_frames = [
        VisionFeatures(
            face_detected=True,
            quality_flag="ok",
            head_pose_yaw_deg=5.0,
            blink_rate_per_min=12.0,
            action_units={"AU04_brow_lowerer": 0.4},
        ),
        VisionFeatures(
            face_detected=True,
            quality_flag="ok",
            head_pose_yaw_deg=25.0,  # non-frontal: excluded from AU average
            blink_rate_per_min=16.0,
            action_units={"AU04_brow_lowerer": 0.9},
        ),
    ]
    assert aggregate_vision_sequence(ok_frames, min_valid_frames=3).quality_flag == "insufficient_frames"
    agg = aggregate_vision_sequence(ok_frames, min_valid_frames=1)
    assert agg.quality_flag == "ok"
    assert agg.blink_rate_per_min == 14.0
    assert agg.action_units["AU04_brow_lowerer"] == 0.4


def test_compute_binary_metrics() -> None:
    """compute_binary_metrics computes exact confusion counts and rates."""
    m = compute_binary_metrics([True, False, True, False], [True, True, False, False])
    assert m == {
        "n": 4,
        "tp": 1,
        "fp": 1,
        "tn": 1,
        "fn": 1,
        "precision": 0.5,
        "recall": 0.5,
        "f1": 0.5,
        "accuracy": 0.5,
    }
    empty = compute_binary_metrics([], [])
    assert empty["n"] == 0 and empty["f1"] == 0.0 and empty["accuracy"] == 0.0


def test_session_store_max_jobs_eviction_all_running(tmp_path) -> None:
    """When all jobs are RUNNING, DCESessionStore evicts the oldest job to stay <= MAX_JOBS."""
    store = DCESessionStore()
    for i in range(store.MAX_JOBS):
        jid = f"run-{i:03d}"
        store._jobs[jid] = _IngestJob(
            job_id=jid,
            session_id=f"sess-{i:03d}",
            status="RUNNING",
            progress=0.2,
            stage="running",
        )
    wav_path = tmp_path / "dummy.wav"
    wav_path.write_bytes(b"RIFF")
    res = store.ingest_media(media_path=str(wav_path), async_ingest=True, use_asr=False)
    assert res["status"] == "INGESTING_ASYNC"
    assert len(store._jobs) == store.MAX_JOBS
    assert "run-000" not in store._jobs


def test_load_priors_correlation_matrix_fallback_on_empty_corr(tmp_path) -> None:
    """load_priors_correlation_matrix continues to fallback priors when primary lacks correlation_matrix."""
    import json
    bad_priors = tmp_path / "no_corr_priors.json"
    bad_priors.write_text(json.dumps({"feature_order": [], "correlation_matrix": [], "priors": {}}), encoding="utf-8")
    order = list(FEATURE_GROUPS.keys())
    corr = load_priors_correlation_matrix(order, priors_path=bad_priors)
    assert corr.shape == (len(order), len(order))
    assert np.allclose(np.diag(corr), 1.0)


def test_benchmark_scripts_standalone_cli_help() -> None:
    """Standalone benchmark scripts resolve REPO_ROOT on sys.path when invoked directly."""
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "benchmarks" / "run_mixed_video_benchmark.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
