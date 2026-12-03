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


def test_praat_prosody_octave_jump_filtering() -> None:
    """Isolated +/-12 semitone pitch jumps must not explode f0_semitone_sd; >20% jump ratio gates it to None."""
    from types import SimpleNamespace
    from dce.extractors.audio_dsp import _extract_praat_prosody_metrics
    from dce.schemas import ProsodyConfig

    # 120 voiced frames (1.2s at 0.01s step) around 150 Hz with 2 isolated octave-doubled frames (~300 Hz)
    f0_vals = np.full(120, 150.0, dtype=np.float64)
    f0_vals[1::2] = 152.0
    f0_vals[30] = 300.0
    f0_vals[90] = 300.0

    fake_pitch = SimpleNamespace(selected_array={"frequency": f0_vals})
    fake_sound = SimpleNamespace(
        to_pitch=lambda **kw: fake_pitch,
        to_harmonicity_cc=lambda **kw: SimpleNamespace(),
        to_harmonicity=lambda **kw: SimpleNamespace(),
    )
    fake_parselmouth = SimpleNamespace(Sound=lambda *args, **kw: fake_sound)

    def _fake_call(obj, cmd, *args):
        if "Get number of periods" in cmd:
            return 40
        if "Get jitter" in cmd:
            return 0.01
        if "Get shimmer" in cmd:
            return 0.04
        if "Get mean" in cmd:
            return 15.0
        return SimpleNamespace()

    audio = 0.2 * np.sin(2.0 * np.pi * 150.0 * np.linspace(0.0, 1.2, int(1.2 * 16000), endpoint=False))
    res = _extract_praat_prosody_metrics(
        parselmouth_mod=fake_parselmouth,
        call_fn=_fake_call,
        audio_arr=audio,
        sample_rate=16000,
        pitch_floor_hz=75.0,
        cfg=ProsodyConfig(),
        voip_or_denoised=False,
        use_opensmile=False,
    )
    assert res.f0_semitone_sd is not None
    assert res.f0_semitone_sd < 0.5  # Not exploded by the two 300 Hz octave jumps

    # Now >20% octave jumps -> f0_semitone_sd gated to None & reverb_corrupted
    f0_noisy = np.where(np.arange(120) % 2 == 0, 150.0, 300.0)
    fake_pitch.selected_array = {"frequency": f0_noisy}
    res_noisy = _extract_praat_prosody_metrics(
        parselmouth_mod=fake_parselmouth,
        call_fn=_fake_call,
        audio_arr=audio,
        sample_rate=16000,
        pitch_floor_hz=75.0,
        cfg=ProsodyConfig(),
        voip_or_denoised=False,
        use_opensmile=False,
    )
    assert res_noisy.f0_semitone_sd is None
    assert res_noisy.fine_wave_quality_flag == "reverberant_or_corrupted"


def test_nli_declarative_content_overlap_and_symmetric_contradiction() -> None:
    """Verify NLIPreFilter filters questions/self-repairs, checks content overlap, and enforces symmetry."""
    from dce.reasoning.claims_ledger import NLIPreFilter

    # 1. Declarative filtering (questions, short turns, self-corrections rejected;
    #    subordinate clauses and polite testimony preserved)
    assert NLIPreFilter.is_declarative_statement("I went to the hotel alone yesterday.")
    assert NLIPreFilter.is_declarative_statement("When I arrived at the hotel, nobody was there.")
    assert NLIPreFilter.is_declarative_statement("What happened was I stayed home all night.")
    assert NLIPreFilter.is_declarative_statement("I am sorry that happened, I never owned a gun.")
    assert not NLIPreFilter.is_declarative_statement("")
    assert not NLIPreFilter.is_declarative_statement("Short turn.")
    assert not NLIPreFilter.is_declarative_statement("Did you go to the hotel alone?")
    assert not NLIPreFilter.is_declarative_statement("Did you go to the hotel alone")
    assert not NLIPreFilter.is_declarative_statement("Where were you at nine o'clock")
    assert not NLIPreFilter.is_declarative_statement("No, excuse me, basketball from seventh to tenth.")
    assert not NLIPreFilter.is_declarative_statement("Sorry, I meant Tuesday not Monday morning.")

    # 2. Content-token overlap ignores stopwords and matches shared topical words (English + Unicode/Thai)
    assert NLIPreFilter.content_overlap_count("I was at the hotel.", "I never visited the hotel.") >= 1
    assert NLIPreFilter.content_overlap_count("I think it is fine.", "Yes, I really know that.") == 0
    assert (
        NLIPreFilter.content_overlap_count(
            "เมื่อวานผมไม่ได้ไปที่โรงแรมเลยครับ",
            "เมื่อวานผมไปที่โรงแรมตอนสามทุ่ม",
        )
        >= 1
    )

    # 3. Symmetric contradiction rejects asymmetric hallucinations and entailment-contaminated pairs
    #    in a single combined batch forward pass
    asymmetric_scores = {
        ("A", "B"): (0.98, 0.01),
        ("B", "A"): (0.12, 0.05),
        ("C", "D"): (0.96, 0.02),
        ("D", "C"): (0.94, 0.03),
        ("E", "F"): (0.95, 0.25),
        ("F", "E"): (0.95, 0.01),
    }

    batch_calls = 0

    def _fake_batch(pairs, batch_size=64):
        nonlocal batch_calls
        batch_calls += 1
        return [asymmetric_scores[p] for p in pairs]

    nli = NLIPreFilter(use_hf_model=False)
    nli.predict_scores_batch = _fake_batch  # type: ignore[method-assign]

    import pytest

    assert nli.predict_symmetric_contradiction_batch([]) == []
    assert batch_calls == 0
    out = nli.predict_symmetric_contradiction_batch([("A", "B"), ("C", "D"), ("E", "F")])
    assert batch_calls == 1
    assert out[0] == pytest.approx(0.12)
    assert out[1] == pytest.approx(0.94)
    assert out[2] == pytest.approx(0.0)
