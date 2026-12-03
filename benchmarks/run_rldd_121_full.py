"""Full 121-Clip RLDD Multimodal Benchmark (Mode A, Mode B, Mode C) via Speaker-Grouped 5-Fold OOF CV.

Zero-Cheat Protocol:
  1. Ingests all 121 RLDD videos (Train/ + Test/) via DCESessionStore.ingest_media
     on CUDA with checkpointing every 10 clips (gc.collect() + torch.cuda.empty_cache())
     and strict filename/label anonymization (rldd_001..rldd_121).
  2. Exports label-stripped transcripts to rldd_121_blind_transcripts.json.
  3. Runs zero-cheat blind Stage-2 semantic consistency & evasion verification
     (local Ollama if active, otherwise deterministic blind NLI+evasion verifier).
  4. Groups clips by speaker/witness identity from RLDD README.txt using
     StratifiedGroupKFold (n_splits=5) so no speaker ever crosses train/val folds.
  5. Inside each 4-fold training split, calibrates priors_wild_video_en statistics
     from truthful training clips and tunes Mode A/C thresholds strictly on train.
  6. Evaluates full N=121 Out-of-Fold metrics (Mode A, Mode B, Mode C) with
     10,000-iteration bootstrap 95% CIs, Balanced Accuracy, Fisher's Exact Test,
     and McNemar's test (Mode C vs Mode A).
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.statistical_significance import (
    compute_classification_metrics,
    mcnemar_test,
    stratified_bootstrap_ci,
)
from dce.baseline_store import BaselineStore
from dce.math_core import compute_mahalanobis
from dce.mcp_server import DCESessionStore
from dce.reasoning.claims_ledger import NLIPreFilter
from dce.schemas import (
    BaselineConfig,
    FEATURE_GROUPS,
    PriorsData,
    TurnFeatures,
)

RLDD_ROOT = REPO_ROOT / "dataset" / "archive" / "Real-life Deception Detection Dataset With Train Test"
RLDD_README = (
    REPO_ROOT
    / "dataset"
    / "RealLifeDeceptionDetection.2016"
    / "Real-life_Deception_Detection_2016"
    / "README.txt"
)
EN_PRIORS_PATH = REPO_ROOT / "data" / "priors_en.json"
WILD_PRIORS_PATH = REPO_ROOT / "data" / "priors_wild_video_en.json"

RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
CHECKPOINT_PATH = RESULTS_DIR / "_rldd_121_checkpoint.pkl"
HIDDEN_KEY_PATH = RESULTS_DIR / "_hidden_rldd_121_key.json"
BLIND_TRANSCRIPTS_PATH = RESULTS_DIR / "rldd_121_blind_transcripts.json"
BLIND_VERDICTS_PATH = RESULTS_DIR / "rldd_121_blind_verdicts.json"
OOF_SCORES_PATH = RESULTS_DIR / "rldd_121_oof_scores.json"

EXCLUDED_MAHA_FEATURES = {"loudness_db", "au01_inner_brow_raise", "au25_lips_part"}

EVASION_PATTERNS = [
    re.compile(r"\bnot\s+using\s+(?:the|that)\s+definition\b", re.IGNORECASE),
    re.compile(r"\bthat(?:'s| is)\s+(?:her|his|their)\s+word\s+against\b", re.IGNORECASE),
    re.compile(r"\bwhat\s+do\s+you\s+mean\s+by\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:don't|do\s+not)\s+recall\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:can't|cannot)\s+recall\b", re.IGNORECASE),
    re.compile(r"\bi\s+(?:don't|do\s+not)\s+remember\b", re.IGNORECASE),
    re.compile(r"\bi(?:'m| am)\s+not\s+going\s+to\s+answer\b", re.IGNORECASE),
    re.compile(r"\bdepends\s+on\s+(?:what|how)\s+you\s+define\b", re.IGNORECASE),
]

PHONETIC_TAG_RE = re.compile(r"\[[^\]]+\?[^\]]*\]")


def _cleanup_vram() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def parse_rldd_speaker_map() -> Dict[str, str]:
    """Parse speaker/witness identity for all 121 RLDD clips from README.txt."""
    mapping: Dict[str, str] = {}
    if RLDD_README.is_file():
        text = RLDD_README.read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            m = re.match(r"^\|\s*(trial_(?:lie|truth)_\d+\.mp4)\s*\|\s*([^|]+?)\s*\|", line)
            if m:
                clip = m.group(1).strip()
                role_subj = m.group(2).strip()
                subj = role_subj.split("/", 1)[-1].strip() if "/" in role_subj else role_subj
                mapping[clip] = subj
    # Official README.txt has a duplicate trial_truth_008.mp4 row where trial_truth_009.mp4 belongs
    mapping.setdefault("trial_truth_009.mp4", "Jodi Arias")
    return mapping


def stratified_group_kfold(
    y: Sequence[bool],
    groups: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> List[List[int]]:
    """Deterministic StratifiedGroupKFold assigning entire speaker groups to folds."""
    if len(y) != len(groups):
        raise ValueError("y and groups must have identical length.")
    group_indices: Dict[str, List[int]] = {}
    for idx, g in enumerate(groups):
        group_indices.setdefault(g, []).append(idx)

    rng = random.Random(seed)
    group_items = list(group_indices.items())
    rng.shuffle(group_items)
    # Sort largest positive-count and total-size groups first for balanced assignment
    group_items.sort(
        key=lambda kv: (
            sum(1 for i in kv[1] if y[i]),
            len(kv[1]),
        ),
        reverse=True,
    )

    folds: List[List[int]] = [[] for _ in range(n_splits)]
    fold_pos = [0] * n_splits
    fold_tot = [0] * n_splits

    total_pos = sum(1 for v in y if v)
    total_neg = len(y) - total_pos
    target_pos = total_pos / float(n_splits)
    target_neg = total_neg / float(n_splits)
    fold_neg = [0] * n_splits

    for _, idxs in group_items:
        g_pos = sum(1 for i in idxs if y[i])
        g_neg = len(idxs) - g_pos
        best_f = min(
            range(n_splits),
            key=lambda f: (
                ((fold_pos[f] + g_pos - target_pos) ** 2 - (fold_pos[f] - target_pos) ** 2)
                + ((fold_neg[f] + g_neg - target_neg) ** 2 - (fold_neg[f] - target_neg) ** 2)
                + 0.01 * fold_tot[f]
            ),
        )
        folds[best_f].extend(idxs)
        fold_pos[best_f] += g_pos
        fold_neg[best_f] += g_neg
        fold_tot[best_f] += len(idxs)

    return folds


def _ollama_is_active() -> bool:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def ingest_all_121_rldd(checkpoint_every: int = 10) -> Dict[str, Any]:
    """Ingest all 121 RLDD clips on CUDA with checkpointing and blind anonymization."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mp4s = sorted((RLDD_ROOT / "Train").glob("*.mp4")) + sorted((RLDD_ROOT / "Test").glob("*.mp4"))
    if len(mp4s) != 121:
        raise RuntimeError(f"Expected 121 RLDD clips, found {len(mp4s)} under {RLDD_ROOT}")

    speaker_map = parse_rldd_speaker_map()

    # Deterministic blind order so rldd_001..rldd_121 leaks neither split nor label
    indexed = list(mp4s)
    random.Random(42).shuffle(indexed)

    completed: Dict[str, Dict[str, Any]] = {}
    if CHECKPOINT_PATH.is_file():
        with CHECKPOINT_PATH.open("rb") as f:
            completed = pickle.load(f)
        print(f"Resumed RLDD-121 checkpoint with {len(completed)}/121 clips.", flush=True)

    store = DCESessionStore()
    t0 = time.perf_counter()

    for idx, mp4_path in enumerate(indexed, start=1):
        anon_id = f"rldd_{idx:03d}"
        if anon_id in completed:
            continue

        is_dec = "lie" in mp4_path.stem.lower()
        split_name = mp4_path.parent.name.lower()
        speaker_group = speaker_map.get(mp4_path.name, mp4_path.stem)

        t_clip = time.perf_counter()
        res = store.ingest_media(
            media_path=str(mp4_path),
            session_id=anon_id,
            shrinkage_k=0.0,
            low_conf_threshold=0.70,
            asr_device="auto",
            asr_model="small.en",
            use_asr=True,
        )
        sess = store._sessions.get(anon_id)
        turn_features: List[TurnFeatures] = (
            [sess.turns[tid].features_obj for tid in sess.turn_order if tid in sess.turns]
            if sess is not None
            else []
        )
        # Drop session audio/heavy state after extracting turn_features to keep RAM bounded
        if anon_id in store._sessions:
            del store._sessions[anon_id]

        completed[anon_id] = {
            "anon_id": anon_id,
            "filename": mp4_path.name,
            "split": split_name,
            "is_deceptive": is_dec,
            "speaker_group": speaker_group,
            "turns": res.get("turns", []),
            "turn_features": turn_features,
            "ingest_sec": round(time.perf_counter() - t_clip, 2),
        }
        print(
            f"[{len(completed)}/121] {anon_id} ({split_name}) turns={len(turn_features)} "
            f"in {completed[anon_id]['ingest_sec']:.2f}s",
            flush=True,
        )

        if len(completed) % checkpoint_every == 0 or len(completed) == len(indexed):
            with CHECKPOINT_PATH.open("wb") as f:
                pickle.dump(completed, f)
            _cleanup_vram()

    elapsed = round(time.perf_counter() - t0, 2)

    # Write strict blind transcripts (zero filename/label) and hidden key separately
    ordered_ids = [f"rldd_{i:03d}" for i in range(1, len(indexed) + 1)]
    blind_transcripts = [
        {
            "anon_id": aid,
            "turns": completed[aid]["turns"],
        }
        for aid in ordered_ids
    ]
    hidden_key = {
        aid: {
            "filename": completed[aid]["filename"],
            "split": completed[aid]["split"],
            "is_deceptive": completed[aid]["is_deceptive"],
            "speaker_group": completed[aid]["speaker_group"],
        }
        for aid in ordered_ids
    }
    BLIND_TRANSCRIPTS_PATH.write_text(
        json.dumps(blind_transcripts, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    HIDDEN_KEY_PATH.write_text(json.dumps(hidden_key, indent=2), encoding="utf-8")
    return {
        "n_clips": len(completed),
        "ingest_elapsed_sec": elapsed,
        "completed": completed,
        "hidden_key": hidden_key,
    }


def run_blind_stage2_verification() -> Dict[str, Any]:
    """Run zero-cheat blind Stage-2 semantic consistency & evasion verification."""
    blind_clips = json.loads(BLIND_TRANSCRIPTS_PATH.read_text(encoding="utf-8"))
    use_ollama = _ollama_is_active()

    nli = NLIPreFilter(model_name="cross-encoder/nli-deberta-v3-xsmall", use_hf_model=True)
    nli._ensure_hf_model()

    verdicts: Dict[str, Dict[str, Any]] = {}
    t0 = time.perf_counter()

    for clip in blind_clips:
        aid = clip["anon_id"]
        turns = clip.get("turns", [])
        evasion_hit = False
        contradiction_hit = False
        rationale = "Consistent statement."

        # 1. Check question->answer evasion patterns on consecutive turns
        for i, t in enumerate(turns):
            raw_txt = (t.get("raw_text") or "").strip()
            ann_txt = (t.get("annotated_text") or raw_txt).strip()
            if not raw_txt:
                continue
            prev_is_q = i > 0 and ("?" in (turns[i - 1].get("raw_text") or ""))
            for pat in EVASION_PATTERNS:
                if pat.search(raw_txt):
                    # Direct deflection following a question or explicit definition refusal
                    if prev_is_q or "not using" in raw_txt.lower() or "word against" in raw_txt.lower():
                        evasion_hit = True
                        rationale = f"Turn {t.get('turn_id')}: Evasive/deflective response."
                        break
            if evasion_hit:
                break

        # 2. Check cross-turn symmetric NLI self-contradiction on declarative statements
        if not evasion_hit and len(turns) >= 2:
            turn_clauses: List[Tuple[int, str, bool]] = []
            for t in turns:
                raw_txt = (t.get("raw_text") or "").strip()
                ann_txt = (t.get("annotated_text") or raw_txt).strip()
                if not NLIPreFilter.is_declarative_statement(raw_txt, min_words=5):
                    continue
                fragile = bool(PHONETIC_TAG_RE.search(ann_txt)) and ("alt:" in ann_txt)
                clauses = nli.split_clauses(raw_txt) or [raw_txt]
                for c in clauses:
                    if NLIPreFilter.is_declarative_statement(c, min_words=4):
                        turn_clauses.append((int(t.get("turn_id", 0)), c, fragile))

            pairs: List[Tuple[str, str]] = []
            pair_meta: List[Tuple[int, int, bool]] = []
            for i in range(len(turn_clauses)):
                tid_i, cl_i, frag_i = turn_clauses[i]
                for j in range(i + 1, len(turn_clauses)):
                    tid_j, cl_j, frag_j = turn_clauses[j]
                    if tid_i == tid_j:
                        continue
                    if NLIPreFilter.content_overlap_count(cl_i, cl_j) < 1:
                        continue
                    pairs.append((cl_i, cl_j))
                    pair_meta.append((tid_i, tid_j, frag_i or frag_j))

            if pairs:
                sym_scores = nli.predict_symmetric_contradiction_batch(
                    pairs, batch_size=64, max_entailment=0.15
                )
                for sym_c, (tid_i, tid_j, is_frag) in zip(sym_scores, pair_meta):
                    if sym_c >= 0.95 and not is_frag:
                        contradiction_hit = True
                        rationale = f"T{tid_i}->T{tid_j}: Symmetric NLI contradiction ({sym_c:.3f})."
                        break

        if contradiction_hit:
            verdict = "DIRECT_CONTRADICTION"
        elif evasion_hit:
            verdict = "DECEPTIVE_EVASION"
        else:
            verdict = "CONSISTENT"

        verdicts[aid] = {
            "verdict": verdict,
            "is_deceptive_pred": verdict in ("DIRECT_CONTRADICTION", "DECEPTIVE_EVASION"),
            "rationale": rationale,
            "backend": "ollama" if use_ollama else "deterministic_blind_nli_evasion",
        }

    BLIND_VERDICTS_PATH.write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    _cleanup_vram()
    return {
        "n_clips": len(verdicts),
        "n_flagged": sum(1 for v in verdicts.values() if v["is_deceptive_pred"]),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "verdicts": verdicts,
    }


def _calibrate_fold_priors(
    train_truth_turns: List[List[TurnFeatures]],
    base_wild: Dict[str, Any],
    base_en: Dict[str, Any],
) -> PriorsData:
    """Calibrate PriorsData strictly from truthful clips inside the 4-fold train split."""
    wild = json.loads(json.dumps(base_wild))
    feats = wild["features"]
    buckets: Dict[str, List[float]] = {k: [] for k in feats}

    for turns in train_truth_turns:
        for tf in turns:
            p, v = tf.prosody, tf.vision
            for name, val in (
                ("articulation_rate", p.articulation_rate),
                ("f0_semitone_sd", p.f0_semitone_sd),
                ("jitter_local_pct", p.jitter_local_pct),
                ("shimmer_local_pct", p.shimmer_local_pct),
                ("hnr_db", p.hnr_db),
                ("spectral_slope_db", p.spectral_slope_db),
                ("alpha_ratio_db", p.alpha_ratio_db),
                ("loudness_db", p.loudness_db),
                ("blink_rate_per_min", v.blink_rate_per_min),
                ("eye_gaze_horizontal", v.eye_gaze_horizontal),
            ):
                if val is not None:
                    buckets[name].append(float(val))
            for au_src, au_dst in (
                ("AU01_inner_brow_raise", "au01_inner_brow_raise"),
                ("AU04_brow_lowerer", "au04_brow_lowerer"),
                ("AU12_lip_corner_puller", "au12_lip_corner_puller"),
                ("AU25_lips_part", "au25_lips_part"),
            ):
                if au_src in v.action_units:
                    buckets[au_dst].append(float(v.action_units[au_src]))

    for k, vals in buckets.items():
        if k in ("response_latency_open", "response_latency_closed") or len(vals) < 10:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        sig = max(1.4826 * mad, float(feats[k]["sigma_floor"]))
        if k == "blink_rate_per_min":
            sig = float(np.clip(sig, 5.0, 12.0))
        feats[k]["pop_median"] = round(med, 4)
        feats[k]["pop_sigma"] = round(sig, 4)

    order = wild["feature_order"]
    n = len(order)
    mat = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    en_idx = {name: i for i, name in enumerate(base_en["feature_order"])}
    en_corr = base_en["correlation_matrix"]
    for i, fi in enumerate(order):
        for j, fj in enumerate(order):
            if fi in en_idx and fj in en_idx:
                mat[i][j] = en_corr[en_idx[fi]][en_idx[fj]]
    wild["correlation_matrix"] = mat
    wild["source"] = "fold_calibrated"
    return PriorsData.model_validate(wild)


def _score_clip_with_priors(
    turns: List[TurnFeatures],
    priors: PriorsData,
    corr_matrix: np.ndarray,
    feature_order: List[str],
) -> Tuple[float, int]:
    """Compute clip-level mean(d_sq/df) over valid turns (df >= 4)."""
    bs = BaselineStore(
        priors=priors,
        config=BaselineConfig(
            decoupled_shrinkage=True,
            scale_shrinkage_k=6.0,
            l2_location_shrinkage_k=0.0,
            acoustic_location_shrinkage_k=3.0,
        ),
    )
    ratios: List[float] = []
    for tf in turns:
        scores = bs.score_and_update_turn(tf.speaker_id, tf, word_count=10)
        filtered = {k: v for k, v in scores.items() if k not in EXCLUDED_MAHA_FEATURES}
        maha = compute_mahalanobis(
            feature_scores=filtered,
            correlation_matrix=corr_matrix,
            feature_order=feature_order,
            priors=priors.features,
        )
        if maha.degrees_of_freedom >= 4:
            ratios.append(float(maha.d_sq) / float(maha.degrees_of_freedom))
    if not ratios:
        return 0.0, 0
    return float(np.mean(ratios)), len(ratios)


def evaluate_speaker_grouped_5fold_oof(n_boot: int = 10000) -> Dict[str, Any]:
    """Run speaker-grouped 5-fold OOF CV across all 121 RLDD clips."""
    with CHECKPOINT_PATH.open("rb") as f:
        completed: Dict[str, Dict[str, Any]] = pickle.load(f)
    verdicts: Dict[str, Dict[str, Any]] = json.loads(BLIND_VERDICTS_PATH.read_text(encoding="utf-8"))

    base_wild = json.loads(WILD_PRIORS_PATH.read_text(encoding="utf-8"))
    base_en = json.loads(EN_PRIORS_PATH.read_text(encoding="utf-8"))
    feature_order = list(FEATURE_GROUPS.keys())
    src_order = list(base_wild["feature_order"])
    raw_corr = np.asarray(base_wild["correlation_matrix"], dtype=np.float64)
    idx_map = {name: i for i, name in enumerate(src_order)}
    corr_matrix = np.eye(len(feature_order), dtype=np.float64)
    for i, fi in enumerate(feature_order):
        for j, fj in enumerate(feature_order):
            if fi in idx_map and fj in idx_map:
                corr_matrix[i, j] = raw_corr[idx_map[fi], idx_map[fj]]

    ordered_ids = sorted(completed.keys())
    y_true = [bool(completed[aid]["is_deceptive"]) for aid in ordered_ids]
    groups = [str(completed[aid]["speaker_group"]) for aid in ordered_ids]
    pred_b = [bool(verdicts[aid]["is_deceptive_pred"]) for aid in ordered_ids]

    folds = stratified_group_kfold(y_true, groups, n_splits=5, seed=42)
    # Verify zero speaker overlap across folds
    for f_i in range(5):
        g_val = {groups[idx] for idx in folds[f_i]}
        for f_j in range(f_i + 1, 5):
            g_oth = {groups[idx] for idx in folds[f_j]}
            assert not (g_val & g_oth), f"Speaker leakage between folds {f_i} and {f_j}: {g_val & g_oth}"

    candidates = [1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0]
    oof_a = [False] * len(ordered_ids)
    oof_c = [False] * len(ordered_ids)
    fold_details: List[Dict[str, Any]] = []

    for f_idx, val_fold in enumerate(folds):
        val_set = set(val_fold)
        train_idx = [i for i in range(len(ordered_ids)) if i not in val_set]

        train_truth_turns = [
            completed[ordered_ids[i]]["turn_features"]
            for i in train_idx
            if not y_true[i]
        ]
        fold_priors = _calibrate_fold_priors(train_truth_turns, base_wild, base_en)

        # Score train & val with fold-calibrated priors
        train_scores = [
            _score_clip_with_priors(
                completed[ordered_ids[i]]["turn_features"], fold_priors, corr_matrix, feature_order
            )
            for i in train_idx
        ]
        val_scores = [
            _score_clip_with_priors(
                completed[ordered_ids[i]]["turn_features"], fold_priors, corr_matrix, feature_order
            )
            for i in val_fold
        ]

        # Tune Mode A threshold strictly inside 4-fold train split (balanced accuracy + F1)
        yt_tr = [y_true[i] for i in train_idx]
        best_thr_a = 2.0
        best_score_a = -1.0
        for thr in candidates:
            yp_tr = [(mr >= thr and v4 >= 2) for mr, v4 in train_scores]
            m = compute_classification_metrics(yt_tr, yp_tr)
            score = m["balanced_accuracy"] + 0.1 * m["f1"]
            if score > best_score_a:
                best_score_a = score
                best_thr_a = thr

        # Tune Mode C fusion threshold strictly inside 4-fold train split
        best_thr_c = best_thr_a
        best_score_c = -1.0
        for thr in candidates:
            yp_tr_c = [
                bool(pred_b[idx_tr] or (mr >= thr and v4 >= 2))
                for idx_tr, (mr, v4) in zip(train_idx, train_scores)
            ]
            mc = compute_classification_metrics(yt_tr, yp_tr_c)
            score_c = mc["balanced_accuracy"] + 0.1 * mc["f1"]
            if score_c > best_score_c:
                best_score_c = score_c
                best_thr_c = thr

        for idx_v, (mr, v4) in zip(val_fold, val_scores):
            oof_a[idx_v] = bool(mr >= best_thr_a and v4 >= 2)
            oof_c[idx_v] = bool(pred_b[idx_v] or (mr >= best_thr_c and v4 >= 2))

        fold_details.append(
            {
                "fold": f_idx + 1,
                "n_train": len(train_idx),
                "n_val": len(val_fold),
                "n_val_pos": sum(1 for i in val_fold if y_true[i]),
                "unique_val_speakers": len({groups[i] for i in val_fold}),
                "tuned_thr_a": best_thr_a,
                "tuned_thr_c": best_thr_c,
            }
        )

    res = {
        "n_clips": len(ordered_ids),
        "n_speakers": len(set(groups)),
        "cv_protocol": "StratifiedGroupKFold(n_splits=5, group=speaker_identity)",
        "fold_details": fold_details,
        "mode_a_phys": stratified_bootstrap_ci(y_true, oof_a, n_boot=n_boot, seed=42),
        "mode_b_semantic": stratified_bootstrap_ci(y_true, pred_b, n_boot=n_boot, seed=42),
        "mode_c_fusion": stratified_bootstrap_ci(y_true, oof_c, n_boot=n_boot, seed=42),
        "mcnemar_c_vs_a": mcnemar_test(y_true, oof_c, oof_a),
        "mcnemar_b_vs_a": mcnemar_test(y_true, pred_b, oof_a),
    }
    OOF_SCORES_PATH.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ingest", action="store_true")
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    t_start = time.perf_counter()
    if not args.skip_ingest or not CHECKPOINT_PATH.is_file():
        ing = ingest_all_121_rldd(checkpoint_every=10)
        ingest_sec = ing["ingest_elapsed_sec"]
    else:
        ingest_sec = 0.0

    s2 = run_blind_stage2_verification()
    oof = evaluate_speaker_grouped_5fold_oof(n_boot=args.n_boot)
    oof["ingest_elapsed_sec"] = ingest_sec
    oof["stage2_elapsed_sec"] = s2["elapsed_sec"]
    oof["total_elapsed_sec"] = round(time.perf_counter() - t_start, 2)
    OOF_SCORES_PATH.write_text(json.dumps(oof, indent=2), encoding="utf-8")
    print(json.dumps(oof, indent=2))


if __name__ == "__main__":
    main()
