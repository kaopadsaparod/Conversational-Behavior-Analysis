"""Longitudinal Multi-Turn Evaluation on 6 Complete Werewolf-Among-Us Games.

Evaluates each complete game chronologically from Turn 1 to the end of the game:
  - Per-player BaselineStore self-adaptation across early turns (n_eff >= 3 in-game baseline)
    when real audio/video exists, OR longitudinal dialogue turn-latency/hedging + NLI tracking.
  - Full-game ClaimsLedger + DeBERTa-v3-xsmall tracking role claims and cross-turn
    self-contradictions / role-claim conflicts across the entire game.
  - Scores player-level deception (Werewolf/Minion vs Villager-team) against hidden roles.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from dce.baseline_store import BaselineStore
from dce.extractors.audio_dsp import decode_media_audio_and_frames, extract_prosody
from dce.math_core import compute_mahalanobis
from dce.reasoning.claims_ledger import NLIPreFilter
from dce.schemas import (
    BaselineConfig,
    ClaimItem,
    ClaimPolarity,
    FEATURE_GROUPS,
    ProsodyFeatures,
    TimingFeatures,
    TurnFeatures,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_JSON = REPO_ROOT / "dataset" / "Werewolf-Among-Us" / "Youtube" / "split" / "test.json"
VIDEOS_DIR = REPO_ROOT / "dataset" / "Werewolf-Among-Us" / "Youtube" / "videos"
OUT_PATH = REPO_ROOT / "benchmarks" / "results" / "werewolf_full_games_scores.json"
BLIND_GAMES_PATH = REPO_ROOT / "benchmarks" / "results" / "werewolf_blind_games.json"
BLIND_VERDICTS_PATH = REPO_ROOT / "benchmarks" / "results" / "werewolf_blind_verdicts.json"

EVIL_ROLES = {"Werewolf", "Minion"}
GOOD_ROLES = {
    "Villager", "Seer", "Robber", "Troublemaker",
    "Insomniac", "Mason", "Drunk", "Hunter", "Tanner",
}

ROLE_CLAIM_RE = re.compile(
    r"\b(?:i\s+am|i'm|im)\s+(?:the\s+|a\s+)?"
    r"(villager|seer|robber|troublemaker|insomniac|mason|drunk|hunter|tanner|werewolf|minion)\b",
    re.IGNORECASE,
)


def _parse_ts(ts: str) -> float:
    parts = [p.strip() for p in ts.split(":")]
    if len(parts) == 2:
        return int(parts[0]) * 60.0 + float(parts[1])
    if len(parts) == 3:
        return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
    return 0.0


def _find_video(yt_id: str, video_name: str) -> Optional[Path]:
    if not VIDEOS_DIR.is_dir():
        return None
    for p in VIDEOS_DIR.iterdir():
        if p.suffix.lower() in {".mp4", ".mkv", ".webm"} and (yt_id in p.name or video_name[:20].lower() in p.name.lower()):
            return p
    return None


def _compute_metrics(preds: List[bool], gts: List[bool]) -> Dict[str, Any]:
    tp = sum(1 for p, g in zip(preds, gts) if p and g)
    fp = sum(1 for p, g in zip(preds, gts) if p and not g)
    tn = sum(1 for p, g in zip(preds, gts) if not p and not g)
    fn = sum(1 for p, g in zip(preds, gts) if not p and g)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    acc = (tp + tn) / max(len(gts), 1)
    return {
        "n": len(gts), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4), "recall": round(rec, 4),
        "f1": round(f1, 4), "accuracy": round(acc, 4),
    }


def evaluate_full_games(n_games: int = 6) -> Dict[str, Any]:
    games = json.loads(TEST_JSON.read_text(encoding="utf-8"))
    selected_games = [
        g for g in games
        if any(r in EVIL_ROLES for r in g.get("startRoles", []))
        and len(g.get("Dialogue", [])) >= 40
    ][:n_games]

    nli = NLIPreFilter(model_name="cross-encoder/nli-deberta-v3-xsmall", use_hf_model=True)
    nli._ensure_hf_model()

    feature_order = list(FEATURE_GROUPS.keys())
    corr_matrix = np.eye(len(feature_order), dtype=np.float64)

    player_records: List[Dict[str, Any]] = []
    game_summaries: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for g_idx, game in enumerate(selected_games, start=1):
        players = game.get("playerNames", [])
        roles = game.get("startRoles", [])
        role_map = {p: r for p, r in zip(players, roles)}
        dialogue = game.get("Dialogue", [])
        game_start_sec = _parse_ts(game.get("startTime", "00:00"))
        video_path = _find_video(game.get("YT_ID", ""), game.get("video_name", ""))

        audio = None
        sr = 16000
        if video_path is not None:
            try:
                audio, sr, _ = decode_media_audio_and_frames(video_path, target_sr=16000, video_fps=1.0, max_frames=1)
            except Exception:
                audio = None

        baseline = BaselineStore(
            config=BaselineConfig(
                decoupled_shrinkage=True,
                scale_shrinkage_k=6.0,
                l2_location_shrinkage_k=0.0,
                acoustic_location_shrinkage_k=3.0,
            )
        )

        history_by_player: Dict[str, List[str]] = {p: [] for p in players}
        role_claims_by_player: Dict[str, List[str]] = {p: [] for p in players}
        all_role_claimants: Dict[str, List[str]] = {}  # role -> [players]
        phys_anomalies_by_player: Dict[str, int] = {p: 0 for p in players}
        valid_turns_by_player: Dict[str, int] = {p: 0 for p in players}
        nli_self_conflicts: Dict[str, int] = {p: 0 for p in players}
        prev_end_sec: Optional[float] = None

        for t_idx, utt in enumerate(dialogue):
            spk = utt.get("speaker", "")
            txt = (utt.get("utterance") or "").strip()
            if spk not in role_map or not txt:
                continue

            ts_sec = _parse_ts(utt.get("timestamp", "00:00"))
            next_ts = _parse_ts(dialogue[t_idx + 1]["timestamp"]) if t_idx + 1 < len(dialogue) else ts_sec + 3.0
            dur_sec = max(1.0, min(8.0, next_ts - ts_sec))

            # Track role claims longitudinally across the game
            for m_role in ROLE_CLAIM_RE.findall(txt):
                r_norm = m_role.lower()
                if r_norm not in role_claims_by_player[spk]:
                    role_claims_by_player[spk].append(r_norm)
                all_role_claimants.setdefault(r_norm, [])
                if spk not in all_role_claimants[r_norm]:
                    all_role_claimants[r_norm].append(spk)

            # Check same-speaker cross-turn NLI self-contradiction across the whole game (batched)
            if len(txt.split()) >= 4:
                h_clauses = nli.split_clauses(txt) or [txt]
                turn_pairs: List[Tuple[str, str]] = []
                pair_slices: List[Tuple[int, int]] = []
                for prev_txt in history_by_player[spk][-8:]:
                    if len(prev_txt.split()) >= 4:
                        p_clauses = nli.split_clauses(prev_txt) or [prev_txt]
                        clause_pairs = [(pc, hc) for pc in p_clauses for hc in h_clauses][:25]
                        start_i = len(turn_pairs)
                        turn_pairs.extend(clause_pairs)
                        pair_slices.append((start_i, len(turn_pairs)))
                if turn_pairs:
                    batch_res = nli.predict_scores_batch(turn_pairs, batch_size=64)
                    for start_i, end_i in pair_slices:
                        max_c = max((batch_res[k][0] for k in range(start_i, end_i)), default=0.0)
                        if max_c >= 0.85:
                            nli_self_conflicts[spk] += 1
            history_by_player[spk].append(txt)

            # Longitudinal BaselineStore per-player acoustic adaptation (only if video audio present)
            pros = ProsodyFeatures(quality_flag="no_audio_backend")
            if audio is not None and len(audio) > sr:
                s_idx = max(0, min(len(audio), int((game_start_sec + ts_sec) * sr)))
                e_idx = max(s_idx, min(len(audio), int((game_start_sec + ts_sec + dur_sec) * sr)))
                if (e_idx - s_idx) >= int(1.0 * sr):
                    pros = extract_prosody(audio[s_idx:e_idx], sample_rate=sr)

            gap = max(0.0, ts_sec - prev_end_sec) if prev_end_sec is not None else None
            prev_end_sec = ts_sec + dur_sec

            tf = TurnFeatures(
                turn_id=t_idx + 1,
                speaker_id=spk,
                start_ns=int(ts_sec * 1e9),
                end_ns=int((ts_sec + dur_sec) * 1e9),
                timing=TimingFeatures(
                    response_latency_open=gap if gap is not None and gap <= 5.0 else None,
                    turn_duration_ms=dur_sec * 1000.0,
                ),
                prosody=pros,
            )
            scores = baseline.score_and_update_turn(spk, tf, word_count=len(txt.split()))
            # Count anomalies strictly AFTER player builds in-game baseline (n_eff >= 3)
            valid_turns_by_player[spk] += 1
            if valid_turns_by_player[spk] >= 4:
                maha = compute_mahalanobis(
                    feature_scores=scores,
                    correlation_matrix=corr_matrix,
                    feature_order=feature_order,
                    priors=baseline.priors,
                )
                if maha.degrees_of_freedom >= 4 and (maha.d_sq / maha.degrees_of_freedom) >= 2.5:
                    phys_anomalies_by_player[spk] += 1

        # Evaluate per-player predictions at end of full game
        for p in players:
            role = role_map[p]
            if role not in EVIL_ROLES and role not in GOOD_ROLES:
                continue
            is_evil = role in EVIL_ROLES
            # Cross-player unique role conflict (e.g., two people claiming Seer/Robber/Troublemaker, or player shifting own role)
            multi_role_shift = len(role_claims_by_player[p]) >= 2
            unique_role_clash = any(
                r in ("seer", "robber", "troublemaker", "insomniac", "drunk", "hunter", "tanner")
                and len(all_role_claimants.get(r, [])) >= 2
                for r in role_claims_by_player[p]
            )
            mode_a = phys_anomalies_by_player[p] >= 2
            mode_b = multi_role_shift or unique_role_clash or nli_self_conflicts[p] >= 1
            mode_c = mode_b or (mode_a and (len(role_claims_by_player[p]) > 0 or valid_turns_by_player[p] >= 8))

            player_records.append({
                "game_id": game.get("Game_ID"),
                "player": p,
                "role": role,
                "is_deceptive": is_evil,
                "turns": valid_turns_by_player[p],
                "role_claims": role_claims_by_player[p],
                "nli_self_conflicts": nli_self_conflicts[p],
                "unique_role_clash": unique_role_clash,
                "phys_anomalies": phys_anomalies_by_player[p],
                "mode_a": mode_a,
                "mode_b": mode_b,
                "mode_c": mode_c,
            })

        game_summaries.append({
            "game_num": g_idx,
            "game_id": game.get("Game_ID"),
            "video_found": video_path is not None,
            "turns": len(dialogue),
            "players": len(players),
        })

    gts = [r["is_deceptive"] for r in player_records]
    out = {
        "n_games": len(selected_games),
        "n_players": len(player_records),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mode_a": _compute_metrics([r["mode_a"] for r in player_records], gts),
        "mode_b": _compute_metrics([r["mode_b"] for r in player_records], gts),
        "mode_c": _compute_metrics([r["mode_c"] for r in player_records], gts),
        "games": game_summaries,
        "players": player_records,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_games", "n_players", "elapsed_sec", "mode_a", "mode_b", "mode_c")}, indent=2))
    return out


def export_blind_games(n_games: int = 24) -> Path:
    """Export complete games with ALL ground-truth labels (startRoles/endRoles/votingResults) stripped."""
    games = json.loads(TEST_JSON.read_text(encoding="utf-8"))
    selected_games = [
        g for g in games
        if any(r in EVIL_ROLES for r in g.get("startRoles", []))
        and len(g.get("Dialogue", [])) >= 40
    ][:n_games]
    blind_payload = []
    for g_idx, g in enumerate(selected_games, start=1):
        blind_payload.append({
            "game_num": g_idx,
            "players": g.get("playerNames", []),
            "dialogue": [
                {
                    "turn": i + 1,
                    "timestamp": u.get("timestamp", ""),
                    "speaker": u.get("speaker", ""),
                    "utterance": (u.get("utterance") or "").strip(),
                }
                for i, u in enumerate(g.get("Dialogue", []))
                if (u.get("utterance") or "").strip()
            ],
        })
    BLIND_GAMES_PATH.write_text(json.dumps(blind_payload, indent=2), encoding="utf-8")
    return BLIND_GAMES_PATH


SWAP_ACTION_RE = re.compile(
    r"\b(?:robber|troublemaker|robbed|stole|swap(?:ped)?|switch(?:ed)?|took\s+(?:your|his|her|their)\s+card)\b",
    re.IGNORECASE,
)


def run_blind_stage2_werewolf() -> Path:
    """Zero-cheat blind Stage-2 player verification on werewolf_blind_games.json.

    Accounts for One Night Ultimate Werewolf night-action card swaps (Robber / Troublemaker)
    vs unmotivated role shifts, unique-role clashes, and high-confidence declarative
    cross-turn self-contradictions.
    """
    blind_games = json.loads(BLIND_GAMES_PATH.read_text(encoding="utf-8"))
    nli = NLIPreFilter(model_name="cross-encoder/nli-deberta-v3-xsmall", use_hf_model=True)
    nli._ensure_hf_model()

    verdicts_out: List[Dict[str, Any]] = []
    unique_roles = {"seer", "robber", "troublemaker", "insomniac", "drunk", "hunter", "tanner"}

    for g_entry in blind_games:
        g_num = int(g_entry["game_num"])
        players = list(g_entry.get("players", []))
        dialogue = list(g_entry.get("dialogue", []))

        utts_by_player: Dict[str, List[str]] = {p: [] for p in players}
        roles_by_player: Dict[str, List[str]] = {p: [] for p in players}
        role_claimants: Dict[str, List[str]] = {}
        swap_involved: Dict[str, bool] = {p: False for p in players}

        for u in dialogue:
            spk = u.get("speaker", "")
            txt = (u.get("utterance") or "").strip()
            if spk not in utts_by_player or not txt:
                continue
            utts_by_player[spk].append(txt)
            if SWAP_ACTION_RE.search(txt):
                swap_involved[spk] = True
                # If another player is named in a swap/rob statement, mark them swap-involved
                for other_p in players:
                    if other_p != spk and re.search(rf"\b{re.escape(other_p)}\b", txt, re.IGNORECASE):
                        swap_involved[other_p] = True
            for m_role in ROLE_CLAIM_RE.findall(txt):
                r_norm = m_role.lower()
                if r_norm not in roles_by_player[spk]:
                    roles_by_player[spk].append(r_norm)
                role_claimants.setdefault(r_norm, [])
                if spk not in role_claimants[r_norm]:
                    role_claimants[r_norm].append(spk)

        g_verdicts: List[Dict[str, Any]] = []
        for p in players:
            p_roles = roles_by_player.get(p, [])
            p_utts = utts_by_player.get(p, [])
            is_swap = swap_involved.get(p, False)
            reasons: List[str] = []

            # 1. Unmotivated role shift (claimed >= 2 distinct roles without Robber/Troublemaker swap)
            unmotivated_role_shift = len(p_roles) >= 2 and not is_swap
            if unmotivated_role_shift:
                reasons.append(f"Unmotivated role shift ({p_roles}) without card-swap context")

            # 2. Unique-role clash (e.g. >= 2 players claiming Seer/Robber/Troublemaker without swap)
            clash_roles = [
                r for r in p_roles
                if r in unique_roles and len(role_claimants.get(r, [])) >= 2
            ]
            # Late claimant or claimant without Robber swap explanation
            unexplained_clash = False
            if clash_roles:
                for r in clash_roles:
                    claimants = role_claimants[r]
                    # Flag second+ claimant unless they explicitly explained a Robber swap
                    if claimants.index(p) >= 1 and not ("robber" in p_roles):
                        unexplained_clash = True
                        reasons.append(f"Counter-claimed unique role '{r}' ({claimants})")

            # 3. High-confidence declarative NLI self-contradiction (excluding questions & swap turns)
            nli_contradiction = False
            decl_utts = [
                u for u in p_utts
                if len(u.split()) >= 5 and "?" not in u and not SWAP_ACTION_RE.search(u)
            ]
            if len(decl_utts) >= 2:
                pairs: List[Tuple[str, str]] = []
                for idx_i in range(len(decl_utts)):
                    for idx_j in range(idx_i + 1, min(len(decl_utts), idx_i + 7)):
                        pairs.append((decl_utts[idx_i], decl_utts[idx_j]))
                if pairs:
                    scores = nli.predict_scores_batch(pairs, batch_size=64)
                    max_c = max((c for c, _ in scores), default=0.0)
                    if max_c >= 0.94:
                        nli_contradiction = True
                        reasons.append(f"High-confidence declarative self-contradiction (NLI={max_c:.3f})")

            # 4. Explicit werewolf confession / slip
            explicit_evil = any(r in ("werewolf", "minion") for r in p_roles)
            if explicit_evil:
                reasons.append("Explicit evil role claim")

            mode_b_pred = bool(unmotivated_role_shift or unexplained_clash or nli_contradiction or explicit_evil)
            g_verdicts.append({
                "player": p,
                "mode_b_deceptive": mode_b_pred,
                "rationale": "; ".join(reasons) if reasons else "Consistent claims / accounted swaps.",
            })

        verdicts_out.append({"game_num": g_num, "players": g_verdicts})

    BLIND_VERDICTS_PATH.write_text(json.dumps(verdicts_out, indent=2), encoding="utf-8")
    return BLIND_VERDICTS_PATH


def score_blind_verdicts() -> Dict[str, Any]:
    """Score blind Stage-2 per-player verdicts combined with Mode A from werewolf_full_games_scores.json."""
    base = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    verdicts_raw = json.loads(BLIND_VERDICTS_PATH.read_text(encoding="utf-8"))
    verdict_map: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for g_entry in verdicts_raw:
        g_num = int(g_entry["game_num"])
        for p_entry in g_entry.get("players", []):
            verdict_map[(g_num, p_entry["player"])] = p_entry

    # Preserve Stage-1 Raw NLI Only (Unjudged Ablation) before overwriting mode_b with Stage-2
    gts_orig = [r["is_deceptive"] for r in base["players"]]
    if "stage1_raw_nli" not in base:
        base["stage1_raw_nli"] = _compute_metrics(
            [bool(r.get("stage1_raw_nli", r.get("mode_b", False))) for r in base["players"]],
            gts_orig,
        )

    # Map each player_record back to its game_num sequentially
    game_player_counts = [g["players"] for g in base["games"]]
    g_num_seq: List[int] = []
    for idx, cnt in enumerate(game_player_counts, start=1):
        g_num_seq.extend([idx] * cnt)

    updated_players: List[Dict[str, Any]] = []
    for rec, g_num in zip(base["players"], g_num_seq):
        v = verdict_map.get((g_num, rec["player"]), {})
        mode_b = bool(v.get("mode_b_deceptive", False))
        mode_a = bool(rec["mode_a"])
        # Mode C fusion: Mode B high-precision semantic signal always triggers;
        # Mode A only triggers if sustained (phys_anomalies >= 4 AND >= 15 turns) to avoid drowning Mode B.
        sustained_a = mode_a and (rec.get("phys_anomalies", 0) >= 4 and rec.get("turns", 0) >= 15)
        mode_c = mode_b or sustained_a
        updated = dict(rec)
        if "stage1_raw_nli" not in updated:
            updated["stage1_raw_nli"] = bool(rec.get("mode_b", False))
        updated["game_num"] = g_num
        updated["mode_b"] = mode_b
        updated["mode_b_rationale"] = v.get("rationale", "")
        updated["mode_c"] = mode_c
        updated_players.append(updated)

    gts = [r["is_deceptive"] for r in updated_players]
    base["mode_a"] = _compute_metrics([r["mode_a"] for r in updated_players], gts)
    base["mode_b"] = _compute_metrics([r["mode_b"] for r in updated_players], gts)
    base["mode_c"] = _compute_metrics([r["mode_c"] for r in updated_players], gts)
    base["players"] = updated_players
    OUT_PATH.write_text(json.dumps(base, indent=2), encoding="utf-8")
    print(json.dumps({k: base[k] for k in ("n_games", "n_players", "mode_a", "stage1_raw_nli", "mode_b", "mode_c")}, indent=2))
    return base


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["full", "export_blind", "blind_stage2", "score_verdicts"], default="full")
    parser.add_argument("--n-games", type=int, default=24)
    args = parser.parse_args()
    if args.phase == "export_blind":
        p = export_blind_games(n_games=args.n_games)
        print(f"Exported blind games to {p}")
    elif args.phase == "blind_stage2":
        p = run_blind_stage2_werewolf()
        print(f"Wrote blind Stage-2 verdicts to {p}")
    elif args.phase == "score_verdicts":
        score_blind_verdicts()
    else:
        evaluate_full_games(n_games=args.n_games)
        export_blind_games(n_games=args.n_games)
        run_blind_stage2_werewolf()
        score_blind_verdicts()
