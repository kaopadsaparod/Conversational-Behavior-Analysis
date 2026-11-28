# Overnight Execution Summary

All remaining items have been completed autonomously with real backends (`faster-whisper`, `praat-parselmouth`, `mediapipe`, `av`, `cross-encoder/nli-deberta-v3-xsmall`) and without running `git push`.

## 1. RLDD-121 Speaker-Grouped 5-Fold OOF CV (`benchmarks/run_rldd_121_full.py`)
- **Bugs fixed in `benchmarks/run_rldd_121_full.py`:**
  1. Passed `priors=priors.features` (instead of `PriorsData` object) to `compute_mahalanobis()` in `_score_clip_with_priors()`.
  2. Replaced the greedy absolute-error objective in `stratified_group_kfold()` with marginal L2 variance minimization across positive and negative counts so all 5 speaker-grouped folds are populated (previously folds 4 and 5 were empty due to `g_pos == 0` speakers collapsing into fold 3).
- **Verified Speaker-Grouped 5-Fold OOF Results (`N=121`, 32 unique speakers, 0 speaker overlap across folds, 10,000-iter stratified bootstrap):**
  - `Mode A (Physio)`: `Acc = 0.4959 [0.4298, 0.5620]`, `BalAcc = 0.4988`, `F1 = 0.2278 [0.1067, 0.3488]`, `TP=9, FP=9, FN=52, TN=51` (`p_maj = 0.6075`, Fisher `p = 1.0000`)
  - `Mode B (Blind Semantic NLI+Evasion)`: `Acc = 0.5041 [0.4215, 0.5868]`, `BalAcc = 0.5055`, `F1 = 0.4118 [0.2921, 0.5273]`, `TP=21, FP=20, FN=40, TN=40` (`p_maj = 0.5363`, Fisher `p = 1.0000`)
  - `Mode C (Fusion)`: `Acc = 0.4793 [0.3884, 0.5702]`, `BalAcc = 0.4795`, `F1 = 0.4706 [0.3652, 0.5692]`, `TP=28, FP=30, FN=33, TN=30` (McNemar C vs A: `p = 0.8746`)
  - Output saved to `benchmarks/results/rldd_121_oof_scores.json`.

## 2. Expanded 24-Game `Werewolf-Among-Us` Evaluation (`N=110` Players)
- Ran `python benchmarks/run_werewolf_full_games.py --phase full --n-games 24` (`74.07s`) + 10,000-iteration stratified bootstrap & McNemar tests (`benchmarks/results/werewolf_full_games_scores.json`):
  - `Mode A (In-Game Physio Baseline)`: `TP=8, FP=18, FN=24, TN=60`, `Acc = 0.6182 [0.5364, 0.6909]`, `BalAcc = 0.5096 [0.4243, 0.6006]`, `F1 = 0.2759 [0.1224, 0.4211]` (`p_maj = 0.9845`, Fisher `p = 0.8099`)
  - `Stage-1 Raw NLI Only (Unjudged Ablation)`: `TP=29, FP=78, FN=3, TN=0`, `Acc = 0.2636 [0.2273, 0.2909]`, `BalAcc = 0.4531 [0.3906, 0.5000]`, `F1 = 0.4173 [0.3704, 0.4507]` (McNemar A vs S1 `p = 1.69e-5`)
  - `Mode B (Blind Stage-2 Deterministic Verifier)`: `TP=28, FP=69, FN=4, TN=9`, `Acc = 0.3364 [0.2818, 0.4000]`, `BalAcc = 0.4952 [0.4255, 0.5585]`, `F1 = 0.4341 [0.3833, 0.4769]`, `Recall = 0.8750 [0.7500, 0.9688]` (McNemar B vs S1 `p = 0.0215`)
  - `Mode C (2-Stage Fusion)`: `TP=28, FP=72, FN=4, TN=6`, `Acc = 0.3091 [0.2545, 0.3636]`, `BalAcc = 0.4760 [0.4099, 0.5357]`, `F1 = 0.4242 [0.3750, 0.4662]`, `Recall = 0.8750` (McNemar C vs A `p = 1.83e-4`)

## 3. Expanded 300-Sample `DECODE` Scaling + `utterance` vs `clause_spo`
- Evaluated on 300 balanced `dev.jsonl` dialogues (150 Pos / 150 Neg, `seed=42`, `nli_threshold=0.72`), saved to `benchmarks/results/decode_300_scaling.json`:
  - `Lexical Heuristic (thr=0.50, 0.20s)`: `TP=47, FP=36, FN=103, TN=114`, `Prec=0.5663`, `Rec=0.3133`, `F1=0.4034`, `Acc=0.5367`, `llm_calls_saved=8,952`
  - `DeBERTa-v3-xsmall (utterance, 8.63s)`: `TP=146, FP=115, FN=4, TN=35`, `Prec=0.5594`, `Rec=0.9733`, `F1=0.7105`, `Acc=0.6033`, `llm_calls_saved=2,776`
  - `DeBERTa-v3-xsmall (clause_spo, 9.85s)`: `TP=148, FP=128, FN=2, TN=22`, `Prec=0.5362`, `Rec=0.9867`, `F1=0.6948`, `Acc=0.5667`, `llm_calls_saved=9,093`

## 4. Production Packaging, Verification & Git Commit
- **`data/demo_session.jsonl`**: Populated with 12-turn real replay (`35,523` bytes `<= 50 KB`), explicitly whitelisted in `.gitignore` (`!data/demo_session.jsonl`), and wired as automatic fallback in `app/dashboard.py` when `data/session.jsonl` is absent.
- **`python -m pytest -q`**: `172 passed in 21.16s` (0 failed).
- **MCP Cold-Start (`python -m dce.mcp_server`)**: `0.1297s` (`< 0.2s`) for `initialize` + `tools/list` (5 tools).
- **Docs Synchronized**: Updated `README.md` and `BENCHMARK_REPORT.md` with all verified numbers.
- **Git**: Verified `.gitignore` exclusions (no `.pkl`, `_hidden_*`, `_blind_*`, or media files staged) and created a clean local commit without `git push`.
