# Discourse Consistency Engine (`dce`)

`dce` tracks cross-turn semantic consistency and speaker-relative vocal/facial shifts in multi-turn English conversations. It pairs a 2-stage NLI + LLM claims ledger with per-speaker Bayesian-shrinkage baselines and a strict boundary that keeps physiological metrics out of LLM prompts until text verdicts are locked.

> **Scope & Non-Diagnostic Notice:** `dce` is a research tool for discourse coherence and cognitive-load telemetry, **not** a lie detector. Vocal jitter, shimmer, pitch shifts, and blink rates reflect cognitive load, emotional arousal, or microphone acoustics just as strongly as deception, and isolated short clips of unfamiliar speakers cannot reliably separate truthful stress from rehearsed falsehood.

## How It Works

1. **Audio / Video Extraction (`audio_dsp.py`, `vision_face.py`)**: Decodes 16 kHz PCM + 15 FPS RGB via PyAV, transcribes with `faster-whisper` (`small.en`), extracts Praat/eGeMAPS prosody (`f0_semitone_sd`, `jitter_local_pct`, `shimmer_local_pct`, `hnr_db`, `spectral_slope_db`, `alpha_ratio_db`, `loudness_db`), and measures MediaPipe `FaceLandmarker` blink rate, AUs, and gaze (gated to frontal faces `|yaw| <= 20°`).
2. **Audio Quality Gates**: Detects reverberation/clipping and VoIP/Zoom noise-gate spoofing (`acoustic_snr_db` artificially ~60 dB), disabling unreliable perturbation features (`jitter`/`shimmer`/`hnr`) before baseline updates.
3. **Per-Speaker Baselines (`BaselineStore`)**: Decouples location shrinkage (`k_mu = 3.0` for acoustic/visual, `0.0` for timing after warm-up) and scale shrinkage (`k_sigma = 6.0`), bypasses z-score outlier rejection during warm-up (`n_eff < 3`) so room mics adapt, and scores turns via block-diagonal regularized Mahalanobis distance (`math_core.py`).
4. **State-Locked 5-Tool MCP Workflow (`dce.mcp_server`)**:
   - `dce_ingest_media`: Extracts audio/video features into locked backend memory (supports `async_mode=True` background execution) and returns only firewall-safe transcripts with low-probability word markers (`[word? p=0.52 | alt: ...]`).
   - `dce_get_job_status`: Polls asynchronous media ingestion progress and retrieves completed firewall-safe transcripts.
   - `dce_submit_verdicts`: Validates `turn_id` references, downgrades phonetic-fragile collisions to `NEEDS_AUDIO_REVIEW`, and locks text verdicts.
   - `dce_unlock_signals`: Refuses (`FIREWALL_LOCKED`) until verdicts are submitted; then unlocks `BaselineStore` + Mahalanobis scores and writes JSONL replay logs.
   - `dce_slice_turn_audio`: Exports a 3-second 16 kHz WAV clip for human review.

## Quick Start

```bash
git clone https://github.com/kaopadsaparod/Conversational-Behavior-Analysis.git
cd Conversational-Behavior-Analysis

# Core + test runner only
pip install -e ".[dev]"

# Full audio/video extraction (CPU / macOS — cross-platform, includes PyAV `av`)
pip install -e ".[dev,audio,vision]"

# Add DeBERTa-v3 NLI pre-filter (`transformers`, `torch`, `sentencepiece`)
pip install -e ".[dev,audio,vision,nli]"

# Optional NVIDIA CUDA acceleration for faster-whisper (Linux / Windows)
pip install -e ".[dev,audio,vision,cuda,nli]"
# For GPU-accelerated DeBERTa NLI pre-filtering, install CUDA PyTorch:
# pip install torch --index-url https://download.pytorch.org/whl/cu124

# Optional LLM / UI extras
pip install -e ".[llm,ui]"
```

Run the test suite:

```bash
python -m pytest -q
```

Start the stdio MCP server:

```bash
python -m dce.mcp_server
```

## Verified Benchmarks

All benchmarks were run with real extractors (`faster-whisper 1.2.1`, `praat-parselmouth 0.4.7`, `mediapipe 1.2.3`, `av 19.0.2`, `cross-encoder/nli-deberta-v3-xsmall`) and blinded inputs (filenames and ground-truth labels stripped before reasoning). Detailed tables and failure analyses are in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md).

### Unit & Integration Tests
- `python -m pytest -q`: **182 passed** (including `tests/test_production_hardening.py`, `tests/test_cuda_acceleration.py`, and `tests/test_tech_debt_hardening.py`)
- MCP stdio cold-start (`initialize` + `tools/list`): **0.1218s** (`< 0.2s`, 5 tools)

### DECODE Contradiction Pipeline (`dev.jsonl`, 100 & 300 Balanced Samples)
Same-speaker raw utterance pairs with clause splitting, Turn-0 context, and `nli_threshold = 0.72` (95% CIs via 10,000-iteration stratified bootstrap):

| Split / Stage | TP | FP | TN | FN | Precision | Recall | F1 [95% CI] | Accuracy [95% CI] | LLM Calls Saved |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| `N=100` Stage 1 (`DeBERTa-v3-xsmall >= 0.72`) | 48 | 35 | 15 | 2 | 0.5783 | 0.9600 | 0.7218 `[0.6769, 0.7656]` | 0.6300 `[0.5600, 0.7000]` | 1,787 / 3,135 (57.0%) |
| **`N=100` Full 2-Stage (Stage 1 + Blind Stage 2)** | **47** | **0** | **50** | **3** | **1.0000** | **0.9400** | **0.9691** `[0.9247, 1.0000]` | **0.9700** `[0.9300, 1.0000]` | **1,787 / 3,135 (57.0%)** |
| `N=300` Stage 1 (`utterance`, `>= 0.72`) | 146 | 115 | 35 | 4 | 0.5594 | 0.9733 | 0.7105 | 0.6033 | 2,776 |
| `N=300` Stage 1 (`clause_spo`, `>= 0.72`) | 148 | 128 | 22 | 2 | 0.5362 | **0.9867** | 0.6948 | 0.5667 | **9,093** |

### RLDD Full-Dataset Speaker-Grouped 5-Fold OOF CV (`N=121` videos, 32 speakers) & 24 Mixed Wild Videos
Across **all 121 RLDD videos** (`61 Deceptive / 60 Truthful`) under strict speaker-grouped 5-fold out-of-fold CV (`StratifiedGroupKFold(n_splits=5)`):
- `Mode A (Physio)`: `Acc = 0.4959 [0.4298, 0.5620]`, `BalAcc = 0.4988`, `F1 = 0.2278 [0.1067, 0.3488]`, `p_maj = 0.6075`
- `Mode B (Symmetric Blind Semantic NLI+Evasion)`: `Acc = 0.4959 [0.4463, 0.5455]`, `BalAcc = 0.4993`, `FP = 5/60` (Specificity `91.7%`), `Prec = 0.5000`, `F1 = 0.1408 [0.0303, 0.2532]`, `p_maj = 0.6075`
- `Mode C (Fusion)`: `Acc = 0.4876 [0.4132, 0.5620]`, `BalAcc = 0.4896`, `F1 = 0.3261 [0.2000, 0.4444]` (McNemar vs A: `p = 1.0000`)

This empirically confirms that isolated short-clip physiology and single-clip transcripts cannot reliably separate truthful stress from rehearsed deception. On the 24-clip held-out mixed split:

### 24 Mixed Wild Videos (`12 RLDD Test/` + `12 Werewolf-YouTube` 20s sub-clips)
Recalibrated on 54 `RLDD Train/` Truthful clips (`priors_wild_video_en.json`, causal 10s rolling blink rate, block-diagonal voice correlations), frontal-gated AUs/gaze (`|yaw| <= 20°`), neutral fillers excluded from `df`, and 5-fold `Train/` CV threshold (`mean(d_sq/df) >= 1.8` across `>= 2` turns with `df >= 4`):

| Split | Mode | TP | FP | TN | FN | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall (`n=24`) | Mode A (Physio) | 0 | 1 | 11 | 12 | 0.0000 | 0.0000 | 0.0000 | 0.4583 |
| Overall (`n=24`) | **Mode B (Semantic)** | **3** | **1** | **11** | **9** | **0.7500** | **0.2500** | **0.3750** | **0.5833** |
| Overall (`n=24`) | Mode C (Fusion) | 3 | 2 | 10 | 9 | 0.6000 | 0.2500 | 0.3529 | 0.5417 |
| `RLDD Test/` (`n=12`) | Mode A (Physio) | 0 | 1 | 5 | 6 | 0.0000 | 0.0000 | 0.0000 | 0.4167 |
| `RLDD Test/` (`n=12`) | **Mode B (Semantic)** | **2** | **0** | **6** | **4** | **1.0000** | **0.3333** | **0.5000** | **0.6667** |
| `RLDD Test/` (`n=12`) | Mode C (Fusion) | 2 | 1 | 5 | 4 | 0.6667 | 0.3333 | 0.4444 | 0.5833 |
| `Werewolf` 20s (`n=12`) | Mode A (Physio) | 0 | 0 | 6 | 6 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| `Werewolf` 20s (`n=12`) | Mode B & Mode C | 1 | 1 | 5 | 5 | 0.5000 | 0.1667 | 0.2500 | 0.5000 |

### Longitudinal `Werewolf-Among-Us` Games (`6-Game Blind Judge n=26` & `24-Game Expanded N=110`)
Evaluated chronologically from Turn 1 to end of game with per-player `BaselineStore` adaptation (`n_eff >= 3`) (`Werewolf/Minion` vs Villager-team):

| Split | Mode | N | Precision | Recall | F1 [95% CI] | Accuracy [95% CI] |
|---|---|---:|---:|---:|---|---|
| 6 Games (Blind Stage-2) | Mode A (In-Game Baseline) | 26 | 0.3077 | 0.5000 | 0.3810 `[0.1176, 0.6087]` | 0.5000 `[0.3077, 0.6923]` |
| 6 Games (Blind Stage-2) | Mode B (Blind Stage-2 Reasoning) | 26 | 0.4444 | 0.5000 | 0.4706 `[0.1538, 0.7368]` | 0.6538 `[0.4615, 0.8462]` |
| 6 Games (Blind Stage-2) | **Mode C (Neuro-Symbolic Fusion)** | 26 | **0.4615** | **0.7500** | **0.5714** `[0.3636, 0.7619]` | **0.6538** `[0.4615, 0.8462]` |
| **24 Games (Expanded)** | **Mode A (In-Game Physio Baseline)** | **110** | 0.3333 | 0.1250 | 0.1818 `[0.0465, 0.3404]` | `0.6727` `[0.6182, 0.7273]` (BalAcc `0.5112`, vs maj `70.91%`: `p=0.8280`, Fisher `p=0.7428`) |
| **24 Games (Expanded)** | **Stage-1 Raw NLI Only (Unjudged Ablation — No Stage-2 Judge)** | **110** | 0.2710 | 0.9062 | 0.4173 `[0.3704, 0.4507]` | `0.2636` `[0.2273, 0.2909]` (BalAcc `0.4531`, McNemar vs A: `p=4.27e-6`) |
| **24 Games (Expanded)** | **Mode B (Symmetric Stage-2 Verifier)** | **110** | **0.3200** | 0.2500 | 0.2807 `[0.1356, 0.4308]` | `0.6273` `[0.5455, 0.7000]` (BalAcc **`0.5160`**, McNemar vs S1: **`p=1.13e-5`**) |
| **24 Games (Expanded)** | **Mode C (2-Stage Fusion)** | **110** | **0.3200** | 0.2500 | 0.2807 `[0.1356, 0.4308]` | `0.6273` `[0.5455, 0.7000]` (BalAcc **`0.5160`**, McNemar vs A: `p=0.4583`) |

## Repository Layout

```
├── BENCHMARK_REPORT.md              # Full benchmark report & failure analysis (Thai)
├── config/
│   ├── default.yaml                 # Engine configuration
│   └── mcp_config.example.json      # Example stdio MCP configuration
├── data/
│   ├── demo_session.jsonl           # Bundled 12-turn demo session for dashboard fallback
│   ├── priors_en.json               # Literature population priors
│   └── priors_wild_video_en.json    # 54-clip RLDD Train-Truthful priors
├── src/dce/
│   ├── mcp_server.py                # 5-tool state-locked stdio MCP server
│   ├── schemas.py                   # Pydantic v2 models & NaN/Inf sanitization
│   ├── math_core.py                 # Semitone, weighted median/MAD, Mahalanobis, ZNCC
│   ├── baseline_store.py            # Shrinkage baselines, anchor locking, warm-up gate
│   ├── speaker_registry.py          # Speaker centroid tracking
│   ├── vad_endpointing.py           # Dual-level VAD & speculative ASR mailbox
│   ├── recorder.py                  # Deterministic JSONL replay recorder
│   ├── pipeline.py                  # Windows spawn multiprocessing pipeline
│   ├── extractors/                  # Audio (Parselmouth/Whisper) & Vision (MediaPipe)
│   └── reasoning/                   # ClaimsLedger, NLIPreFilter, templates, LLM adapter
├── benchmarks/                      # Reproducible DECODE, audio stress, RLDD & Werewolf scripts
└── tests/                           # 182 unit & integration tests
```

## License

GNU General Public License v3.0 (GPL-3.0-or-later). See [LICENSE](LICENSE) for the full license text (including copyleft obligations for derivative works, source distribution, and patent/liability terms). External datasets (e.g., RAVDESS CC BY-NC-SA 4.0) remain subject to their respective licenses.
