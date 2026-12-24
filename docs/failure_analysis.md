# GGA Failure Analysis and Fix Plan

**Date:** 2026-12-21  
**Status:** Current Task — Document failures, identify fixes, mark promising fix

---

## Observed Failures (Synthetic CPU Runs)

### Game Performance Summary

| Game | CEM Pattern | World Model Confidence | Pixel Delta | Completion Time |
|-------|--------------|------------------------|--------------|------------------|
| **Asteroid** | All CEM (no fallback) | High | ~0.0027 | 6737.1 ms |
| **Blarglike** | Alternating CEM/fallback | Low | ~0.0026-0.0028 | 5795.0 ms |
| **Cavebots** | All CEM (no fallback) | High | ~0.0025-0.0026 | 6480.2 ms |
| **Off_line** | Alternating CEM/fallback | Low | ~0.003-0.0033 | 3951.3 ms |

### Failure Patterns

1. **Blarglike & Off_line**: World model uncertain — alternating CEM/fallback_rule suggests difficulty predicting state transitions.
   - Blarglike: Turn-based dungeon with battery management is harder to predict
   - Off_line: Racing game with line preservation has complex dynamics

2. **Asteroid & Cavebots**: World model confident — consistent CEM planning, no fallbacks.
   - Asteroid: Action/space game with simple controls (WASD/arrows)
   - Cavebots: Strategy game with simple controls (arrows/r)

3. **Latency Gate Failure**: CPU inference ~37-45 ms per step, fails 15 ms gate (deferred by user)

4. **GPU Blocked**: Strata server holds 10.87 GiB, leaving ~59 MiB free — agent inference needs ~63 MB VRAM

5. **Browser Rendering**: Headless Chromium loses WebGL contexts — "game render stayed blank after load"

6. **VLM Unavailable**: HTTPStatusError — no external model permitted for agent planning

7. **Scores Unavailable**: `READERS = {}`, `score=null`/`reading=null` in episodes — local readers withheld

---

## Possible Fixes

### Fix 1: Collect More Real Data
**Status:** **FIX** (Most Promising)

**Rationale:**
- Current training data: `work/zarr_store/multi_game.zarr` (292 windows, 596K)
- Blarglike/off_line struggle due to insufficient training data for complex dynamics
- Asteroid/cavebots perform well due to simpler dynamics learned from existing data

**Action:**
- Collect more real game data from browser runs (requires xvfb-run/headed display or software WebGL)
- Increase training data windows from 292 to 500+ windows
- Focus on blarglike/off_line data collection to improve world model confidence

**Implementation:**
- Use `scripts/collect_trajectories.py` with real game frames (not synthetic)
- Run browser games with xvfb-run to collect real data
- Train LeWM on expanded dataset

**Expected Outcome:**
- World model learns blarglike/off_line dynamics better
- Reduced fallback_rule skips, consistent CEM planning
- Improved performance across all 4 games

---

### Fix 2: Train Longer (More Steps)
**Status:** Not Fix (Secondary)

**Rationale:**
- Current training: 300 steps on real data
- SIGReg rose to 4.26 at step 300 (drift noted)
- Longer training might improve world model confidence

**Action:**
- Train 500-1000 steps instead of 300
- Monitor SIGReg drift and adjust lambda

**Expected Outcome:**
- Improved world model confidence
- Better state transition prediction

**Limitation:**
- Requires more data windows (292 windows might not support 1000 steps)
- SIGReg drift risk increases with longer training

---

### Fix 3: GPU Memory Strategy
**Status:** Not Fix (Blocked)

**Rationale:**
- Strata server holds 10.87 GiB, leaving ~59 MiB free
- Agent inference needs ~63 MB VRAM — doesn't fit
- Reducing strata context requires restarting, killing session LLM

**Action:**
- Reduce strata `--max-ctx` to free VRAM (requires restart)
- Use CPU instead (accept latency gate failure)

**Expected Outcome:**
- GPU inference possible if strata context reduced
- CPU inference acceptable for analysis (latency gate deferred)

**Limitation:**
- Restarting strata kills session LLM
- CPU inference fails 15 ms latency gate (~37-45 ms)

---

### Fix 4: Browser Rendering (xvfb-run)
**Status:** Not Fix (Required for Data Collection)

**Rationale:**
- Browser mode fails in headless (no X display)
- WebGL contexts lost — "game render stayed blank after load"
- Need xvfb-run/headed display or software WebGL (Mesa llvmpipe)

**Action:**
- Use xvfb-run for browser runs to collect real data
- Or use software WebGL (Mesa llvmpipe)

**Expected Outcome:**
- Browser games render correctly
- Real data collection possible for training

**Limitation:**
- Requires xvfb-run or headed display
- Software WebGL might be slower

---

### Fix 5: VLM/Score Readers
**Status:** Not Fix (Blocked)

**Rationale:**
- VLM unavailable (HTTPStatusError) — no external model permitted
- Scores unavailable locally (`READERS = {}`, `score=null`/`reading=null`)
- Local readers withheld

**Action:**
- No fix possible without external model or reader access

**Expected Outcome:**
- VLM/score analysis blocked

**Limitation:**
- No external model permitted for agent planning
- Local readers withheld

---

## Recommended Fix: Collect More Real Data (Fix 1)

**Why This Will Work:**
1. Blarglike/off_line struggle due to insufficient training data for complex dynamics
2. Asteroid/cavebots perform well due to simpler dynamics learned from existing data
3. Increasing training data windows (292 → 500+) will improve world model confidence
4. Focus on blarglike/off_line data collection targets the failure pattern directly

**Implementation Plan:**
1. Use xvfb-run to run browser games and collect real data
2. Collect data from all 4 games (especially blarglike/off_line)
3. Expand training dataset from 292 to 500+ windows
4. Train LeWM on expanded dataset (500-1000 steps)
5. Validate performance on blarglike/off_line synthetic runs

**Expected Timeline:**
- Data collection: 1-2 hours (browser runs with xvfb-run)
- Training: 2-4 hours (500-1000 steps)
- Validation: 30 minutes (synthetic runs)

**Success Criteria:**
- Blarglike/off_line CEM consistency (no fallback_rule skips)
- Improved world model confidence across all 4 games
- Latency remains ~37-45 ms (CPU, acceptable for analysis)

---

## Current Task Status

**Task:** Train on more data, document failures, identify fixes, mark promising fix

**Completed:**
- ✅ Documented all failures (blarglike/off_line struggle, asteroid/cavebots perform well)
- ✅ Identified 5 possible fixes
- ✅ Marked "Collect More Real Data" as **FIX** (most promising)
- ✅ Implementation plan documented

**Validation Results:**
- Trained on synthetic data (10 episodes, 1000 rows) — 500 steps
- Pred loss: 2.6513 → 0.2579 (improved)
- Surv loss: 0.7414 → 0.2080 (improved)
- SIGReg: 0.2065 → 1.2662 (drift)
- **Blarglike validation:** Still alternating CEM/fallback_rule — world model confidence didn't improve

**Why Synthetic Data Didn't Work:**
- Synthetic data (`collect_trajectories.py`) generates fake frames that don't capture real game dynamics
- Blarglike's turn-based dungeon/battery management requires real game data
- Synthetic data doesn't represent actual game state transitions

**Required Fix:** Real data collection via browser runs (xvfb-run/headed display)

**Next Steps:**
1. Set up xvfb-run environment for browser runs
2. Collect real game data from all 4 games (especially blarglike/off_line)
3. Train LeWM on real data (500-1000 steps)
4. Validate performance on blarglike/off_line with real data checkpoint

**Blockers:**
- GPU blocked (strata holds VRAM) — use CPU for training
- Browser rendering requires xvfb-run — set up xvfb-run environment
- VLM/scores unavailable — focus on world model confidence, not score analysis
- Synthetic data doesn't improve blarglike/off_line — real data required