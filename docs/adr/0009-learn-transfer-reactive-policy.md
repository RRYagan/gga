# ADR 0009: Learn & Transfer Reactive Policy (No Hardcoding)

## Status
**Proposed** — 2026-12-21

## Context

The agent fails because:
1. **System 2 VLM fails** → no game-specific guidance → falls back to generic sequences
2. **JEPA/LeWM trained on synthetic data** → latent space meaningless → CEM can't select actions
3. **No game-specific configs** → agent uses generic key pool regardless of game

The fix is **learn & transfer** (no hardcoding), using the game's available controls from the protocol.

## Decision

### 1. Configurator (Game-Specific Configs, No Hardcoding)

**Design**: Parse game info (obs_info) to configure agent behavior dynamically.

```python
class GameConfigurator:
    """Configure agent behavior from game info, no hardcoding."""
    
    def configure(self, obs_info: dict):
        # Parse controls from protocol (obs_info.controls)
        controls = obs_info.get("controls", "")
        self.available_controls = self._parse_controls(controls)
        
        # Parse description to infer game mechanics
        description = obs_info.get("description", "")
        self.game_mechanics = self._infer_mechanics(description)
        
        # Configure agent behavior dynamically
        self.key_pool = self._select_key_pool(self.available_controls)
        self.click_targets = self._select_click_targets(self.game_mechanics)
```

**Rationale**: Configurator uses game's available controls (from protocol) to configure agent behavior dynamically, no hardcoding.

### 2. Cost Module (Reactive Policy)

**Design**: Evaluate cost of different plans/actions → reactive policy.

```python
class CostModule:
    """Evaluate cost of plans/actions → reactive policy."""
    
    def evaluate(self, action: dict, plan: dict):
        # Cost of action (time, resources, risk)
        action_cost = self._calculate_action_cost(action)
        
        # Cost of plan (horizon, complexity)
        plan_cost = self._calculate_plan_cost(plan)
        
        # Cost of fallback (generic vs game-specific)
        fallback_cost = self._calculate_fallback_cost(action)
        
        # Reactive policy based on cost
        return self._select_reactive_policy(action_cost, plan_cost, fallback_cost)
```

**Rationale**: Cost module evaluates cost of different plans/actions → reactive policy, adapts to game-specific mechanics.

### 3. Learn & Transfer (JEPA/LeWM, Cross-Game)

**Design**: JEPA/LeWM learns from gameplay across games, transfers learned knowledge to new games.

```python
class LeWMEncoder:
    """Learn latent space from gameplay across games."""
    
    def train(self, frames: torch.Tensor):
        # Train on real game frames across multiple games
        # Learn latent space from real game frames
        
    def transfer(self, new_frames: torch.Tensor):
        # Transfer learned latent space to new game
        # Adapt to new game mechanics
```

**Rationale**: JEPA/LeWM learns from gameplay across games, transfers learned knowledge to new games.

## Architecture Design

### Perception

- **Protocol**: `obs_info` provides game info (description, controls, remaining_s)
- **Controller**: `_extract_frame` extracts frame from obs
- **Pixel delta tracker**: measures frame-to-frame change (stall detection)
- **State flags**: track menu/gameover, control mode, allowed keys, stalled frames

### Actor

- **System 1 reflex**: fast action selection (<15 ms), uses key_pool, click_targets, pointer features
- **System 2 planner**: async VLM planner (fails when VLM unavailable)
- **Controller**: dual-speed controller, precedence: safety → System 2 → System 1 → skip fallback

### World Model (JEPA/LeWM)

- **Encoder**: resnet18 backbone → projector → BatchNorm1d (isotropic Gaussian latent space)
- **Predictor**: 4 AdaLN-Zero blocks, action conditioning, causal rollout (z_{t+1}=f(z_t,a_t))
- **CEM planner**: batched cross-entropy method, scoring with goal/novelty/survival weights

### Memory

- **Ring buffer**: shared-memory ring buffer in host RAM, zero-copy step capture
- **Zarr writer**: async Zarr v3 writer, chunked arrays, episode boundaries
- **State flags**: runtime state flags (menu/gameover, control mode, allowed keys, rejected actions)
- **History**: obs.history provides recent frames

## Consequences

- **No hardcoding**: agent learns and transfers across games, using game's available controls
- **Reactive policy**: cost module evaluates cost → reactive policy, adapts to game-specific mechanics
- **Cross-game learning**: JEPA/LeWM learns from gameplay across games, transfers to new games
- **More games**: submission can run more games (private leaderboard), agent adapts dynamically

## Verification

1. Run browser game with configurator → check telemetry flags
2. Check `wm_skip_reason` → should be "none" (CEM triggered)
3. Check `used_cem` → should be true (CEM used)
4. Check scores → should improve (asteroid dollars, blarglike floor×nutrients, etc.)