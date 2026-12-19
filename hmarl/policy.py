"""Hierarchical policy implementation: High-Level, Mid-Level, Low-Level."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from hmarl.env import (
    get_ball_x, get_ball_position, get_distance, get_player_position,
    get_player_role, ball_owned_by_us,
    ROLE_GK, ROLE_CB, ROLE_LB, ROLE_RB, ROLE_DM, ROLE_CM,
    ROLE_LM, ROLE_RM, ROLE_AM, ROLE_CF,
)

# ---------------------------------------------------------------------------
# Macro strategies (High-Level output)
# ---------------------------------------------------------------------------
STRATEGY_HIGH_PRESSING = 0
STRATEGY_COUNTER_ATTACK = 1
STRATEGY_POSSESSION = 2

MACRO_STRATEGIES = {
    STRATEGY_HIGH_PRESSING: 'High Pressing',
    STRATEGY_COUNTER_ATTACK: 'Counter Attack',
    STRATEGY_POSSESSION: 'Possession Play',
}

# ---------------------------------------------------------------------------
# Sub-goals (Mid-Level output)
# ---------------------------------------------------------------------------
SUBGOAL_ZONAL_MARKING = 0
SUBGOAL_BUILD_UP = 1
SUBGOAL_WING_ATTACK = 2
SUBGOAL_MAN_MARKING = 3
SUBGOAL_CLEARANCE = 4

SUBGOALS = {
    SUBGOAL_ZONAL_MARKING: 'Zonal Marking',
    SUBGOAL_BUILD_UP: 'Build-up',
    SUBGOAL_WING_ATTACK: 'Wing Attack',
    SUBGOAL_MAN_MARKING: 'Man Marking',
    SUBGOAL_CLEARANCE: 'Clearance',
}

NUM_SUBGOALS = 5
SUBGOAL_EMBED_DIM = 16  # Embedding dimension for sub-goal

# 2026-10-17: the sub-goal must actually steer the low-level policy, otherwise
# the hierarchy is decorative and RCI measures nothing.  Measured on the obs103
# checkpoint: swapping the sub-goal input moved the action distribution by
# Jensen-Shannon 4e-5..4e-4 with only 2.5-4.3% argmax flips.  Root cause: the
# embedding vector has norm ~4.2 while the 165-dim observation has norm ~23.6,
# so the shared layers can ignore it.  One scale factor (single choke point,
# both rollout sampling and the PPO update read embeddings through here) makes
# the sub-goal comparable in magnitude to the observation.
SUBGOAL_SCALE = 3.0


# ---------------------------------------------------------------------------
# High-Level Policy (Rule-Based)
# ---------------------------------------------------------------------------
class HighLevelPolicy:
    """Rule-based High-Level Policy: global state -> macro strategy.

    Tabel 5 (BAB_4): Decision logic for π^H.
    """

    def decide(self, game_state: Dict) -> int:
        """Select macro strategy based on global state.

        Rules (extended from thesis Table 5):
        - ball_owned_team != our team -> High Pressing
        - ball_owned_team == our team AND ball_x >= 0.3 -> Counter Attack
        - ball_owned_team == our team AND ball_x < 0.3 ->
            check local numerical advantage at ball position
        """
        ball_x = get_ball_x(game_state)
        has_possession = ball_owned_by_us(game_state, team_id=0)

        if not has_possession:
            return STRATEGY_HIGH_PRESSING

        if ball_x >= 0.3:
            return STRATEGY_COUNTER_ATTACK

        # In midfield/back with ball: check numerical advantage
        ball_pos = get_ball_position(game_state)
        our_near = sum(
            1 for i in range(11)
            if get_distance(get_player_position(game_state, 'left', i), ball_pos) < 0.2
        )
        opp_near = sum(
            1 for j in range(11)
            if get_distance(get_player_position(game_state, 'right', j), ball_pos) < 0.2
        )

        return STRATEGY_COUNTER_ATTACK if our_near > opp_near else STRATEGY_POSSESSION


# ---------------------------------------------------------------------------
# Mid-Level Policy (Rule-Based)
# ---------------------------------------------------------------------------
class MidLevelPolicy:
    """Rule-based Mid-Level Policy: (role, macro_strategy, local_state) -> sub-goal.

    Tabel 6 (BAB_4): Decision logic for π^M.
    """

    # Distance thresholds for spatial decisions (GRF coordinates)
    DEFENSIVE_ZONE_X = -0.2
    ATTACKING_ZONE_X = 0.3
    WING_THRESHOLD_Y = 0.15
    # 2026-10-17: clearance used to trigger whenever ball_x < -0.3, which in
    # the measured leg-3/leg-4 rollouts covered 68% of ALL steps for
    # CB/LB/RB/CM — seven players permanently booting the ball in their own
    # third while the ball's median x was -0.53. Clearance is now restricted to
    # the own box only (same boundary the GK penalty uses in hmarl/reward.py),
    # so defenders/midfielders circulate the ball instead of clearing it.
    CLEARANCE_ZONE_X = -0.7

    # 2026-12-18: macro -> sub-goal table, one distinct sub-goal per macro for
    # every role group.  Previously HIGH_PRESSING and COUNTER_ATTACK mapped to
    # the SAME sub-goal for defenders and attackers, and the keeper ignored the
    # macro entirely, so swapping the macro strategy moved at most the four
    # midfielders: measured JSD 7,6e-5..1,6e-4 with 0-8,2% argmax flips
    # (scripts/mechanism_battery.py).  The high level was therefore inert by
    # construction, which left the "team strategy" claim in the title resting on
    # a level that never reached the low level.
    # The table keeps each mapping tactically defensible: press = man-mark,
    # counter = attack the wing, possession = circulate/build up.
    # Keyed by ROLE, not by role group: a group table gave all four defenders
    # the same sub-goal, so the eleven per-timestep sub-goals collapsed onto two
    # or three values (measured differentiation entropy 0,18 against the 0,30
    # criterion).  Per-role instructions are also what a role-based hierarchy
    # should produce: the keeper holds, centre backs mark, full backs push into
    # the channel on the counter, the playmaker circulates.
    # Each entry is (HIGH_PRESSING, COUNTER_ATTACK, POSSESSION).
    _ROLE_SUBGOAL = {
        ROLE_GK: (SUBGOAL_ZONAL_MARKING, SUBGOAL_ZONAL_MARKING, SUBGOAL_BUILD_UP),
        ROLE_CB: (SUBGOAL_MAN_MARKING, SUBGOAL_ZONAL_MARKING, SUBGOAL_BUILD_UP),
        ROLE_LB: (SUBGOAL_MAN_MARKING, SUBGOAL_WING_ATTACK, SUBGOAL_BUILD_UP),
        ROLE_RB: (SUBGOAL_MAN_MARKING, SUBGOAL_WING_ATTACK, SUBGOAL_BUILD_UP),
        # holding midfielder screens even in possession, so the eleven
        # instructions keep three distinct values there as well
        ROLE_DM: (SUBGOAL_MAN_MARKING, SUBGOAL_ZONAL_MARKING, SUBGOAL_ZONAL_MARKING),
        ROLE_CM: (SUBGOAL_MAN_MARKING, SUBGOAL_WING_ATTACK, SUBGOAL_BUILD_UP),
        ROLE_AM: (SUBGOAL_WING_ATTACK, SUBGOAL_BUILD_UP, SUBGOAL_BUILD_UP),
        ROLE_LM: (SUBGOAL_WING_ATTACK, SUBGOAL_WING_ATTACK, SUBGOAL_WING_ATTACK),
        ROLE_RM: (SUBGOAL_WING_ATTACK, SUBGOAL_WING_ATTACK, SUBGOAL_WING_ATTACK),
        ROLE_CF: (SUBGOAL_MAN_MARKING, SUBGOAL_BUILD_UP, SUBGOAL_BUILD_UP),
    }
    _DEFAULT_ROLE_SUBGOAL = (SUBGOAL_MAN_MARKING, SUBGOAL_ZONAL_MARKING,
                             SUBGOAL_BUILD_UP)

    def decide(self, game_state: Dict, player_idx: int, macro_strategy: int) -> int:
        """Select sub-goal for a specific player based on role and macro strategy.

        Rules (thesis Table 6, revised 2026-12-18):
        - every role group reads the macro strategy (see _MACRO_SUBGOAL)
        - ball inside our box overrides everything with CLEARANCE
        - keeper does not clear, it only differs between build-up and marking
        """
        role = int(get_player_role(game_state, 'left', player_idx))
        ball_pos = get_ball_position(game_state)
        ball_in_box = ball_pos[0] < self.CLEARANCE_ZONE_X

        if ball_in_box and role != ROLE_GK:
            return SUBGOAL_CLEARANCE

        idx = {STRATEGY_HIGH_PRESSING: 0, STRATEGY_COUNTER_ATTACK: 1,
               STRATEGY_POSSESSION: 2}.get(macro_strategy, 2)
        return self._ROLE_SUBGOAL.get(role, self._DEFAULT_ROLE_SUBGOAL)[idx]


# ---------------------------------------------------------------------------
# Low-Level Policy (PPO-Trained Neural Network)
# ---------------------------------------------------------------------------
class SubGoalEmbedding(nn.Module):
    """Learnable embedding for sub-goal discrete values."""

    def __init__(self, num_subgoals: int = NUM_SUBGOALS, embed_dim: int = SUBGOAL_EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(num_subgoals, embed_dim)

    def forward(self, subgoal: torch.Tensor) -> torch.Tensor:
        """Map sub-goal index to embedding vector.

        Args:
            subgoal: (batch_size,) or (batch_size, 1) integer tensor
        Returns:
            (batch_size, embed_dim) embedding
        """
        if subgoal.dim() == 1:
            subgoal = subgoal.unsqueeze(1)
        return self.embedding(subgoal).squeeze(1) * SUBGOAL_SCALE


class HierarchicalActorCritic(nn.Module):
    """Actor-Critic for Low-Level Policy with sub-goal conditioning.

    Architecture (from thesis Table 8):
    - Input: concat(observation_local, subgoal_embedding)
    - Shared layers: 2 × 256 ReLU
    - Policy head: 128 ReLU -> 19 linear (Categorical)
    - Value head: 128 ReLU -> 1 linear
    """

    def __init__(
        self,
        obs_dim: int = 115,
        subgoal_embed_dim: int = SUBGOAL_EMBED_DIM,
        hidden_dim: int = 256,
        head_dim: int = 128,
        action_dim: int = 19,
    ):
        super().__init__()

        input_dim = obs_dim + subgoal_embed_dim

        # Shared feature extraction
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, action_dim),
        )

        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, 1),
        )

    def forward(self, obs: torch.Tensor, subgoal_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            obs: (batch, obs_dim) - agent observation
            subgoal_embed: (batch, subgoal_embed_dim) - sub-goal embedding
        Returns:
            logits: (batch, action_dim) - action logits
            value: (batch, 1) - state value estimate
        """
        x = torch.cat([obs, subgoal_embed], dim=-1)
        features = self.shared(x)
        logits = self.policy_head(features)
        value = self.value_head(features)
        return logits, value

    def get_action_and_value(
        self, obs: torch.Tensor, subgoal_embed: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate action.

        action_mask: bool tensor (..., action_dim) — True = legal. Illegal
        logits are zeroed out (-1e9) so rollout sampling and PPO update see
        the same distribution.

        Returns:
            action, log_prob, entropy, value
        """
        logits, value = self.forward(obs, subgoal_embed)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        dist = torch.distributions.Categorical(logits=logits)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy, value.squeeze(-1)

    def get_value(self, obs: torch.Tensor, subgoal_embed: torch.Tensor) -> torch.Tensor:
        """Get value estimate only."""
        _, value = self.forward(obs, subgoal_embed)
        return value.squeeze(-1)


# ---------------------------------------------------------------------------
# Hierarchical Controller (ties all levels together)
# ---------------------------------------------------------------------------
class HierarchicalController:
    """Orchestrates the 3-level hierarchy at each timestep.

    - High-Level: global state -> macro_strategy
    - Mid-Level: (role, macro_strategy, local_state) -> sub_goal per agent
    - Low-Level PPO will be called externally with sub_goal embeddings
    """

    def __init__(self):
        self.high_level = HighLevelPolicy()
        self.mid_level = MidLevelPolicy()

    def get_macro_strategy(self, game_state: Dict) -> int:
        """Decide macro strategy from global state."""
        return self.high_level.decide(game_state)

    def get_sub_goals(self, game_state: Dict, macro_strategy: int) -> List[int]:
        """Decide sub-goal for each of the 11 agents."""
        return [
            self.mid_level.decide(game_state, i, macro_strategy)
            for i in range(11)
        ]
