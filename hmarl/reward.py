"""Reward shaping components for HMARL training.

Implements:
- Formation Adherence Index (FAI) - r_high
- Progressive Pass Ratio (PPR) - r_mid
- Role Coherence Index (RCI) - r_low (component, not full metric)
- Ball Progression Reward - r_progression (dense forward-progress signal)
- GK Positional Penalty - r_gk (penalise goalkeeper leaving the box)

Combined reward: R_t = r_game + α_H·ρ_fa(t) + α_M·PPR(t) + (α_L/N)·Σ RCI_i(t) + α_P·progression(t) + gk_penalty(t)
"""

from typing import Dict, List, Tuple, Optional

import numpy as np

from hmarl.env import (
    ROLE_GK, ROLE_CB, ROLE_LB, ROLE_RB, ROLE_DM, ROLE_CM,
    ROLE_LM, ROLE_RM, ROLE_AM, ROLE_CF,
    get_ball_position, get_player_position, get_distance, get_player_role,
    get_action_category, ACTION_CATEGORIES, role_formation_targets,
)
from hmarl.policy import (
    STRATEGY_HIGH_PRESSING, STRATEGY_COUNTER_ATTACK, STRATEGY_POSSESSION,
    SUBGOAL_ZONAL_MARKING, SUBGOAL_BUILD_UP, SUBGOAL_WING_ATTACK,
    SUBGOAL_MAN_MARKING, SUBGOAL_CLEARANCE,
    HighLevelPolicy, MidLevelPolicy, NUM_SUBGOALS,
)

# Reward coefficients (rescaled 2026-10-13)
# Previous values made shaping ~99% of episode reward (game signal ≈ 1.5%).
# New balance: game ≈ 71%, shaping ≈ 29%.  r_mid and r_low are non-trivial
# (29% and 22% of shaping respectively).  See analysis in commit message.
#
# Rebalance 2026-10-15 (training_log 500-ep analysis): measured per-step
# r_high was 0.001 (flat baseline, no gradient) and r_mid ≡ 0 (get_ppr
# collapsed to 0 with no completed pass).  Raised r_high 5× and r_mid 5×
# against a now-bounded [0,1] success-independent PPR path (see get_ppr).
ALPHA_HIGH = 2e-5
ALPHA_MID = 5e-5
ALPHA_LOW = 1e-5
# ---------------------------------------------------------------------------
# 2026-12-18: reward rescaled to the Kurach et al. (2020) CHECKPOINT budget.
# Their only working shaped reward pays at most +1 for the WHOLE episode --
# exactly one goal.  Ours was 1-2 orders of magnitude above that (goal 25.0,
# FAI 0.005/step = 15/episode, GK 0.02/step, win +30), so episode return was
# dominated by terms that are not football.  New contract:
#   goal = +1.0, concede = -1.0 (raw SCORING), no terminal win/lose bonus,
#   and every shaping term bounded so their sum stays within ~1 goal/episode.
# Per-episode ceiling at 3000 steps: prog <=0.4, formation <=0.44 (team),
# possession <=0.15 (at 10%), pass 0.05/pass, FAI+PPR+RCI <=0.45, GK <0.1.
# Do not raise a coefficient without redoing that arithmetic.
# ---------------------------------------------------------------------------
# Ball progression dense reward (v3, 2026-10-15): potential-based and
# ownership-ungated, see BallProgressionTracker docstring.
# 2026-10-18: φ is two-sided ball_x (the max(0,·) gate tried on leg 5 died
# instantly — see BallProgressionTracker.update).  Bound rule: a full episode
# of forward grinding must not out-earn one goal.  Max |φ| swing per episode is
# the pitch length 2.0, so 0.2 caps grinding at 0.4 against a 1.0 goal.
ALPHA_PROG = 0.2

# Scale raw GRF game reward (±1 per goal).
# obs101 (2026-10-16): previously concede -10/goal (scaled) vs win +10 once —
# the dominant gradient was "never concede" -> passive defense (poss 9%,
# ball_x -0.42, GF 0/250).  Now concede -2.5/goal and win +30 so an attacking
# game can out-earn the concede penalty.
GAME_SCALE = 1.0

# 2026-12-18: terminal win/lose bonus removed.  With symmetric ±1 per goal the
# outcome is already in the sum; the +30/-15 pair was the term that made
# "never concede" pay more than "score" -> passive defence (poss 9%, GF 0).
GAME_WIN = 0.0
GAME_DRAW = 0.0
GAME_LOSE = 0.0

# Concede penalty: per goal against during episode (raw SCORING symmetry)
CONCEDE_PENALTY = -1.0
# At -2.5/goal a conceded goal cost 10% of a scored goal (25.0), so defence
# had almost no weight while the team already conceded 9.3 goals/ep.  -7.5
# keeps one goal scored (25.0) clearly worth 3.3 conceded goals.

# Goal scored: per goal FOR during episode (mirror of CONCEDE_PENALTY).
# 2026-10-17 diagnosis: mid-episode team_reward was hard-coded 0.0, so the only
# in-episode game signal was the concede penalty — scoring paid nothing until
# the terminal win/lose bonus, which needs ~10 goals and never fires.  The
# gradient degenerated to "never concede" -> passive defence (0.17% shot
# action share, GF 1/200 eps).  Raw +1.0 => +5.0/goal scaled, i.e. 2:1
# offence:defence against CONCEDE_PENALTY.
# 2026-10-18: +1.0 -> +5.0 raw (= +25.0 scaled).  At the +1.0 setting the
# conceded-goal drain (−20/ep) plus the terminal loss (−15/ep) still dominated
# every attack-side signal, and obs104 scored 0 goals in 100 episodes.  A goal
# must now clearly outweigh the retentional cost of getting into position.
GOAL_REWARD = 1.0

# Maximum possible deviation (diagonal of the pitch)
D_MAX = 2.24  # sqrt(2^2 + 1.2^2) ≈ 2.33, use 2.24 as practical max

# Ball progression (potential-based v2): per-step clip
PROG_CLIP = 0.1

# GK positional penalty: penalise goalkeeper leaving the penalty area.
# GRF penalty area ≈ x ∈ [-1.0, -0.7], y ∈ [-0.26, 0.26].
# Penalty is linear in overshoot per axis (summed) so the agent learns
# a soft rectangular boundary.
GK_BOX_X = -0.7
GK_BOX_Y = 0.26
ALPHA_GK = 0.0005   # per-step penalty weight (bounded <0.1/episode)

# --- 2026-12-08 (sidang fix bundle) -------------------------------------
# Diagnosis from dumps_fix1m (1M steps, mask + ent_coef 0.03): mode collapse
# gone (action share ~8% each, 48 pass attempts/ep) but the *outcome* stayed
# at random-policy level: possession 6%, completed passes 0.5/ep, goals
# against 9.3/ep, goals for 0.  Reading: without the ball neither attack nor
# defence can be learned, and nothing in the reward made holding the ball or
# completing a pass pay.
ALPHA_POSS = 0.0001   # per-step bonus while our team owns the ball (<=0.15/ep at 10% poss)
PASS_BONUS = 0.02     # per progressive pass; hard-capped below

# 2026-12-15: per-agent formation potential shaping.  The per-agent FAI/RCI
# terms above were scaled by 1/N to keep the team total unchanged, which left
# each agent with ~5e-4 per step against team-level noise of order 0.7 -- after
# minibatch advantage normalisation that is indistinguishable from zero, and
# dumps_easy_ckpt10m (2,3M steps) stayed flat with entropy locked at 2.2.
# This term is potential-based and per agent: phi_i = -distance_to_target_i /
# D_MAX, r_i = ALPHA_FORM * (phi_i(t+1) - phi_i(t)).  Bounded per episode by
# ALPHA_FORM * 2 (|phi| <= 1), cannot be farmed, and the optimum is unchanged
# under gamma=1 (Ng et al. 1999).
ALPHA_FORM = 0.01
FORM_CLIP = 0.15     # per-step clip on delta-phi

# Hard per-episode cap on the pass bonus: many short passes would otherwise
# out-earn a goal.  Once the episode has paid this much, pass rewards stop.
PASS_BONUS_CAP = 0.2



def compute_formation_targets(
    game_state: Dict,
    ball_pos: List[float],
) -> List[List[float]]:
    """Role-based formation targets (2026-12-15 bug fix).

    Delegates to hmarl.env.role_formation_targets so the reward shaping and the
    FAI metric share one definition.  The previous index-based template mapped
    the wrong slot to each player (GRF's player order is not role order) and
    actively rewarded players for leaving their assigned positions.
    """
    return role_formation_targets(game_state, ball_pos)


# ---------------------------------------------------------------------------
# Formation Adherence Index (FAI) - ρ_fa
# ---------------------------------------------------------------------------
def compute_fai(
    game_state: Dict,
    num_agents: int = 11,
) -> float:
    """Compute Formation Adherence Index.

    ρ_fa(t) = 1 - (1/(N·D_max)) · Σ d_{i,t}

    where d_{i,t} is Euclidean distance from player i's actual position
    to its target position in the formation.
    """
    ball_pos = get_ball_position(game_state)
    targets = compute_formation_targets(game_state, ball_pos)

    total_deviation = 0.0
    for i in range(num_agents):
        actual = get_player_position(game_state, 'left', i)
        target = targets[i]
        d_i = get_distance(actual, target)
        total_deviation += d_i

    rho_fa = 1.0 - (total_deviation / (num_agents * D_MAX))
    return float(np.clip(rho_fa, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Ball Progression Reward (dense signal for moving ball forward)
# ---------------------------------------------------------------------------
class BallProgressionTracker:
    """Track ball-possession-progress for dense shaping (v3, potential-based, ungated).

    Potential φ(s) = ball_x; reward r_t = clip(φ(s_{t+1}) − φ(s_t)).

    Why v1 failed (2026-10-13 diagnosis): v1 rewarded Δx only past a 0.02
    threshold; typical per-step Δx ≈ 0.005, so r_prog fired ~never
    (episode_r_progression ≈ 0.004/episode) and gave PPO zero dense gradient.
    v1 also ignored possession: shoving the ball forward with no control paid
    the same as a real attack.

    Why v2 (ownership gate) failed (2026-10-15 diagnosis, 500-episode run):
    φ = ball_x × [we own the ball], and possession was so rare that the
    per-step mean of r_prog stayed ≈ 0.000 for the whole run — the gate
    switched the dense signal off exactly when the team was defending,
    which is most of the game.  v3 drops the gate: φ = ball_x is active
    every step.  Territory loss still pays (opponent driving the ball back
    drops φ, clipped at −PROG_CLIP), and possession quality shows up as
    sustained positive Δφ.  As a potential-difference term it does not bias
    optimal policy (Ng et al. 1999).
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self._prev_phi = None
        self.total_progression = 0.0

    def update(self, game_state: Dict) -> float:
        """Compute potential-based progression reward for current step."""
        # 2026-10-18 (second attempt — the first one was WRONG): potential is
        # plain ball_x again, two-sided over the whole pitch.
        # Attempt 1 used φ = max(0, ball_x) to stop penalising own-half
        # possession (obs104 was deeper than random: ball_x −0.628 vs −0.378).
        # That gate backfired badly on obs105: the policy parked at
        # ball_x ≈ −0.19 and never pushed past the midline, so φ stayed 0 for
        # the entire run, r_progression paid +0.00004/ep (dead), and with the
        # only live signal being "don't concede" the policy collapsed —
        # entropy 2.31 → 0.53 and 0 shots in 8 greedy episodes.  A gate AT the
        # policy's operating point is a flat region, not an incentive.
        # Two-sided φ(s')−φ(s) still pays forward in the own half (so the push
        # toward the midline exists) and cancels over oscillation, so it cannot
        # be farmed; only the ALPHA_PROG weight needs bounding (see above).
        phi = get_ball_position(game_state)[0]

        if self._prev_phi is None:
            self._prev_phi = phi
            return 0.0

        delta = phi - self._prev_phi
        self._prev_phi = phi
        reward = float(np.clip(delta, -PROG_CLIP, PROG_CLIP))
        self.total_progression += reward
        return reward


# ---------------------------------------------------------------------------
# Progressive Pass Ratio (PPR) - PPR(t)
# ---------------------------------------------------------------------------
class PassTracker:
    """Track pass attempts and success for PPR computation.

    PPR = P_progressive / P_success

    A pass is progressive if ball moves forward (Δx > 0 toward opponent goal).
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.pass_attempts = 0
        self.successful_passes = 0
        self.progressive_passes = 0
        self.forward_failures = 0   # failed passes that advanced the ball (2026-10-15)
        self._last_possessor = -1
        self._last_possessor_pos = None
        self._pass_initiated = False
        self._pass_start_pos = None
        self._prev_owned_team = -1
        self._prev_owned_player = -1
        self.last_passer = -1
        self.last_receiver = -1
        # reward-side bookkeeping (must be cleared, or a new episode inherits
        # the previous pass count / spent bonus budget)
        self._paid_success = 0
        self._paid_progressive = 0
        self._pass_bonus_spent = 0.0

    def update(self, game_state: Dict, prev_game_state: Dict = None):
        """Update pass tracking with current game state.

        Detects:
        1. Pass initiated: ball changes from player A to player B on same team
        2. Pass progressive: ball x increased during the pass
        """
        ball_owned_team = game_state.get('ball_owned_team', -1)
        ball_owned_player = game_state.get('ball_owned_player', -1)

        if prev_game_state is not None:
            prev_team = prev_game_state.get('ball_owned_team', -1)
            prev_player = prev_game_state.get('ball_owned_player', -1)

            if prev_team == 0 and ball_owned_team == 0 and prev_player != ball_owned_player:
                # Pass completed within our team
                self.pass_attempts += 1
                self.successful_passes += 1
                # 2026-12-08: attribution for per-agent pass credit
                self.last_passer = prev_player
                self.last_receiver = ball_owned_player

                # Check if progressive using pass initiator position
                if self._pass_start_pos is not None:
                    start_x = self._pass_start_pos[0]
                    end_pos = get_player_position(game_state, 'left', ball_owned_player)
                    if end_pos[0] > start_x:
                        self.progressive_passes += 1

            elif prev_team == 0 and ball_owned_team != 0:
                # Pass failed (lost possession) — reset pass tracking
                self.pass_attempts += 1
                # Success-independent forward-intent count: a lost pass that
                # still advanced the ball counts toward the forward share
                # (keeps r_mid alive when no pass ever completes).
                if self._pass_start_pos is not None:
                    ball_x = get_ball_position(game_state)[0]
                    if ball_x > self._pass_start_pos[0]:
                        self.forward_failures += 1
                self._pass_start_pos = None
                self._last_possessor = -1

            elif prev_team == 0 and ball_owned_team == 0 and prev_player == ball_owned_player:
                # Same possessor, no pass — just update position
                pass
            elif ball_owned_team != 0 or ball_owned_player < 0:
                # Loose ball or opponent possession — reset
                self._pass_start_pos = None
                self._last_possessor = -1

        # Track pass initiation position
        if ball_owned_team == 0 and ball_owned_player >= 0:
            if self._last_possessor != ball_owned_player:
                # New possessor: set pass start to PREVIOUS possessor's position
                if self._last_possessor >= 0 and self._last_possessor_pos is not None:
                    self._pass_start_pos = self._last_possessor_pos
                else:
                    self._pass_start_pos = get_player_position(game_state, 'left', ball_owned_player)
            self._last_possessor = ball_owned_player
            self._last_possessor_pos = get_player_position(game_state, 'left', ball_owned_player)
        elif ball_owned_team != 0 or ball_owned_player < 0:
            self._last_possessor = -1
            self._last_possessor_pos = None
            self._pass_start_pos = None

    def get_ppr(self) -> float:
        """Successful progressive-pass share used by r_mid (reward path only).

        = progressive passes / attempts, bounded [0,1].

        2026-10-15: denominator changed from P_successful to attempts, because
        no pass ever completed early in training and r_mid was identically 0.
        2026-10-17: that fallback also added `forward_failures` to the
        numerator, i.e. it paid for failed forward passes.  Measured on the
        leg-3 run: corr(r_mid, goals_against) = +0.001 while r_mid averaged
        +8.78 per episode — a subsidy uncorrelated with any outcome, which
        simply rewards hoofing the ball forward.  Numerator is now successful
        progressive passes only; attempts stays as the denominator so the
        value is bounded and cannot divide by zero.
        """
        if self.pass_attempts == 0:
            return 0.0
        return self.progressive_passes / self.pass_attempts

    def get_stats(self) -> Dict[str, int]:
        """Get pass statistics."""
        return {
            'attempts': self.pass_attempts,
            'successful': self.successful_passes,
            'progressive': self.progressive_passes,
            'forward_failures': self.forward_failures,
            'ppr': self.get_ppr(),
        }


# ---------------------------------------------------------------------------
# Role Coherence Index (RCI) - reward component
# ---------------------------------------------------------------------------
class RCITracker:
    """Track per-agent role coherence for reward shaping.

    Computes running average of f_cat(action, ideal_action) for each agent.
    """
    def __init__(self, num_agents: int = 11):
        self.num_agents = num_agents
        self.reset()

    def reset(self):
        self.scores = np.zeros(self.num_agents)
        self.counts = np.zeros(self.num_agents)

    def update(self, actual_actions: List[int], ideal_actions: List[int]):
        """Update RCI scores with new actions.

        Args:
            actual_actions: actions taken by each agent
            ideal_actions: ideal actions from expert policy
        """
        for i in range(self.num_agents):
            if i < len(actual_actions) and i < len(ideal_actions):
                cat_actual = get_action_category(actual_actions[i])
                cat_ideal = get_action_category(ideal_actions[i])
                match = 1.0 if cat_actual == cat_ideal else 0.0
                self.scores[i] += match
                self.counts[i] += 1

    def get_rci_per_agent(self) -> List[float]:
        """Get RCI for each agent."""
        rci = np.zeros(self.num_agents)
        for i in range(self.num_agents):
            if self.counts[i] > 0:
                rci[i] = self.scores[i] / self.counts[i]
        return rci.tolist()

    def get_team_rci(self) -> float:
        """Get average RCI across all agents."""
        per_agent = self.get_rci_per_agent()
        return float(np.mean(per_agent))


# ---------------------------------------------------------------------------
# Per-agent formation potential tracker (2026-12-15)
# ---------------------------------------------------------------------------
class FormationPotentialTracker:
    """Potential-based formation shaping credited per agent.

    phi_i(game_state) = -distance(player_i, formation_target_i) / D_MAX
    r_i = ALPHA_FORM * clip(phi_i(t+1) - phi_i(t), -FORM_CLIP, FORM_CLIP)
    """

    def __init__(self, num_agents: int = 11):
        self.num_agents = num_agents
        self.prev_phi = None

    def reset(self):
        self.prev_phi = None

    def update(self, game_state: Dict, num_agents: Optional[int] = None) -> np.ndarray:
        n = num_agents or self.num_agents
        targets = compute_formation_targets(game_state, get_ball_position(game_state))
        phi = np.empty(n)
        for i in range(n):
            d = get_distance(get_player_position(game_state, 'left', i), targets[i])
            phi[i] = -d / D_MAX
        if self.prev_phi is None or len(self.prev_phi) != n:
            self.prev_phi = phi
            return np.zeros(n)
        delta = np.clip(phi - self.prev_phi, -FORM_CLIP, FORM_CLIP)
        self.prev_phi = phi
        return ALPHA_FORM * delta


# ---------------------------------------------------------------------------
# Combined reward computation
# ---------------------------------------------------------------------------
def compute_hierarchical_reward(
    game_reward: float,
    game_state: Dict,
    actual_actions: List[int],
    ideal_actions: List[int],
    pass_tracker: PassTracker,
    rci_tracker: RCITracker,
    num_agents: int = 11,
    ball_progression_tracker: Optional[BallProgressionTracker] = None,
    enable_fai: bool = True,
    enable_ppr: bool = True,
    enable_rci: bool = True,
    enable_gk_penalty: bool = True,
    enable_possession: bool = True,
    formation_tracker: Optional[FormationPotentialTracker] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute combined hierarchical reward.

    R_t = r_game + α_H·ρ_fa(t) + α_M·PPR(t) + (α_L/N)·Σ RCI_i(t)
          + α_P·progression(t) + gk_penalty(t)

    Ablation flags: enable_fai, enable_ppr, enable_rci, enable_gk_penalty
    (default True).  Set to False to ablate individual reward components.

    Returns:
        total_reward, breakdown_dict
    """
    # FAI (formation adherence)
    rho_fa = compute_fai(game_state, num_agents) if enable_fai else 0.0

    # PPR (progressive pass ratio)
    ppr = pass_tracker.get_ppr() if enable_ppr else 0.0

    # RCI per agent
    if enable_rci:
        rci_tracker.update(actual_actions, ideal_actions)
        rci_per_agent = rci_tracker.get_rci_per_agent()
        avg_rci = float(np.mean(rci_per_agent))
    else:
        avg_rci = 0.0

    # Ball progression (dense signal)
    r_progression = 0.0
    if ball_progression_tracker is not None:
        r_progression = ball_progression_tracker.update(game_state)

    # GK positional penalty: linear penalty when the GK leaves the box.
    # 2026-12-18: gate on the ROLE, not on index 0.  In the academy curriculum
    # the single controlled player IS index 0, so a hard-coded index 0 made
    # every forward run by the striker pay the keeper penalty: the agent that
    # was supposed to learn "run and score" learned to stand still and scored
    # 2 goals in 350 episodes while a RANDOM policy scores 2 in 6.
    r_gk = 0.0
    if enable_gk_penalty and num_agents >= 11 and get_player_role(game_state, 'left', 0) == ROLE_GK:
        gk_pos = get_player_position(game_state, 'left', 0)
        overshoot_x = max(0.0, gk_pos[0] - GK_BOX_X)          # too far forward
        overshoot_y = max(0.0, abs(gk_pos[1]) - GK_BOX_Y)      # too far sideways
        overshoot = overshoot_x + overshoot_y
        if overshoot > 0:
            r_gk = -ALPHA_GK * overshoot

    # Possession bonus: pay for holding the ball (2026-12-08)
    r_poss = ALPHA_POSS if (enable_possession and game_state.get('ball_owned_team', -1) == 0) else 0.0

    # Combined reward terms (kept for logging / comparability)
    r_high = ALPHA_HIGH * rho_fa
    r_mid = ALPHA_MID * ppr
    r_low = ALPHA_LOW * avg_rci
    r_prog = ALPHA_PROG * r_progression

    # --- 2026-12-08: per-agent credit assignment ---------------------------
    # dumps_fix3m (1,9M steps) showed entropy flat at 2.23 and GF/GA flat at
    # 0/10.4: with one shared scalar for eleven agents that act independently,
    # the only learnable signal is the team average, whose variance is ~11x
    # the individual contribution.  Every agent sees a noise baseline and the
    # gradient averages to zero.  The reward is therefore split into a team
    # share plus components owned by a specific agent: formation adherence of
    # agent i, RCI of agent i, possession bonus for the ball carrier, and pass
    # bonus for the passer and the receiver.  FAI/RCI per-agent terms carry a
    # 1/N factor so the team total matches the earlier shared term.
    team_share = (GAME_SCALE * game_reward + r_mid + r_prog + r_gk) / num_agents
    per_agent = np.full(num_agents, team_share, dtype=float)

    if enable_fai:
        _targets = compute_formation_targets(game_state, get_ball_position(game_state))
        for i in range(num_agents):
            _d = get_distance(get_player_position(game_state, 'left', i), _targets[i])
            per_agent[i] += (ALPHA_HIGH / num_agents) * float(np.clip(1.0 - _d / D_MAX, 0.0, 1.0))

    if enable_rci:
        for i in range(num_agents):
            if i < len(actual_actions) and i < len(ideal_actions):
                _match = 1.0 if (
                    get_action_category(actual_actions[i])
                    == get_action_category(ideal_actions[i])
                ) else 0.0
                per_agent[i] += (ALPHA_LOW / num_agents) * _match

    if enable_possession:
        _owner = game_state.get('ball_owned_player', -1)
        _team = game_state.get('ball_owned_team', -1)
        if _team == 0 and 0 <= _owner < num_agents:
            per_agent[_owner] += ALPHA_POSS

    # Per-agent formation potential shaping (2026-12-15)
    r_form = 0.0
    if formation_tracker is not None:
        _rf = formation_tracker.update(game_state, num_agents)
        per_agent += _rf
        r_form = float(np.mean(_rf))

    # Completed-pass bonus: credited to passer and receiver (per-agent).
    # 2026-12-18: progressive passes only, and the team total is capped at
    # PASS_BONUS_CAP per episode so short-pass farming cannot out-earn a goal.
    r_pass = 0.0
    if enable_ppr:
        _paid = getattr(pass_tracker, '_paid_success', 0)
        _new = pass_tracker.successful_passes - _paid
        _paid_prog = getattr(pass_tracker, '_paid_progressive', 0)
        _new_prog = max(0, pass_tracker.progressive_passes - _paid_prog)
        _spent = getattr(pass_tracker, '_pass_bonus_spent', 0.0)
        _pay = min(PASS_BONUS * _new_prog, max(0.0, PASS_BONUS_CAP - _spent))
        if _pay > 0:
            r_pass = _pay
            for _idx in (getattr(pass_tracker, 'last_passer', -1),
                         getattr(pass_tracker, 'last_receiver', -1)):
                if 0 <= _idx < num_agents:
                    per_agent[_idx] += _pay
            pass_tracker._pass_bonus_spent = _spent + _pay
        pass_tracker._paid_success = pass_tracker.successful_passes
        pass_tracker._paid_progressive = pass_tracker.progressive_passes

    total = float(per_agent.sum())

    breakdown = {
        'game_reward': GAME_SCALE * game_reward,
        'fai': rho_fa,
        'ppr': ppr,
        'rci_avg': avg_rci,
        'r_high': r_high,
        'r_mid': r_mid,
        'r_low': r_low,
        'r_progression': r_prog,
        'r_gk_penalty': r_gk,
        'r_possession': r_poss,
        'r_pass_bonus': r_pass,
        'r_formation': r_form,
        'per_agent': per_agent,
        'total': total,
    }

    return total, breakdown
