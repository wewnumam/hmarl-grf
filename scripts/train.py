"""HMARL Training Script.

Trains the Hierarchical Multi-Agent Reinforcement Learning architecture
with rule-based High/Mid-Level policies and PPO-trained Low-Level policy.

Algorithm (from thesis BAB_4, Algoritme 1):
1. High-Level (rule-based) -> macro strategy
2. Mid-Level (rule-based) -> sub-goal per agent
3. Low-Level (PPO) -> action per agent
4. Combined reward: r_game + α_H·FAI + α_M·PPR + α_L·RCI
5. PPO update on Low-Level policy parameters
"""

import math
import os
import signal
import sys
import time
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None
from typing import Dict, List, Optional

# Ensure project root is on path so `import hmarl` works
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
# tiny forward passes (eval, 11-agent policies) thrash with default thread pool on the 3.7GB WSL2 VM
torch.set_num_threads(1)
import torch.nn as nn
import torch.optim as optim
from hmarl.utils import set_seed as _set_seed_util, extract_obs_vector as _extract_obs_util, save_checkpoint as _save_ckpt, load_ckpt as _load_ckpt
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TB = True
except (ImportError, AttributeError):
    HAS_TB = False
    class SummaryWriter:
        def __init__(self, **kw): pass
        def add_scalar(self, *a, **kw): pass
        def close(self): pass

from hmarl.env import (
    create_raw_env, NUM_AGENTS, ACTION_SPACE_SIZE,
    extract_game_state, get_action_category, get_action_mask,
)
from hmarl.policy import (
    HierarchicalActorCritic, HierarchicalController,
    SubGoalEmbedding, SUBGOAL_EMBED_DIM,
    STRATEGY_HIGH_PRESSING, STRATEGY_COUNTER_ATTACK,
    STRATEGY_POSSESSION,
)
from hmarl.expert import ExpertPolicyAllAgents
from hmarl.reward import (PassTracker, RCITracker, BallProgressionTracker, FormationPotentialTracker,
                          compute_hierarchical_reward, CONCEDE_PENALTY, GOAL_REWARD)
from hmarl.metrics import (
    compute_win_rate, compute_goal_difference,
    pass_success_ratio, progressive_pass_ratio,
    positional_entropy, team_compactness,
    formation_adherence_index,
)
from hmarl.rci import compute_rci
from hmarl.run_logging import (
    run_metadata, save_run_log, hyperparams_snapshot, obs_snapshot, OBS_HMARL_115,
)

# ---------------------------------------------------------------------------
# PPO Hyperparameters (from thesis Table 9)
# ---------------------------------------------------------------------------
LEARNING_RATE = 1.2e-4   # 2026-12-18: Kurach et al. (2020) PPO best-scoring 1.19e-4
GAMMA = 0.997         # 2026-12-18: 1.0 -> 0.997 (Kurach et al. 2020, PPO
                      # best-scoring gamma).  At gamma=1 every potential-based
                      # shaping term (progression, per-agent formation)
                      # telescopes to alpha*(phi_T - phi_0) and stops acting as
                      # a dense per-step signal — the exact thing it was added
                      # for.  The Ng et al. (1999) optimum-invariance argument
                      # is stated for gamma < 1.
GAE_LAMBDA = 0.95      # GAE lambda — thesis Table 9 (BAB IV: "GAE-λ = 0,95")
                       # 2026-10-24: restored 0.99 -> 0.95.  The 3M run must match
                       # the hyperparameter table written in BAB IV/V, and it
                       # continues the lineage of the reported run (dumps/,
                       # 11_vs_11_stochastic, GAE 0.95).  The 0.99 value belonged
                       # to the obs10x ladder, which is archived, not reported.
CLIP_RANGE = 0.1      # PPO clip range (2026-12-18: 0.2 -> 0.1, Kurach et al. 2020)
# 2026-12-15: overridable for the entropy sweep (greedy eval of the
# formrole checkpoint showed 38.7% possession vs 10% under sampling).
ENT_COEF = float(os.environ.get("ENT_COEF", "0.003"))
_ENT_COEF_DOC = 0.003      # 2026-12-18: 0.015 -> 0.003 (Kurach et al. 2020 PPO
                      # best-scoring 0.00155, best-checkpoint 0.003).  0.015 was
                      # 5-10x above the paper's tuned range and kept the policy
                      # near-uniform: entropy locked at ~2.2 against ln 19 = 2.94
                      # for 3M steps, possession 6-13%, GF 0.
                      # near-uniform (~8% per action, entropy ~2.4), so possession
                      # stayed at 6% and completed passes at 0.5/ep.  The degenerate
                      # attractor that forced 0.03 (release_* no-op spam) is now masked
                      # in EVERY ownership mode (hmarl/env.py), so the policy can be
                      # allowed to sharpen again without collapsing onto it.
                      # Evidence that 0.01 was too weak: entropy fell 2.45->1.94
                      # (min 0.49) across the 3M run and the obs106 arm collapsed
                      # onto one action (99.1% action 14); the 3M policy also
                      # spent 68.9% of its actions on release_direction.
                      # History: 0.03 was the archived obs10x-ladder value, cut to
                      # 0.01 (2026-10-24) so the reported 3M run matched Table 9;
                      # Table 9 is patched to 0,03 for the fix run.
VF_COEF = 0.5         # Value loss coefficient (c1)
MINIBATCH_SIZE = 2048   # 2026-12-18: 64 -> 2048 (Kurach et al. 2020: 4-8
                        # minibatches of ~2k over 16x512 unroll).  A 64-sample
                        # estimate of the advantage over 33k transitions per
                        # episode is dominated by noise.
NUM_EPOCHS = 2        # PPO epochs per update (Kurach et al. 2020: 2)
TOTAL_TIMESTEPS = 3_000_000  # 2-5 juta (thesis)
# 2026-10-18: 3000 -> 1500 (leg 5) -> back to 3000 (leg 6).
# The halving was meant to double terminal-reward density, but the obs105 run
# showed it bought nothing and cost a lot: normalised per 1000 env steps the
# reward went -6.34 -> -10.96 (worse), and 1500 steps leaves too little time to
# build an attack from our own half.  The apparent GA 8.06 -> 3.70 improvement
# was pure horizon arithmetic (2.69 -> 2.47 per 1k steps).
EPISODE_MAX_STEPS = 3000
LOG_FREQ = 25              # TensorBoard scalars + print every N episodes
SAVE_FREQ = 25             # Checkpoint + eval every N episodes (1000-ep run: 20 saves, hard crash loses ≤50 ep ≈ 2.6h)
NUM_EVAL_EPISODES = 10     # Episodes per mid-training eval
DUMP_FREQ = 500          # Enable dump every N episodes
MAX_DUMPS = 10            # Keep at most N dump files

from hmarl.utils import HIDDEN_DIM, HEAD_DIM, OBS_DIM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG_DIR = "dumps"
MODEL_DIR = "checkpoints"

# ---------------------------------------------------------------------------
# Ablation flags — disable reward components individually
# Set via environment variables: ENABLE_FAI=0, ENABLE_PPR=0, ENABLE_RCI=0
# ---------------------------------------------------------------------------
import os as _os
ENABLE_FAI = _os.environ.get("ENABLE_FAI", "1") != "0"   # Formation Adherence Index
ENABLE_PPR = _os.environ.get("ENABLE_PPR", "1") != "0"   # Progressive Pass Ratio
ENABLE_RCI = _os.environ.get("ENABLE_RCI", "1") != "0"   # Role Coherence Index
print(f"Ablation: FAI={ENABLE_FAI} | PPR={ENABLE_PPR} | RCI={ENABLE_RCI}")
# Saltyfish-style legal-action mask (ball_owned_team dependent), default ON.
# Entropy ceiling drops from ln(19)≈2.944 to ln(18)≈2.890 when masked.
USE_ACTION_MASK = _os.environ.get("ACTION_MASK", "1") != "0"
print(f"Action mask: {USE_ACTION_MASK}")


def _possession_stats(game_states):
    """(mean ball_x all steps, mean ball_x saat kita pegang, fraksi poss kita).

    Koordinat GRF ternormalisasi x∈[-1,1]; kita selalu kiri (left_agents=11,
    terverifikasi via ScenarioConfig) jadi +x = menyerang. ball_owned_team 0 = kita.
    Empty list -> (0.0, 0.0, 0.0) supaya series tetap sejajar.
    """
    xs = [float(gs.get('ball', (0.0, 0.0, 0.0))[0]) for gs in game_states]
    ours = [x for gs, x in zip(game_states, xs) if gs.get('ball_owned_team') == 0]
    n = len(xs)
    return (sum(xs) / n if n else 0.0,
            sum(ours) / len(ours) if ours else 0.0,
            len(ours) / n if n else 0.0)


def set_seed(seed: int):
    """Set random seeds for reproducibility (delegates to hmarl.utils)."""
    _set_seed_util(seed)


# ---------------------------------------------------------------------------
# Rollout Buffer
# ---------------------------------------------------------------------------
class RolloutBuffer:
    """Stores trajectory data for PPO updates."""

    def __init__(self, capacity: int = EPISODE_MAX_STEPS):
        self.capacity = capacity
        self.reset()

    def reset(self):
        self.observations = []
        self.subgoal_embeds = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.advantages = []
        self.returns = []
        self.action_masks = []  # bool (19,) per transition; all-legal default

        # Buffer tracks per-agent transitions (one per agent per timestep)
        # Rewards are filled retroactively after computing the combined reward
        self.agent_buffer_indices = []  # indices for current timestep's agents

    def add_transition(
        self,
        obs: np.ndarray,
        subgoal_embed: np.ndarray,
        action: int,
        log_prob: float,
        value: float,
        action_mask: np.ndarray = None,
    ):
        """Add a single agent's transition (reward filled later)."""
        self.observations.append(obs)
        self.subgoal_embeds.append(subgoal_embed)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(0.0)  # placeholder
        self.values.append(value)
        self.dones.append(False)
        if action_mask is None:
            action_mask = np.ones(ACTION_SPACE_SIZE, dtype=bool)
        self.action_masks.append(action_mask)

    def start_timestep(self):
        """Mark start of a new timestep's agent transitions."""
        self.agent_buffer_indices = []

    def record_agent_index(self):
        """Record current buffer position for the latest agent."""
        self.agent_buffer_indices.append(len(self.rewards) - 1)

    def fill_timestep_reward(self, reward_per_agent):
        """Fill reward for all agents in the current timestep.

        2026-12-08: accepts either one scalar (legacy, team-shared) or a vector
        of length len(agent_buffer_indices) for per-agent rewards.
        """
        vec = np.atleast_1d(np.asarray(reward_per_agent, dtype=float))
        if vec.size == 1:
            vec = np.full(len(self.agent_buffer_indices), float(vec[0]))
        for k, idx in enumerate(self.agent_buffer_indices):
            if idx < len(self.rewards) and k < vec.size:
                self.rewards[idx] = float(vec[k])

    def add_timestep_reward(self, extra_reward_per_agent: float):
        """Add a bonus (e.g. the terminal win/lose reward) on top of the
        per-step reward already stored for the current timestep, instead of
        overwriting it."""
        for idx in self.agent_buffer_indices:
            if idx < len(self.rewards):
                self.rewards[idx] += extra_reward_per_agent

    def compute_gae(
        self,
        last_value: float,
        gamma: float = GAMMA,
        gae_lambda: float = GAE_LAMBDA,
    ):
        """Compute Generalized Advantage Estimation."""
        T = len(self.rewards)
        self.advantages = [0.0] * T
        self.returns = [0.0] * T

        gae = 0.0
        for t in reversed(range(T)):
            if t == T - 1:
                next_value = last_value
                next_done = self.dones[t]
            else:
                next_value = self.values[t + 1]
                next_done = self.dones[t]

            delta = (
                self.rewards[t]
                + gamma * next_value * (1.0 - float(self.dones[t]))
                - self.values[t]
            )
            gae = delta + gamma * gae_lambda * (1.0 - float(self.dones[t])) * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]

    def get_batches(self, batch_size: int = MINIBATCH_SIZE):
        """Yield random mini-batches."""
        T = len(self.observations)
        indices = np.random.permutation(T)

        for start in range(0, T, batch_size):
            end = min(start + batch_size, T)
            batch_indices = indices[start:end]

            yield {
                'obs': torch.FloatTensor(np.array([self.observations[i] for i in batch_indices])).to(DEVICE),
                'subgoal_embed': torch.FloatTensor(np.array([self.subgoal_embeds[i] for i in batch_indices])).to(DEVICE),
                'actions': torch.LongTensor([self.actions[i] for i in batch_indices]).to(DEVICE),
                'log_probs_old': torch.FloatTensor([self.log_probs[i] for i in batch_indices]).to(DEVICE),
                'advantages': torch.FloatTensor([self.advantages[i] for i in batch_indices]).to(DEVICE),
                'returns': torch.FloatTensor([self.returns[i] for i in batch_indices]).to(DEVICE),
                'action_mask': torch.BoolTensor(np.array([self.action_masks[i] for i in batch_indices])).to(DEVICE),
            }


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class HMARLTrainer:
    """Main training loop for HMARL architecture."""

    def __init__(
        self,
        total_timesteps: int = TOTAL_TIMESTEPS,
        log_dir: str = LOG_DIR,
        model_dir: str = MODEL_DIR,
        render: bool = False,
        scenario: str = "11_vs_11_stochastic",
        checkpoint_reward: bool = False,
        init_from: str = None,
        flat_policy: bool = False,
    ):
        self.total_timesteps = total_timesteps
        self.log_dir = log_dir
        self.model_dir = model_dir
        self.render = render
        self.scenario = scenario
        # 2026-12-18: ablation arm.  flat_policy zeroes the sub-goal embedding,
        # so the low-level policy sees no hierarchical context while the
        # network, PPO settings and reward stay identical.  Without this arm the
        # HMARL-vs-flat comparison is confounded by the reward function.
        self.flat_policy = flat_policy
        # GRF built-in checkpoint reward on top of scoring (dense backcourt ->
        # frontcourt signal; Saltyfish recipe for the early PVE phase).
        self.checkpoint_reward = checkpoint_reward
        self.rewards = "scoring,checkpoints" if checkpoint_reward else "scoring"

        # Map scenario → env_name + num_agents
        SCENARIO_MAP = {
            "11_vs_11_stochastic": {"env": "11_vs_11_stochastic", "agents": 11},
            # Curriculum stages: bot difficulty baked into the scenario
            # (0.05 / 0.6 / 0.95), Saltyfish-style easy-bot-first training.
            "11_vs_11_easy_stochastic": {"env": "11_vs_11_easy_stochastic", "agents": 11},
            "11_vs_11_hard_stochastic": {"env": "11_vs_11_hard_stochastic", "agents": 11},
            "academy_single_goal_versus_lazy": {"env": "academy_single_goal_versus_lazy", "agents": 11},
            "academy_empty_goal": {"env": "academy_empty_goal", "agents": 1},
            # 2026-12-18 curriculum: 1 actor first.  The 11v11 arm registers
            # policy loss ~1e-4 and entropy flat at 2.32 for 350 episodes on
            # the Kurach-parity config, i.e. the blocker is credit ambiguity
            # among eleven simultaneous actors, not the reward or lr.
            "academy_run_to_score": {"env": "academy_run_to_score", "agents": 1},
            "academy_3_vs_1_with_keeper": {"env": "academy_3_vs_1_with_keeper", "agents": 3},
        }
        cfg = SCENARIO_MAP.get(scenario, SCENARIO_MAP["11_vs_11_stochastic"])
        self.env_name = cfg["env"]
        self.num_agents = cfg["agents"]

        os.makedirs(model_dir, exist_ok=True)

        # Create environment (use raw for full game state access)
        self.env = create_raw_env(env_name=self.env_name, num_agents=self.num_agents,
                                  render=render, write_dumps=False, rewards=self.rewards)

        # Hierarchical controller (rule-based high/mid)
        self.controller = HierarchicalController()

        # Expert policy (for RCI)
        self.expert = ExpertPolicyAllAgents()

        # Sub-goal embedding
        self.subgoal_embedding = SubGoalEmbedding().to(DEVICE)

        # Low-Level Policy (PPO-trained)
        self.policy = HierarchicalActorCritic(
            obs_dim=OBS_DIM,
            subgoal_embed_dim=SUBGOAL_EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            head_dim=HEAD_DIM,
            action_dim=ACTION_SPACE_SIZE,
        ).to(DEVICE)

        # Curriculum warm start (2026-12-18): weights only.  The step counter
        # and the log start from zero, so a leg with --timesteps 3M runs 3M
        # ADDITIONAL steps and must never be compared as a 3M total.
        if init_from:
            _ck = _load_ckpt(init_from, map_location='cpu')
            self.policy.load_state_dict(_ck['policy_state'])
            if 'subgoal_embedding_state' in _ck:
                self.subgoal_embedding.load_state_dict(_ck['subgoal_embedding_state'])
            print(f"Warm start from {init_from} "
                  f"(prev step {_ck.get('global_step')}, prev episodes {_ck.get('episode_count')})")

        # Optimizer (shared for policy + subgoal embedding)
        params = list(self.policy.parameters()) + list(self.subgoal_embedding.parameters())
        self.optimizer = optim.Adam(params, lr=LEARNING_RATE, eps=1e-5)

        # Rollout buffer
        self.buffer = RolloutBuffer()

        # Trackers
        self.pass_tracker = PassTracker()
        self.rci_tracker = RCITracker(num_agents=self.num_agents)
        self.ball_progression_tracker = BallProgressionTracker()
        self.formation_tracker = FormationPotentialTracker(num_agents=self.num_agents)

        # Logging
        self.writer = SummaryWriter(log_dir=f"{log_dir}/hmarl_runs")

        # Log hyperparams as scalars (add_hparams removed in newer TensorBoard)
        hparam_dict = {
            'lr': LEARNING_RATE, 'gamma': GAMMA,
            'gae_lambda': GAE_LAMBDA, 'clip_range': CLIP_RANGE,
            'ent_coef': ENT_COEF, 'vf_coef': VF_COEF,
            'minibatch_size': MINIBATCH_SIZE, 'num_epochs': NUM_EPOCHS,
            'hidden_dim': HIDDEN_DIM, 'head_dim': HEAD_DIM,
        }
        for k, v in hparam_dict.items():
            self.writer.add_scalar(f'hparams/{k}', v, 0)

        # Training state
        self.global_step = 0
        self.episode_count = 0

    def _get_obs_vector(self, game_state: Dict, player_idx: int) -> np.ndarray:
        """Extract observation vector (delegates to hmarl.utils)."""
        return _extract_obs_util(game_state, player_idx, OBS_DIM)

    def _get_subgoal_embed(self, sub_goal: int) -> np.ndarray:
        """Get sub-goal embedding vector.

        flat_policy (ablation arm) returns a zero vector, so the trained policy
        sees no sub-goal conditioning — the hierarchical structure is removed
        while everything else (network, PPO settings, reward) stays identical.
        """
        if getattr(self, "flat_policy", False):
            return np.zeros(SUBGOAL_EMBED_DIM, dtype=np.float32)
        with torch.no_grad():
            sg_tensor = torch.LongTensor([sub_goal]).to(DEVICE)
            embed = self.subgoal_embedding(sg_tensor)
            return embed.cpu().numpy().flatten()

    def _run_episode(self, training: bool = True) -> Dict:
        """Run one episode.

        Returns episode statistics.
        """
        reset_result = self.env.reset()
        if isinstance(reset_result, tuple) and len(reset_result) == 2:
            obs_raw, info = reset_result
        else:
            obs_raw = reset_result; info = {}
        # Raw obs is list[dict]; extract_game_state handles this
        game_state = extract_game_state(obs_raw)

        self.pass_tracker.reset()
        self.rci_tracker.reset()
        self.ball_progression_tracker.reset()
        self.formation_tracker.reset()

        episode_reward = 0.0
        episode_steps = 0
        all_actual_actions = []
        all_ideal_actions = []
        all_game_states = []
        breakdown_sums = {}  # Accumulate reward breakdown for episode average
        abs_sums = {}        # |value| sums for density checks (2026-10-15)
        prev_goals_against = 0  # Track for concede penalty
        prev_goals_for = 0      # Track for goal bonus (mirror of concede)

        prev_game_state = None
        done = False

        while not done and episode_steps < EPISODE_MAX_STEPS:
            # ---- Tahap 1: High-Level Policy (rule-based) ----
            macro_strategy = self.controller.get_macro_strategy(game_state)

            # ---- Tahap 2: Mid-Level Policy (rule-based) ----
            sub_goals = self.controller.get_sub_goals(game_state, macro_strategy)

            # ---- Expert ideal actions (for RCI) ----
            # random_expert (ablation arm): replace the rule-based oracle with
            # uniform-random ideal actions, so RCI no longer encodes the
            # hand-designed tactic prior.
            if getattr(self, "random_expert", False):
                ideal_actions = [np.random.randint(0, 18) for _ in range(self.num_agents)]
            else:
                ideal_actions = self.expert.get_ideal_actions(
                    game_state, sub_goals, macro_strategy,
                )

            # ---- Tahap 3: Low-Level Policy (PPO) per agent ----
            joint_actions = []
            step_log_probs = []
            step_values = []

            # Legal-action mask (same for every agent: ball_owned_team is a
            # global field). None -> unmasked, buffer stores all-legal mask so
            # rollout sampling and PPO update stay consistent.
            if USE_ACTION_MASK:
                step_mask = get_action_mask(game_state)
                mask_t = torch.from_numpy(step_mask).to(DEVICE)
            else:
                step_mask = None
                mask_t = None

            if training:
                self.buffer.start_timestep()

            for i in range(self.num_agents):
                obs_vec = self._get_obs_vector(game_state, i)
                sg_embed = self._get_subgoal_embed(sub_goals[i])

                if training:
                    with torch.no_grad():
                        obs_t = torch.FloatTensor(obs_vec).unsqueeze(0).to(DEVICE)
                        sg_t = torch.FloatTensor(sg_embed).unsqueeze(0).to(DEVICE)
                        action, log_prob, _, value = self.policy.get_action_and_value(
                            obs_t, sg_t, action_mask=mask_t,
                        )
                        action = action.item()
                        log_prob = log_prob.item()
                        value = value.item()
                else:
                    with torch.no_grad():
                        obs_t = torch.FloatTensor(obs_vec).unsqueeze(0).to(DEVICE)
                        sg_t = torch.FloatTensor(sg_embed).unsqueeze(0).to(DEVICE)
                        logits, value = self.policy(obs_t, sg_t)
                        if mask_t is not None:
                            logits = logits.masked_fill(~mask_t, -1e9)
                        action = logits.argmax(dim=-1).item()
                        log_prob = 0.0
                        value = value.item()

                joint_actions.append(action)
                step_log_probs.append(log_prob)
                step_values.append(value)

                # Store in buffer
                if training:
                    self.buffer.add_transition(
                        obs=obs_vec,
                        subgoal_embed=sg_embed,
                        action=action,
                        log_prob=log_prob,
                        value=value,
                        action_mask=step_mask,
                    )
                    self.buffer.record_agent_index()

            # ---- Execute in environment ----
            step_result = self.env.step(joint_actions)
            if len(step_result) == 5:
                obs_raw, game_reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                obs_raw, game_reward, done, info = step_result

            # Apply game reward modifiers (Opsi A + Lose Penalty)
            # Sparse reward: only at episode end (win/draw/lose)
            # Mid-episode: game_reward = 0 (shaping provides dense signal)
            # Terminal reward applied AFTER episode loop (see below)
            team_reward = 0.0  # mid-episode: no game reward, shaping only
            if self.checkpoint_reward:
                # rewards='scoring,checkpoints': env reward = scoring (per
                # player, in info['score_reward']) + checkpoint bonuses.
                # Keep ONLY the checkpoint component — scoring stays with the
                # manual concede penalty + terminal win/lose bonus, so nothing
                # is double-counted.
                _gr = np.atleast_1d(np.asarray(game_reward, dtype=np.float64))
                _score = float(info.get('score_reward', 0.0))
                team_reward = float(_gr.sum() - _gr.size * _score)

            new_game_state = extract_game_state(obs_raw)

            # Score-change rewards: symmetric per-goal signal, both directions.
            # 2026-10-17: previously only conceding was priced in-episode, so
            # the policy's only live game gradient was "do not concede".
            _score_now = new_game_state.get('score', [0, 0])
            if isinstance(_score_now, (list, tuple)):
                _gf_now, _ga_now = _score_now[0], _score_now[1]
            else:
                _gf_now = _ga_now = 0
            if _gf_now > prev_goals_for:
                team_reward += GOAL_REWARD * (_gf_now - prev_goals_for)
                prev_goals_for = _gf_now
            if _ga_now > prev_goals_against:
                team_reward += CONCEDE_PENALTY * (_ga_now - prev_goals_against)
                prev_goals_against = _ga_now

            # ---- Tahap 4: Compute combined reward ----
            self.pass_tracker.update(new_game_state, prev_game_state)
            _reward_fn = getattr(self, "reward_fn", None) or compute_hierarchical_reward
            total_reward, reward_breakdown = _reward_fn(
                game_reward=team_reward,
                game_state=new_game_state,
                actual_actions=joint_actions,
                ideal_actions=ideal_actions,
                pass_tracker=self.pass_tracker,
                rci_tracker=self.rci_tracker,
                ball_progression_tracker=self.ball_progression_tracker,
                formation_tracker=self.formation_tracker,
                enable_fai=ENABLE_FAI,
                enable_ppr=ENABLE_PPR,
                enable_rci=ENABLE_RCI,
            )

            # Update buffer rewards (2026-12-08: per-agent credit vector)
            if training:
                _pa = reward_breakdown.get('per_agent')
                if _pa is not None and len(_pa) == self.num_agents:
                    self.buffer.fill_timestep_reward(np.asarray(_pa, dtype=float))
                else:
                    self.buffer.fill_timestep_reward(total_reward / self.num_agents)
                # Mark done for all agents in this timestep if episode ended
                if done:
                    for idx in self.buffer.agent_buffer_indices:
                        if idx < len(self.buffer.dones):
                            self.buffer.dones[idx] = True

            episode_reward += total_reward
            episode_steps += 1
            self.global_step += 1

            # Accumulate reward breakdown
            for k, v in reward_breakdown.items():
                if k == 'per_agent':
                    continue  # 2026-12-08: vector, not a scalar component
                breakdown_sums[k] = breakdown_sums.get(k, 0.0) + float(v)
                if k in ('r_progression', 'r_mid'):
                    abs_sums[k] = abs_sums.get(k, 0.0) + abs(float(v))

            all_actual_actions.append(joint_actions)
            all_ideal_actions.append(ideal_actions)
            all_game_states.append(new_game_state)

            prev_game_state = game_state
            game_state = new_game_state

        # ---- Terminal Reward (after episode loop) ----
        # GRF doesn't always set done=True at step 3000
        # Apply terminal reward based on final score
        from hmarl.reward import GAME_WIN, GAME_DRAW, GAME_LOSE
        _final_score = game_state.get('score', [0, 0])
        _gf = _final_score[0] if isinstance(_final_score, (list, tuple)) else 0
        _ga = _final_score[1] if isinstance(_final_score, (list, tuple)) else 0
        if _gf > _ga:
            terminal_reward = GAME_WIN
        elif _gf < _ga:
            terminal_reward = GAME_LOSE
        else:
            terminal_reward = GAME_DRAW

        # Apply terminal reward to episode total and breakdown
        episode_reward += terminal_reward
        breakdown_sums['game_reward'] = breakdown_sums.get('game_reward', 0.0) + terminal_reward

        # 2026-10-17: the terminal reward was added ONLY to the episode total
        # and the breakdown dict — it never reached the rollout buffer, so the
        # win/lose bonus (GAME_WIN=+30) produced no gradient at all.  Measured:
        # training_log update_value_loss ~0.015 against a reward std of 6.6
        # (critic never had to predict the outcome) and obs103 scored 1 goal in
        # 902 conceded while reward improved.  Write it into the last transition
        # of every agent, exactly like the per-step rewards above.
        if training and self.buffer.agent_buffer_indices:
            self.buffer.add_timestep_reward(terminal_reward / self.num_agents)

        # ---- PPO Update ----
        if training and len(self.buffer.observations) > 0:
            # Compute last value for GAE
            with torch.no_grad():
                last_obs = torch.FloatTensor(self.buffer.observations[-1]).unsqueeze(0).to(DEVICE)
                last_sg = torch.FloatTensor(self.buffer.subgoal_embeds[-1]).unsqueeze(0).to(DEVICE)
                last_value = self.policy.get_value(last_obs, last_sg).item()

            self.buffer.compute_gae(last_value)
            self._ppo_update()

        self.episode_count += 1

        # Determine match result
        score_left = game_state.get('score', [0, 0])[0] if isinstance(game_state.get('score'), (list, tuple)) else 0
        score_right = game_state.get('score', [0, 0])[1] if isinstance(game_state.get('score'), (list, tuple)) else 0

        # Compute episode averages for breakdown
        ep_steps = max(episode_steps, 1)
        breakdown_avg = {k: v / ep_steps for k, v in breakdown_sums.items()}
        # Density diagnostics: signed means of r_progression/r_mid are ≈0 by
        # construction (zero-sum / rare events); the mean |·| shows whether
        # the dense terms actually fire each step (2026-10-15).
        breakdown_avg['r_progression_abs'] = abs_sums.get('r_progression', 0.0) / ep_steps
        breakdown_avg['r_mid_abs'] = abs_sums.get('r_mid', 0.0) / ep_steps

        return {
            'episode_reward': episode_reward,
            'episode_length': episode_steps,
            'score_left': score_left,
            'score_right': score_right,
            'all_actual_actions': all_actual_actions,
            'all_ideal_actions': all_ideal_actions,
            'all_game_states': all_game_states,
            'reward_breakdown': reward_breakdown,
            'reward_breakdown_avg': breakdown_avg,
            'ball_progression_total': self.ball_progression_tracker.total_progression,
            'pass_stats': self.pass_tracker.get_stats(),
        }

    def _ppo_update(self):
        """Perform PPO update on collected rollout data."""
        self.policy.train()
        self.subgoal_embedding.train()

        total_pg_loss = 0.0
        total_v_loss = 0.0
        total_v_loss_norm = 0.0
        total_entropy = 0.0
        kl_accum = 0.0
        clipfrac_accum = 0.0
        adv_sum, adv_sumsq, adv_n = 0.0, 0.0, 0
        num_updates = 0

        # 2026-10-26: the critic dominated the joint loss.  Median
        # vf_coef*value_loss was 0.053 against a policy_loss of 0.0016 (33x)
        # because raw returns are O(1e2) while the advantages are already
        # unit-normalised; with grad-norm clipping at 0.5 applied to the
        # COMBINED loss, the value term then rescaled/rotated the policy
        # gradient.  Dividing prediction and target by one detached scale per
        # update makes the value gradient O(1) and leaves the minimiser
        # unchanged (MSE(v/s, r/s) == MSE(v, r)/s^2).  The raw value loss is
        # still logged, so runs remain comparable.
        ret_std = float(np.std(self.buffer.returns)) if self.buffer.returns else 1.0
        v_scale = max(ret_std, 1e-3)

        for epoch in range(NUM_EPOCHS):
            for batch in self.buffer.get_batches(MINIBATCH_SIZE):
                obs = batch['obs']
                sg_embed = batch['subgoal_embed']
                actions = batch['actions']
                old_log_probs = batch['log_probs_old']
                advantages = batch['advantages']
                returns = batch['returns']

                # Raw (pre-normalization) advantage spread — logged 2026-10-15:
                # tells whether GAE produced a usable gradient at all.
                adv_sum += float(advantages.sum())
                adv_sumsq += float((advantages ** 2).sum())
                adv_n += int(advantages.numel())

                # Normalize advantages
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                # Forward pass (same legal-action mask as rollout sampling)
                _, new_log_probs, entropy, new_values = self.policy.get_action_and_value(
                    obs, sg_embed, actions, action_mask=batch['action_mask'],
                )

                # Policy loss (clipped)
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - CLIP_RANGE, 1.0 + CLIP_RANGE) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Update diagnostics (2026-10-15)
                kl_accum += float((new_log_probs - old_log_probs).mean())
                clipfrac_accum += float(((ratio - 1.0).abs() > CLIP_RANGE).float().mean())

                # Value loss (prediction and target share v_scale, see above)
                value_loss_raw = nn.MSELoss()(new_values, returns)
                value_loss = nn.MSELoss()(new_values / v_scale, returns / v_scale)

                # Entropy bonus
                entropy_loss = -entropy.mean()

                # Combined loss
                loss = (
                    policy_loss
                    + VF_COEF * value_loss
                    + ENT_COEF * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

                total_pg_loss += policy_loss.item()
                total_v_loss += value_loss_raw.item()
                total_v_loss_norm += value_loss.item()
                total_entropy += -entropy_loss.item()
                num_updates += 1

        self.buffer.reset()

        if num_updates > 0:
            self.writer.add_scalar('loss/policy', total_pg_loss / num_updates, self.global_step)
            self.writer.add_scalar('loss/value', total_v_loss / num_updates, self.global_step)
            self.writer.add_scalar('loss/entropy', total_entropy / num_updates, self.global_step)

            # Per-update diagnostics → run JSON (2026-10-15)
            if adv_n > 0:
                adv_std = math.sqrt(max(adv_sumsq / adv_n - (adv_sum / adv_n) ** 2, 0.0))
            else:
                adv_std = 0.0
            diagnostics = {
                'update_policy_loss': total_pg_loss / num_updates,
                'update_value_loss': total_v_loss / num_updates,
                'update_value_loss_norm': total_v_loss_norm / num_updates,
                'update_value_scale': v_scale,
                'update_entropy': total_entropy / num_updates,
                'update_approx_kl': kl_accum / num_updates,
                'update_clipfrac': clipfrac_accum / num_updates,
                'update_adv_std': adv_std,
            }
            for key, value in diagnostics.items():
                self._train_log[key].append(float(value))
            self.writer.add_scalar('loss/approx_kl', diagnostics['update_approx_kl'], self.global_step)
            self.writer.add_scalar('loss/clipfrac', diagnostics['update_clipfrac'], self.global_step)
            self.writer.add_scalar('training/adv_std', adv_std, self.global_step)

    def _init_training_log(self):
        """Initialize per-episode training log for visualizations."""
        self._train_log = {
            'episode_rewards': [],
            'episode_rci_cat': [],
            'episode_rci_strict': [],
            'episode_fai': [],
            'episode_ppr': [],
            'episode_compactness': [],
            'episode_goals_for': [],
            'episode_goals_against': [],
            'episode_ball_progression': [],
            # Possession/ball-position instrumentation (penetration evidence)
            'episode_ball_x_mean': [],    # mean ball x, all steps (x∈[-1,1], +x = menyerang; kita selalu kiri)
            'episode_ball_x_poss': [],    # mean ball x saat ball_owned_team==0 (0.0 bila tak pernah pegang)
            'episode_poss_frac': [],      # fraksi step dengan penguasaan kita
            'episode_action_distribution': [],  # [counts per action] per episode
            # PPR diagnostics
            'episode_pass_attempts': [],
            'episode_pass_successful': [],
            'episode_pass_progressive': [],
            # Reward breakdown (per-step average)
            'episode_r_game': [],
            'episode_r_high': [],
            'episode_r_mid': [],
            'episode_r_low': [],
            'episode_r_progression': [],
            'episode_r_possession': [],   # 2026-12-08: shaping penguasaan bola
            'episode_r_pass_bonus': [],   # 2026-12-08: bonus umpan sukses
            'episode_r_formation': [],    # 2026-12-15: shaping formasi potensial
            # Density diagnostics: mean |value| per step (2026-10-15)
            'episode_r_progression_abs': [],
            'episode_r_mid_abs': [],
            # PPO update diagnostics — one entry per update (= per episode;
            # updates run once per episode).  2026-10-15: the 500-ep run had
            # no way to see gradient health beyond action entropy.
            'update_policy_loss': [],
            'update_value_loss': [],
            'update_entropy': [],
            'update_approx_kl': [],
            'update_clipfrac': [],
            'update_adv_std': [],
            # 2026-10-26: value-loss rescaling diagnostics (see _ppo_update)
            'update_value_loss_norm': [],
            'update_value_scale': [],
        }

    def _append_training_log(self, stats: Dict):
        """Append per-episode metrics to training log."""
        self._train_log['episode_rewards'].append(float(stats['episode_reward']))
        self._train_log['episode_goals_for'].append(int(stats['score_left']))
        self._train_log['episode_goals_against'].append(int(stats['score_right']))

        # Compute per-episode RCI
        actual = stats.get('all_actual_actions', [])
        ideal = stats.get('all_ideal_actions', [])
        if actual and ideal:
            from hmarl.rci import compute_rci
            rci_res = compute_rci(actual, ideal)
            self._train_log['episode_rci_cat'].append(rci_res['rci_cat'])
            self._train_log['episode_rci_strict'].append(rci_res['rci_strict'])
        else:
            self._train_log['episode_rci_cat'].append(0.0)
            self._train_log['episode_rci_strict'].append(0.0)

        # Compute per-episode FAI, PPR, compactness from game states
        game_states = stats.get('all_game_states', [])
        if game_states:
            fai_mean, _ = formation_adherence_index(game_states)
            ppr_stats = 0.0
            if stats.get('all_actual_actions'):
                _, _, ppr_val = progressive_pass_ratio(
                    stats.get('all_actual_actions', []), game_states,
                )
                ppr_stats = ppr_val
            tc_mean, _, _, _ = team_compactness(game_states)
            self._train_log['episode_fai'].append(fai_mean)
            self._train_log['episode_ppr'].append(ppr_stats if isinstance(ppr_stats, float) else 0.0)
            self._train_log['episode_compactness'].append(tc_mean)
        else:
            self._train_log['episode_fai'].append(0.0)
            self._train_log['episode_ppr'].append(0.0)
            self._train_log['episode_compactness'].append(0.0)

        # Ball progression (sum of ball x-delta over episode)
        ball_prog = stats.get('ball_progression_total', 0.0)
        self._train_log['episode_ball_progression'].append(float(ball_prog))

        # Possession/ball-position instrumentation (penetration evidence)
        bx_mean, bx_poss, poss_frac = _possession_stats(game_states)
        self._train_log['episode_ball_x_mean'].append(bx_mean)
        self._train_log['episode_ball_x_poss'].append(bx_poss)
        self._train_log['episode_poss_frac'].append(poss_frac)

        # PPR diagnostics from PassTracker
        pass_stats = stats.get('pass_stats', {})
        self._train_log['episode_pass_attempts'].append(int(pass_stats.get('attempts', 0)))
        self._train_log['episode_pass_successful'].append(int(pass_stats.get('successful', 0)))
        self._train_log['episode_pass_progressive'].append(int(pass_stats.get('progressive', 0)))

        # Reward breakdown (per-step average)
        rb_avg = stats.get('reward_breakdown_avg', {})
        self._train_log['episode_r_game'].append(float(rb_avg.get('game_reward', 0.0)))
        self._train_log['episode_r_high'].append(float(rb_avg.get('r_high', 0.0)))
        self._train_log['episode_r_mid'].append(float(rb_avg.get('r_mid', 0.0)))
        self._train_log['episode_r_low'].append(float(rb_avg.get('r_low', 0.0)))
        self._train_log['episode_r_progression'].append(float(rb_avg.get('r_progression', 0.0)))
        self._train_log['episode_r_progression_abs'].append(float(rb_avg.get('r_progression_abs', 0.0)))
        self._train_log['episode_r_possession'].append(float(rb_avg.get('r_possession', 0.0)))
        self._train_log['episode_r_pass_bonus'].append(float(rb_avg.get('r_pass_bonus', 0.0)))
        self._train_log['episode_r_formation'].append(float(rb_avg.get('r_formation', 0.0)))
        self._train_log['episode_r_mid_abs'].append(float(rb_avg.get('r_mid_abs', 0.0)))

        # Action distribution: count of each action across all agents in episode
        all_actions = stats.get('all_actual_actions', [])
        action_counts = [0] * 19
        for timestep_actions in all_actions:
            for a in timestep_actions:
                if 0 <= a < 19:
                    action_counts[a] += 1
        self._train_log['episode_action_distribution'].append(action_counts)

    def _merge_previous_log(self):
        """Prepend per-episode arrays from the existing log in this log_dir.

        2026-10-17: every restart of the auto-resume loop re-entered train()
        with global_step already >= total_timesteps, skipped the episode loop
        and wrote a fresh, empty log over the previous leg's data — obs101 and
        obs102 both ended with 0 recorded episodes, destroying the run history.
        Merging here (plus the guard in _save_training_log) keeps legs additive.
        """
        import json as _json
        path = os.path.join(self.log_dir, 'training_log.json')
        if not os.path.isfile(path):
            return
        try:
            with open(path) as f:
                old = _json.load(f)
        except (OSError, ValueError):
            return
        if not old.get('episode_rewards'):
            return
        merged = 0
        for k, cur in self._train_log.items():
            prev = old.get(k)
            if isinstance(cur, list) and isinstance(prev, list) and prev:
                cur[:0] = prev
                merged = max(merged, len(prev))
        if merged:
            print(f"Merged {merged} episodes from existing training log in {self.log_dir}")

    def _save_training_log(self):
        """Save training log to JSON for visualization."""
        import json as _json
        path = os.path.join(self.log_dir, 'training_log.json')
        # Never clobber recorded history with an empty log (see _merge_previous_log).
        if not self._train_log.get('episode_rewards') and os.path.isfile(path):
            try:
                with open(path) as f:
                    if _json.load(f).get('episode_rewards'):
                        print(f"[WARN] refusing to overwrite non-empty {path} with an empty log")
                        return
            except (OSError, ValueError):
                pass
        # Convert numpy types
        serializable = {}
        for k, v in self._train_log.items():
            if isinstance(v, list):
                serializable[k] = [float(x) if hasattr(x, 'item') else x for x in v]
            else:
                serializable[k] = v
        payload = run_metadata(
            script="scripts/train.py",
            algo="hmarl",
            scenario=self.scenario,
            env_name=self.env_name,
            num_agents=self.num_agents,
            total_timesteps=self.total_timesteps,
            timesteps_executed=self.global_step,
            episodes=self.episode_count,
            train_time_s=round(time.time() - self._train_start, 2)
            if getattr(self, '_train_start', None) else None,
            hyperparams=hyperparams_snapshot({
                "learning_rate": LEARNING_RATE, "gamma": GAMMA, "gae_lambda": GAE_LAMBDA,
                "clip_range": CLIP_RANGE, "ent_coef": ENT_COEF, "vf_coef": VF_COEF,
                "minibatch_size": MINIBATCH_SIZE, "num_epochs": NUM_EPOCHS,
                "hidden_dim": HIDDEN_DIM, "head_dim": HEAD_DIM,
                "subgoal_embed_dim": SUBGOAL_EMBED_DIM,
                "enable_fai": ENABLE_FAI, "enable_ppr": ENABLE_PPR, "enable_rci": ENABLE_RCI,
            }),
            observation=obs_snapshot(
                "raw game_state -> hmarl.utils.extract_obs_vector", [OBS_DIM], OBS_HMARL_115,
            ),
        )
        payload.update(serializable)
        save_run_log(path, payload)

    def train(self):
        """Main training loop."""
        # Restart of the auto-resume loop after completion: nothing to do, and
        # running would rewrite the log (2026-10-17). Exit before _init_training_log.
        if self.global_step >= self.total_timesteps:
            print(f"Already at target ({self.global_step} >= {self.total_timesteps}) — nothing to do")
            return
        print(f"HMARL Training | Device: {DEVICE}")
        print(f"Total timesteps: {self.total_timesteps:,}")
        print(f"Log dir: {self.log_dir}")
        print(f"Dump every {DUMP_FREQ} episodes (max {MAX_DUMPS} kept)")
        print(f"{'='*60}")

        start_time = time.time()
        self._train_start = start_time
        episode_rewards = []
        self._init_training_log()
        self._merge_previous_log()

        pbar = tqdm(total=self.total_timesteps, desc="Training", unit="step", dynamic_ncols=True) if tqdm else None
        while self.global_step < self.total_timesteps:
            # --- Selective dump: recreate env with dumps at interval ---
            dump_this_episode = (
                DUMP_FREQ > 0
                and self.episode_count % DUMP_FREQ == 0
                and self.episode_count > 0
            )
            if dump_this_episode:
                self.env.close()
                self.env = create_raw_env(env_name=self.env_name, num_agents=self.num_agents,
                                          render=self.render, write_dumps=True, rewards=self.rewards)
                print(f"  [DUMP] Episode {self.episode_count} — dumps enabled")

            stats = self.run_episode(training=True)

            if dump_this_episode:
                self.env.close()
                self.env = create_raw_env(env_name=self.env_name, num_agents=self.num_agents,
                                          render=self.render, write_dumps=False, rewards=self.rewards)
                self._cleanup_dumps()

            episode_rewards.append(stats['episode_reward'])
            self._append_training_log(stats)
            if pbar:
                pbar.update(stats['episode_length'])
                pbar.set_postfix({
                    'Ep': self.episode_count,
                    'R': f"{stats['episode_reward']:.0f}",
                    'GF': stats['score_left'],
                    'GA': stats['score_right'],
                })

            # Logging
            if self.episode_count % LOG_FREQ == 0 and self.episode_count > 0:
                avg_reward = np.mean(episode_rewards[-100:])
                elapsed = time.time() - start_time
                steps_per_sec = self.global_step / max(elapsed, 1)

                # Rolling window for thesis-critical metrics (last 50 eps)
                window = min(50, len(self._train_log['episode_rci_cat']))
                rci_cat_avg = np.mean(self._train_log['episode_rci_cat'][-window:])
                rci_strict_avg = np.mean(self._train_log['episode_rci_strict'][-window:])
                fai_avg = np.mean(self._train_log['episode_fai'][-window:])
                ppr_avg = np.mean(self._train_log['episode_ppr'][-window:])
                comp_avg = np.mean(self._train_log['episode_compactness'][-window:])

                pct = 100.0 * self.global_step / self.total_timesteps
                remaining = (self.total_timesteps - self.global_step) / max(steps_per_sec, 1)
                hrs, rem = divmod(int(remaining), 3600)
                mins, secs = divmod(rem, 60)
                print(
                    f"[{pct:5.1f}%] Ep {self.episode_count:6d} | "
                    f"Step {self.global_step:8d}/{self.total_timesteps:,} | "
                    f"AvgR(100): {avg_reward:8.2f} | "
                    f"RCI: {rci_cat_avg:.3f} | FAI: {fai_avg:.3f} | "
                    f"PPR: {ppr_avg:.3f} | Cmp: {comp_avg:.3f} | "
                    f"{steps_per_sec:.1f} steps/s | ETA {hrs:02d}:{mins:02d}:{secs:02d}"
                )

                # Reward curve
                self.writer.add_scalar('reward/episode', stats['episode_reward'], self.episode_count)
                self.writer.add_scalar('reward/avg_100', avg_reward, self.episode_count)
                self.writer.add_scalar('training/episode_length', stats['episode_length'], self.episode_count)

                # Reward breakdown (last episode)
                rb = stats.get('reward_breakdown', {})
                if rb:
                    self.writer.add_scalar('reward/game', rb.get('game_reward', 0), self.episode_count)
                    self.writer.add_scalar('reward/r_high', rb.get('r_high', 0), self.episode_count)
                    self.writer.add_scalar('reward/r_mid', rb.get('r_mid', 0), self.episode_count)
                    self.writer.add_scalar('reward/r_low', rb.get('r_low', 0), self.episode_count)

                # Thesis-critical metrics (rolling avg)
                self.writer.add_scalar('metrics/rci_cat', rci_cat_avg, self.episode_count)
                self.writer.add_scalar('metrics/rci_strict', rci_strict_avg, self.episode_count)
                self.writer.add_scalar('metrics/fai', fai_avg, self.episode_count)
                self.writer.add_scalar('metrics/ppr', ppr_avg, self.episode_count)
                self.writer.add_scalar('metrics/compactness', comp_avg, self.episode_count)

            # Save checkpoint + mid-training eval
            if self.episode_count % SAVE_FREQ == 0 and self.episode_count > 0:
                self._save_checkpoint()
                self._save_training_log()

                # Mid-training evaluation
                eval_stats = self._quick_eval(num_episodes=10)
                self.writer.add_scalar('eval/win_rate', eval_stats['win_rate'], self.episode_count)
                self.writer.add_scalar('eval/avg_reward', eval_stats['avg_reward'], self.episode_count)
                self.writer.add_scalar('eval/goal_diff', eval_stats['goal_diff'], self.episode_count)
                print(
                    f"  [EVAL] WR: {eval_stats['win_rate']:.1f}% | "
                    f"Avg Reward: {eval_stats['avg_reward']:.2f} | "
                    f"GD: {eval_stats['goal_diff']}"
                )

        self._save_checkpoint()
        self._save_training_log()
        self.writer.close()
        if pbar:
            pbar.close()
        print(f"\nTraining complete. Total time: {time.time() - start_time:.1f}s")

    def run_episode(self, training: bool = True) -> Dict:
        """Public method to run an episode."""
        if training:
            self.policy.train()
            self.subgoal_embedding.train()
        else:
            self.policy.eval()
            self.subgoal_embedding.eval()

        return self._run_episode(training=training)

    def _save_checkpoint(self):
        """Save model checkpoint with reproducibility metadata."""
        path = os.path.join(self.model_dir, "hmarl_model.pt")
        _save_ckpt(
            path,
            policy_state=self.policy.state_dict(),
            subgoal_embedding_state=self.subgoal_embedding.state_dict(),
            optimizer_state=self.optimizer.state_dict(),
            extra={
                'global_step': self.global_step,
                'episode_count': self.episode_count,
                'hyperparams': {
                    'learning_rate': LEARNING_RATE,
                    'gamma': GAMMA,
                    'gae_lambda': GAE_LAMBDA,
                    'clip_range': CLIP_RANGE,
                    'ent_coef': ENT_COEF,
                    'vf_coef': VF_COEF,
                    'minibatch_size': MINIBATCH_SIZE,
                    'num_epochs': NUM_EPOCHS,
                    'total_timesteps': self.total_timesteps,
                    'hidden_dim': HIDDEN_DIM,
                    'head_dim': HEAD_DIM,
                    'obs_dim': OBS_DIM,
                },
            },
        )
        print(f"Checkpoint saved: {path}")

    def _cleanup_dumps(self):
        """Remove old dump files, keep only the most recent MAX_DUMPS."""
        import glob
        dump_files = sorted(
            glob.glob(os.path.join(self.log_dir, "*.dump")),
            key=os.path.getmtime,
        )
        if len(dump_files) > MAX_DUMPS:
            for f in dump_files[: len(dump_files) - MAX_DUMPS]:
                os.remove(f)
            print(f"  [DUMP] Cleaned up {len(dump_files) - MAX_DUMPS} old dumps ({len(dump_files)} → {MAX_DUMPS})")


    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = _load_ckpt(path, map_location='cpu')
        self.policy.load_state_dict(checkpoint['policy_state'])
        self.subgoal_embedding.load_state_dict(checkpoint['subgoal_embedding_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.global_step = checkpoint['global_step']
        self.episode_count = checkpoint['episode_count']
        print(f"Checkpoint loaded: {path} (step {self.global_step})")

    def _quick_eval(self, num_episodes: int = 10) -> Dict:
        """Run quick evaluation during training. Returns eval metrics."""
        self.policy.eval()
        self.subgoal_embedding.eval()

        # Eval on the SAME scenario as training: a curriculum run (bot 0.05,
        # checkpoint reward) is meaningless if evaluated against bot 1.0.
        eval_env = create_raw_env(env_name=self.env_name, num_agents=self.num_agents,
                                  render=False)
        controller = HierarchicalController()
        expert = ExpertPolicyAllAgents()

        wins = 0
        total_goals_for = 0
        total_goals_against = 0
        total_reward = 0.0

        for _ in range(num_episodes):
            reset_result = eval_env.reset()
            obs_raw = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            game_state = extract_game_state(obs_raw)
            ep_reward = 0.0
            done = False
            step = 0

            while not done and step < EPISODE_MAX_STEPS:
                macro = controller.get_macro_strategy(game_state)
                sub_goals = controller.get_sub_goals(game_state, macro)

                joint_actions = []
                for i in range(self.num_agents):
                    obs_vec = self._get_obs_vector(game_state, i)
                    with torch.no_grad():
                        sg_embed = self.subgoal_embedding(
                            torch.LongTensor([sub_goals[i]]).to(DEVICE)
                        ).cpu().numpy().flatten()
                        obs_t = torch.FloatTensor(obs_vec).unsqueeze(0).to(DEVICE)
                        sg_t = torch.FloatTensor(sg_embed).unsqueeze(0).to(DEVICE)
                        logits, _ = self.policy(obs_t, sg_t)
                        if USE_ACTION_MASK:
                            _mask_t = torch.from_numpy(get_action_mask(game_state)).to(DEVICE)
                            logits = logits.masked_fill(~_mask_t, -1e9)
                        joint_actions.append(logits.argmax(dim=-1).item())

                step_result = eval_env.step(joint_actions)
                if len(step_result) == 5:
                    obs_raw, reward, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    obs_raw, reward, done, info = step_result
                ep_reward += float(np.sum(reward))
                game_state = extract_game_state(obs_raw)
                step += 1

            score = game_state.get('score', [0, 0])
            gf, ga = (score[0], score[1]) if isinstance(score, (list, tuple)) and len(score) >= 2 else (0, 0)
            if gf > ga:
                wins += 1
            total_goals_for += gf
            total_goals_against += ga
            total_reward += ep_reward

        eval_env.close()
        self.policy.train()
        self.subgoal_embedding.train()

        return {
            'win_rate': (wins / num_episodes * 100.0),
            'avg_reward': total_reward / num_episodes,
            'goal_diff': total_goals_for - total_goals_against,
            'num_episodes': num_episodes,
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train HMARL on GRF 11v11")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS,
                        help="Total training timesteps")
    parser.add_argument("--render", action="store_true",
                        help="Render during training")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("--log-dir", type=str, default=LOG_DIR)
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR)
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--dump-freq", type=int, default=DUMP_FREQ,
                        help="Enable dump every N episodes (0=never)")
    parser.add_argument("--scenario", type=str, default="11_vs_11_stochastic",
                        help="GRF scenario: 11_vs_11_stochastic, 11_vs_11_easy_stochastic (bot 0.05), "
                             "11_vs_11_hard_stochastic (bot 0.95), academy_single_goal_versus_lazy, academy_empty_goal")
    parser.add_argument("--checkpoint-reward", action="store_true",
                        help="Add GRF built-in dense checkpoint reward (scoring,checkpoints) — "
                             "early-phase curriculum; drop it once offense works")
    parser.add_argument("--init-from", type=str, default=None,
                        help="Warm start the policy weights from a checkpoint (curriculum legs)")
    parser.add_argument("--flat", dest="flat_policy", action="store_true",
                        help="Ablation: zero the sub-goal embedding (hierarchy off, reward identical)")
    parser.add_argument("--max-dumps", type=int, default=MAX_DUMPS,
                        help="Max dump files to keep")

    args = parser.parse_args()
    DUMP_FREQ = args.dump_freq
    MAX_DUMPS = args.max_dumps

    set_seed(args.seed)

    trainer = HMARLTrainer(
        total_timesteps=args.timesteps,
        log_dir=args.log_dir,
        model_dir=args.model_dir,
        render=args.render,
        scenario=args.scenario,
        checkpoint_reward=args.checkpoint_reward,
        init_from=args.init_from,
        flat_policy=args.flat_policy,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Graceful shutdown: save checkpoint on SIGINT/SIGTERM
    def _shutdown(signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n[SHUTDOWN] {sig_name} received — saving checkpoint...")
        trainer._save_checkpoint()
        trainer._save_training_log()
        trainer.writer.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    trainer.train()

    # Target timesteps reached: signal scripts/train_loop.sh to stop restarting.
    # (Graceful SIGTERM path above exits before this — loop treats it as stop
    # only via `docker stop`, otherwise it resumes, by design.)
    try:
        os.makedirs(args.log_dir, exist_ok=True)
        open(os.path.join(args.log_dir, '.DONE'), 'w').close()
    except OSError:
        pass
    print("[DONE] target timesteps reached — checkpoint and run log saved")
