"""MAPPO Baseline — Multi-Agent PPO with Shared Policy + Centralized Critic.

Key difference from IPPO:
- IPPO: each agent trains independently (or with shared weights, no central info)
- MAPPO: all agents share one policy, centralized critic uses global state

Reference: Yu et al. (2022) "The surprising effectiveness of PPO in cooperative, multi-agent games"
           Song et al. (2024) "An Empirical Study on Google Research Football Multi-agent Scenarios"
"""

import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from hmarl.utils import set_seed, extract_obs_vector, quick_eval, OBS_DIM
from hmarl.env import (create_raw_env, NUM_AGENTS, extract_game_state,
                       get_action_mask, get_ball_position)

HIDDEN_DIM = 256
ACTION_SPACE_SIZE = 19
GAMMA = 0.99            # setara HMARL (train_full.py)
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5
MINIBATCH_SIZE = 256
NUM_EPOCHS = 4
TOTAL_TIMESTEPS = 3_000_000
LOG_FREQ = 50
EPISODE_MAX_STEPS = 3000
LEARNING_RATE = 3e-4

# Kondisi yang disamakan dengan HMARL (Bab 4, Tabel kesetaraan).
SCENARIO = '11_vs_11_easy_stochastic'
POTENTIAL_WEIGHT = 1.0
POTENTIAL_CLIP = 0.05

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SharedActorCritic(nn.Module):
    """Shared policy for all agents (MAPPO). Centralized critic uses global state."""

    def __init__(self, obs_dim: int = OBS_DIM, state_dim: int = None,
                 action_dim: int = ACTION_SPACE_SIZE, hidden: int = HIDDEN_DIM):
        super().__init__()
        if state_dim is None:
            state_dim = obs_dim * NUM_AGENTS  # concatenation of all agent obs

        # Actor: shared policy (same weights for all agents)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )

        # Critic: centralized — sees ALL agents' observations (global state)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def get_action_and_value(self, obs, state=None, action=None, legal=None):
        """obs: (B, obs_dim), state: (B, state_dim)."""
        logits = self.policy_head(self.actor(obs))
        if legal is not None:
            logits = logits.masked_fill(~legal, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        value = self.critic(state).squeeze(-1)
        return action, dist.log_prob(action), dist.entropy(), value

    def forward(self, obs, state=None):
        """obs: (B, obs_dim), state: (B, state_dim) -> (logits, values)."""
        logits = self.policy_head(self.actor(obs))
        if state is None:
            state = obs
        values = self.critic(state).squeeze(-1)
        return logits, values


class MAPPORolloutBuffer:
    """Rollout buffer with global state for centralized critic."""

    def __init__(self):
        self.obs = []
        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.legal = []

    def reset(self):
        self.obs.clear(); self.states.clear(); self.actions.clear()
        self.log_probs.clear(); self.rewards.clear(); self.values.clear()
        self.dones.clear(); self.legal.clear()

    def add(self, obs, state, action, log_prob, reward, value, done, legal=None):
        self.obs.append(obs)
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.legal.append(legal)

    def compute_gae(self, last_value, gamma=GAMMA, lam=GAE_LAMBDA):
        T = len(self.rewards)
        self.advantages = [0.0] * T
        self.returns = [0.0] * T
        gae = 0.0
        for t in reversed(range(T)):
            next_val = self.values[t + 1] if t < T - 1 else last_value
            delta = self.rewards[t] + gamma * next_val * (1 - self.dones[t]) - self.values[t]
            gae = delta + gamma * lam * (1 - self.dones[t]) * gae
            self.advantages[t] = gae
            self.returns[t] = gae + self.values[t]

    def get_batches(self, bs=MINIBATCH_SIZE):
        T = len(self.obs)
        indices = np.random.permutation(T)
        for start in range(0, T, bs):
            end = min(start + bs, T)
            idx = indices[start:end]
            yield {
                'obs': torch.FloatTensor(np.array([self.obs[i] for i in idx])).to(DEVICE),
                'state': torch.FloatTensor(np.array([self.states[i] for i in idx])).to(DEVICE),
                'actions': torch.LongTensor([self.actions[i] for i in idx]).to(DEVICE),
                'log_probs_old': torch.FloatTensor([self.log_probs[i] for i in idx]).to(DEVICE),
                'advantages': torch.FloatTensor([self.advantages[i] for i in idx]).to(DEVICE),
                'returns': torch.FloatTensor([self.returns[i] for i in idx]).to(DEVICE),
                'legal': (None if self.legal[0] is None else
                          torch.BoolTensor(np.stack([self.legal[i] for i in idx])).to(DEVICE)),
            }


class MAPPOTrainer:
    """MAPPO: shared policy + centralized critic for all 11 agents."""

    def __init__(self, total_timesteps=TOTAL_TIMESTEPS, log_dir="dumps", render=False,
                 scenario=SCENARIO, use_mask=True, potential_weight=POTENTIAL_WEIGHT,
                 gamma=GAMMA, minibatch=MINIBATCH_SIZE, ent_coef=ENT_COEF):
        self.total_timesteps = total_timesteps
        self.log_dir = log_dir
        self.render = render
        self.scenario = scenario
        self.use_mask = use_mask
        self.potential_weight = potential_weight
        self.gamma = gamma
        self.minibatch = minibatch
        self.ent_coef = ent_coef
        self.episode_log = []
        self.env = create_raw_env(env_name=scenario, num_agents=NUM_AGENTS,
                                  rewards='scoring,checkpoints', render=render)
        self.policy = SharedActorCritic().to(DEVICE)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE, eps=1e-5)
        self.buffer = MAPPORolloutBuffer()
        os.makedirs(log_dir, exist_ok=True)
        self.global_step = 0
        self.episode_count = 0

    def _get_global_state(self, game_state: Dict) -> np.ndarray:
        """Concatenate all agent observations into a global state vector."""
        all_obs = []
        for i in range(NUM_AGENTS):
            all_obs.append(extract_obs_vector(game_state, i, OBS_DIM))
        return np.concatenate(all_obs).astype(np.float32)

    def train(self):
        print(f"MAPPO Training | Device: {DEVICE} | Timesteps: {self.total_timesteps:,}")
        start = time.time()

        while self.global_step < self.total_timesteps:
            reset_result = self.env.reset()
            obs_raw = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            game_state = extract_game_state(obs_raw)
            self.buffer.reset()

            episode_reward = 0.0
            prev_phi = get_ball_position(game_state)[0]
            obs_list = [extract_obs_vector(game_state, i, OBS_DIM) for i in range(NUM_AGENTS)]

            with torch.no_grad():
                obs_tensor = torch.FloatTensor(np.array(obs_list)).to(DEVICE)
                global_state = self._get_global_state(game_state)
                state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(DEVICE)
                # Get value from centralized critic for all agents
                all_values = self.policy.critic(state_tensor).squeeze(-1).item()

            for step in range(EPISODE_MAX_STEPS):
                obs_tensor = torch.FloatTensor(np.array(obs_list)).to(DEVICE)
                global_state = self._get_global_state(game_state)
                state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(DEVICE)

                mask = get_action_mask(game_state) if self.use_mask else None
                legal = None if mask is None else torch.from_numpy(mask).to(DEVICE)
                with torch.no_grad():
                    logits = self.policy.policy_head(self.policy.actor(obs_tensor))
                    if legal is not None:
                        logits = logits.masked_fill(~legal, -1e9)
                    dist = torch.distributions.Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)
                    values = self.policy.critic(state_tensor).squeeze(-1).expand(NUM_AGENTS)

                action_list = actions.cpu().numpy().tolist()
                reset_result2 = self.env.step(action_list)
                if isinstance(reset_result2, tuple):
                    obs_raw2, reward, done, info = reset_result2[:4]
                else:
                    obs_raw2 = reset_result2
                    reward, done, info = 0.0, False, {}

                r_vec = np.atleast_1d(np.asarray(reward, dtype=float))
                if r_vec.size == 1:
                    r_vec = np.full(NUM_AGENTS, float(r_vec[0]))
                r_vec = r_vec[:NUM_AGENTS]
                episode_reward += float(np.sum(r_vec))

                # Kredit per agen, sama dengan level rendah HMARL.
                _gs_next = extract_game_state(obs_raw2)
                phi_now = get_ball_position(_gs_next)[0]
                d_phi = float(np.clip(phi_now - prev_phi, -POTENTIAL_CLIP, POTENTIAL_CLIP))
                prev_phi = phi_now
                shap = self.potential_weight * d_phi / NUM_AGENTS

                # Store per-agent transitions
                for i in range(NUM_AGENTS):
                    self.buffer.add(
                        obs_list[i], global_state,
                        actions[i].item(), log_probs[i].item(),
                        float(r_vec[i]) + shap, values[i].item(), float(done), legal
                    )
                # satu langkah lingkungan = satu timestep (sama dengan IPPO/HMARL)
                self.global_step += 1

                if done or step == EPISODE_MAX_STEPS - 1:
                    break

                game_state = extract_game_state(obs_raw2)
                obs_list = [extract_obs_vector(game_state, i, OBS_DIM) for i in range(NUM_AGENTS)]

            # Compute GAE with last value
            with torch.no_grad():
                last_obs = torch.FloatTensor(np.array(obs_list)).to(DEVICE)
                last_state = torch.FloatTensor(self._get_global_state(game_state)).unsqueeze(0).to(DEVICE)
                last_value = self.policy.critic(last_state).squeeze(-1).item()
            self.buffer.compute_gae(last_value, gamma=self.gamma)

            # PPO update
            total_pg_loss, total_v_loss, total_ent = 0.0, 0.0, 0.0
            n_updates = 0
            for _epoch in range(NUM_EPOCHS):
                for batch in self.buffer.get_batches(bs=self.minibatch):
                    logits = self.policy.policy_head(self.policy.actor(batch['obs']))
                    if batch.get('legal') is not None:
                        logits = logits.masked_fill(~batch['legal'], -1e9)
                    values = self.policy.critic(batch['state']).squeeze(-1)
                    dist = torch.distributions.Categorical(logits=logits)
                    new_log_probs = dist.log_prob(batch['actions'])
                    entropy = dist.entropy().mean()

                    adv = batch['advantages']
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    ratio = (new_log_probs - batch['log_probs_old']).exp()
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1 - CLIP_RANGE, 1 + CLIP_RANGE) * adv
                    pg_loss = -torch.min(surr1, surr2).mean()
                    v_loss = nn.functional.mse_loss(values, batch['returns'])
                    loss = pg_loss + VF_COEF * v_loss - self.ent_coef * entropy

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                    self.optimizer.step()

                    total_pg_loss += pg_loss.item()
                    total_v_loss += v_loss.item()
                    total_ent += entropy.item()
                    n_updates += 1

            score = game_state.get('score', [0, 0])
            self.episode_log.append({
                'episode': self.episode_count + 1,
                'steps': self.global_step,
                'reward': float(episode_reward),
                'goals_for': int(score[0]) if len(score) > 0 else 0,
                'goals_against': int(score[1]) if len(score) > 1 else 0,
            })

            self.episode_count += 1
            if self.episode_count % LOG_FREQ == 0:
                elapsed = time.time() - start
                avg_pg = total_pg_loss / max(n_updates, 1)
                avg_v = total_v_loss / max(n_updates, 1)
                avg_e = total_ent / max(n_updates, 1)
                print(f"[MAPPO] Ep {self.episode_count:5d} | "
                      f"Steps {self.global_step:8,d} | "
                      f"Reward {episode_reward:7.3f} | "
                      f"PG {avg_pg:.4f} V {avg_v:.4f} Ent {avg_e:.4f} | "
                      f"Time {elapsed:.0f}s")

        print(f"MAPPO training complete. Total steps: {self.global_step:,}")
        import json
        with open(os.path.join(self.log_dir, 'training_log.json'), 'w') as f:
            json.dump({'algo': 'mappo', 'scenario': self.scenario,
                       'gamma': self.gamma, 'minibatch': self.minibatch,
                       'ent_coef': self.ent_coef, 'use_mask': self.use_mask,
                       'potential_weight': self.potential_weight,
                       'episodes': self.episode_log}, f)
        torch.save({
            'policy_state': self.policy.state_dict(),
            'global_step': self.global_step,
            'episode_count': self.episode_count,
        }, os.path.join(self.log_dir, 'mappo_checkpoint.pt'))

    def close(self):
        self.env.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="MAPPO Baseline")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--log-dir", type=str, default="dumps")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", type=str, default=SCENARIO)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--minibatch", type=int, default=MINIBATCH_SIZE)
    parser.add_argument("--ent-coef", type=float, default=ENT_COEF)
    parser.add_argument("--potential-weight", type=float, default=POTENTIAL_WEIGHT)
    parser.add_argument("--no-mask", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    trainer = MAPPOTrainer(total_timesteps=args.timesteps, log_dir=args.log_dir,
                           render=args.render, scenario=args.scenario,
                           use_mask=not args.no_mask,
                           potential_weight=args.potential_weight,
                           gamma=args.gamma, minibatch=args.minibatch,
                           ent_coef=args.ent_coef)
    try:
        trainer.train()
    finally:
        trainer.close()
