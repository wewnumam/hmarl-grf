"""Independent PPO (IPPO) Baseline.

Each of the 11 agents is trained independently with its own PPO policy.
No hierarchical structure - flat policy from observation to action.
Used as comparison baseline per thesis BAB_4.

Note: Baselines use game reward only (no FAI/PPR/RCI reward shaping).
Consequence: any gap versus HMARL is confounded by the reward function,
so it cannot be attributed to the hierarchical architecture alone. Use the
`flat_policy` arm (identical reward, sub-goal channel zeroed) as the
primary comparison for the hierarchy claim.

Reference: Song et al. (2024) - An Empirical Study on Google Research Football
"""

import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from hmarl.utils import set_seed, extract_obs_vector, quick_eval, load_ckpt, OBS_DIM
from hmarl.env import (create_raw_env, NUM_AGENTS, extract_game_state,
                       get_action_mask, get_ball_position)

HIDDEN_DIM = 256
ACTION_SPACE_SIZE = 19
GAMMA = 0.99          # setara HMARL (train_full.py)
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.01
VF_COEF = 0.5
MINIBATCH_SIZE = 256
NUM_EPOCHS = 4
TOTAL_TIMESTEPS = 3_000_000
LOG_FREQ = 50              # Print progress every N episodes
EPISODE_MAX_STEPS = 3000
LEARNING_RATE = 3e-4

# Kondisi yang disamakan dengan HMARL (Bab 4, Tabel kesetaraan):
# skenario, reward (scoring+checkpoints+potensial), mask aksi legal, anggaran.
SCENARIO = '11_vs_11_easy_stochastic'
POTENTIAL_WEIGHT = 1.0
POTENTIAL_CLIP = 0.05

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FlatActorCritic(nn.Module):
    """Flat Actor-Critic (no hierarchy). MLP with shared layers."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_SPACE_SIZE, hidden: int = HIDDEN_DIM):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        x = self.shared(obs)
        return self.policy_head(x), self.value_head(x)

    def get_action_and_value(self, obs, action=None, legal=None):
        logits, value = self.forward(obs)
        if legal is not None:
            logits = logits.masked_fill(~legal, -1e9)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value.squeeze(-1)


class IPPORolloutBuffer:
    """Per-agent rollout buffer for IPPO."""

    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        self.legal = []

    def reset(self):
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.legal.clear()

    def add(self, obs, action, log_prob, reward, value, done, legal=None):
        self.obs.append(obs)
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
                'actions': torch.LongTensor([self.actions[i] for i in idx]).to(DEVICE),
                'log_probs_old': torch.FloatTensor([self.log_probs[i] for i in idx]).to(DEVICE),
                'advantages': torch.FloatTensor([self.advantages[i] for i in idx]).to(DEVICE),
                'returns': torch.FloatTensor([self.returns[i] for i in idx]).to(DEVICE),
                'legal': (None if self.legal[0] is None else
                          torch.BoolTensor(np.stack([self.legal[i] for i in idx])).to(DEVICE)),
            }


class IPPOTrainer:
    """Independent PPO: trains one shared policy for all agents (flat)."""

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
        self.policy = FlatActorCritic().to(DEVICE)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=LEARNING_RATE, eps=1e-5)
        self.buffer = IPPORolloutBuffer()

        os.makedirs(log_dir, exist_ok=True)
        self.global_step = 0
        self.episode_count = 0

    def train(self):
        print(f"IPPO Training | Device: {DEVICE} | Timesteps: {self.total_timesteps:,}")
        start = time.time()

        while self.global_step < self.total_timesteps:
            reset_result = self.env.reset()
            obs_raw = reset_result[0] if isinstance(reset_result, tuple) else reset_result
            game_state = extract_game_state(obs_raw)
            self.buffer.reset()

            episode_reward = 0.0
            done = False
            step = 0
            prev_phi = get_ball_position(game_state)[0]

            # Collect transitions for all agents
            agent_transitions = {i: [] for i in range(NUM_AGENTS)}

            while not done and step < EPISODE_MAX_STEPS:
                joint_actions = []
                mask = get_action_mask(game_state) if self.use_mask else None
                legal = None if mask is None else torch.from_numpy(mask).to(DEVICE)
                for i in range(NUM_AGENTS):
                    obs_vec = extract_obs_vector(game_state, i)
                    obs_t = torch.FloatTensor(obs_vec).unsqueeze(0).to(DEVICE)

                    with torch.no_grad():
                        action, log_prob, _, value = self.policy.get_action_and_value(
                            obs_t, legal=legal)

                    a = action.item()
                    lp = log_prob.item()
                    v = value.item()
                    joint_actions.append(a)

                    agent_transitions[i].append((obs_vec, a, lp, v))

                step_result = self.env.step(joint_actions)
                if len(step_result) == 5:
                    obs_raw_new, reward, terminated, truncated, info = step_result
                    done = terminated or truncated
                else:
                    obs_raw_new, reward, done, info = step_result
                r_vec = np.atleast_1d(np.asarray(reward, dtype=float))
                if r_vec.size == 1:
                    r_vec = np.full(NUM_AGENTS, float(r_vec[0]))
                r_vec = r_vec[:NUM_AGENTS]
                team_reward = float(np.sum(r_vec))
                obs_raw = obs_raw_new
                game_state = extract_game_state(obs_raw)

                # Kredit per agen, sama dengan level rendah HMARL:
                # r_i = r_GRF_i + weight*clip(phi' - phi; +-0.05)/N
                phi_now = get_ball_position(game_state)[0]
                d_phi = float(np.clip(phi_now - prev_phi, -POTENTIAL_CLIP, POTENTIAL_CLIP))
                prev_phi = phi_now
                shap = self.potential_weight * d_phi / NUM_AGENTS

                for i in range(NUM_AGENTS):
                    obs_vec, a, lp, v = agent_transitions[i][-1]
                    self.buffer.add(
                        obs_vec, a, lp,
                        float(r_vec[i]) + shap,
                        v, float(done), legal,
                    )

                episode_reward += team_reward
                step += 1
                self.global_step += 1  # count env steps, not per-agent

            # PPO update
            with torch.no_grad():
                last_obs = torch.FloatTensor(extract_obs_vector(game_state, 0)).unsqueeze(0).to(DEVICE)
                _, _, _, last_val = self.policy.get_action_and_value(last_obs)
                last_value = last_val.item()

            self.buffer.compute_gae(last_value, gamma=self.gamma)
            self._ppo_update()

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
                steps_per_sec = self.global_step / max(elapsed, 1)
                pct = 100.0 * self.global_step / self.total_timesteps
                remaining = (self.total_timesteps - self.global_step) / max(steps_per_sec, 1)
                hrs, rem = divmod(int(remaining), 3600)
                mins, secs = divmod(rem, 60)
                print(
                    f"[{pct:5.1f}%] Ep {self.episode_count:6d} | "
                    f"Step {self.global_step:8d}/{self.total_timesteps:,} | "
                    f"Rwd {episode_reward:7.2f} | "
                    f"{steps_per_sec:.1f} steps/s | ETA {hrs:02d}:{mins:02d}:{secs:02d}"
                )

            # Mid-training evaluation + save every 500 episodes
            if self.episode_count % 500 == 0:
                self._save()
                eval_stats = self._quick_eval(num_episodes=10)
                print(
                    f"  [EVAL] WR: {eval_stats['win_rate']:.1f}% | "
                    f"Avg Reward: {eval_stats['avg_reward']:.2f} | "
                    f"GD: {eval_stats['goal_diff']}"
                )

        self._save()
        import json
        with open(os.path.join(self.log_dir, 'training_log.json'), 'w') as f:
            json.dump({'algo': 'ippo', 'scenario': self.scenario,
                       'gamma': self.gamma, 'minibatch': self.minibatch,
                       'ent_coef': self.ent_coef, 'use_mask': self.use_mask,
                       'potential_weight': self.potential_weight,
                       'episodes': self.episode_log}, f)
        print(f"\nIPPO Training complete. ({time.time()-start:.1f}s)")

    def _ppo_update(self):
        self.policy.train()
        for _ in range(NUM_EPOCHS):
            for batch in self.buffer.get_batches(bs=self.minibatch):
                obs = batch['obs']
                actions = batch['actions']
                old_lp = batch['log_probs_old']
                adv = batch['advantages']
                returns = batch['returns']
                legal = batch.get('legal')

                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                _, new_lp, entropy, values = self.policy.get_action_and_value(
                    obs, actions, legal=legal)

                ratio = torch.exp(new_lp - old_lp)
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1 - CLIP_RANGE, 1 + CLIP_RANGE) * adv
                pg_loss = -torch.min(s1, s2).mean()
                v_loss = nn.MSELoss()(values, returns)
                loss = pg_loss + VF_COEF * v_loss - self.ent_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()

        self.buffer.reset()

    def _save(self):
        path = os.path.join(self.log_dir, "ippo_model.pt")
        torch.save({
            'policy_state': self.policy.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'episode_count': self.episode_count,
        }, path)
        print(f"Model saved: {path}")

    def load(self, path):
        ckpt = load_ckpt(path, map_location=DEVICE)
        self.policy.load_state_dict(ckpt['policy_state'])
        self.optimizer.load_state_dict(ckpt['optimizer_state'])
        self.global_step = ckpt['global_step']
        self.episode_count = ckpt['episode_count']

    def _quick_eval(self, num_episodes: int = 10) -> Dict:
        """Run quick evaluation during training."""
        return quick_eval(self.policy, num_episodes)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train IPPO baseline")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--log-dir", type=str, default="dumps")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint (.pt file)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--scenario", type=str, default=SCENARIO)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--minibatch", type=int, default=MINIBATCH_SIZE)
    parser.add_argument("--ent-coef", type=float, default=ENT_COEF)
    parser.add_argument("--potential-weight", type=float, default=POTENTIAL_WEIGHT,
                        help="0 = tanpa shaping potensial")
    parser.add_argument("--no-mask", action="store_true",
                        help="matikan mask aksi legal (default: mask aktif)")
    args = parser.parse_args()

    set_seed(args.seed)
    trainer = IPPOTrainer(
        total_timesteps=args.timesteps,
        log_dir=args.log_dir,
        render=args.render,
        scenario=args.scenario,
        use_mask=not args.no_mask,
        potential_weight=args.potential_weight,
        gamma=args.gamma,
        minibatch=args.minibatch,
        ent_coef=args.ent_coef,
    )
    if args.resume:
        trainer.load(args.resume)
        print(f"Resumed from {args.resume} at step {trainer.global_step}")
    trainer.train()
