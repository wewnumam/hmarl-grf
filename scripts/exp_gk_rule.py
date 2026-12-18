"""Quick experiment: does a rule-based goalkeeper reduce goals conceded?

Loads a trained HMARL checkpoint and plays N greedy episodes in two modes:
  learned  - all eleven agents use the policy (current behaviour)
  gk_rule  - agent 0 (goalkeeper) is driven by a position rule instead, the
             other ten still use the policy.

Rationale: the policy concedes ~9 goals/episode while scoring ~0.  The
goalkeeper is one of eleven agents sharing one network and gets ~0.02/step for
leaving the box, so it wanders.  A goalkeeper that holds the goal line and
tracks the ball is a rule of the same kind as the High/Mid level rules already
present in the architecture, so it is consistent with the thesis design.

Usage:
  python scripts/exp_gk_rule.py --checkpoint checkpoints_formrole10m/hmarl_model.pt \
      --episodes 10 --scenario 11_vs_11_easy_stochastic
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import (
    create_raw_env, extract_game_state, get_action_mask, NUM_AGENTS,
    get_ball_position, get_player_position,
)
from hmarl.policy import HierarchicalController, SUBGOAL_EMBED_DIM
from hmarl.utils import (
    OBS_DIM, extract_obs_vector, load_hmarl_checkpoint, EPISODE_MAX_STEPS,
)

DEVICE = torch.device("cpu")

# GRF action ids for the eight movement directions
_DIR_ID = {
    (-1, 0): 1, (-1, 1): 2, (0, 1): 3, (1, 1): 4,
    (1, 0): 5, (1, -1): 6, (0, -1): 7, (-1, -1): 8,
}


def gk_rule_action(game_state):
    """Goalkeeper rule: hold the goal line, track the ball laterally."""
    gk = get_player_position(game_state, 'left', 0)
    ball = get_ball_position(game_state)
    tx = -0.95
    ty = float(np.clip(ball[1] * 0.6, -0.18, 0.18))
    dx = tx - gk[0]
    dy = ty - gk[1]
    if abs(dx) < 0.03 and abs(dy) < 0.03:
        return 0  # idle: keep momentum / stand
    sx = 0 if abs(dx) < 0.03 else (1 if dx > 0 else -1)
    sy = 0 if abs(dy) < 0.03 else (1 if dy > 0 else -1)
    return _DIR_ID[(sx, sy)]


def play_episodes(policy, subgoal_embedding, controller, env, mode, n_episodes):
    goals_for, goals_against, ball_x, poss = [], [], [], []
    for _ in range(n_episodes):
        res = env.reset()
        obs_raw = res[0] if isinstance(res, tuple) else res
        gs = extract_game_state(obs_raw)
        done = False
        step = 0
        bx_sum, poss_n = 0.0, 0
        while not done and step < EPISODE_MAX_STEPS:
            macro = controller.get_macro_strategy(gs)
            sub_goals = controller.get_sub_goals(gs, macro)
            actions = []
            for i in range(NUM_AGENTS):
                if mode == 'gk_rule' and i == 0:
                    actions.append(gk_rule_action(gs))
                    continue
                obs_vec = extract_obs_vector(gs, i, OBS_DIM)
                with torch.no_grad():
                    sg = subgoal_embedding(
                        torch.LongTensor([sub_goals[i]]).to(DEVICE)
                    ).cpu().numpy().flatten()
                    logits, _ = policy(
                        torch.FloatTensor(obs_vec).unsqueeze(0).to(DEVICE),
                        torch.FloatTensor(sg).unsqueeze(0).to(DEVICE),
                    )
                    mask = torch.from_numpy(get_action_mask(gs)).to(DEVICE)
                    logits = logits.masked_fill(~mask, -1e9)
                    actions.append(int(logits.argmax(dim=-1).item()))
            r = env.step(actions)
            obs_raw = r[0]
            done = bool(r[2] or (len(r) == 5 and r[3]))
            gs = extract_game_state(obs_raw)
            bx_sum += float(gs.get('ball', [0, 0, 0])[0])
            poss_n += 1 if gs.get('ball_owned_team', -1) == 0 else 0
            step += 1
        score = gs.get('score', [0, 0])
        goals_for.append(int(score[0]))
        goals_against.append(int(score[1]))
        ball_x.append(bx_sum / max(1, step))
        poss.append(poss_n / max(1, step))
    return goals_for, goals_against, ball_x, poss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--episodes', type=int, default=10)
    ap.add_argument('--scenario', default='11_vs_11_easy_stochastic')
    ap.add_argument('--modes', default='learned,gk_rule')
    args = ap.parse_args()

    policy, sg_emb, _meta = load_hmarl_checkpoint(args.checkpoint, device='cpu')
    policy.eval()
    controller = HierarchicalController()

    for mode in args.modes.split(','):
        env = create_raw_env(env_name=args.scenario, rewards='scoring')
        gf, ga, bx, pf = play_episodes(policy, sg_emb, controller, env, mode, args.episodes)
        print(f"[{mode:8s}] GF={sum(gf):3d} GA={sum(ga):3d} "
              f"GD={sum(gf)-sum(ga):4d} per-ep GA={np.mean(ga):5.2f} "
              f"ball_x={np.mean(bx):+.3f} poss={np.mean(pf):.3f}",
              flush=True)
        env.close()


if __name__ == '__main__':
    main()
