"""Evaluasi protokol sama untuk baseline IPPO/MAPPO dan aksi acak.

Protokol identik dengan evaluasi HMARL pada Bab 6: skenario 11_vs_11_easy_stochastic,
pemilihan aksi greedy (argmax), mask aksi legal aktif, 20 episode, satu seed evaluasi.
Keluaran: JSON per episode (gol, kebobolan, penguasaan bola, selisih gol).

Contoh:
    PYTHONPATH=/root/hmarl-grf python3 scripts/eval_baseline_equal.py \
        --algo ippo --checkpoint dumps_eq_ippo_s42/ippo_model.pt \
        --episodes 20 --seed 7 --out eval_eq_ippo_s42.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmarl.env import (create_raw_env, NUM_AGENTS, extract_game_state,
                       get_action_mask, get_ball_position)
from hmarl.utils import extract_obs_vector, set_seed, OBS_DIM, EPISODE_MAX_STEPS

DEVICE = 'cpu'
SCENARIO = '11_vs_11_easy_stochastic'


def load_policy(algo, path):
    if algo == 'ippo':
        from hmarl.ippo import FlatActorCritic
        model = FlatActorCritic().to(DEVICE)
        ck = torch.load(path, map_location=DEVICE)
        model.load_state_dict(ck['policy_state'])
    elif algo == 'mappo':
        from hmarl.mappo import SharedActorCritic
        model = SharedActorCritic().to(DEVICE)
        ck = torch.load(path, map_location=DEVICE)
        model.load_state_dict(ck['policy_state'])
    else:
        return None
    model.eval()
    return model


def global_state(game_state):
    return np.concatenate([extract_obs_vector(game_state, i, OBS_DIM)
                           for i in range(NUM_AGENTS)]).astype(np.float32)


def act(model, algo, obs, gs, mask):
    if model is None:                      # aksi acak seragam atas aksi legal
        legal_idx = np.flatnonzero(mask)
        return [int(np.random.choice(legal_idx)) for _ in range(NUM_AGENTS)]

    legal = torch.from_numpy(mask).to(DEVICE)
    with torch.no_grad():
        if algo == 'ippo':
            obs_t = torch.FloatTensor(obs).to(DEVICE)
            logits, _ = model(obs_t)
            logits = logits.masked_fill(~legal, -1e9)
            return logits.argmax(dim=-1).tolist()

        obs_t = torch.FloatTensor(np.array(obs)).to(DEVICE)
        st = torch.FloatTensor(global_state(gs)).unsqueeze(0).to(DEVICE)
        logits, _ = model(obs_t, st)
        logits = logits.masked_fill(~legal, -1e9)
        return logits.argmax(dim=-1).tolist()


def run(algo, checkpoint, episodes, seed, out):
    set_seed(seed)
    model = load_policy(algo, checkpoint) if algo != 'random' else None
    env = create_raw_env(env_name=SCENARIO, num_agents=NUM_AGENTS,
                         rewards='scoring,checkpoints')
    rows = []
    for ep in range(episodes):
        res = env.reset()
        raw = res[0] if isinstance(res, tuple) else res
        gs = extract_game_state(raw)
        poss = 0
        steps = 0
        done = False
        while not done and steps < EPISODE_MAX_STEPS:
            obs = [extract_obs_vector(gs, i, OBS_DIM) for i in range(NUM_AGENTS)]
            mask = get_action_mask(gs)
            actions = act(model, algo, np.array(obs), gs, mask)
            step_res = env.step(actions)
            raw = step_res[0]
            if len(step_res) == 5:
                done = bool(step_res[2] or step_res[3])
            else:
                done = bool(step_res[2])
            gs = extract_game_state(raw)
            if gs.get('ball_owned_team', -1) == 0:
                poss += 1
            steps += 1
        score = gs.get('score', [0, 0])
        rows.append({
            'episode': ep + 1,
            'goals_for': int(score[0]),
            'goals_against': int(score[1]),
            'gd': int(score[0]) - int(score[1]),
            'possession_frac': poss / max(1, steps),
            'ball_x_mean': None,
            'steps': steps,
        })
        print(f"[{algo} s{seed}] ep {ep+1}/{episodes} GF {score[0]} GA {score[1]}", flush=True)

    summary = {
        'algo': algo,
        'checkpoint': checkpoint,
        'scenario': SCENARIO,
        'eval_seed': seed,
        'episodes': episodes,
        'goals_for': float(np.mean([r['goals_for'] for r in rows])),
        'goals_against': float(np.mean([r['goals_against'] for r in rows])),
        'goal_diff': float(np.mean([r['gd'] for r in rows])),
        'possession_frac': float(np.mean([r['possession_frac'] for r in rows])),
        'per_episode': rows,
    }
    with open(out, 'w') as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_episode'}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', choices=['ippo', 'mappo', 'random'], required=True)
    ap.add_argument('--checkpoint', type=str, default=None)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', type=str, default='eval_baseline_equal.json')
    a = ap.parse_args()
    if a.algo != 'random' and not a.checkpoint:
        ap.error('--checkpoint wajib untuk ippo/mappo')
    run(a.algo, a.checkpoint, a.episodes, a.seed, a.out)
