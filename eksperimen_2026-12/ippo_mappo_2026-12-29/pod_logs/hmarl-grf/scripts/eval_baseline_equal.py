"""Evaluasi protokol sama untuk baseline IPPO/MAPPO.

Protokol identik dengan evaluasi HMARL pada Bab 6: skenario 11_vs_11_easy_stochastic,
pemilihan aksi greedy (argmax), mask aksi legal aktif, 20 episode per seed evaluasi,
lingkungan diberi seed, plus metrik koordinasi online yang sama dengan
`eval_full_compare.py`. Keluaran JSON memakai skema `results[mode]` yang sama.

Contoh:
    PYTHONPATH=/root/hmarl-grf python3 scripts/eval_baseline_equal.py \
        --algo ippo --checkpoint dumps_eq_ippo_s42/ippo_model.pt \
        --episodes 20 --seed 99 --out eval_eq_ippo_s42_s99.json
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
from scripts.eval_full_compare import _step_metrics, COORD_KEYS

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


def act(model, algo, obs, gs, mask, rng):
    if model is None:
        return [int(rng.integers(0, 19)) for _ in range(NUM_AGENTS)]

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


def run_episode(model, algo, env, rng):
    res = env.reset()
    raw = res[0] if isinstance(res, tuple) else res
    gs = extract_game_state(raw)
    st = {'acc': {k: 0.0 for k in COORD_KEYS}, 'sub_vals': set(),
          'sub_switches': 0, 'sub_blocks': 0, 'prev_subs': None,
          'pass_att': 0, 'pass_ok': 0, 'shots': 0, 'slides': 0,
          'pending': [], 'step': 0, 'rec': [], 'loss_t0': None, 'owned_prev': None}
    done, steps, poss_n, bx = False, 0, 0, 0.0
    while not done and steps < EPISODE_MAX_STEPS:
        obs = [extract_obs_vector(gs, i, OBS_DIM) for i in range(NUM_AGENTS)]
        mask = get_action_mask(gs)
        actions = act(model, algo, np.array(obs), gs, mask, rng)
        st['step'] = steps
        _step_metrics(gs, actions, [], True, st)
        step_res = env.step(actions)
        raw = step_res[0]
        if len(step_res) == 5:
            done = bool(step_res[2] or step_res[3])
        else:
            done = bool(step_res[2])
        gs = extract_game_state(raw)
        if gs.get('ball_owned_team', -1) == 0:
            poss_n += 1
        bx += float(get_ball_position(gs)[0])
        steps += 1
    score = gs.get('score', [0, 0])
    n = max(1, steps)
    out = {'gf': int(score[0]), 'ga': int(score[1]),
           'gd': int(score[0]) - int(score[1]),
           'poss': poss_n / n, 'ball_x': bx / n}
    out.update({k: st['acc'][k] / n for k in COORD_KEYS})
    out.update({'pass_att': st['pass_att'], 'pass_ok': st['pass_ok'],
                'shots': st['shots'], 'slides': st['slides'],
                'sub_switches': 0, 'sub_blocks': 0, 'sub_block_len': 0.0,
                'sub_unique': 0,
                'rec_events': len(st['rec']),
                'rec_steps_mean': float(np.mean(st['rec'])) if st['rec'] else 0.0})
    return out


def run(algo, checkpoint, episodes, seed, out, mode='learned'):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = load_policy(algo, checkpoint) if algo != 'random' else None
    env = create_raw_env(env_name=SCENARIO, num_agents=NUM_AGENTS,
                         rewards='scoring')
    rows = [run_episode(model, algo, env, rng) for _ in range(episodes)]
    env.close()
    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg['gd_total'] = int(sum(r['gd'] for r in rows))
    agg['ga_total'] = int(sum(r['ga'] for r in rows))
    agg['gf_total'] = int(sum(r['gf'] for r in rows))
    agg['n'] = len(rows)
    agg['per_episode'] = {k: [float(r[k]) for r in rows] for k in rows[0]}
    summary = {'checkpoint': checkpoint, 'scenario': SCENARIO,
               'algo': algo, 'eval_seed': seed,
               'results': {mode: agg}}
    with open(out, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"[{algo} s{seed}] n={len(rows)} GF={agg['gf_total']} GA={agg['ga_total']} "
          f"GD={agg['gd_total']:+d} GD/ep={agg['gd']:+.2f} poss={agg['poss']:.3f} "
          f"ball_x={agg['ball_x']:+.3f}", flush=True)
    print('written', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--algo', choices=['ippo', 'mappo', 'random'], required=True)
    ap.add_argument('--checkpoint', type=str, default=None)
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--seed', type=int, default=99)
    ap.add_argument('--out', type=str, default='eval_baseline_equal.json')
    a = ap.parse_args()
    if a.algo != 'random' and not a.checkpoint:
        ap.error('--checkpoint wajib untuk ippo/mappo')
    run(a.algo, a.checkpoint, a.episodes, a.seed, a.out)
