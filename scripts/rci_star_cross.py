"""Compute RCI* for each policy from its own traces (self-referential reference)."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, '/root/hmarl-grf')

from hmarl.rci_v2 import RoleCoherenceIndexV2, context_id

BASE = '/root/hmarl-grf/dumps_rci'


def load_steps(path):
    trace = json.load(open(path))
    steps = []
    for e in trace:
        gs = {'ball': e.get('ball', [0.0, 0.0, 0.0]),
              'ball_owned_team': e.get('ball_owned_team', -1)}
        ball = np.asarray(gs['ball'][:2], dtype=float)
        dists = [float(np.linalg.norm(np.asarray(p[:2], dtype=float) - ball))
                 for p in e.get('left_team', [])]
        acts = e.get('actions', [])
        while len(dists) < len(acts):
            dists.append(1.0)
        steps.append({'context': int(context_id(gs)),
                      'actions': [int(a) for a in acts],
                      'ball_dist': dists[:len(acts)]})
    roles = trace[0].get('roles', [])
    return steps, roles


def main():
    for pol in ('hmarl', 'ippo', 'mappo'):
        eps = []
        for s in (1, 2, 3):
            p = os.path.join(BASE, f'{pol}_{s}', 'trace.json')
            if os.path.exists(p):
                eps.append(load_steps(p))
        if not eps:
            print(pol, 'no traces')
            continue
        idx = RoleCoherenceIndexV2(n_perm=100, seed=0)
        for steps, roles in eps:
            for st in steps:
                idx.add_step({'ball': [0.0, 0.0, 0.0], 'ball_owned_team': -1},
                             st['actions'], roles)
        # refit properly: use per-step context
        idx2 = RoleCoherenceIndexV2(n_perm=100, seed=0)
        for steps, roles in eps:
            for st, raw in zip(steps, steps):
                c = st['context']
                for i, a in enumerate(st['actions']):
                    if i < len(roles):
                        r = int(roles[i])
                        if 0 <= r < idx2.R and 0 <= int(a) < idx2.A:
                            idx2.counts[r, c, int(a)] += 1.0
        idx2.finalize()
        scores = [idx2.score(steps, roles)['rci_star'] for steps, roles in eps]
        raw = [idx2.score(steps, roles)['rci'] for steps, roles in eps]
        print(f'{pol}: RCI* = {np.mean(scores):.3f} (per episode {[round(x,3) for x in scores]}), '
              f'raw = {np.mean(raw):.3f}, roles={roles[:11]}')


if __name__ == '__main__':
    main()
