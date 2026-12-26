import glob
import json
from collections import Counter

import numpy as np

BASE = '/root/hmarl-grf/dumps_rci'
PASS = {9, 10, 11}


def stats(path):
    t = json.load(open(path))
    n = len(t)
    owned = np.asarray([e.get('ball_owned_team', -1) for e in t])
    bx = np.asarray([e.get('ball', [0, 0, 0])[0] for e in t], dtype=float)
    acts = Counter()
    passes = 0
    for e in t:
        acts.update(e.get('actions', []))
        passes += sum(1 for a in e.get('actions', []) if a in PASS)
    total = sum(acts.values())
    spells = []
    cur, start = owned[0], 0
    for i in range(1, n):
        if owned[i] != cur:
            spells.append(i - start)
            cur, start = owned[i], i
    spells.append(n - start)
    macro = len({e.get('macro', -1) for e in t})
    subs = set()
    for e in t[:200]:
        subs.update(e.get('sub_goals', []))
    return dict(steps=n, passes=passes, top_share=100 * acts.most_common(1)[0][1] / max(1, total),
                top_action=acts.most_common(1)[0][0], ball_x=float(bx.mean()),
                spells=len(spells), spell_len=float(np.mean(spells)), macro=macro, subs=len(subs))


for pol in ('hmarl', 'ippo', 'mappo'):
    rows = [stats(p) for p in sorted(glob.glob(f'{BASE}/{pol}_*/trace.json'))]
    if not rows:
        continue
    print(pol)
    for r in rows:
        print('  ', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    print('  mean', {k: round(float(np.mean([r[k] for r in rows])), 2) for k in rows[0]})
