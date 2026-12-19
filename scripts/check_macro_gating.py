"""Self-check: does the macro strategy actually reach the sub-goal channel?

2026-12-18.  Before the fix, HIGH_PRESSING and COUNTER_ATTACK produced the SAME
sub-goal for defenders and attackers, and the keeper ignored the macro, so
swapping the macro moved at most 4 of 11 agents and the measured JSD was ~1e-4.

Run: PYTHONPATH=. python3 scripts/check_macro_gating.py
"""
import numpy as np

from hmarl.policy import (
    MidLevelPolicy, STRATEGY_HIGH_PRESSING, STRATEGY_COUNTER_ATTACK,
    STRATEGY_POSSESSION, NUM_SUBGOALS,
)

ROLES = [0, 1, 1, 2, 3, 4, 5, 5, 6, 7, 9]
STATE = {
    'left_team_roles': np.asarray(ROLES),
    'ball': np.array([0.0, 0.0, 0.0]),
    'ball_owned_team': 0,
    'ball_owned_player': 5,
}
STATE_IN_BOX = dict(STATE, ball=np.array([-0.85, 0.0, 0.0]))

mid = MidLevelPolicy()


def subgoals(macro, state=STATE):
    return [mid.decide(state, i, macro) for i in range(11)]


hp = subgoals(STRATEGY_HIGH_PRESSING)
ca = subgoals(STRATEGY_COUNTER_ATTACK)
po = subgoals(STRATEGY_POSSESSION)
print('HIGH_PRESSING ', hp)
print('COUNTER_ATTACK', ca)
print('POSSESSION    ', po)

def entropy_norm(vals):
    c = np.bincount(np.asarray(vals, dtype=int), minlength=NUM_SUBGOALS)
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(NUM_SUBGOALS))


for name, a, b in [('HP vs CA', hp, ca), ('HP vs POSS', hp, po), ('CA vs POSS', ca, po)]:
    diff = sum(1 for x, y in zip(a, b) if x != y)
    print(f'{name:11s}: {diff}/11 agents change sub-goal')
    # the two wings keep WING_ATTACK under every macro, so 8/11 is the ceiling
    # for the press<->counter pair; anything below 7 means the macros collapsed
    assert diff >= 7, f'{name} moves only {diff}/11 agents'

# per-timestep diversity of the eleven instructions (U2 criterion, >= 0.30)
for name, v in [('HP', hp), ('CA', ca), ('POSS', po)]:
    e = entropy_norm(v)
    print(f'differentiation entropy {name:5s}: {e:.3f}')
    assert e >= 0.30, f'{name} differentiation entropy {e:.3f} < 0.30'

# the keeper must also respond (previously pinned to ZONAL_MARKING forever)
assert hp[0] != po[0], 'keeper ignores the macro strategy'

# defensive clearance still overrides, but not for the keeper
in_box = subgoals(STRATEGY_POSSESSION, STATE_IN_BOX)
print('ball in our box:', in_box)
assert in_box[1] == 4, 'defender should clear when the ball is in our box'
assert in_box[0] != 4, 'keeper must never be told to clear'

# every emitted id must be a real sub-goal
assert all(0 <= s < NUM_SUBGOALS for s in hp + ca + po + in_box), 'sub-goal id out of range'

print('\nOK')
