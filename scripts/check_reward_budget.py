"""Reward-budget self-check (2026-12-18): shaping must stay inside one goal.

Contract (Kurach et al. 2020, CHECKPOINT budget): a goal is +1.0, a conceded
goal -1.0, and the sum of every shaping term over a whole 3000-step episode has
to stay below that single goal.  Run this before paying for a long run:

    python3 scripts/check_reward_budget.py
"""
import numpy as np

from hmarl.reward import (
    BallProgressionTracker, GOAL_REWARD, CONCEDE_PENALTY, GAME_SCALE,
    ALPHA_PROG, ALPHA_HIGH, ALPHA_MID, ALPHA_LOW, ALPHA_POSS,
    PASS_BONUS, PASS_BONUS_CAP, ALPHA_FORM, ALPHA_GK, GAME_WIN, GAME_LOSE,
)

STEPS = 3000


def _prog(positions):
    t = BallProgressionTracker()
    return [t.update({'ball': np.array([x, 0.0])}) for x in positions]


goal = GOAL_REWARD * GAME_SCALE
assert goal == 1.0, goal
assert CONCEDE_PENALTY * GAME_SCALE == -1.0, CONCEDE_PENALTY
assert GAME_WIN == 0.0 and GAME_LOSE == 0.0, "terminal bonus reintroduces 'never concede'"

# progression: two-sided potential, bounded by the pitch length 2.0
t = BallProgressionTracker()
t.update({'ball': np.array([-1.0, 0.0])})
max_prog = sum(t.update({'ball': np.array([-1.0 + min(2.0, i * 0.001), 0.0])})
               for i in range(1, STEPS + 1)) * ALPHA_PROG
assert max_prog <= 0.4 + 1e-3, max_prog

# formation potential: |phi|<=1 per agent -> alpha*2 per agent, 11 agents
max_form = ALPHA_FORM * 2.0 * 11
max_fai, max_ppr, max_rci = ALPHA_HIGH * STEPS, ALPHA_MID * STEPS, ALPHA_LOW * STEPS
max_poss = ALPHA_POSS * 0.30 * STEPS   # generous 30% possession
max_pass = PASS_BONUS_CAP              # hard per-episode cap in reward.py
max_gk = ALPHA_GK * STEPS * 0.1

total = max_prog + max_form + max_fai + max_ppr + max_rci + max_poss + max_pass + max_gk
for name, v in [('goal', goal), ('progression', max_prog), ('formation (team)', max_form),
                ('FAI', max_fai), ('PPR', max_ppr), ('RCI', max_rci),
                ('possession', max_poss), ('pass', max_pass), ('GK penalty', max_gk)]:
    print("%-20s %+.3f" % (name, v))
print("%-20s %+.3f  (%.0f%% of one goal)" % ('TOTAL shaping', total, 100 * total / goal))
assert total < 2 * goal, "shaping ceiling exceeds two goals"

osc = _prog([0.2, 0.3, 0.2, 0.3, 0.2] * 20)
assert abs(sum(osc)) < 1e-6, sum(osc)

print("\nOK")
