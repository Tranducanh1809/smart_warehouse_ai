from collections import deque
import unittest

from agent import (
    ACTIONS,
    DEFAULT_REWARDS,
    Agent,
    _rewards_from,
    finite_horizon_policies,
    move_result,
    predict_outcomes,
)
from core.environment import DELTAS, MAPS, Config, Warehouse
from core.runner import run_episode


def _independent_bellman_q(env, max_steps):
    """Ground-truth finite-horizon Q_h(s, a) using ONLY Warehouse.transition_outcomes."""
    states = env.all_states()
    value = {s: 0.0 for s in states}
    q_tables = {}
    for h in range(1, max_steps + 1):
        nxt_value = {}
        q_h = {}
        for s in states:
            if env.terminal(s):
                nxt_value[s] = 0.0
                q_h[s] = {a: 0.0 for a in ACTIONS}
                continue
            q_s = {}
            for a in ACTIONS:
                q_s[a] = sum(
                    prob * (reward + (0.0 if done else value[ns]))
                    for prob, ns, reward, done in env.transition_outcomes(s, a)
                )
            q_h[s] = q_s
            nxt_value[s] = max(q_s.values())
        value = nxt_value
        q_tables[h] = q_h
    return q_tables


def _shortest_path_length(grid, start, target):
    """Exact BFS shortest path length on a grid between two coordinates."""
    if start == target:
        return 0
    rows, cols = len(grid), len(grid[0])
    seen = {start}
    queue = deque([(start[0], start[1], 0)])
    while queue:
        r, c, dist = queue.popleft()
        for dr, dc in DELTAS.values():
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] == '#' or (nr, nc) in seen:
                continue
            if (nr, nc) == target:
                return dist + 1
            seen.add((nr, nc))
            queue.append((nr, nc, dist + 1))
    raise AssertionError(f'No path from {start} to {target}')


class MdpAndPlanningTests(unittest.TestCase):
    """Tests verifying MDP transition/reward parity and finite-horizon Value Iteration."""

    def test_move_result_matches_environment(self):
        configs = [
            Config(),
            Config(
                slip_probability=0.0,
                step_penalty=-0.25,
                collision_penalty=-1.0,
                pickup_reward=3.5,
                delivery_reward=15.0,
                shaping_weight=0.4,
            ),
        ]
        for cfg in configs:
            for map_name in MAPS:
                env = Warehouse(map_name, config=cfg)
                rewards = _rewards_from(env.observation())
                for state in env.all_states():
                    for direction in ACTIONS:
                        nxt, reward, done = move_result(
                            state, direction, env.grid, env.pickup, env.goal, rewards
                        )
                        env_nxt, env_reward = env.move(state, direction)
                        self.assertEqual(nxt, env_nxt)
                        self.assertAlmostEqual(reward, env_reward, places=9)
                        self.assertEqual(done, env.terminal(env_nxt))

    def test_predict_outcomes_matches_environment_distribution(self):
        for slip in (0.0, 0.2, 0.5):
            cfg = Config(slip_probability=slip)
            for map_name in MAPS:
                env = Warehouse(map_name, config=cfg)
                for state in env.all_states():
                    for action in ACTIONS:
                        mine = predict_outcomes(
                            state, action, env.grid, env.pickup, env.goal, slip, DEFAULT_REWARDS
                        )
                        theirs = env.transition_outcomes(state, action)
                        self.assertAlmostEqual(sum(p for p, *_ in mine), 1.0, places=9)

                        mine_agg = {}
                        for prob, nxt, reward, done in mine:
                            bucket = mine_agg.setdefault((nxt, done), [0.0, 0.0])
                            bucket[0] += prob
                            bucket[1] += prob * reward

                        their_agg = {}
                        for prob, nxt, reward, done in theirs:
                            bucket = their_agg.setdefault((nxt, done), [0.0, 0.0])
                            bucket[0] += prob
                            bucket[1] += prob * reward

                        self.assertEqual(set(mine_agg), set(their_agg))
                        for key in mine_agg:
                            self.assertAlmostEqual(mine_agg[key][0], their_agg[key][0], places=9)
                            self.assertAlmostEqual(mine_agg[key][1], their_agg[key][1], places=9)

    def test_predict_outcomes_terminal_and_invalid_action(self):
        env = Warehouse('warehouse_a')
        terminal_state = (env.goal[0], env.goal[1], True)
        self.assertEqual(
            predict_outcomes(
                terminal_state, 'UP', env.grid, env.pickup, env.goal, 0.2, DEFAULT_REWARDS
            ),
            [(1.0, terminal_state, 0.0, True)],
        )
        with self.assertRaises(ValueError):
            predict_outcomes(
                (0, 0, False), 'INVALID', env.grid, env.pickup, env.goal, 0.2, DEFAULT_REWARDS
            )

    def test_no_shaping_on_pickup_transition(self):
        env = Warehouse('warehouse_a', config=Config(slip_probability=0.0))
        pr, pc = env.pickup
        state = (pr, pc - 1, False)
        nxt, reward, done = move_result(
            state, 'RIGHT', env.grid, env.pickup, env.goal, DEFAULT_REWARDS
        )
        self.assertEqual(nxt, (pr, pc, True))
        self.assertFalse(done)
        expected = DEFAULT_REWARDS['step'] + DEFAULT_REWARDS['pickup']
        self.assertAlmostEqual(reward, expected, places=9)

    def test_deterministic_optimality_matches_shortest_two_phase_path(self):
        for map_name in MAPS:
            env = Warehouse(map_name, config=Config(slip_probability=0.0))
            optimal_steps = (
                _shortest_path_length(env.grid, env.start, env.pickup)
                + _shortest_path_length(env.grid, env.pickup, env.goal)
            )
            out = run_episode(Agent, map_name=map_name, seed=0, slip_probability=0.0)
            self.assertTrue(out['success'], f'Failed on {map_name}')
            self.assertEqual(out['steps'], optimal_steps)

    def test_finite_horizon_policies_structure_and_exact_deadline(self):
        custom_grid = (
            'S..',
            '.#.',
            'P.G',
        )
        env = Warehouse(grid=custom_grid, seed=0, config=Config(slip_probability=0.0, max_steps=4))
        policies = finite_horizon_policies(
            env.grid, env.pickup, env.goal, 0.0, DEFAULT_REWARDS, max_steps=4
        )
        self.assertEqual(set(policies.keys()), {1, 2, 3, 4})
        all_states = set(env.all_states())
        for horizon, policy in policies.items():
            self.assertEqual(set(policy.keys()), all_states)
            for action in policy.values():
                self.assertIn(action, ACTIONS)

        # Shortest path S(0,0) -> P(2,0) -> G(2,2) takes exactly 4 steps.
        agent = Agent()
        obs = env.reset()
        agent.reset(obs)
        while not env.done:
            obs, _reward, _done, info = env.step(agent.act(obs))
        self.assertTrue(info['success'])
        self.assertEqual(info['steps'], 4)

    def test_rewards_from_preserves_zero_values(self):
        zero_obs = {
            'rewards': {
                'step': 0.0,
                'collision': 0.0,
                'pickup': 0.0,
                'delivery': 0.0,
                'shaping_weight': 0.0,
            }
        }
        self.assertEqual(
            _rewards_from(zero_obs),
            {'step': 0.0, 'collision': 0.0, 'pickup': 0.0, 'delivery': 0.0, 'shaping': 0.0},
        )

    def test_stochastic_bellman_optimality_under_slip(self):
        for map_name in MAPS:
            env = Warehouse(map_name, config=Config(slip_probability=0.2, max_steps=100))
            q_tables = _independent_bellman_q(env, max_steps=100)
            agent = Agent()
            obs = env.reset()
            agent.reset(obs)

            for horizon in (1, 5, 20, 100):
                for state in env.all_states():
                    if env.terminal(state):
                        continue
                    test_obs = dict(
                        obs,
                        position=[state[0], state[1]],
                        carrying=state[2],
                        step=100 - horizon,
                        steps_remaining=horizon,
                    )
                    chosen = agent.act(test_obs)
                    best_q = max(q_tables[horizon][state].values())
                    self.assertAlmostEqual(
                        q_tables[horizon][state][chosen],
                        best_q,
                        places=9,
                        msg=f'Suboptimal action at {map_name} h={horizon} s={state}',
                    )

    def test_agent_adapts_behavior_to_custom_rewards(self):
        # Grid where row 0 is a narrow corridor (wall above, '#' below at (1,2))
        # while row 2 is an open, wall-safe detour.
        risky_grid = ('....G', 'S.#..', '.....', 'P....')

        low_pen_env = Warehouse(
            grid=risky_grid, config=Config(slip_probability=0.2, collision_penalty=-0.5)
        )
        low_agent = Agent()
        low_obs = low_pen_env.reset()
        low_agent.reset(low_obs)
        act_low = low_agent.act(dict(low_obs, position=[1, 1], carrying=True))

        high_pen_env = Warehouse(
            grid=risky_grid, config=Config(slip_probability=0.2, collision_penalty=-15.0)
        )
        high_agent = Agent()
        high_obs = high_pen_env.reset()
        high_agent.reset(high_obs)
        act_high = high_agent.act(dict(high_obs, position=[1, 1], carrying=True))

        self.assertEqual(act_low, 'UP')
        self.assertEqual(act_high, 'DOWN')

        # Also verify shaping_weight=0.0 is honored against an independent Bellman solver.
        zero_shaping_env = Warehouse(
            'warehouse_a',
            config=Config(slip_probability=0.2, max_steps=30, shaping_weight=0.0),
        )
        q_tables = _independent_bellman_q(zero_shaping_env, max_steps=30)
        z_agent = Agent()
        z_obs = zero_shaping_env.reset()
        z_agent.reset(z_obs)
        for state in zero_shaping_env.all_states():
            if zero_shaping_env.terminal(state):
                continue
            q_obs = dict(z_obs, position=[state[0], state[1]], carrying=state[2])
            chosen = z_agent.act(q_obs)
            self.assertAlmostEqual(
                q_tables[30][state][chosen],
                max(q_tables[30][state].values()),
                places=9,
            )


if __name__ == '__main__':
    unittest.main()
