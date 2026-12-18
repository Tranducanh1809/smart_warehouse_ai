import unittest

from agent import (
    ACTIONS,
    DEFAULT_REWARDS,
    Agent,
    _blocked,
    _greedy_fallback,
    _rewards_from,
    _stay_or_step_away,
)
from core.environment import Config, Warehouse


class GeneralizationAndIntegrityTests(unittest.TestCase):
    """Tests for unseen maps, observation-only integrity, and fallback edge cases."""

    def test_unseen_grids_varying_sizes_and_layouts(self):
        unseen_grids = [
            # 6x6 rotated/reversed layout with narrow bottleneck
            (
                'G.#...',
                '..#.#.',
                '.##...',
                '....#.',
                '.#.##.',
                'P....S',
            ),
            # 5x9 rectangular warehouse
            (
                'S..#....G',
                '.#.#.##..',
                '...#....#',
                '.##..#...',
                'P........',
            ),
            # 10x10 larger warehouse
            (
                'S....#....',
                '.##..#.##.',
                '.....#....',
                '###.###.#.',
                '....P...#.',
                '.##...###.',
                '...#......',
                '.#.#.###..',
                '...#.....G',
                '.....#....',
            ),
        ]
        for idx, grid in enumerate(unseen_grids):
            # Deterministic: must succeed in 1 episode
            det_env = Warehouse(
                map_name=f'hidden_map_{idx}',
                seed=0,
                config=Config(slip_probability=0.0, max_steps=100),
                grid=grid,
            )
            det_agent = Agent()
            obs = det_env.reset()
            det_agent.reset(obs)
            while not det_env.done:
                action = det_agent.act(obs)
                self.assertIn(action, ACTIONS)
                obs, _reward, _done, info = det_env.step(action)
            self.assertTrue(info['success'], f'Failed on unseen grid {idx} with slip=0.0')

            # Stochastic (slip=0.2): evaluate over 10 seeds and check success threshold
            successes = 0
            seeds = range(10)
            for seed in seeds:
                env = Warehouse(
                    map_name=f'hidden_map_{idx}',
                    seed=seed,
                    config=Config(slip_probability=0.2, max_steps=100),
                    grid=grid,
                )
                agent = Agent()
                obs = env.reset()
                agent.reset(obs)
                while not env.done:
                    action = agent.act(obs)
                    self.assertIn(action, ACTIONS)
                    obs, _reward, _done, info = env.step(action)
                if info['success']:
                    successes += 1
            success_rate = successes / len(seeds)
            self.assertGreaterEqual(
                success_rate,
                0.90,
                f'Low success rate on unseen grid {idx} at slip=0.2: {success_rate}',
            )

    def test_uses_only_allowed_observation_keys(self):
        allowed_keys = (
            'grid',
            'position',
            'carrying',
            'pickup',
            'goal',
            'step',
            'steps_remaining',
            'slip_probability',
            'rewards',
        )

        def strip_obs(obs):
            return {k: obs[k] for k in allowed_keys}

        env_full = Warehouse('warehouse_a', seed=3, config=Config(slip_probability=0.2))
        env_stripped = Warehouse('warehouse_a', seed=3, config=Config(slip_probability=0.2))

        agent_full = Agent()
        agent_stripped = Agent()

        obs_full = env_full.reset()
        obs_full['map_name'] = 'unknown_hidden_map'
        obs_full['seed'] = 99999
        obs_stripped = strip_obs(env_stripped.reset())

        agent_full.reset(obs_full)
        agent_stripped.reset(obs_stripped)

        seq_full = []
        seq_stripped = []
        while not env_full.done:
            act_full = agent_full.act(obs_full)
            act_stripped = agent_stripped.act(obs_stripped)
            seq_full.append(act_full)
            seq_stripped.append(act_stripped)

            obs_full, _, _, info_full = env_full.step(act_full)
            obs_full['map_name'] = 'unknown_hidden_map'
            obs_full['seed'] = 99999

            obs_stripped_raw, _, _, info_stripped = env_stripped.step(act_stripped)
            obs_stripped = strip_obs(obs_stripped_raw)

        self.assertEqual(seq_full, seq_stripped)
        self.assertTrue(info_full['success'])
        self.assertTrue(info_stripped['success'])

    def test_rewards_fallback_when_missing_or_none(self):
        self.assertEqual(_rewards_from({}), DEFAULT_REWARDS)
        self.assertEqual(_rewards_from({'rewards': None}), DEFAULT_REWARDS)

        minimal_obs = {
            'grid': ['S.P', '...', '..G'],
            'position': [0, 0],
            'carrying': False,
            'pickup': [0, 2],
            'goal': [2, 2],
            'step': 0,
            'steps_remaining': 20,
            'slip_probability': 0.0,
            'rewards': None,
            'actions': list(ACTIONS),
            'map_name': 'minimal',
        }
        agent = Agent()
        agent.reset(minimal_obs)
        self.assertIn(agent.act(minimal_obs), ACTIONS)

    def test_stay_or_step_away_behavior(self):
        # Corner cell (0, 0) has UP and LEFT blocked -> returns a blocked action to stay on P.
        corner_grid = ('P..', '...', '...')
        act_corner = _stay_or_step_away(corner_grid, 0, 0)
        self.assertTrue(_blocked(corner_grid, 0, 0, act_corner))
        self.assertIn(act_corner, ('UP', 'LEFT'))

        # Partially blocked cell (1, 1) with '#' above -> must pick UP to stay on P.
        one_wall_grid = ('.#.', '.P.', '...')
        self.assertEqual(_stay_or_step_away(one_wall_grid, 1, 1), 'UP')

        # Center cell (1, 1) with all 4 neighbors open -> returns an unblocked move.
        open_grid = ('...', '.P.', '...')
        act_open = _stay_or_step_away(open_grid, 1, 1)
        self.assertIn(act_open, ACTIONS)
        self.assertFalse(_blocked(open_grid, 1, 1, act_open))
        self.assertEqual(act_open, ACTIONS[0])

    def test_greedy_fallback_and_horizon_clamping(self):
        grid = (
            'S..',
            '.#.',
            'P.G',
        )
        # Standing on P without cargo triggers _stay_or_step_away (LEFT or DOWN is blocked).
        self.assertIn(_greedy_fallback(grid, 2, 0, False, (2, 0), (2, 2)), ('DOWN', 'LEFT'))
        # Carrying cargo at (2, 0) moves RIGHT toward G at (2, 2), avoiding blocked UP/DOWN/LEFT.
        self.assertEqual(_greedy_fallback(grid, 2, 0, True, (2, 0), (2, 2)), 'RIGHT')

        env = Warehouse(grid=grid, seed=0, config=Config(slip_probability=0.0, max_steps=10))
        agent = Agent()
        obs = env.reset()
        agent.reset(obs)

        # Out-of-range horizons clamp cleanly without crashing.
        obs_low = dict(obs, steps_remaining=0)
        obs_high = dict(obs, steps_remaining=999)
        self.assertIn(agent.act(obs_low), ACTIONS)
        self.assertIn(agent.act(obs_high), ACTIONS)

        # Missing policy entry triggers _greedy_fallback and still returns a valid action.
        agent.policies.clear()
        self.assertIn(agent.act(obs), ACTIONS)


if __name__ == '__main__':
    unittest.main()
