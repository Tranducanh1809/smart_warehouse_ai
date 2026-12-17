import unittest

from agent import (
    ACTIONS,
    DEFAULT_REWARDS,
    Agent,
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
            for slip in (0.0, 0.2):
                env = Warehouse(
                    map_name=f'hidden_map_{idx}',
                    seed=idx,
                    config=Config(slip_probability=slip, max_steps=100),
                    grid=grid,
                )
                agent = Agent()
                obs = env.reset()
                agent.reset(obs)
                while not env.done:
                    action = agent.act(obs)
                    self.assertIn(action, ACTIONS)
                    obs, _reward, _done, info = env.step(action)
                self.assertTrue(
                    info['success'],
                    f'Failed on unseen grid {idx} with slip={slip}',
                )

    def test_ignores_map_name_and_uses_only_documented_observation(self):
        env_named = Warehouse('warehouse_a', seed=3, config=Config(slip_probability=0.2))
        env_renamed = Warehouse('warehouse_a', seed=3, config=Config(slip_probability=0.2))

        agent_a = Agent()
        agent_b = Agent()

        obs_a = env_named.reset()
        obs_b = env_renamed.reset()
        obs_b['map_name'] = 'completely_unknown_map_name'

        agent_a.reset(obs_a)
        agent_b.reset(obs_b)

        while not env_named.done:
            act_a = agent_a.act(obs_a)
            act_b = agent_b.act(obs_b)
            self.assertEqual(act_a, act_b)
            obs_a, _, _, info_a = env_named.step(act_a)
            obs_b, _, _, info_b = env_renamed.step(act_b)
            obs_b['map_name'] = 'completely_unknown_map_name'
        self.assertTrue(info_a['success'])
        self.assertTrue(info_b['success'])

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
        self.assertIn(act_corner, ('UP', 'LEFT'))

        # Center cell (1, 1) has all 4 neighbors open -> returns a valid open move.
        open_grid = ('...', '.P.', '...')
        act_open = _stay_or_step_away(open_grid, 1, 1)
        self.assertIn(act_open, ACTIONS)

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
