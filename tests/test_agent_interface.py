import copy
import time
import unittest
from pathlib import Path

from core.environment import ACTIONS, Config, MAPS, Warehouse
from core.runner import load_agent, run_episode

ROOT = Path(__file__).resolve().parents[1]
AGENT_PATH = ROOT / 'agent.py'


class AgentInterfaceTests(unittest.TestCase):
    """Contract and protocol tests for the student submission in agent.py."""

    @classmethod
    def setUpClass(cls):
        cls.agent_cls = load_agent(AGENT_PATH)

    def test_constructor_and_required_methods(self):
        agent = self.agent_cls()
        self.assertTrue(callable(getattr(agent, 'reset', None)))
        self.assertTrue(callable(getattr(agent, 'act', None)))

    def test_act_returns_valid_actions_across_all_maps(self):
        for map_name in MAPS:
            env = Warehouse(map_name, seed=0, config=Config(slip_probability=0.2))
            agent = self.agent_cls()
            obs = env.reset()
            agent.reset(obs)
            while not env.done:
                action = agent.act(obs)
                self.assertIn(action, ACTIONS)
                obs, _reward, _done, info = env.step(action)
            self.assertTrue(info['success'], f'Failed on {map_name} with seed=0')
            self.assertLessEqual(info['steps'], env.config.max_steps)

    def test_reset_isolates_episodes_on_reused_instance(self):
        agent = self.agent_cls()
        configs = [
            ('warehouse_a', Config(slip_probability=0.0, max_steps=60)),
            ('warehouse_b', Config(slip_probability=0.2, max_steps=100)),
            ('warehouse_c', Config(slip_probability=0.0, max_steps=80)),
        ]
        for map_name, cfg in configs:
            env = Warehouse(map_name, seed=1, config=cfg)
            obs = env.reset()
            agent.reset(obs)
            self.assertEqual(tuple(agent.pickup), env.pickup)
            self.assertEqual(tuple(agent.goal), env.goal)
            self.assertEqual(len(agent.grid), env.height)
            while not env.done:
                action = agent.act(obs)
                self.assertIn(action, ACTIONS)
                obs, _reward, _done, info = env.step(action)
            self.assertTrue(info['success'], f'Reused instance failed on {map_name}')

    def test_episode_reproducibility(self):
        for map_name in MAPS:
            first = run_episode(self.agent_cls, map_name=map_name, seed=7, slip_probability=0.2)
            second = run_episode(self.agent_cls, map_name=map_name, seed=7, slip_probability=0.2)
            self.assertEqual(first['steps'], second['steps'])
            self.assertEqual(first['total_reward'], second['total_reward'])
            self.assertEqual(first['trajectory'], second['trajectory'])

    def test_does_not_mutate_observation(self):
        for map_name in MAPS:
            env = Warehouse(map_name, seed=0, config=Config(slip_probability=0.2))
            agent = self.agent_cls()
            obs = env.reset()
            reset_snapshot = copy.deepcopy(obs)
            agent.reset(obs)
            self.assertEqual(obs, reset_snapshot)

            while not env.done:
                step_snapshot = copy.deepcopy(obs)
                action = agent.act(obs)
                self.assertIn(action, ACTIONS)
                self.assertEqual(obs, step_snapshot)
                obs, _reward, _done, _info = env.step(action)

    def test_episode_runtime_within_budget(self):
        start = time.perf_counter()
        for map_name in MAPS:
            env = Warehouse(map_name, seed=0, config=Config(slip_probability=0.2))
            agent = self.agent_cls()
            obs = env.reset()
            t0 = time.perf_counter()
            agent.reset(obs)
            self.assertLess(time.perf_counter() - t0, 5.0, f'reset() too slow on {map_name}')
            while not env.done:
                obs, _reward, _done, info = env.step(agent.act(obs))
            self.assertTrue(info['success'])
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 10.0, f'3 episodes took too long: {elapsed:.3f}s')


if __name__ == '__main__':
    unittest.main()
