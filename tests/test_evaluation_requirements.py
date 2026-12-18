import unittest

from agent import Agent
from baseline_agent import BaselineAgent
from core.environment import MAPS, Config
from core.runner import evaluate


class EvaluationRequirementsTests(unittest.TestCase):
    """Tests verifying REQUIREMENTS.md Section 2.2 evaluation & comparison rules."""

    def test_standard_evaluation_30_episodes_metrics(self):
        report = evaluate(Agent, maps=list(MAPS), seeds=range(10), slip_probability=0.2)
        self.assertEqual(report['episodes'], 30)
        self.assertEqual(len(report['maps']), 3)
        self.assertAlmostEqual(report['slip_probability'], 0.2)

        for key in ('success_rate', 'mean_reward', 'mean_steps', 'mean_steps_successful'):
            self.assertIn(key, report)
            self.assertIsNotNone(report[key])

        self.assertEqual(report['success_rate'], 1.0)
        self.assertLessEqual(report['mean_steps'], 100.0)

    def test_improved_agent_outperforms_or_matches_baseline(self):
        improved = evaluate(Agent, maps=list(MAPS), seeds=range(10), slip_probability=0.2)
        baseline = evaluate(BaselineAgent, maps=list(MAPS), seeds=range(10), slip_probability=0.2)

        for report in (improved, baseline):
            for key in ('success_rate', 'mean_reward', 'mean_steps', 'mean_steps_successful'):
                self.assertIn(key, report)

        self.assertGreaterEqual(improved['success_rate'], baseline['success_rate'])
        self.assertGreater(improved['mean_reward'], baseline['mean_reward'])

    def test_slip_probability_sensitivity_sweep(self):
        slips = (0.0, 0.1, 0.2, 0.3, 0.5)
        reports = {
            slip: evaluate(Agent, maps=list(MAPS), seeds=range(10), slip_probability=slip)
            for slip in slips
        }
        self.assertEqual(reports[0.0]['success_rate'], 1.0)
        self.assertGreaterEqual(reports[0.2]['success_rate'], 0.90)
        for slip, report in reports.items():
            self.assertEqual(report['episodes'], 30)
            self.assertGreater(report['success_rate'], 0.0, f'Zero success rate at slip={slip}')

        for s_prev, s_next in zip(slips, slips[1:]):
            self.assertGreater(
                reports[s_prev]['mean_reward'],
                reports[s_next]['mean_reward'],
                f'Expected mean_reward({s_prev}) > mean_reward({s_next})',
            )

    def test_core_config_defaults_match_requirements(self):
        cfg = Config()
        self.assertGreaterEqual(len(MAPS), 3)
        self.assertAlmostEqual(cfg.slip_probability, 0.20)
        self.assertEqual(cfg.max_steps, 100)
        self.assertAlmostEqual(cfg.step_penalty, -0.10)
        self.assertAlmostEqual(cfg.collision_penalty, -0.50)
        self.assertAlmostEqual(cfg.pickup_reward, 2.0)
        self.assertAlmostEqual(cfg.delivery_reward, 10.0)
        self.assertAlmostEqual(cfg.shaping_weight, 0.15)


if __name__ == '__main__':
    unittest.main()
