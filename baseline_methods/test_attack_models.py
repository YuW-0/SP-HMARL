import unittest

from environment import NAConfig, NAEnvironment


class AttackModelTests(unittest.TestCase):
    def make_environment(self, attack_type):
        config = NAConfig(
            n_na=4,
            malicious_attack_indices=[0],
            malicious_attack_type=attack_type,
            malicious_attack_enabled=True,
            random_seed=42,
        )
        return NAEnvironment(config)

    def test_osa_uses_twenty_step_on_off_cycle(self):
        env = self.make_environment("OSA")
        baseline = float(env.na_initial_success_rates[0])

        observed = []
        for step in (0, 9, 10, 19, 20):
            env.current_step = step
            observed.append(env._get_malicious_attack_success_rate(0))

        self.assertEqual(observed[0], 0.0)
        self.assertEqual(observed[1], 0.0)
        self.assertAlmostEqual(observed[2], baseline)
        self.assertAlmostEqual(observed[3], baseline)
        self.assertEqual(observed[4], 0.0)

    def test_ooa_toggles_every_step(self):
        env = self.make_environment("OOA")
        baseline = float(env.na_initial_success_rates[0])

        observed = []
        for step in range(4):
            env.current_step = step
            observed.append(env._get_malicious_attack_success_rate(0))

        self.assertAlmostEqual(observed[0], baseline)
        self.assertEqual(observed[1], 0.0)
        self.assertAlmostEqual(observed[2], baseline)
        self.assertEqual(observed[3], 0.0)

    def test_me_remains_monotonic(self):
        env = self.make_environment("ME")
        baseline = float(env.na_initial_success_rates[0])
        env.current_step = 1
        first = env._get_malicious_attack_success_rate(0)
        env.current_step = 10
        later = env._get_malicious_attack_success_rate(0)

        self.assertAlmostEqual(first, max(0.0, baseline - 0.01))
        self.assertLessEqual(later, first)


if __name__ == "__main__":
    unittest.main()
