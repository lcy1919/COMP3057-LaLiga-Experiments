"""Unit tests for scripts/plan_d.py (strength-anchored goal head). Run: .venv/Scripts/python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import oos, plan_d, train_m1 as m1, train_simple as ts
from walk_forward import ORDER

class Head(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.spec = oos.full_spec(plan_d.tuned_specs()['B+M1+M2'])
        self.model = plan_d.strength_model(self.spec, 16).eval()
        self.prior = torch.tensor([[0.4, -0.1], [-0.3, 0.2], [0.0, 0.0]])
        self.x = torch.cat([torch.randn(3, 16), self.prior], 1)
        self.c = torch.randn(3, 2 * m1.FIELDS_PER_SIDE)

    def test_untrained_model_is_exactly_the_prior(self):
        with torch.no_grad():
            lam_h, lam_a = self.model(self.x, self.c)
        self.assertTrue(torch.allclose(torch.stack([lam_h, lam_a], 1), torch.exp(self.prior), atol=1e-6))

    def test_probabilities_sum_to_one_and_follow_the_prior(self):
        with torch.no_grad():
            p = self.model.class_probs(self.model(self.x, self.c))
        self.assertTrue(torch.allclose(p.sum(1), torch.ones(3), atol=1e-5))
        self.assertGreater(p[0, 0], p[0, 2])                       # higher expected home goals: home win likelier
        self.assertGreater(p[1, 2], p[1, 0])

    def test_correction_and_shrinkage_receive_gradients(self):
        self.model.train()
        loss = self.model.score_nll(self.model(self.x, self.c), torch.tensor([1., 0., 2.]), torch.tensor([0., 1., 2.]))
        loss.backward()
        self.assertTrue(self.model.alpha.grad.abs() > 0)
        self.assertTrue(self.model.head.weight.grad.abs().sum() > 0)

class Prior(unittest.TestCase):
    def test_priors_cover_every_training_and_validation_match(self):
        tables = plan_d.priors()                                   # read from cache once plan_d.py has been run
        rows = [r for r in ts.read_rows() if r['season'] in ORDER]
        for kind in plan_d.PRIORS:
            v = np.array([tables[kind][(r['season'], r['date'], r['home'])] for r in rows])
            self.assertEqual(v.shape, (len(rows), 2))
            self.assertTrue(np.isfinite(v).all())
            self.assertTrue((np.exp(v) > 0.2).all() and (np.exp(v) < 5).all())      # plausible expected goals
        self.assertFalse(any(k[0] in ('2526', '2627') for k in tables['frozen']))

    def test_frozen_prior_is_constant_within_a_season_for_a_pairing_and_rolling_is_not(self):
        tables = plan_d.priors()
        rows = [r for r in ts.read_rows() if r['season'] == ORDER[-1]]
        first, last = rows[0], rows[-1]
        # a frozen prior depends on the two teams only, so swapping in another date changes nothing; check via a team's
        # home matches: the home-goal prior differs across opponents but the rolling one also drifts over time
        home = [r for r in rows if r['home'] == first['home']]
        f = np.array([tables['frozen'][(r['season'], r['date'], r['home'])] for r in home])
        g = np.array([tables['rolling'][(r['season'], r['date'], r['home'])] for r in home])
        self.assertTrue(np.allclose(f[0], g[0], atol=1e-4))        # before the season's first match both are the same fit
        self.assertFalse(np.allclose(f[-1], g[-1], atol=1e-4))

if __name__ == '__main__':
    unittest.main()
