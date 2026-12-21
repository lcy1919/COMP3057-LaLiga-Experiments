"""Unit tests for scripts/models.py. Run: .venv/Scripts/python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
import torch
from scipy.stats import poisson

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import models as M

class ScoreHead(unittest.TestCase):
    def setUp(self):
        self.lh = torch.tensor([0.4, 1.3, 2.9])
        self.la = torch.tensor([0.6, 1.1, 0.3])

    def test_grid_sums_to_one(self):
        for rho in (None, torch.tensor(0.15), torch.tensor(-0.2)):
            grid = M.score_matrix(self.lh, self.la, rho)
            self.assertTrue(torch.allclose(grid.sum((1, 2)), torch.ones(3), atol=1e-6))
            self.assertTrue((grid >= 0).all())

    def test_rho_zero_is_independent_poisson(self):
        a = M.score_matrix(self.lh, self.la, torch.tensor(0.0))
        b = M.score_matrix(self.lh, self.la, None)
        self.assertTrue(torch.allclose(a, b, atol=1e-7))
        # and matches scipy's Poisson pmf (renormalised on the 0..10 grid)
        i, j = 2, 1
        ref = poisson.pmf(i, 1.3) * poisson.pmf(j, 1.1)
        norm = sum(poisson.pmf(x, 1.3) * poisson.pmf(y, 1.1) for x in range(11) for y in range(11))
        self.assertAlmostEqual(b[1, i, j].item(), ref / norm, places=6)

    def test_outcomes_sum_to_one_and_order(self):
        p = M.outcome_probs(M.score_matrix(self.lh, self.la, torch.tensor(0.1)))
        self.assertTrue(torch.allclose(p.sum(1), torch.ones(3), atol=1e-6))
        self.assertGreater(p[2, 0].item(), p[2, 2].item())       # lam_home 2.9 vs 0.3: home win most likely

    def test_tau_changes_only_low_scores(self):
        a = M.score_matrix(self.lh, self.la, torch.tensor(0.0))
        b = M.score_matrix(self.lh, self.la, torch.tensor(-0.1))
        ratio = (b / a)[:, 2:, 2:]
        self.assertTrue(torch.allclose(ratio, ratio[:, :1, :1].expand_as(ratio), atol=1e-5))  # rescaled only by normalisation

    def test_gradients_finite(self):
        model = M.Model('b', 16, 14, [11, 12, 13], head='dc')
        x, c = torch.randn(8, 16), torch.zeros(8, 28)
        out = model(x, c)
        loss = model.score_nll(out, torch.randint(0, 12, (8,)).float(), torch.randint(0, 4, (8,)).float())
        loss.backward()
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertLessEqual(abs(model.rho().item()), M.RHO_LIMIT)

class Heads(unittest.TestCase):
    def test_class_probs_sum_to_one_for_every_head(self):
        x, c = torch.randn(5, 16), torch.rand(5, 28)
        for kind in ('b', 'gated', 'concat'):
            for head in ('softmax', 'dc', 'poisson'):
                model = M.Model(kind, 16, 14, [11, 12, 13], head=head)
                p = model.class_probs(model(x, c))
                self.assertEqual(p.shape, (5, 3))
                self.assertTrue(torch.allclose(p.sum(1), torch.ones(5), atol=1e-5), (kind, head))

    def test_gate_ignores_context_when_unobserved(self):
        torch.manual_seed(0)
        model = M.Model('gated', 16, 14, [11, 12, 13]).eval()
        x = torch.randn(4, 16)
        c1 = torch.randn(4, 28); c1[:, [11, 12, 13, 25, 26, 27]] = 0
        c2 = torch.randn(4, 28); c2[:, [11, 12, 13, 25, 26, 27]] = 0
        self.assertTrue(torch.allclose(model(x, c1), model(x, c2)))

class Training(unittest.TestCase):
    def data(self, n=40):
        import numpy as np
        rng = np.random.default_rng(0)
        split = lambda: rng.normal(size=(n, 16)).astype(np.float32)
        xs = {k: split() for k in ('fit', 'stop')}
        cs = {k: np.zeros((n, 28), np.float32) for k in xs}
        ys = {k: rng.integers(0, 3, n) for k in xs}
        return xs, cs, ys

    def test_score_head_requires_goals(self):
        xs, cs, ys = self.data()
        with self.assertRaises(ValueError):
            M.train(M.Model('b', 16, 14, [11, 12, 13], head='dc'), 0, xs, cs, ys)

    def test_nonfinite_first_epoch_raises_diverged(self):
        xs, cs, ys = self.data()
        xs['stop'][0, 0] = float('nan')                       # stop loss is NaN from the first epoch
        with self.assertRaises(M.Diverged):
            M.train(M.Model('b', 16, 14, [11, 12, 13]), 0, xs, cs, ys, max_epochs=3)

class EloSpec(unittest.TestCase):
    def test_elo_context_refuses_absence_drop(self):
        import elo
        with self.assertRaises(ValueError):
            elo.check({'context': 'elo', 'drop': 'schedule+absence'})
        elo.check({'context': 'elo', 'drop': 'schedule+load'})
        elo.check({'drop': 'absence'})

if __name__ == '__main__':
    unittest.main()
