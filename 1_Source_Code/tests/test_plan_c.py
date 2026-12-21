"""Unit tests for scripts/plan_c.py (B' = B + Elo inputs). Run: .venv/Scripts/python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import oos, plan_c, train_simple as ts
from walk_forward import FOLDS

class Inputs(unittest.TestCase):
    def setUp(self):
        self.spec = oos.full_spec(plan_c.tuned_specs()['B+M1+M2'])
        self.xs, self.cs, self.ys, self.gl = plan_c.fold_inputs(FOLDS[0], self.spec)

    def test_two_elo_columns_appended_to_the_form_features(self):
        base = oos.fold_data(FOLDS[0], 'raw', 'v2')[0]
        for k in base:
            self.assertEqual(self.xs[k].shape, (len(base[k]), len(ts.FEATURES) + 2))
            self.assertTrue(np.allclose(self.xs[k][:, :len(ts.FEATURES)], base[k]))      # form features unchanged
            self.assertTrue(np.isfinite(self.xs[k]).all())

    def test_elo_is_scaled_with_fit_split_statistics_only(self):
        elo_fit = self.xs['fit'][:, -2:]
        self.assertTrue(np.allclose(elo_fit.mean(0), 0, atol=1e-4))
        self.assertTrue(np.allclose(elo_fit.std(0), 1, atol=1e-3))

    def test_raw_elo_is_plausible_and_only_allowed_seasons_are_used(self):
        rows = oos.fold_parts(plan_c._ROWS['rows'], FOLDS[-1])
        for part in rows.values():
            self.assertFalse(any(r['split'] in ('test', 'forward') for r in part))
        e = np.array([plan_c.elo_inputs(r) for r in rows['val']])
        self.assertTrue(((e > 1000) & (e < 2200)).all())

    def test_main_variant_absence_inputs_stay_dropped(self):
        idx = oos.drop_columns('absence')
        for k in self.cs:
            self.assertFalse(self.cs[k][:, idx].any())

class Contrasts(unittest.TestCase):
    def test_two_by_two_recovers_additive_effects(self):
        fold = np.repeat(np.arange(9), 10)
        rng = np.random.default_rng(0)
        b = rng.normal(1, 0.1, len(fold))
        d = {"B'": b, "B'+M1": b - 0.02, "B'+M2": b - 0.01, "B'+M1+M2": b - 0.03}
        out = plan_c.two_by_two(d, fold)
        self.assertAlmostEqual(out['M1_main_effect']['mean'], -0.02, places=6)
        self.assertAlmostEqual(out['M2_main_effect']['mean'], -0.01, places=6)
        self.assertAlmostEqual(out['interaction']['mean'], 0.0, places=6)

if __name__ == '__main__':
    unittest.main()
