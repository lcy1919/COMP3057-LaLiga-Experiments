"""Unit tests for scripts/plan_e.py and the plan E part of final_test.py (addendum 4), on synthetic feature tables;
no real data is read. Run: .venv/Scripts/python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import plan_e, pilot_check as pc
from walk_forward import ORDER

TEST = pc.SEASONS[pc.SEASONS.index(ORDER[-1]) + 1]

def table(seasons, n=6, seed=0):
    """A synthetic plan E feature table: n La Liga and n other-league rows per season."""
    rng = np.random.default_rng(seed)
    rows = [(c, s) for c in ('SP1', 'E0') for s in seasons for _ in range(n)]
    N = len(rows)
    values = rng.normal(size=(N, 8)); values[::7, 0] = np.nan
    pctx = rng.normal(size=(N, 16)); pctx[:, 7] = pctx[:, 15] = 1.0
    return {'form': rng.normal(size=(N, 16)), 'elo': rng.normal(1500, 100, (N, 2)), 'league': rng.integers(0, 2, (N, 5)).astype(float),
            'values': values, 'pos': rng.normal(size=(N, 18)), 'pctx': pctx, 'y': rng.integers(0, 3, N),
            'goals': rng.integers(0, 4, (N, 2)).astype(float), 'season': np.array([s for _, s in rows]),
            'code': np.array([c for c, _ in rows]), 'date': np.array([f'{s}-{i:03d}' for i, (_, s) in enumerate(rows)]),
            'home': np.array([f'h{i}' for i in range(N)]), 'away': np.array([f'a{i}' for i in range(N)])}

class Splits(unittest.TestCase):
    def test_test_season_follows_the_walk_forward_rule(self):
        self.assertEqual(plan_e.seasons_for(ORDER[-1]), ORDER)
        self.assertEqual(plan_e.seasons_for(TEST), ORDER + [TEST])
        with self.assertRaises(AssertionError):
            plan_e.seasons_for(pc.SEASONS[pc.SEASONS.index(TEST) + 1])         # two seasons ahead is not allowed

    def test_fit_stop_val_rows_for_the_test_season(self):
        F = table(ORDER + [TEST])
        xs, cs, ys, gl = plan_e.matrices(F, TEST, True, True, True)
        sp1 = F['code'] == 'SP1'
        n_fit = (sp1 & np.isin(F['season'], ORDER[:-1])).sum() + (~sp1 & np.isin(F['season'], ORDER)).sum()
        self.assertEqual(len(xs['fit']), n_fit)                              # other leagues include the season before
        self.assertEqual(len(xs['stop']), (sp1 & (F['season'] == ORDER[-1])).sum())
        self.assertEqual(len(xs['val']), (sp1 & (F['season'] == TEST)).sum())
        self.assertLessEqual(np.abs(np.concatenate(list(xs.values()))).max(), plan_e.CLIP + 1e-5)
        self.assertTrue(np.isfinite(np.concatenate(list(xs.values()))).all())

    def test_matrices_of_a_fold_ignore_later_rows(self):
        """Rows of a later season present in the table do not change an earlier fold's inputs or statistics."""
        new = table(ORDER + [TEST])
        old = {k: v[new['season'] != TEST] for k, v in new.items()}
        a, b = plan_e.matrices(old, ORDER[-1], True, True, True), plan_e.matrices(new, ORDER[-1], True, True, True)
        for x, y in zip(a, b):
            for k in x:
                np.testing.assert_array_equal(x[k], y[k])

class Extension(unittest.TestCase):
    """final_test.extension_changes: the guard that a table rebuilt up to the test season keeps every earlier row."""
    def setUp(self):
        import final_test
        self.check = final_test.extension_changes
        self.new = table(ORDER + [TEST])
        self.old = {k: v[~((self.new['code'] == 'SP1') & (self.new['season'] == TEST))].copy() for k, v in self.new.items()}

    def test_unchanged_rows_pass_with_missing_values(self):
        self.assertTrue(np.isnan(self.old['values']).any())
        self.assertEqual(self.check(self.new, self.old, TEST), [])

    def test_a_changed_earlier_row_is_reported(self):
        self.new['values'][0, 1] += 1.0                                    # row 0 is a La Liga row of an earlier season
        self.new['home'] = self.new['home'].copy(); self.new['home'][1] = 'renamed'
        self.assertEqual(sorted(self.check(self.new, self.old, TEST)), ['home', 'values'])

    def test_misaligned_tables_are_reported(self):
        short = {k: v[1:] for k, v in self.old.items()}
        self.assertEqual(self.check(self.new, short, TEST), ['<rows or fields do not line up>'])

    def test_val_keys_are_the_la_liga_rows_of_the_season(self):
        F = table(ORDER + [TEST])
        keys = plan_e.val_keys(F, TEST)
        self.assertEqual(len(keys), ((F['code'] == 'SP1') & (F['season'] == TEST)).sum())
        self.assertTrue(all(d.startswith(TEST) for d, _, _ in keys))

class EStar(unittest.TestCase):
    def test_fixed_half_weight_average(self):
        import final_test
        n, dc = np.array([[0.5, 0.3, 0.2]]), np.array([[0.3, 0.3, 0.4]])
        np.testing.assert_allclose(final_test.e_star(n, dc), [[0.4, 0.3, 0.3]])
        self.assertEqual(plan_e.WEIGHT, 0.5)

    def test_reference_file_name(self):
        self.assertEqual(plan_e.tag(plan_e.SYSTEM), 'Bp_M2_V_P_L')

if __name__ == '__main__':
    unittest.main()
