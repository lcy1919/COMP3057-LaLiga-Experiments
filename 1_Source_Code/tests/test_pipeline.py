"""Unit tests for the tuning, analysis, comparator-cache and final-test helpers.
Run: .venv/Scripts/python -m unittest discover -s tests"""
import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import analysis, comparators as C, final_test as F, oos, run_variants as R, train_simple as ts
from walk_forward import FOLDS, ORDER

class Tuning(unittest.TestCase):
    def test_two_by_two_separates_main_effects_and_interaction(self):
        out = R.two_by_two({'B': 1.00, 'B+M1': 0.98, 'B+M2': 0.99, 'B+M1+M2': 0.96})
        self.assertAlmostEqual(out['M1_main_effect'], -0.025)
        self.assertAlmostEqual(out['M2_main_effect'], -0.015)
        self.assertAlmostEqual(out['interaction'], -0.01)

    def test_nested_pick_uses_earlier_folds_only(self):
        fold = np.repeat([0, 1, 2], 2)
        nll = {'a': np.array([1.0, 1.0, 5.0, 5.0, 1.0, 1.0]),      # best on fold 0, bad on fold 1
               'b': np.array([2.0, 2.0, 1.0, 1.0, 9.0, 9.0])}      # best over folds 0-1 together
        per_match, picks = R.nested_pick(['a', 'b'], nll, fold, 3)
        self.assertEqual(picks, ['a', 'b'])
        self.assertTrue(np.isnan(per_match[:2]).all())             # fold 0 has no earlier fold
        self.assertEqual(per_match[2:].tolist(), [5.0, 5.0, 9.0, 9.0])

class Analysis(unittest.TestCase):
    def test_best_epoch_is_epochs_minus_patience_after_early_stopping(self):
        self.assertEqual(analysis.best_epoch(25, [1.0] * 25), 5)

    def test_best_epoch_replays_the_acceptance_rule_at_the_epoch_cap(self):
        curve = [1.0] * analysis.MAX_EPOCHS
        curve[9], curve[10] = 0.9, 0.89995                         # the second gain is below 1e-4 and is not accepted
        self.assertEqual(analysis.best_epoch(analysis.MAX_EPOCHS, curve), 10)

    def test_equal_frequency_ece_spreads_a_narrow_distribution_over_all_bins(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.20, 0.30, 2000)                          # all in one equal-width bin
        hit = (rng.uniform(size=2000) < np.where(p > 0.25, p + 0.1, p - 0.1)).astype(float)
        self.assertLess(analysis.ece(p, hit), 0.03)                # one bin averages the miscalibration away
        self.assertGreater(analysis.ece(p, hit, equal_freq=True), 0.07)

    def test_rest_difference_subset_caps_rest_days(self):
        row = lambda d, h: {'season': '2425', 'date': d, 'home': h, 'h_pts5': '1', 'a_pts5': '1'}
        side = lambda p, rest: {p + 'sched_ok': '1', p + 'rest_days': str(rest), p + 'inj_ok': '0', p + 'inj_w': '', p + 'susp_w': ''}
        rows = [row('2024-08-17', 'X'), row('2024-09-01', 'Y')]
        ctx = {('2425', '2024-08-17', 'X'): {**side('h_', 90), **side('a_', 60)},       # summer break both sides
               ('2425', '2024-09-01', 'Y'): {**side('h_', 7), **side('a_', 4)}}
        m = analysis.subset_masks(rows, ctx, np.array([0, 1]))
        self.assertEqual(m['congestion_S2'].tolist(), [False, True])
        self.assertEqual(m['congestion_S2_uncapped'].tolist(), [True, True])

class ComparatorCache(unittest.TestCase):
    def test_fingerprints_are_per_model(self):
        names = ['xgb16_c0', 'xgbsched_c0', 'tabpfn', 'dc_frozen_xi0.001', 'dc_rolling_xi0.001', 'elo']
        self.assertEqual(len({C.fingerprint(n) for n in names}), len(names))

    def test_load_cached_never_trains(self):
        with self.assertRaises(FileNotFoundError):
            C.load_cached('dc_frozen_xi0.123')

    def test_raw_files_stop_at_the_given_season(self):
        files = C.raw_files(ORDER[-1])
        self.assertEqual(len(files), 2 * (len(ORDER) + 1))         # warm-up season + ORDER, two divisions
        self.assertFalse(any(f.name.startswith(('2526', '2627')) for f in files))

class FinalTest(unittest.TestCase):
    def test_holm(self):
        adj = F.holm({'H1': 0.01, 'H2': 0.04, 'H3': 0.03})
        self.assertAlmostEqual(adj['H1'], 0.03)
        self.assertAlmostEqual(adj['H3'], 0.06)
        self.assertAlmostEqual(adj['H2'], 0.06)                    # monotone: never below the previous one

    def test_paired_bootstrap(self):
        b = F.paired_bootstrap(np.full(50, -0.01))
        self.assertAlmostEqual(b['mean'], -0.01)
        self.assertEqual(b['p_one_sided'], 0.0)
        x = np.random.default_rng(1).normal(0, 1, 200)
        z = F.paired_bootstrap(np.r_[x, -x], n=4000)               # mean exactly 0: no evidence either way
        self.assertTrue(0.4 < z['p_one_sided'] < 0.6)
        self.assertTrue(z['ci95'][0] < z['mean'] < z['ci95'][1])
        s = F.paired_bootstrap(np.r_[np.full(10, 1.0), np.full(30, -1.0)], strata=np.repeat([0, 1], [10, 30]))
        self.assertAlmostEqual(s['ci95'][0], -0.5)                 # constant within strata: no resampling variance
        self.assertAlmostEqual(s['ci95'][1], -0.5)

    def test_rehearsal_split_is_walk_forward_fold_9(self):
        rows = [r for r in ts.read_rows() if r['season'] in ORDER]
        ref, got = oos.fold_parts(rows, FOLDS[-1]), F.split(F.DRY)
        key = lambda r: (r['season'], r['date'], r['home'])
        for k in ref:
            self.assertEqual([key(r) for r in got[k]], [key(r) for r in ref[k]])

    def test_test_split_seasons(self):
        parts = F.split(F.TEST)
        self.assertEqual({r['season'] for r in parts['val']}, {'2526'})
        self.assertEqual({r['season'] for r in parts['stop']}, {'2425'})
        self.assertEqual(sorted({r['season'] for r in parts['fit']}), ORDER[:-1])
        self.assertFalse(any(r['split'] in ('test', 'forward') for k in ('fit', 'stop') for r in parts[k]))

    def test_frozen_check_reports_changed_missing_and_new_files(self):
        now = {F.rel(f): F.sha(f) for f in F.hashed_files()}
        import elo
        frozen = {'files_sha256': dict(now), 'seeds': ts.SEEDS,
                  'elo': {'K': elo.ELO_K, 'home_advantage': elo.ELO_HOME, 'season_carry': elo.ELO_CARRY},
                  'plan_e': F.plan_e_settings()}
        self.assertEqual(F.frozen_mismatches(frozen), [])
        self.assertIn('plan E settings changed', F.frozen_mismatches({**frozen, 'plan_e': {**frozen['plan_e'], 'weight': 0.6}}))
        frozen['files_sha256']['scripts/models.py'] = '0' * 64
        frozen['files_sha256']['scripts/gone.py'] = '1' * 64
        del frozen['files_sha256']['scripts/final_test.py']
        frozen['seeds'] = [0]
        bad = F.frozen_mismatches(frozen)
        self.assertIn('scripts/models.py: changed', bad)
        self.assertIn('scripts/gone.py: missing', bad)
        self.assertIn('scripts/final_test.py: not in frozen.json', bad)
        self.assertIn('seeds changed', bad)

if __name__ == '__main__':
    unittest.main()
