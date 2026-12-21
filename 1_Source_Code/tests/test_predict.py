"""Unit tests for scripts/predict.py and the feature code it shares with build_features.py.
Run: .venv/Scripts/python -m unittest discover -s tests"""
import sys, unittest
from datetime import date
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import build_features as bf, final_test as F, oos, predict as P, train_simple as ts
from walk_forward import FOLDS, ORDER

class Records(unittest.TestCase):
    def test_season_of(self):
        self.assertEqual(P.season_of(date(2024, 8, 17)), '2425')
        self.assertEqual(P.season_of(date(2025, 5, 25)), '2425')
        self.assertEqual(P.season_of(date(2020, 7, 19)), '2021')          # July belongs to the new season

    def test_records_equal_the_training_features(self):
        """predict.records rebuilds a played fixture's 16 values exactly as features_v1.csv has them."""
        rows = [r for r in ts.read_rows() if r['season'] == FOLDS[-1]]
        for r in rows[::37]:
            feats, last5 = P.records(r['home'], r['away'], date.fromisoformat(r['date']), r['season'])
            for k in bf.FEATURES:
                self.assertAlmostEqual(feats[k], float(r[k]), places=12, msg=(r['date'], r['home'], k))
            self.assertLessEqual(len(last5['home_last5']), 5)
            self.assertTrue(all(x['date'] < r['date'] for x in last5['home_last5'] + last5['away_last5']))

    def test_unknown_team_is_refused_with_suggestions(self):
        with self.assertRaises(SystemExit) as e:
            P.records('Barca', 'Sevilla', date(2024, 10, 26), '2425')
        self.assertIn('Barcelona', str(e.exception))

class Guard(unittest.TestCase):
    def test_test_season_is_refused_until_it_has_been_scored(self):
        if P.test_scored():
            self.skipTest('the test season has been scored; the guard is open by design')
        for d in (date(2025, 8, 16), date(2026, 11, 20)):
            with self.assertRaises(SystemExit):
                P.check_date(d)
        self.assertEqual(P.check_date(date(2025, 5, 25)), '2425')

    def test_seasons_without_enough_history_are_refused(self):
        with self.assertRaises(SystemExit):
            P.check_date(date(2015, 9, 1))

class Prediction(unittest.TestCase):
    def test_played_fixture_reproduces_the_walk_forward_prediction(self):
        """A 2024/25 fixture predicted through predict.py equals the cached walk-forward ensemble (fold 9)."""
        rows = [r for r in ts.read_rows() if r['season'] in ORDER]
        val = [r for v in FOLDS for r in oos.fold_parts(rows, v)['val']]
        i = next(k for k, r in enumerate(val) if (r['season'], r['home'], r['away']) == ('2425', 'Real Madrid', 'Barcelona'))
        ref = oos.run(F.tuned()['B'], verbose=False)['probs'].mean(0)[i]
        res = P.predict_match('Real Madrid', 'Barcelona', val[i]['date'], 'B')
        self.assertTrue(np.allclose(list(res['probabilities'].values()), ref, atol=1e-4))
        self.assertAlmostEqual(sum(res['probabilities'].values()), 1, places=3)
        self.assertTrue(res['calendar_context_available'])
        self.assertIn('actual', res)

    def test_fixture_outside_the_calendar_gets_an_empty_context(self):
        row, known = P.context_for(('2425', '2025-01-08', 'Girona'), 'Betis')
        self.assertFalse(known)
        self.assertTrue(all(row[p + k] == '0' for p in ('h_', 'a_') for k in ('sched_ok', 'susp_ok', 'inj_ok')))

if __name__ == '__main__':
    unittest.main()
