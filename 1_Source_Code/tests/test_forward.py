"""Unit tests for scripts/forward.py (2026/27 forward test) and the E* single-match prediction in predict.py.
Synthetic files in a temporary folder; nothing is downloaded and no model is trained.
Run: .venv/Scripts/python -m unittest discover -s tests"""
import csv, json, sys, tempfile, unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import forward as FW

def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

class Paths(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.old = FW.RAW, FW.OUT, FW.LOG, FW.ROOT
        FW.ROOT, FW.RAW, FW.OUT, FW.LOG = self.tmp, self.tmp / 'raw', self.tmp / 'out', self.tmp / 'forward_log.jsonl'
        self.folder = FW.RAW / '2026-12-10_1200'
        self.folder.mkdir(parents=True)
        (self.folder / 'audit.json').write_text('{}', encoding='utf-8')

    def tearDown(self):
        FW.RAW, FW.OUT, FW.LOG, FW.ROOT = self.old

class Fixtures(Paths):
    def test_only_la_liga_and_uk_time_to_utc(self):
        write_csv(self.folder / 'fixtures.csv', [
            {'Div': 'SP1', 'Date': '12/12/2026', 'Time': '20:00', 'HomeTeam': 'Sevilla', 'AwayTeam': 'Betis'},
            {'Div': 'E0', 'Date': '12/12/2026', 'Time': '15:00', 'HomeTeam': 'Arsenal', 'AwayTeam': 'Chelsea'},
            {'Div': 'SP1', 'Date': '13/07/2027', 'Time': '20:00', 'HomeTeam': 'Getafe', 'AwayTeam': 'Girona'}])
        fx = FW.fixtures(self.folder)
        self.assertEqual([(h, a) for _, _, h, a in fx], [('Sevilla', 'Betis'), ('Getafe', 'Girona')])
        self.assertEqual(fx[0][0], datetime(2026, 12, 12, 20, 0, tzinfo=timezone.utc))       # GMT in winter
        self.assertEqual(fx[1][0], datetime(2027, 7, 13, 19, 0, tzinfo=timezone.utc))        # BST in summer

    def test_newest_download_is_used(self):
        later = FW.RAW / '2026-12-17_0900'
        later.mkdir(); (later / 'audit.json').write_text('{}', encoding='utf-8')
        self.assertEqual(FW.newest(), later)

class Log(Paths):
    def logged(self, rows, kind='blind', logged='2026-12-11T10:00:00+00:00'):
        FW.OUT.mkdir(exist_ok=True)
        path = FW.OUT / f'{kind}_{len(list(FW.OUT.glob("*.csv")))}.csv'
        write_csv(path, rows)
        with open(FW.LOG, 'a', encoding='utf-8') as f:
            f.write(json.dumps({'file': path.relative_to(FW.ROOT).as_posix(), 'sha256': FW.sha(path),
                                'logged_utc': logged, 'kind': kind, 'matches': 1}) + '\n')
        return path

    def rows(self, kickoff='2026-12-12T20:00+00:00', p=(0.5, 0.3, 0.2), kind='blind'):
        return [{'kind': kind, 'kickoff_utc': kickoff, 'date': kickoff[:10], 'home': 'Sevilla', 'away': 'Betis', 'variant': v,
                 'p_H': p[0], 'p_D': p[1], 'p_A': p[2], 'predicted': 'H', 'predicted_draw_rule': 'H', 'delta': 0.4,
                 'generated_utc': '2026-12-11T10:00:00+00:00'} for v in FW.VARIANTS]

    def test_changed_file_is_refused(self):
        path = self.logged(self.rows())
        path.write_text(path.read_text(encoding='utf-8').replace('0.5', '0.9'), encoding='utf-8')
        with self.assertRaises(SystemExit):
            FW.logged_rows()

    def test_only_predictions_logged_before_kickoff_count_as_blind(self):
        self.logged(self.rows())                                                      # logged a day before kickoff
        self.logged(self.rows(kickoff='2026-12-13T20:00+00:00'), logged='2026-12-14T09:00:00+00:00')   # too late
        write_csv(self.folder / '2627_SP1.csv', [
            {'Date': '12/12/2026', 'HomeTeam': 'Sevilla', 'AwayTeam': 'Betis', 'FTHG': 2, 'FTAG': 0, 'FTR': 'H'},
            {'Date': '13/12/2026', 'HomeTeam': 'Sevilla', 'AwayTeam': 'Betis', 'FTHG': 0, 'FTAG': 0, 'FTR': 'D'}])
        FW.score()
        rep = json.loads((FW.OUT / 'forward_score.json').read_text(encoding='utf-8'))
        self.assertEqual(rep['blind']['n'], 1)
        self.assertAlmostEqual(rep['blind']['models']['B']['log_loss'], -__import__('math').log(0.5), places=6)
        self.assertEqual(rep['retro']['n'], 0)

class EStar(unittest.TestCase):
    def test_unplayed_fixture_is_refused(self):
        import predict as P
        with self.assertRaises(SystemExit):
            P.predict_e_star('Girona', 'Betis', '2025-01-08')

    def test_played_fixture_mixes_its_components(self):
        import predict as P
        r = P.predict_e_star('Real Madrid', 'Barcelona', '2024-10-26')
        comp = list(r['components'].values())
        for c in 'HDA':
            self.assertAlmostEqual(r['probabilities'][c], (comp[0][c] + comp[1][c]) / 2, places=3)
        self.assertEqual(r['actual'], 'A (0-4)')

if __name__ == '__main__':
    unittest.main()
