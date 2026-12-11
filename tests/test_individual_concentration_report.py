import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from contextlib import closing

import numpy as np
from openpyxl import load_workbook


spec = importlib.util.spec_from_file_location(
    "individual_report", Path(__file__).resolve().parents[1] / "scripts/14_individual_concentration_report.py",
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class IndividualReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "pred_log.sqlite"
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("CREATE TABLE predictions(video_path TEXT, t REAL, score REAL, student_name TEXT, situation TEXT, situation_override TEXT)")
            conn.executemany("INSERT INTO predictions VALUES(?,?,?,?,?,?)", [
                ('v1', 0., 1., 'A', '聞く', None),
                ('v1', 0., 3., 'A', '聞く', None),
                ('v1', 1., 4., 'A', '聞く', None),
                ('v1', 10., 5., 'A', '聞く', 'AB'),
                ('v1', 0., 6., 'B', '書く', None),
                ('v2', 0., 7., 'A', '聞く', None),
                ('v1', 0., 7., None, '聞く', None),
                ('v1', 0., 7., '  ', '聞く', None),
                ('v1', -1., 7., 'A', '聞く', None),
                ('v1', 1., float('inf'), 'A', '聞く', None),
            ])

    def test_statistics_and_identity_boundaries(self):
        frame, counts = report.load_predictions(self.db)
        self.assertEqual(counts, dict(selected_rows=10, unidentified_rows=2, invalid_rows=2))
        bins, summary, situations = report.aggregate(frame, 5)
        a = summary[(summary.video_path == 'v1') & (summary.student_name == 'A')].iloc[0]
        self.assertEqual(a.mean_score, 4.)  # bin means: 3, 5; equal bin weights
        self.assertEqual(a.std_score, 1.)
        self.assertEqual(a.prediction_rows, 4)
        self.assertEqual(a.n_bins, 2)
        self.assertEqual(a['rank'], 2)
        self.assertEqual(summary[summary.video_path == 'v2'].iloc[0]['rank'], 1)
        self.assertEqual(len(summary), 3)  # same name in different video stays separate
        self.assertEqual(summary[summary.student_name == 'B'].iloc[0].std_score, 0.)
        self.assertIn('AB', situations.situation.values)
        filtered, _ = report.load_predictions(self.db, 'v2')
        self.assertEqual(len(filtered), 1)
        for width in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                report.aggregate(frame, width)

    def test_saved_workbook_charts_and_missing_bins(self):
        frame, counts = report.load_predictions(self.db)
        bins, summary, situations = report.aggregate(frame, 5)
        output = Path(self.temp.name) / 'report.xlsx'
        report.build_workbook(output, bins, summary, situations, self.db, 5, counts)
        wb = load_workbook(output)
        self.addCleanup(wb.close)
        self.assertEqual(wb['個人別集計']['C2'].value, 6.)
        self.assertEqual(wb['個人別集計']['I2'].value, 1)
        ws = wb['動画1']
        self.assertEqual(len(ws._charts), 2)
        self.assertEqual(ws['A3'].value, 7.5)
        self.assertIsNone(ws['B3'].value)  # missing bin is a gap, not a zero
        self.assertEqual(ws._charts[0].display_blanks, 'gap')
        self.assertEqual(len(ws._charts[0].series), 2)
        comparison = ws._charts[1]
        self.assertEqual(len(comparison.series), 1)
        self.assertEqual(comparison.type, 'col')
        errors = comparison.series[0].errBars
        self.assertEqual(errors.errDir, 'y')
        self.assertEqual(errors.errBarType, 'both')
        self.assertEqual(errors.errValType, 'cust')
        self.assertFalse(errors.noEndCap)
        self.assertEqual(errors.plus.numRef.f, "'動画1'!$G$28:$G$29")
        self.assertEqual(errors.minus.numRef.f, errors.plus.numRef.f)
        self.assertEqual(ws['E28'].value, 'B')
        self.assertEqual(ws['G28'].value, 0.)
        self.assertEqual(ws['G29'].value, 1.)
        self.assertEqual(ws['H28'].value, 1)
        self.assertEqual(ws['H29'].value, 2)
        self.assertIn('README', wb.sheetnames)

    def test_missing_identity_column_and_missing_db(self):
        with self.assertRaises(FileNotFoundError):
            report.load_predictions(Path(self.temp.name) / 'missing.sqlite')
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute('ALTER TABLE predictions DROP COLUMN student_name')
        with self.assertRaisesRegex(ValueError, 'student_name'):
            report.load_predictions(self.db)

    def test_more_than_twelve_students_share_one_video_sheet(self):
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.executemany('INSERT INTO predictions VALUES(?,?,?,?,?,?)', [
                ('v1', 0., 4., f'Student{i:02}', '聞く', None) for i in range(20)
            ])
        frame, counts = report.load_predictions(self.db)
        bins, summary, situations = report.aggregate(frame, 5)
        ranks = summary[summary.video_path == 'v1'].set_index('student_name')['rank']
        self.assertEqual(ranks['B'], 1)
        self.assertEqual(ranks['A'], 2)
        self.assertTrue((ranks.filter(like='Student') == 2).all())
        output = Path(self.temp.name) / 'all_students.xlsx'
        report.build_workbook(output, bins, summary, situations, self.db, 5, counts)
        wb = load_workbook(output)
        self.addCleanup(wb.close)
        self.assertEqual([name for name in wb.sheetnames if name.startswith('動画')], ['動画1', '動画2'])
        ws = wb['動画1']
        self.assertEqual(len(ws._charts[0].series), 22)
        self.assertEqual(ws._charts[1].series[0].val.numRef.f.split('!')[1], '$Z$28:$Z$49')
        self.assertEqual(ws._charts[1].series[0].errBars.plus.numRef.f.split('!')[1], '$AA$28:$AA$49')
        # The comparison chart must start below the full statistics table.
        self.assertGreater(ws._charts[1].anchor._from.row, 48)


if __name__ == '__main__':
    unittest.main()
