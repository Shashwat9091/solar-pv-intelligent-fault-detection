import json
import sys
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'dashboard'))
from utils.data_loader import _parse_identifier_list


class DemoTests(unittest.TestCase):
    def test_literal_identifier_parser(self):
        self.assertEqual(_parse_identifier_list("['demo-a', 'demo-b']"), ['demo-a', 'demo-b'])
        with self.assertRaises((ValueError, SyntaxError)):
            _parse_identifier_list('not_a_literal()')

    def test_outputs(self):
        out = ROOT / 'pipeline' / 'output'
        self.assertTrue((out / 'run_meta.json').exists(), 'Run python pipeline/run_pipeline.py first')
        meta = json.loads((out / 'run_meta.json').read_text(encoding='utf-8'))
        self.assertEqual(meta['n_cycles'], 721)
        decisions = pd.read_parquet(out / 'decisions.parquet')
        summary = pd.read_parquet(out / 'cycle_summary.parquet')
        self.assertEqual(len(summary), meta['n_cycles'])
        self.assertEqual(len(decisions), meta['n_cycles'] * 10)
        for name in ['event_log.csv', 'fault_log.csv', 'kpi_by_string.csv', 'ml_labels.csv', 'shap_explanations.csv']:
            self.assertTrue((out / name).exists(), name)

    def test_dashboard_pages(self):
        pages = [ROOT / 'dashboard' / 'app.py', *sorted((ROOT / 'dashboard' / 'pages').glob('*.py'))]
        for page in pages:
            with self.subTest(page=page.name):
                app = AppTest.from_file(str(page), default_timeout=90).run()
                self.assertFalse(app.exception, [str(e.message) for e in app.exception])


if __name__ == '__main__':
    unittest.main()
