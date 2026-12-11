import json
import unittest
from pathlib import Path
from flask import Flask
from trial_comparison import register_comparisons, metrics


class ResultSummaryTests(unittest.TestCase):
    def setUp(self):
        self.base=Path(__file__).parent
        self.path=self.base/'estimation_accuracy/result_summaries/20261109_142754_summary.html'
        self.report=json.loads(self.path.with_suffix('.json').read_text())

    def test_frozen_sources_and_metrics(self):
        runs=self.report['runs']
        self.assertEqual([r['original_no'] for r in runs[:4]],[1,2,3,4])
        self.assertEqual(len({r['id'] for r in runs}),2)
        for run in runs:
            for comparison in run['comparisons']:
                self.assertEqual(comparison['overall'],metrics(comparison['points']))
        for tuned in [r for r in runs if r['variant']=='tuned']:
            raw=next(r for r in runs if r['id']==tuned['id'] and r['variant']=='raw')
            for a,b in zip(raw['comparisons'],tuned['comparisons']):
                self.assertEqual([(p['turn'],p['pair'],p['human']) for p in a['points']],[(p['turn'],p['pair'],p['human']) for p in b['points']])
        html=self.path.read_text()
        self.assertNotIn('/* REPORT_DATA */',html)
        self.assertNotIn('<script src=',html)

    def test_summary_route_and_navigation(self):
        app=Flask(__name__)
        app.template_folder=str(self.base/'templates')
        register_comparisons(app,self.base/'estimation_accuracy/viewer_runs')
        client=app.test_client()
        response=client.get('/results-summary')
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.data,self.path.read_bytes())
        response.close()
        self.assertIn('/results-summary',client.get('/comparisons').text)


if __name__=='__main__':
    unittest.main()
