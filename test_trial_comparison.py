import csv
import json
import tempfile
import unittest
from pathlib import Path
from trial_comparison import build_comparisons, change_comparison, metrics

class TrialComparisonTest(unittest.TestCase):
    def test_change_comparison_skips_missing_times_and_keeps_pairs_separate(self):
        points = [
            dict(pair=pair, turn=turn, human=human, prediction=prediction, n=3)
            for pair, turn, human, prediction in [
                ('A-B', 24, -.25, .25),
                ('A-B', 6, -.75, -.5),
                ('B-C', 18, 1, 0),
                ('A-B', 12, .75, .5),
                ('B-C', 24, 1, -.5),
            ]
        ]
        result = change_comparison(points, 6)
        self.assertEqual([(p['pair'], p['from_turn'], p['turn']) for p in result['points']],
                         [('A-B', 6, 12), ('B-C', 18, 24)])
        self.assertEqual(result['points'][0]['human'], 1.5)
        self.assertEqual(result['points'][0]['prediction'], 1)
        self.assertAlmostEqual(result['overall']['mae'], .5)
        self.assertEqual(result['overall']['direction_matches'], 1)
        self.assertEqual(result['metrics']['A-C']['n'], 0)

    def test_metrics_and_constant_correlation(self):
        m=metrics([dict(human=0,prediction=.2),dict(human=1,prediction=.6)])
        self.assertAlmostEqual(m['mae'],.3)
        self.assertAlmostEqual(m['rmse'],(.1)**.5)
        self.assertAlmostEqual(m['bias'],-.1)
        self.assertAlmostEqual(m['pearson'],1)
        self.assertAlmostEqual(m['slope'],.4)
        self.assertAlmostEqual(m['intercept'],.2)
        self.assertIsNone(metrics([dict(human=0,prediction=.2)])['slope'])
        self.assertIsNone(metrics([dict(human=0,prediction=.2)])['pearson'])
        self.assertEqual(metrics([])['n'],0)

    def test_match_by_utterance_not_round_and_separate_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);runs=root/'runs';run=runs/'20261101_test';run.mkdir(parents=True)
            (run/'metadata.json').write_text(json.dumps(dict(input='conversation_muzintou_ari.txt',step=6)))
            humans=root/'humans.csv'
            with humans.open('w',newline='') as stream:
                w=csv.writer(stream);w.writerow(['experiment','pair','index','group','respondent','value'])
                for group in ['text','video','experiment']:
                    for person,value in [('1',.2),('2',.4)]:
                        w.writerow(['muzintou_ari','A-B',1,group,person,-1])
                        w.writerow(['muzintou_ari','A-B',2,group,person,value])
            with (run/'llm_only_predictions.csv').open('w',newline='') as stream:
                w=csv.writer(stream);w.writerow(['Method','Round','Trial','Pair','Prediction','Human_Turn'])
                w.writerow(['LLM-only',1,1,'A–B',.5,6]);w.writerow(['LLM-only',1,2,'B–A',.1,6])
                w.writerow(['LLM-only',2,1,'A–B','',12])
            result=build_comparisons([runs],humans)
            self.assertEqual(len(result['runs']),2)
            first=result['runs'][0]['comparisons'][0]
            self.assertEqual(first['points'][0]['turn'],6)
            self.assertEqual(first['points'][0]['n'],2)
            self.assertAlmostEqual(first['points'][0]['human'],.3)
            self.assertAlmostEqual(first['metrics']['A-B']['mae'],.2)
            self.assertEqual(first['missing'],1)
            self.assertEqual(first['overall']['n'],1)
            self.assertAlmostEqual(first['overall']['mae'],.2)
            self.assertAlmostEqual(result['runs'][1]['comparisons'][0]['metrics']['A-B']['bias'],-.2)

    def test_prompt_diff_ignores_conversation_and_keeps_changes(self):
        from trial_comparison import describe_prompts
        runs=[dict(id='1',mode='全文・相対評価',prompt='全体を評価\n評価対象ペア：A-B\n会話全文：会話その1'),
              dict(id='2',mode='全文・相対評価',prompt='全体を評価\n評価対象ペア：A-B\n会話全文：会話その2'),
              dict(id='3',mode='全文・相対評価',prompt='全体を評価\n緊張も評価\n評価対象ペア：A-B'),
              dict(id='4',mode='LLM-only高速取得',prompt=None)]
        catalog=describe_prompts(runs)
        self.assertEqual(len(catalog),2)
        self.assertEqual(runs[0]['prompt_id'],runs[1]['prompt_id'])
        self.assertEqual(runs[2]['prompt_base'],'P1')
        self.assertIn('+ 緊張も評価',runs[2]['prompt_delta'])
        self.assertNotIn('会話その',str(catalog))
        self.assertIsNone(runs[3]['prompt_id'])

    def test_full_context_step_preserves_old_runs(self):
        from trial_comparison import full_context_step
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'metadata.json').write_text('{"step":6}')
            self.assertEqual(full_context_step(root),3)
            (root/'full_context_settings.json').write_text('{"step":6}')
            self.assertEqual(full_context_step(root),6)

    def test_negative_metrics_use_only_negative_human_means(self):
        m=metrics([dict(human=-.8,prediction=.1),dict(human=-.2,prediction=-.1),dict(human=0,prediction=-.4),dict(human=.5,prediction=.5)])
        self.assertEqual(m['negative_n'],2)
        self.assertEqual(m['negative_hits'],1)
        self.assertAlmostEqual(m['negative_mae'],.5)
        self.assertAlmostEqual(m['negative_recall'],.5)
        for points in [[],[dict(human=0,prediction=-.2)]]:
            self.assertIsNone(metrics(points)['negative_mae'])
            self.assertIsNone(metrics(points)['negative_recall'])
        self.assertEqual(metrics([dict(human=-.1,prediction=0)])['negative_recall'],0)

    def test_sign_agreement_includes_zero_on_positive_side(self):
        points=[dict(human=-.5,prediction=-.1),dict(human=.4,prediction=.9),dict(human=0,prediction=0),dict(human=-.2,prediction=.1),dict(human=.2,prediction=0),dict(human=0,prediction=-.1)]
        m=metrics(points)
        self.assertEqual(m['sign_matches'],4)
        self.assertEqual(m['sign_total'],6)
        self.assertEqual(metrics([])['sign_total'],0)
