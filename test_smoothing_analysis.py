import unittest
from pathlib import Path
from smoothing_analysis import sweep
from trial_comparison import build_comparisons


class SmoothingTests(unittest.TestCase):
    root = Path(__file__).parent/'estimation_accuracy/viewer_runs'
    human = Path(__file__).parent/'estimation_accuracy/questionnaire_analysis/human_rating_raw_points.csv'

    def test_invalid_parameters_and_paths(self):
        for payload in [dict(ids=['../x'],gammas=[.8],histories=[3]),
                        dict(ids=['x'],gammas=[float('nan')],histories=[3]),
                        dict(ids=['x'],gammas=[.8],histories=[2.5])]:
            with self.assertRaises(ValueError):
                sweep({self.root},self.human,payload)

    def test_saved_baseline_and_grid(self):
        ids=['20261109_135412_993843','20261109_135444_828693']
        if not all((self.root/i).exists() for i in ids):
            self.skipTest('Local saved trials unavailable')
        result=sweep({self.root},self.human,dict(ids=ids,gammas=[.8,.95],histories=[3,6]))
        self.assertEqual(len(result['results']),4)
        baseline=result['results'][0]
        saved=build_comparisons({self.root},self.human)['runs']
        for episode in baseline['episodes']:
            run=next(r for r in saved if r['id'] in ids and r['experiment']==episode['experiment'] and r['method']=='Full-context-MAVeRD' and '個別' not in r['mode'])
            for comparison in run['comparisons']:
                recalculated=episode['groups'][comparison['group']]
                self.assertAlmostEqual(recalculated['pearson'],comparison['overall']['pearson'],places=10)
                self.assertAlmostEqual(recalculated['mae'],comparison['overall']['mae'],places=10)
        self.assertNotEqual(baseline['mae'],result['results'][-1]['mae'])


if __name__=='__main__':
    unittest.main()
