import math
import unittest

from paper_significance import paired_test,t_probability,compare_paper


class PaperSignificanceTests(unittest.TestCase):
    def test_known_t_and_edge_cases(self):
        result=paired_test([1,2,3,4,5])
        self.assertAlmostEqual(result['t'],4.242640687119285)
        self.assertAlmostEqual(result['p_raw'],.013235599563682695,places=12)
        self.assertEqual(result['df'],4)
        self.assertAlmostEqual(paired_test([-1,-2,-3,-4,-5])['p_raw'],result['p_raw'])
        self.assertIsNone(paired_test([1])['p_raw'])
        self.assertIsNone(paired_test([1,1,1])['p_raw'])
        for statistic in [.01,.5,1,5,100]:
            self.assertAlmostEqual(t_probability(statistic,1),1-2*math.atan(statistic)/math.pi,places=12)
        self.assertEqual(t_probability(0,191),1)

    def test_paper_units_shared_points_and_fisher_exclusions(self):
        points=[]
        for experiment in ['one','two']:
            for pair in ['A-B','B-C','A-C']:
                for index,human in enumerate([-.4,.1,.3,.2,.6],1):
                    for method in ['LLM-only','LLM + SMA','MAVeRD']:
                        predicted=human if method=='LLM-only' else human*.5+(.05 if index%2 else -.05)
                        points.append(dict(experiment=experiment,run='run',method=method,group='text',pair=pair,index=index,human=human,prediction=predicted))
        config=dict(experiments=[dict(id=experiment,aggregate_run='run',condition_id='same') for experiment in ['one','two']])
        results,errors,correlations,selection=compare_paper(points,config)
        self.assertEqual(len(results),4)
        self.assertEqual(len(errors),60)
        for row in results:
            if row['metric']=='mae':
                self.assertEqual(row['n'],30)
                self.assertEqual(row['df'],29)
                if row['baseline']=='LLM-only':
                    self.assertLess(row['difference'],0)
            elif row['baseline']=='LLM-only':
                self.assertEqual(row['n'],0)
                self.assertEqual(row['n_excluded'],6)
                self.assertIsNone(row['p_raw'])
            else:
                self.assertEqual(row['n'],6)
        self.assertTrue(any(row['status']=='infinite_fisher_z' for row in correlations))


if __name__=='__main__':
    unittest.main()
