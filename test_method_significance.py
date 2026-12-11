import unittest

from method_significance import exact_sign_test,holm_adjust,compare_methods


class MethodSignificanceTests(unittest.TestCase):
    def test_exact_sign_and_holm(self):
        self.assertEqual(exact_sign_test([.2,.3]),(.5,2,0))
        self.assertEqual(exact_sign_test([.2,-.3]),(1,1,1))
        self.assertEqual(exact_sign_test([0,0]),(None,0,0))
        self.assertEqual(exact_sign_test([.1]*6)[0],.03125)
        self.assertEqual(holm_adjust([.01,.04,.03,None]),[.03,.06,.06,None])

    def test_conversations_are_units_not_turns_or_runs(self):
        points=[dict(experiment=experiment,run=run,group='text',pair='A-B',index=index,
                     method=method,human=0,prediction=score)
                for experiment,count in [('one',3),('two',7)] for index in range(1,count+1)
                for run in ['chosen','unused']
                for method,score in [('LLM-only',.4),('LLM + SMA',.3),('MAVeRD',.2)]]
        config=dict(experiments=[dict(id=experiment,aggregate_run='chosen',condition_id='same') for experiment in ['one','two']])
        comparisons,metrics,selection=compare_methods(points,config)
        self.assertEqual(len(comparisons),2)
        self.assertEqual(len(metrics),6)
        for row in comparisons:
            self.assertEqual(row['n_conversations'],2)
            self.assertEqual(row['p_raw'],.5)
            self.assertEqual(row['p_holm'],1)
            self.assertGreater(row['mae_reduction'],0)
        self.assertEqual({row['run'] for row in metrics},{'chosen'})
        points.append(dict(points[0]))
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            compare_methods(points,config)

    def test_common_points_and_conditions_not_mixed(self):
        points=[dict(experiment=experiment,run='run',group='video',pair='A-B',index=index,
                     method=method,human=0,prediction=.1)
                for experiment in ['one','two'] for index in [1,2]
                for method in ['LLM-only','LLM + SMA','MAVeRD'] if not (method=='MAVeRD' and index==2)]
        config=dict(experiments=[dict(id=experiment,aggregate_run='run',condition_id=experiment) for experiment in ['one','two']])
        comparisons,metrics,selection=compare_methods(points,config)
        self.assertTrue(all(row['n_points']==1 for row in metrics))
        self.assertTrue(all(row['n_conversations']==1 for row in comparisons))


if __name__=='__main__':
    unittest.main()
