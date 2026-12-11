import json
import unittest
from full_context_mode import build_prompt, parse_response

class FullContextTest(unittest.TestCase):
    def test_all_context_and_three_utterance_intervals(self):
        logs=[dict(speaker='A' if i%2 else 'B', utterance=f'発言{i}') for i in range(7)]
        prompt, rounds, pairs=build_prompt(logs,['A','B'])
        self.assertEqual(rounds,2)
        self.assertIn('7 [B] 発言6',prompt)
        self.assertIn('2: 人間発話4〜6',prompt)
        rows=parse_response(json.dumps({'ratings':[{'round':1,'scores':{'A-B':None}},{'round':2,'scores':{'A-B':-.3}}]}),rounds,pairs)
        self.assertIsNone(rows[0]['value'])
        self.assertEqual(rows[1]['value'],-.3)

    def test_rejects_missing_duplicate_and_invalid_scores(self):
        for items in [[],[{'round':1,'scores':{'A-B':2}}],[{'round':1,'scores':{'A-B':True}}],[{'round':1,'scores':{'B-A':0}}]]:
            with self.assertRaises(ValueError):
                parse_response(json.dumps({'ratings':items}),1,['A-B'])

    def test_route_worker_and_csv(self):
        import tempfile
        import time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        from flask import Flask
        from full_context_mode import register_full_context
        client_api=MagicMock()
        client_api.chat.completions.create.return_value=NS(choices=[NS(finish_reason='stop',message=NS(content='{"ratings":[{"round":1,"scores":{"A-B":-0.3}}]}'))])
        cfg=NS(llm=NS(relation_temperature=.3))
        with tempfile.TemporaryDirectory() as directory, patch('full_context_mode.get_azure_chat_completion_client',return_value=(client_api,'test')), patch('full_context_mode.build_chat_completion_params',return_value={}):
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            source=Path(directory)/'sample.txt'
            source.write_text('[A]発言\n[B]発言\n[A]発言\n')
            register_full_context(app,[dict(speaker=p,utterance='発言') for p in ['A','B','A']],['A','B'],cfg,None,Path(directory),source)
            client=app.test_client()
            self.assertEqual(client.get('/full-context').status_code,200)
            self.assertEqual(client.post('/full-context/start').status_code,200)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                state=client.get('/full-context/state').json
                if state['done']:break
                time.sleep(.01)
            self.assertIsNone(state['error'])
            self.assertEqual(state['rows'][0]['value'],-.3)
            response=client.get('/full-context/download')
            self.assertEqual(response.status_code,200)
            self.assertIn('-0.3',response.data.decode())
            response.close()
            self.assertEqual(client.post('/full-context/start').status_code,409)

    def test_maverd_weight_and_missing(self):
        from full_context_mode import compute_maverd
        import relation_estimator_from_txt as estimator
        logs=[dict(speaker=s,utterance='発言') for s in ['A','A','B','A','B','B','A','B','A','B','A','B']]
        rows=[dict(round=i,trial=1,pair='A–B',value=v) for i,v in enumerate([.6,-.6,None,.3],1)]
        values=compute_maverd(rows,logs,['A','B'])
        alpha=1/(1+estimator.GAMMA)
        self.assertAlmostEqual(values[1]['value'],alpha*(-.6)+(1-alpha)*.6)
        self.assertIsNone(values[2]['value'])
        alpha4=1/(1+sum(estimator.GAMMA**i for i in [1,2,3]))
        self.assertAlmostEqual(values[3]['value'],alpha4*.3+(1-alpha4)*values[1]['value'])

    def test_six_utterance_intervals_and_weights(self):
        from full_context_mode import compute_maverd
        import relation_estimator_from_txt as estimator
        logs=[dict(speaker=s,utterance='発言') for s in ['A','A','A','A','B','B','A','A','A','B','B','B','A']]
        prompt,rounds,pairs=build_prompt(logs,['A','B'],step=6)
        self.assertEqual(rounds,2)
        self.assertIn('6人間発話ごと',prompt)
        self.assertIn('1: 人間発話1〜6',prompt)
        self.assertIn('2: 人間発話7〜12',prompt)
        self.assertIn('13 [A]',prompt)
        rows=[dict(round=i,trial=1,pair='A–B',value=v) for i,v in enumerate([.6,-.6],1)]
        values=compute_maverd(rows,logs,['A','B'],step=6)
        alpha=3/(3+2*estimator.GAMMA)
        self.assertAlmostEqual(values[1]['value'],alpha*(-.6)+(1-alpha)*.6)

    def test_custom_instructions_and_repeat_preserve_previous_run(self):
        import tempfile
        import time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        from flask import Flask
        from full_context_mode import register_full_context
        api=MagicMock()
        api.chat.completions.create.return_value=NS(choices=[NS(finish_reason='stop',message=NS(content='{"ratings":[{"round":1,"scores":{"A-B":-0.3}}]}'))])
        cfg=NS(llm=NS(relation_temperature=.3))
        with tempfile.TemporaryDirectory() as directory, patch('full_context_mode.get_azure_chat_completion_client',return_value=(api,'test')), patch('full_context_mode.build_chat_completion_params',return_value={}) as params:
            first=Path(directory)/'runs'/'first';first.mkdir(parents=True)
            (first/'metadata.json').write_text('{}')
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            source=Path(directory)/'sample.txt'
            source.write_text('[A]会話です\n[B]会話です\n[A]会話です\n[B]会話です\n[A]会話です\n[B]会話です\n')
            register_full_context(app,[dict(speaker=p,utterance='会話です') for p in ['A','B','A','B','A','B']],['A','B'],cfg,None,first,source,step=3)
            client=app.test_client()
            self.assertIn('評価方針（自由に編集できます）',client.get('/full-context').get_data(as_text=True))
            self.assertEqual(client.post('/full-context/start',json={'instructions':'  '}).status_code,400)
            for instructions in ['親密度を評価してください。','対立を評価してください。']:
                self.assertEqual(client.post('/full-context/start',json={'instructions':instructions,'step':6,'num_trials':1}).status_code,200)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    state=client.get('/full-context/state').json
                    if state['done']:break
                    time.sleep(.01)
                self.assertIsNone(state['error'])
                sent=params.call_args.args[1][0]['content']
                self.assertIn(instructions,sent)
                self.assertIn('1: 人間発話1〜6',sent)
                self.assertIn('会話です',sent)
                self.assertNotIn('最初に全区間を比較し',sent)
            self.assertEqual(api.chat.completions.create.call_count,2)
            self.assertTrue((first/'full_context_instructions.txt').read_text().startswith('親密度'))
            folders=list(first.parent.iterdir())
            self.assertEqual(len(folders),2)
            second=next(folder for folder in folders if folder!=first)
            self.assertTrue((second/'full_context_instructions.txt').read_text().startswith('対立'))
            self.assertTrue((first/'full_context_predictions.csv').exists())
            self.assertTrue((second/'full_context_predictions.csv').exists())

    def test_five_api_trials_are_averaged_and_saved(self):
        import csv
        import tempfile
        import time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        from flask import Flask
        from full_context_mode import register_full_context, average_trials
        api=MagicMock()
        values=[-.4,-.2,0,.2,.4]
        api.chat.completions.create.side_effect=[NS(choices=[NS(finish_reason='stop',message=NS(content=json.dumps({'ratings':[{'round':1,'scores':{'A-B':value}}]})))]) for value in values]
        cfg=NS(llm=NS(relation_temperature=.3))
        with tempfile.TemporaryDirectory() as directory, patch('full_context_mode.get_azure_chat_completion_client',return_value=(api,'test')), patch('full_context_mode.build_chat_completion_params',return_value={}):
            root=Path(directory)
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            source=Path(directory)/'sample.txt'
            source.write_text('[A]発言\n[B]発言\n[A]発言\n')
            register_full_context(app,[dict(speaker=p,utterance='発言') for p in ['A','B','A']],['A','B'],cfg,None,root,source,num_trials=1)
            client=app.test_client()
            self.assertEqual(client.post('/full-context/start',json={'instructions':'親密度を評価','step':3,'num_trials':5}).status_code,200)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                state=client.get('/full-context/state').json
                if state['done']:break
                time.sleep(.01)
            self.assertIsNone(state['error'])
            self.assertEqual(api.chat.completions.create.call_count,5)
            self.assertAlmostEqual(state['rows'][0]['value'],0)
            self.assertAlmostEqual(state['maverd_rows'][0]['value'],0)
            self.assertEqual(len(list(root.glob('full_context_response_trial_*.txt'))),5)
            with (root/'full_context_predictions.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual({row['Num_Trials'] for row in rows},{'5'})
            with (root/'full_context_trial_predictions.csv').open() as f:
                trials=list(csv.DictReader(f))
            self.assertEqual(len(trials),10)
            self.assertEqual([float(row['Prediction']) for row in trials if row['Method']=='Full-context-relative'],values)
            self.assertIsNone(average_trials([[dict(round=1,pair='A–B',value=None)],[dict(round=1,pair='A–B',value=.3)]])[0]['value'])

    def test_select_ai_and_mujinto_and_save_correct_sources(self):
        import tempfile
        import time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        from flask import Flask
        from full_context_mode import register_full_context
        import relation_estimator_from_txt as estimator
        api=MagicMock()
        cfg=NS(llm=NS(relation_temperature=.3))
        with tempfile.TemporaryDirectory() as directory, patch('full_context_mode.get_azure_chat_completion_client',return_value=(api,'test')), patch('full_context_mode.build_chat_completion_params',return_value={}):
            root=Path(directory);out=root/'runs'/'initial';out.mkdir(parents=True)
            source=root/'sample.txt';source.write_text('[A]元の会話\n[B]はい\n[A]はい\n')
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            register_full_context(app,estimator.parse_conversation_file(source),['A','B'],cfg,None,out,source,step=6)
            client=app.test_client()
            source_dir=Path('estimation_accuracy/conversation_pre_experiment')
            for choice in ['ai_nashi','muzintou_ari']:
                selected=source_dir/('conversation_'+choice+'.txt')
                logs=estimator.parse_conversation_file(selected);people=estimator.detect_participants(logs)
                _,rounds,pairs=build_prompt(logs,people,step=6)
                api.chat.completions.create.return_value=NS(choices=[NS(finish_reason='stop',message=NS(content=json.dumps({'ratings':[{'round':i,'scores':{pair:.2 for pair in pairs}} for i in range(1,rounds+1)]})))])
                response=client.post('/full-context/start',json={'source':choice,'instructions':'評価してください','step':6,'num_trials':1})
                self.assertEqual(response.status_code,200)
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    state=client.get('/full-context/state').json
                    if state['done']:break
                    time.sleep(.01)
                self.assertIsNone(state['error'])
                self.assertEqual(state['source'],choice)
                self.assertEqual(state['input'],str(selected.resolve()))
                self.assertEqual(len(state['rows']),rounds*len(pairs))
            folders=[p for p in (root/'runs').iterdir() if (p/'full_context_predictions.csv').exists()]
            self.assertEqual(len(folders),2)
            inputs={json.loads((p/'metadata.json').read_text())['input'] for p in folders}
            self.assertEqual(inputs,{str((source_dir/('conversation_'+key+'.txt')).resolve()) for key in ['ai_nashi','muzintou_ari']})

    def test_window_mode_only_sends_past_window_and_averages(self):
        import csv
        import tempfile
        import time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        from flask import Flask
        from full_context_mode import register_full_context, window_requests
        from trial_comparison import read_candidates
        api=MagicMock()
        api.chat.completions.create.side_effect=[NS(choices=[NS(finish_reason='stop',message=NS(content=json.dumps({'ratings':[{'round':1,'scores':{'A-B':v}}]})))]) for v in [.2,.4,.6,.8]]
        cfg=NS(llm=NS(relation_temperature=.3))
        with tempfile.TemporaryDirectory() as directory, patch('full_context_mode.get_azure_chat_completion_client',return_value=(api,'test')), patch('full_context_mode.build_chat_completion_params',return_value={}) as params:
            root=Path(directory);source=root/'sample.txt'
            logs=[dict(speaker='A' if i%2 else 'B',utterance=f'発言{i}') for i in range(1,7)]
            source.write_text(''.join(f"[{r['speaker']}]{r['utterance']}\n" for r in logs))
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            register_full_context(app,logs,['A','B'],cfg,None,root,source)
            client=app.test_client()
            response=client.post('/full-context/start',json={'instructions':'提示された会話だけ評価','reference_mode':'window','window_size':2,'step':3,'num_trials':2})
            self.assertEqual(response.status_code,200)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                state=client.get('/full-context/state').json
                if state['done']:break
                time.sleep(.01)
            self.assertIsNone(state['error'])
            self.assertEqual(api.chat.completions.create.call_count,4)
            sent=[call.args[1][0]['content'] for call in params.call_args_list]
            for i in [0,2]:
                self.assertIn('発言2',sent[i]);self.assertIn('発言3',sent[i]);self.assertNotIn('発言1',sent[i]);self.assertNotIn('発言4',sent[i])
            for i in [1,3]:
                self.assertIn('発言5',sent[i]);self.assertIn('発言6',sent[i]);self.assertNotIn('発言4',sent[i])
            self.assertAlmostEqual(state['rows'][0]['value'],.4)
            self.assertAlmostEqual(state['rows'][1]['value'],.6)
            settings=json.loads((root/'full_context_settings.json').read_text())
            self.assertEqual(settings['reference_mode'],'window')
            self.assertEqual(settings['window_size'],2)
            candidates,_=read_candidates(root,{'step':3})
            self.assertIn(('区間参照','Window-relative','2回平均'),candidates)
            self.assertIn(('区間参照','Window-MAVeRD','2回平均'),candidates)
            requests=window_requests(logs,['A','B'],6,2,'評価')
            self.assertEqual(len(requests),1)
            self.assertIn('発言5',requests[0][1])
            self.assertNotIn('発言4',requests[0][1])

    def test_both_conversations_batch_same_instructions_and_summary(self):
        import re
        import tempfile
        import time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import patch, MagicMock
        from flask import Flask
        from full_context_mode import register_full_context
        from trial_comparison import build_comparisons
        api=MagicMock()
        def response(**kwargs):
            prompt=kwargs['messages'][0]['content']
            rounds=[int(n) for n in re.findall(r'^(\d+): 人間発話',prompt,re.M)]
            return NS(choices=[NS(finish_reason='stop',message=NS(content=json.dumps({'ratings':[{'round':i,'scores':{p:.2 for p in ['A-B','A-C','B-C']}} for i in rounds]})))])
        api.chat.completions.create.side_effect=response
        cfg=NS(llm=NS(relation_temperature=.3))
        with tempfile.TemporaryDirectory() as directory, patch('full_context_mode.get_azure_chat_completion_client',return_value=(api,'test')), patch('full_context_mode.build_chat_completion_params',side_effect=lambda deployment,messages,*args,**kwargs:dict(messages=messages)):
            root=Path(directory);out=root/'runs'/'initial';out.mkdir(parents=True)
            source=root/'sample.txt';source.write_text('[A]はい\n[B]はい\n[A]はい\n')
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            register_full_context(app,[dict(speaker=p,utterance='はい') for p in ['A','B','A']],['A','B'],cfg,None,out,source)
            client=app.test_client()
            self.assertEqual(client.post('/full-context/start',json={'source':'both','instructions':'同じ基準で評価してください','step':6,'num_trials':2}).status_code,200)
            deadline=time.monotonic()+5
            while time.monotonic()<deadline:
                state=client.get('/full-context/state').json
                if state['done']:break
                time.sleep(.01)
            self.assertTrue(state['done'])
            self.assertIsNone(state['error'])
            self.assertEqual(len(state['batch_results']),2)
            self.assertEqual(api.chat.completions.create.call_count,4)
            results=build_comparisons([root/'runs'],Path('estimation_accuracy/questionnaire_analysis/human_rating_raw_points.csv'))
            batches=results['batches']
            self.assertEqual(len(batches),2)
            for b in batches:
                self.assertTrue(b['complete'])
                self.assertEqual({e['experiment'] for e in b['episodes']},{'muzintou_ari','ai_nashi'})
                self.assertAlmostEqual(b['mae'],sum(e['mae'] for e in b['episodes'])/2)
                self.assertEqual(b['worst_mae'],max(e['mae'] for e in b['episodes']))
            folders=[d for d in (root/'runs').iterdir() if (d/'full_context_predictions.csv').exists()]
            self.assertEqual(len(folders),2)
            self.assertEqual(len({(d/'full_context_instructions.txt').read_text() for d in folders}),1)
