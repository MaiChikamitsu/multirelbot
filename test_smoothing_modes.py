import csv
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch, MagicMock
from flask import Flask
from full_context_mode import compute_simple_smoothing, register_full_context
import relation_estimator_from_txt as estimator


class SmoothingModesTests(unittest.TestCase):
    def test_nulls_and_pair_independence(self):
        rows=[dict(round=i, pair='A–B',value=v) for i,v in enumerate([1,None,-1,0],1)]
        rows+=[dict(round=1,pair='A–C',value=-.5)]
        sma=compute_simple_smoothing(rows,'SMA',window=2)
        self.assertEqual([r['value'] for r in sma if r['pair']=='A–B'],[1,None,-1,-.5])
        ema=compute_simple_smoothing(rows,'EMA',alpha=.5)
        self.assertEqual([r['value'] for r in ema if r['pair']=='A–B'],[1,None,0,0])
        self.assertEqual(next(r['value'] for r in ema if r['pair']=='A–C'),-.5)

    def test_api_once_per_trial_and_saved_methods(self):
        api=MagicMock()
        responses=[{'ratings':[{'round':i,'scores':{'A-B':v}} for i,v in enumerate(values,1)]} for values in [[1,-1,1],[-1,1,0]]]
        api.chat.completions.create.side_effect=[NS(choices=[NS(finish_reason='stop',message=NS(content=json.dumps(r)))]) for r in responses]
        with tempfile.TemporaryDirectory() as d,patch('full_context_mode.get_azure_chat_completion_client',return_value=(api,'test')),patch('full_context_mode.build_chat_completion_params',return_value={}):
            root=Path(d);source=root/'sample.txt';source.write_text('[A]はい\n[B]はい\n[A]はい\n'*3)
            app=Flask(__name__,template_folder=str(Path('templates').resolve()))
            register_full_context(app,estimator.parse_conversation_file(source),['A','B'],NS(llm=NS(relation_temperature=.3)),None,root,source)
            c=app.test_client()
            config=dict(methods=['MAVeRD','SMA','EMA'],gamma=.95,history=6,sma_window=2,ema_alpha=.5)
            self.assertEqual(c.post('/full-context/start',json=dict(num_trials=2,smoothing=config)).status_code,200)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                state=c.get('/full-context/state').json
                if state['done']:break
                time.sleep(.01)
            self.assertIsNone(state['error'])
            self.assertEqual(api.chat.completions.create.call_count,2)
            self.assertEqual(set(state['smoothing_rows']),{'SMA','EMA','MAVeRD'})
            self.assertEqual([r['value'] for r in state['smoothing_rows']['SMA']],[0,0,.25])
            self.assertEqual([r['value'] for r in state['smoothing_rows']['EMA']],[0,0,.25])
            with (root/'full_context_predictions.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),12)
            self.assertEqual({r['Method'] for r in rows},{'Full-context-relative','Full-context-SMA','Full-context-EMA','Full-context-MAVeRD'})
            self.assertEqual(json.loads((root/'full_context_settings.json').read_text())['smoothing'],config)
            for invalid in [dict(methods=['unknown']),dict(methods=['SMA'],sma_window=0),dict(methods=['EMA'],ema_alpha=0)]:
                self.assertEqual(c.post('/full-context/start',json=dict(instructions='評価',smoothing=invalid)).status_code,400)


if __name__=='__main__':unittest.main()
