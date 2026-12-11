import csv
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import text_relation_viewer as viewer


class LLMOnlyViewerTest(unittest.TestCase):
    def test_fast_run_preserves_raw_trials_and_downloads_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'conversation.txt'
            source.write_text('[A]はい\n[B]うん\n' * 3)
            cfg = SimpleNamespace(llm=SimpleNamespace(relation_model='test', azure_model='test', relation_temperature=.3))
            values = [{('A', 'B'): value} for value in [.1, .2, -.3, -.4]]
            with patch.object(viewer.config, 'get_config', return_value=cfg), patch.object(viewer.estimator, 'estimate_relation_once', side_effect=values) as estimate, patch.object(viewer, 'estimate_stance') as stance:
                client = viewer.create_app(source, interval=100, step=3, num_trials=2, output_dir=root / 'runs').test_client()
                self.assertEqual(client.get('/llm-only').status_code, 200)
                self.assertEqual(client.get('/comparison').status_code, 200)
                self.assertEqual(client.get('/comparisons').status_code, 200)
                human_page = client.get('/human-ratings')
                self.assertEqual(human_page.status_code, 200)
                self.assertIn('muzintou_ari', human_page.get_data(as_text=True))
                self.assertIn('動画版', human_page.get_data(as_text=True))
                self.assertEqual(estimate.call_count, 0)
                self.assertEqual(client.post('/llm-only/start').status_code, 200)
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    state = client.get('/llm-only/state').json
                    if state['done']:
                        break
                    time.sleep(.01)
                self.assertTrue(state['done'])
                self.assertIsNone(state['error'])
                self.assertEqual([row['value'] for row in state['rows']], [.1, .2, -.3, -.4])
                self.assertEqual(estimate.call_count, 4)
                stance.assert_not_called()
                response = client.get('/llm-only/download')
                self.assertEqual(response.status_code, 200)
                rows = list(csv.DictReader(response.data.decode().splitlines()))
                self.assertEqual([float(row['Prediction']) for row in rows], [.1, .2, -.3, -.4])
                response.close()
                self.assertEqual(client.post('/llm-only/start').status_code, 409)
                self.assertEqual(client.get('/state').json['position'], 0)

    def test_full_context_landing_uses_input_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'sample.txt'
            source.write_text('[A]会話ファイルの内容です\n[B]はい\n[A]終わり\n')
            cfg=SimpleNamespace(llm=SimpleNamespace(relation_model='test',azure_model='test',relation_temperature=.3))
            with patch.object(viewer.config,'get_config',return_value=cfg):
                client=viewer.create_app(source,output_dir=root/'runs',mode='full-context').test_client()
                self.assertEqual(client.get('/').headers['Location'],'/full-context')
                self.assertEqual(client.get('/comparison').status_code,200)
                self.assertIn('会話ファイルの内容です',client.get('/full-context/state').json['prompt'])
                self.assertFalse(client.get('/full-context/state').json['running'])
