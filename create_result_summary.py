"""Create a standalone, frozen report for the selected four saved results."""
import csv
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from full_context_mode import compute_maverd, average_trials
import relation_estimator_from_txt as estimator
from trial_comparison import build_comparisons, canonical_pair, metrics

BASE = Path(__file__).resolve().parent
IDS = ['20261109_142831_229333', '20261109_142754_355091']
DEST = BASE/'estimation_accuracy/result_summaries/20261109_142754_summary.html'


def build_report():
    root = BASE/'estimation_accuracy/viewer_runs'
    human = BASE/'estimation_accuracy/questionnaire_analysis/human_rating_raw_points.csv'
    all_runs = build_comparisons({root},human)['runs']
    runs = [r for r in all_runs if r['id'] in IDS and '個別試行' not in r['mode']]
    if len(runs)!=4:
        raise ValueError('Expected exactly four saved results')
    for number,run in enumerate(runs,1):
        run.update(original_no=number,variant='raw' if run['method'].endswith('relative') else 'saved')
    for original in list(runs):
        if original['variant']!='raw':
            continue
        directory=Path(original['path'])
        meta=json.loads((directory/'metadata.json').read_text())
        source=Path(meta['input'])
        if hashlib.sha256(source.read_bytes()).hexdigest()!=meta['input_sha256']:
            raise ValueError('Conversation has changed since original run')
        settings=json.loads((directory/'full_context_settings.json').read_text())
        metadata=json.loads((directory/'full_context_maverd_metadata.json').read_text())
        for saved in runs:
            if saved['id']==original['id'] and saved['variant']=='saved':
                saved['smoothing']=metadata
        trial_rows={}
        with (directory/'full_context_trial_predictions.csv').open(newline='',encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                if row['Method']!=original['method']:
                    continue
                trial_rows.setdefault(row['Trial'],[]).append(dict(round=int(row['Round']),trial=1,pair=row['Pair'],value=float(row['Prediction']) if row['Prediction'] else None))
        if len(trial_rows)!=settings['num_trials']:
            raise ValueError('Missing individual trials')
        logs=estimator.parse_conversation_file(str(source))
        participants=estimator.detect_participants(logs)
        averaged=average_trials([compute_maverd(rows,logs,participants,gamma=.95,max_history_sessions=6,step=original['step']) for rows in trial_rows.values()])
        values={(r['round']*original['step'],canonical_pair(r['pair'])):r['value'] for r in averaged}
        tuned=deepcopy(original)
        tuned.update(original_no=None,variant='tuned',method='MAVeRD（履歴6・γ0.95で再計算）',smoothing=dict(gamma=.95,max_history_sessions=6))
        for c in tuned['comparisons']:
            points=[]
            for point in c['points']:
                value=values[point['turn'],point['pair']]
                if value is not None:
                    points.append(dict(point,prediction=value,error=value-point['human']))
            c.update(points=points,overall=metrics(points),metrics={pair:metrics([p for p in points if p['pair']==pair]) for pair in ['A-B','B-C','A-C']})
        runs.append(tuned)
    return dict(title='今回の結果まとめ｜No.1〜No.4',batch_id='batch_20261109_142754_355091',human_sha256=hashlib.sha256(human.read_bytes()).hexdigest(),runs=runs)


def write_report(report=None):
    report=build_report() if report is None else report
    source=(BASE/'templates/trial_comparison.html').read_text()
    # Reuse the same scatter and timeline rendering as the comparison page.
    helpers=source.split('<script>',1)[1].split('function trialRunKey',1)[0]
    helpers=helpers.replace("let data={runs:[],warnings:[],prompts:[]},signature='';",'')
    html=(BASE/'templates/result_summary.html').read_text()
    html=html.replace('/* REPORT_DATA */', 'const report='+json.dumps(report,ensure_ascii=False).replace('<','\\u003c')+';')
    html=html.replace('/* SHARED_CHARTS */',helpers)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    DEST.write_text(html)
    DEST.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return DEST


if __name__=='__main__':
    print(write_report())
