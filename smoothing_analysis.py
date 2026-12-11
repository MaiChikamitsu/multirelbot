"""Offline parameter comparisons. Never calls an LLM or changes saved trials."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def sweep(roots, human_path, payload):
    from trial_comparison import (GROUPS, EPISODES, MAIN_EXPERIMENTS, canonical_pair,
                                  change_comparison, metrics, load_humans, rating_interval)
    from full_context_mode import compute_maverd, compute_simple_smoothing, average_trials
    import relation_estimator_from_txt as estimator

    method = payload.get('method', 'MAVeRD')
    if method == 'SMA':
        values = payload.get('windows', [])
        windows = sorted(set(int(value) for value in values))
        if not windows or any(not 1 <= window <= 100 for window in windows) or any(float(value) != int(value) for value in values):
            raise ValueError('SMAの窓幅は1〜100の整数で指定してください。')
        settings_grid = [dict(window=window) for window in windows]
    elif method == 'MAVeRD':
        gammas = sorted(set(float(x) for x in payload.get('gammas', [])))
        histories = sorted(set(int(x) for x in payload.get('histories', [])))
        if (not gammas or not histories or len(gammas)*len(histories)>100
                or any(not math.isfinite(g) or not 0<=g<=1 for g in gammas)
                or any(not 1<=h<=100 for h in histories)
                or any(float(x)!=int(x) for x in payload.get('histories', []))):
            raise ValueError('γは0〜1、履歴数は1〜100の整数、組合せは100通り以内で指定してください。')
        settings_grid = [dict(gamma=gamma, history=history) for gamma in gammas for history in histories]
    else:
        raise ValueError('SMAまたはMAVeRDを選択してください。')
    ids = payload.get('ids', [])
    if not isinstance(ids, list) or len(ids) not in (1, 2, 6) or any(not isinstance(i, str) for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('会話1件、予備実験2会話、または本実験6会話の一括実行を選択してください。')
    directories = {p.name:p for root in roots if root.exists() for p in root.iterdir() if p.is_dir() and not p.is_symlink()}
    humans = load_humans(human_path)
    rated_experiments = {key[0] for key in humans}
    sources = []
    for identifier in ids:
        directory = directories.get(identifier)
        if directory is None:
            raise ValueError('保存済み実行が見つかりません。')
        meta = json.loads((directory/'metadata.json').read_text())
        settings = json.loads((directory/'full_context_settings.json').read_text())
        source = Path(meta['input'])
        if not source.is_file() and source.stem in EPISODES:
            source = Path(__file__).parent / 'estimation_accuracy' / 'conversation_pre_experiment' / source.name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest()!=meta.get('input_sha256'):
            raise ValueError(identifier+': 会話ファイルが保存時と一致しないため再計算できません。')
        episode = EPISODES.get(source.stem, source.stem)
        if episode not in rated_experiments:
            raise ValueError('対応する人評価がありません。')
        trials = defaultdict(list)
        trial_file = directory/'full_context_trial_predictions.csv'
        file = trial_file if trial_file.exists() else directory/'full_context_predictions.csv'
        if not trial_file.exists() and int(settings.get('num_trials', 1))>1:
            raise ValueError('個別試行の生値が未保存のため、複数回平均を再計算できません。')
        with file.open(newline='', encoding='utf-8-sig') as handle:
            for row in csv.DictReader(handle):
                if row['Method'] not in ('Full-context-relative', 'Window-relative'):
                    continue
                value = float(row['Prediction']) if row['Prediction'] else None
                if value is not None and (not math.isfinite(value) or not -1<=value<=1):
                    raise ValueError('保存値が範囲外です。')
                trials[row.get('Trial', '1')].append(dict(round=int(row['Round']),trial=1,pair=row['Pair'],value=value))
        if len(trials)!=int(settings.get('num_trials', 1)):
            raise ValueError(identifier+': 全試行の保存が完了していません。')
        shapes = [{(r['round'],r['pair']) for r in rows} for rows in trials.values()]
        if not shapes or any(s!=shapes[0] for s in shapes) or any(len(s)!=len(rows) for s,rows in zip(shapes,trials.values())):
            raise ValueError('試行間の評価時点が一致しません。')
        logs = estimator.parse_conversation_file(str(source))
        sources.append(dict(id=identifier,experiment=episode,step=int(settings.get('step',3)),trials=list(trials.values()),logs=logs,participants=estimator.detect_participants(logs),
                            batch_id=settings.get('batch_id'), batch_sources=settings.get('batch_sources', [])))
    if len({s['experiment'] for s in sources})!=len(sources):
        raise ValueError('総合比較には異なる会話を選んでください。')
    main_batch = len(sources) == 6
    if main_batch and (not sources[0]['batch_id'] or
        {s['batch_id'] for s in sources} != {sources[0]['batch_id']} or
        {s['experiment'] for s in sources} != MAIN_EXPERIMENTS or
        any(set(s['batch_sources']) != MAIN_EXPERIMENTS or len(s['trials']) != 5 for s in sources)):
        raise ValueError('同じ一括実行に属する本実験6会話の5回平均を選択してください。')
    sources.sort(key=lambda s: s['experiment'])
    results = []
    for params in settings_grid:
        episodes, pooled, pooled_change = [], [], []
        for source in sources:
            if method == 'SMA':
                smoothed = [compute_simple_smoothing(trial, 'SMA', window=params['window']) for trial in source['trials']]
            else:
                smoothed = [compute_maverd(trial, source['logs'], source['participants'], gamma=params['gamma'],
                                           max_history_sessions=params['history'], step=source['step'])
                            for trial in source['trials']]
            rows = average_trials(smoothed)
            groups = {}
            for group in GROUPS:
                points = []
                for row in rows:
                    pair, turn = canonical_pair(row['pair']), row['round']*source['step']
                    human = humans.get((source['experiment'], pair, group, turn))
                    if human is not None and row['value'] is not None:
                        points.append(dict(pair=pair,turn=turn,human=human['value'],prediction=row['value']))
                groups[group] = metrics(points)
                change = change_comparison(points, rating_interval(source['experiment']))
                groups[group]['change'] = change['overall']
                if group == 'experiment':
                    pooled.extend(points)
                    pooled_change.extend(change['points'])
            def avg(key):
                values = [groups[g][key] for g in GROUPS]
                return mean(values) if all(v is not None for v in values) else None
            episodes.append(dict(experiment=source['experiment'],r=avg('pearson'),mae=avg('mae'),groups=groups))
        def overall(key):
            values = [e[key] for e in episodes]
            return mean(values) if all(v is not None for v in values) else None
        results.append(dict(**params,r=overall('r'),mae=overall('mae'),episodes=episodes,
                            pooled=metrics(pooled),pooled_change=metrics(pooled_change)))
    return dict(results=results,ids=ids,main_batch=main_batch,method=method)
