"""Compare saved viewer runs with human group means at matching utterance counts."""
import csv
import difflib
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from flask import jsonify, render_template, request, send_file
from relation_trends import direction

GROUPS = ('text', 'video', 'experiment')
EPISODES = {'conversation_muzintou_ari': 'muzintou_ari', 'conversation_ai_nashi': 'ai_nashi'}


MAIN_EXPERIMENTS = frozenset({
    '1122_mujinto_ari', '1125_ai_ari', '1128_mujinto_nashi', '1129_ai_nashi',
    '1201_ai_ari', '1202_gaikoku_ari',
})


def rating_interval(experiment):
    return 6 if experiment in MAIN_EXPERIMENTS else 3


def canonical_pair(value):
    names = value.replace('–', '-').replace('−', '-').split('-')
    return '-'.join(sorted(names))


def metrics(points):
    if not points:
        return dict(n=0, mae=None, rmse=None, bias=None, pearson=None, slope=None, intercept=None, sign_matches=0, sign_total=0, negative_n=0, negative_hits=0, negative_mae=None, negative_recall=None)
    xs, ys = [p['human'] for p in points], [p['prediction'] for p in points]
    sign_matches = sum((x >= 0) == (y >= 0) for x,y in zip(xs,ys))
    errors = [y-x for x,y in zip(xs,ys)]
    negatives = [p for p in points if p['human'] < 0]
    negative_hits = sum(p['prediction'] < 0 for p in negatives)
    xmean, ymean = mean(xs), mean(ys)
    variance_x = sum((x-xmean)**2 for x in xs)
    covariance = sum((x-xmean)*(y-ymean) for x,y in zip(xs,ys))
    denominator = math.sqrt(variance_x*sum((y-ymean)**2 for y in ys))
    slope = covariance / variance_x if variance_x else None
    return dict(n=len(points), sign_matches=sign_matches, sign_total=len(points), mae=mean(abs(e) for e in errors), rmse=math.sqrt(mean(e*e for e in errors)),
                bias=mean(errors), pearson=covariance/denominator if denominator else None,
                slope=slope, intercept=ymean-slope*xmean if slope is not None else None,
                negative_n=len(negatives), negative_hits=negative_hits,
                negative_mae=mean(abs(p['prediction']-p['human']) for p in negatives) if negatives else None,
                negative_recall=negative_hits/len(negatives) if negatives else None)


PAIRS = ('A-B', 'B-C', 'A-C')


def change_comparison(points, interval):
    """Compare changes only across adjacent questionnaire time points."""
    lookup = {(point['pair'], point['turn']): point for point in points}
    changes = []
    for point in points:
        previous = lookup.get((point['pair'], point['turn'] - interval))
        if previous is None:
            continue
        human = point['human'] - previous['human']
        prediction = point['prediction'] - previous['prediction']
        changes.append(dict(point, from_turn=previous['turn'], human=human,
                            prediction=prediction, error=prediction-human))
    def summarize(series):
        result = metrics(series)
        result['direction_matches'] = sum(direction(p['human']) == direction(p['prediction']) for p in series)
        return result

    return dict(points=changes, overall=summarize(changes),
                metrics={pair: summarize([p for p in changes if p['pair'] == pair]) for pair in PAIRS})


def load_humans(path):
    paths = (path,) if isinstance(path, Path) else path
    values = defaultdict(list)
    individual = defaultdict(dict)
    for path in paths:
        roles = {}
        participant_path = path.with_name('human_ratings.csv')
        if participant_path.is_file():
            with participant_path.open(encoding='utf-8-sig', newline='') as stream:
                roles = {(row['experiment'], row['respondent']): row['role']
                         for row in csv.DictReader(stream)}
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                value = float(row['value'])
                if not math.isfinite(value) or not -1 <= value <= 1:
                    raise ValueError('人評価に範囲外の値があります。')
                experiment, group = row['experiment'], row['group']
                key = (experiment, canonical_pair(row['pair']), group,
                       int(row['index']) * rating_interval(experiment))
                values[key].append(value)
                role = roles.get((experiment, row.get('respondent'))) if group == 'experiment' else None
                if role in ('A', 'B', 'C'):
                    individual[key][role] = value
    return {key: dict(value=mean(scores), n=len(scores), individual=individual.get(key, {}))
            for key, scores in values.items()}


def full_context_step(directory):
    path = directory / 'full_context_settings.json'
    if path.exists():
        return int(json.loads(path.read_text(encoding='utf-8'))['step'])
    # Full-context runs before configurable intervals always used three utterances,
    # even when the main viewer metadata had step=6.
    return 3


PREDICTION_FILES = (
    ('predictions.csv', '6手法比較'),
    ('trial_predictions.csv', '6手法比較・個別試行'),
    ('llm_only_predictions.csv', 'LLM-only高速取得'),
    ('full_context_predictions.csv', '全文・相対評価'),
    ('full_context_trial_predictions.csv', '全文・相対評価・個別試行'),
)
COMPARISON_METHODS = frozenset({
    'LLM-only', 'LLM + SMA', 'MAVeRD', 'Full-context-relative',
    'Full-context-MAVeRD', 'Full-context-SMA', 'Full-context-EMA',
    'Window-relative', 'Window-MAVeRD', 'Window-SMA', 'Window-EMA',
})


def prediction_sources(directory, settings):
    for filename, mode in PREDICTION_FILES:
        path = directory / filename
        if path.is_file():
            if filename.startswith('full_context') and settings.get('reference_mode') == 'window':
                mode = mode.replace('全文・相対評価', '区間参照')
            yield path, mode


def saved_prompt_runs(directory, settings):
    # The catalog needs one representative per source, not its score history.
    seen = set()
    for path, mode in prediction_sources(directory, settings):
        filename = ('full_context_prompt.txt' if path.name.startswith('full_context')
                    else 'window_prompt_template.txt')
        prompt_path = directory / filename
        if filename in seen or not prompt_path.is_file():
            continue
        with path.open(encoding='utf-8-sig', newline='') as stream:
            if not any(row.get('Method') in COMPARISON_METHODS for row in csv.DictReader(stream)):
                continue
        seen.add(filename)
        yield dict(id=directory.name, path=str(directory), mode=mode,
                   prompt=prompt_path.read_text(encoding='utf-8'))


def read_candidates(directory, metadata):
    candidates = defaultdict(list)
    settings_path=directory/'full_context_settings.json'
    settings=json.loads(settings_path.read_text()) if settings_path.exists() else {}
    for path, mode in prediction_sources(directory, settings):
        filename = path.name
        seen = set()
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                method = row['Method']
                if method not in COMPARISON_METHODS:
                    continue
                trial_count = settings.get('num_trials',1) if filename.startswith('full_context') else metadata.get('num_trials',1)
                trial = row.get('Trial') or (f'{trial_count}回平均' if trial_count>1 else '1')
                pair = canonical_pair(row['Pair'])
                turn = int(row['Human_Turn']) if row.get('Human_Turn') else int(row['Round']) * int(metadata['step'])
                key = (mode,method,trial)
                identity = (key,pair,turn)
                if identity in seen:
                    raise ValueError(f'{filename}: ペア・時点が重複しています。')
                seen.add(identity)
                value = float(row['Prediction']) if row['Prediction'].strip() else None
                if value is not None and (not math.isfinite(value) or not -1 <= value <= 1):
                    raise ValueError(f'{filename}: 評価値が範囲外です。')
                candidates[key].append(dict(pair=pair, turn=turn, value=value))
    # Older full-context runs saved only the raw values. Reconstruct smoothing
    # only if the exact original conversation is still available and verified.
    key = ('全文・相対評価','Full-context-relative','1')
    derived_key = ('全文・相対評価','Full-context-MAVeRD','1')
    note = None
    if key in candidates and derived_key not in candidates and 'smoothing' not in settings:
        source = Path(metadata.get('input',''))
        if source.is_file() and metadata.get('input_sha256') == hashlib.sha256(source.read_bytes()).hexdigest():
            import relation_estimator_from_txt as estimator
            from full_context_mode import compute_maverd
            logs = estimator.parse_conversation_file(source)
            raw = [dict(round=r['turn']//full_context_step(directory), trial=1, pair=r['pair'].replace('-','–'), value=r['value']) for r in candidates[key]]
            smoothed = compute_maverd(raw,logs,estimator.detect_participants(logs),gamma=metadata.get('gamma',.8),max_history_sessions=metadata.get('max_history_sessions',3), step=full_context_step(directory))
            candidates[derived_key] = [dict(pair=canonical_pair(r['pair']),turn=r['round']*full_context_step(directory),value=r['value']) for r in smoothed]
            note = '旧版の全文評価MAVeRDは保存済みの生の値と実行設定から再計算（API呼び出しなし）。'
        else:
            note = '旧版の全文評価MAVeRDは、元会話の一致を確認できないため再計算していません。'
    return candidates, note


def build_comparisons(roots, human_path, *, prompts_only=False):
    humans = load_humans(human_path)
    rated_experiments = {key[0] for key in humans}
    participant_ratings = defaultdict(list)
    if not prompts_only:
        for (experiment, pair, group, turn), rating in sorted(humans.items()):
            if group == 'experiment' and rating['individual']:
                participant_ratings[experiment].append(dict(pair=pair, turn=turn, **rating['individual']))
    result, warnings = [], []
    directories = sorted({p.resolve() for root in roots if root.exists() for p in root.iterdir() if p.is_dir()}, reverse=True)
    for directory in directories:
        try:
            metadata_path = directory / 'metadata.json'
            if not metadata_path.exists():
                continue
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            episode = Path(metadata.get('input','')).stem
            experiment = EPISODES.get(episode, episode)
            if experiment not in rated_experiments:
                warnings.append(f'{directory.name}: {episode} に対応する人評価が未登録のため比較対象外。')
                continue
            prompt_files = {'全文・相対評価': directory/'full_context_prompt.txt', 'window':directory/'window_prompt_template.txt'}
            settings_path = directory / 'full_context_settings.json'
            settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
            if prompts_only:
                result.extend(saved_prompt_runs(directory, settings))
                continue
            candidates, note = read_candidates(directory, metadata)
            for (mode, method, trial), rows in candidates.items():
                prompt_file = prompt_files['全文・相対評価' if mode.startswith(('全文・相対評価','区間参照')) else 'window']
                saved_prompt = prompt_file.read_text(encoding='utf-8') if prompt_file.exists() else None
                comparisons = []
                for group in GROUPS:
                    points = []
                    for row in rows:
                        human = humans.get((experiment,row['pair'],group,row['turn']))
                        if human is not None and row['value'] is not None:
                            points.append(dict(pair=row['pair'],turn=row['turn'],human_turn=row['turn'] // rating_interval(experiment),
                                               human=human['value'],prediction=row['value'],n=human['n'],error=row['value']-human['value']))
                    pair_metrics = {pair: metrics([p for p in points if p['pair']==pair]) for pair in PAIRS}
                    comparisons.append(dict(group=group,points=points,metrics=pair_metrics,overall=metrics(points),missing=sum(r['value'] is None for r in rows), unmatched=sum(r['value'] is not None and (experiment,r['pair'],group,r['turn']) not in humans for r in rows)))
                    if group == 'experiment':
                        comparisons[-1]['change'] = change_comparison(points, rating_interval(experiment))
                result.append(dict(smoothing=settings.get('smoothing'),batch_id=settings.get('batch_id'),
                                   batch_sources=settings.get('batch_sources'),id=directory.name,mode=mode,method=method,trial=trial,experiment=experiment, rating_interval=rating_interval(experiment),
                                   step=full_context_step(directory) if mode.startswith(('全文・相対評価','区間参照')) else metadata.get('step'),window_size=settings.get('window_size', 6) if mode.startswith('区間参照') else None if mode.startswith('全文・相対評価') else metadata.get('window_size'),model=metadata.get('model'),
                                   prompt=saved_prompt,
                                   prompt_hash=hashlib.sha256(saved_prompt.encode()).hexdigest()[:12] if saved_prompt else None,
                                   note=note if mode.startswith(('全文・相対評価','区間参照')) else None, comparisons=comparisons,
                                   saved_points=len(rows),max_turn=max(r['turn'] for r in rows),
                                   path=str(directory)))
        except (ValueError,KeyError,TypeError,OSError,csv.Error) as exc:
            warnings.append(f'{directory.name}: {exc}')
    catalog = describe_prompts(result)
    if prompts_only:
        return catalog, result
    return dict(runs=result,warnings=warnings,prompts=catalog,batches=summarize_batches(result),
                participant_ratings=dict(participant_ratings))


def summarize_batches(runs):
    grouped=defaultdict(list)
    for run in runs:
        if run.get('batch_id') and '個別試行' not in run['mode']:
            grouped[run['batch_id'],run['method']].append(run)
    summaries=[]
    for (batch_id,method),items in sorted(grouped.items(),reverse=True):
        by_episode={item['experiment']:item for item in items}
        expected = items[0].get('batch_sources') or ['muzintou_ari', 'ai_nashi']
        main_batch = set(expected) == MAIN_EXPERIMENTS
        complete = all(key in by_episode for key in expected)
        episodes=[]
        def avg(values):
            return mean(values) if values and all(v is not None for v in values) else None
        for key in expected:
            if key not in by_episode:
                continue
            item=by_episode[key]
            comparisons = [c for c in item['comparisons'] if not main_batch or c['group'] == 'experiment']
            ms=[c['overall'] for c in comparisons]
            episodes.append(dict(experiment=key,run_id=item['id'],r=avg([m['pearson'] for m in ms]),mae=avg([m['mae'] for m in ms]),bias=avg([m['bias'] for m in ms]),groups=comparisons))
        rs=[e['r'] for e in episodes];maes=[e['mae'] for e in episodes]
        counts={k:sum(c['overall'].get(k,0) for e in episodes for c in e['groups']) for k in ['sign_matches','sign_total','negative_hits','negative_n']}
        if main_batch:
            pooled = metrics([point for episode in episodes for group in episode['groups'] for point in group['points']])
            complete = complete and all(e['mae'] is not None for e in episodes)
            for episode in episodes:
                episode['change'] = next((g['change']['overall'] for g in episode['groups'] if 'change' in g), metrics([]))
            pooled_change = metrics([point for episode in episodes for group in episode['groups']
                                     for point in group.get('change', {}).get('points', [])])
            # Keep details in the individual runs to avoid repeating the full time series.
            summaries.append(dict(batch_id=batch_id, method=method, complete=complete, main_batch=True,
                                  expected_count=len(expected), episodes=[
                                      {k:v for k,v in episode.items() if k != 'groups'} for episode in episodes
                                  ], pooled=pooled if complete else None,
                                  macro_mae=avg(maes) if complete else None,
                                  pooled_change=pooled_change if complete else None,
                                  macro_change_mae=avg([e['change']['mae'] for e in episodes]) if complete else None))
            continue
        summaries.append(dict(batch_id=batch_id,method=method,complete=complete,episodes=episodes,
                              r=avg(rs) if complete else None,mae=avg(maes) if complete else None,
                              bias=avg([e['bias'] for e in episodes]) if complete else None,
                              worst_r=min(rs) if complete and all(v is not None for v in rs) else None,
                              worst_mae=max(maes) if complete and all(v is not None for v in maes) else None,
                              **counts))
    return summaries


def prompt_instructions(prompt):
    if not prompt:
        return None
    text = prompt
    if text.startswith('ウィンドウ評価の指示'):
        text = text.split('\n',1)[1]
    for marker in ['\n評価対象ペア：', '\n評価対象は以下のペアです', '\n会話全文：']:
        text = text.split(marker,1)[0]
    return '\n'.join(line.rstrip() for line in text.strip().splitlines())


def describe_prompts(runs):
    catalog, seen, previous = [], {}, {}
    for run in sorted(runs, key=lambda r:r['id']):
        instructions = prompt_instructions(run['prompt'])
        if instructions is None:
            run.update(prompt_id=None, prompt_delta='プロンプト未保存（当時の内容は確認できません）')
            continue
        family = '全文' if run['mode'].startswith('全文・相対評価') else 'ウィンドウ'
        key = (family,instructions)
        if key not in seen:
            prompt_id = 'P'+str(len(catalog)+1)
            before = previous.get(family)
            diff = '\n'.join(line for line in difflib.ndiff(before['instructions'].splitlines(), instructions.splitlines()) if line.startswith(('+ ','- '))) if before else ''
            entry = dict(id=prompt_id,family=family,instructions=instructions,base=before['id'] if before else None,
                         delta=diff or ('基準プロンプト（本文は上の一覧に1回だけ表示）' if not before else '指示文の変更なし'))
            seen[key] = entry
            previous[family] = entry
            catalog.append(entry)
        entry = seen[key]
        run.update(prompt_id=entry['id'], prompt_delta=entry['delta'], prompt_base=entry['base'])
    return catalog


def comparison_sources(output_root):
    base = Path(__file__).parent / 'estimation_accuracy'
    roots = {(base/'viewer_runs').resolve(), Path(output_root).resolve()}
    human_path = base/'questionnaire_analysis/human_rating_raw_points.csv'
    november_path = base/'questionnaire_analysis_november/human_rating_raw_points.csv'
    ratings = (human_path, november_path) if november_path.is_file() else (human_path,)
    return roots, ratings


def register_comparisons(app, output_root):
    base = Path(__file__).parent
    roots, _ = comparison_sources(output_root)

    def rating_paths():
        return comparison_sources(output_root)[1]

    @app.get('/results-summary')
    def results_summary():
        return send_file(base/'estimation_accuracy/result_summaries/20261109_142754_summary.html', max_age=0)

    @app.get('/comparisons')
    def comparisons_page():
        return render_template('trial_comparison.html')

    @app.get('/comparisons/data')
    def comparisons_data():
        try:
            return jsonify(build_comparisons(roots, rating_paths()))
        except (OSError,ValueError,KeyError) as exc:
            return jsonify(error=str(exc)), 500

    @app.post('/comparisons/smoothing')
    def smoothing_comparison():
        from smoothing_analysis import sweep
        try:
            return jsonify(sweep(roots, rating_paths(), request.get_json() or {}))
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            return jsonify(error=str(exc)), 400
