"""Retrospective full-conversation scoring, separate from online inference."""
import csv
import hashlib
import re
import shutil
from datetime import datetime
from pathlib import Path
import json
import math
import threading
from statistics import mean
from collections import Counter
from itertools import combinations
import relation_estimator_from_txt as estimator
from flask import jsonify, render_template, send_file, request
from azure_clients import get_azure_chat_completion_client, build_chat_completion_params, format_azure_error


def default_instructions(step=3):
    instructions = f'''会話全文を読み、会話全体の流れを把握してください。
そのうえで、{step}人間発話ごとの各評価区間について、各ペアのその時点の「仲の良さ（親密度）」を−1.0〜＋1.0の間の実数（小数第1位まで）で評価してください。
0.0は特に親しさも対立も感じない「中立的な状態」です。
そこから−1.0（強い対立）〜＋1.0（非常に親しい）に向けて、どれくらい離れているかを評価してください。
全文は文脈を理解するために参照し、各区間の親密度を個別に評価してください。
出力形式を厳守し、理由・補足説明などは一切加えないでください。

具体例：
−1.0例：皮肉、批判、無視、相手を無視して話を進める
＋1.0例：共感、褒める、相手に話題を振る、一緒に行動する
'''
    return instructions.strip()


def build_prompt(logs, participants, step=3, instructions=None):
    if step < 1:
        raise ValueError("step must be positive")
    numbered, count = [], 0
    for log in logs:
        if log['speaker'] in participants:
            count += 1
            label = str(count)
        else:
            label = '参考・ロボット発話'
        numbered.append(f"{label} [{log['speaker']}] {log['utterance']}")
    rounds = count // step
    pairs = ['-'.join(pair) for pair in combinations(participants, 2)]
    instructions = default_instructions(step) if instructions is None else instructions.strip()
    if not instructions:
        raise ValueError('評価方針を入力してください。')
    example = json.dumps({'ratings':[{'round':1,'scores':{pair:0.0 for pair in pairs}}]}, ensure_ascii=False)
    instructions += f'\n\n【出力・評価区間の指定】\n以下の評価区間に従い、{step}人間発話ごとに評価してください。値は−1〜＋1、評価不能はnullです。理由や補足は出さずJSONのみを出力してください。\n形式：{example}\n'
    intervals = '\n'.join(f'{r}: 人間発話{step*(r-1)+1}〜{step*r}' for r in range(1, rounds+1))
    return instructions + '\n評価対象ペア：' + ', '.join(pairs) + '\n評価区間（全件出力・最後の端数は評価対象外）：\n' + intervals + '\n会話全文：\n' + '\n'.join(numbered), rounds, pairs


def default_window_instructions():
    return """提示された会話区間を読み、各ペアのその時点の「仲の良さ（親密度）」を−1.0〜＋1.0の小数第1位までで評価してください。
0.0は特に親しさも対立も感じない中立的な状態、−1.0は強い対立、＋1.0は非常に親しい状態です。
具体例：
−1.0：皮肉、批判、無視、相手を無視して話を進める
＋1.0：共感、褒める、相手に話題を振る、一緒に行動する
提示されていない過去・未来の会話は推測しないでください。
指定されたJSON形式のみを出力してください。"""


def window_requests(logs, participants, step, window_size, instructions):
    requests, count = [], 0
    pairs = ['-'.join(pair) for pair in combinations(participants, 2)]
    example = json.dumps({'ratings':[{'round':1,'scores':{pair:0.0 for pair in pairs}}]},ensure_ascii=False)
    for index, log in enumerate(logs):
        if log['speaker'] not in participants:
            continue
        count += 1
        if count % step:
            continue
        window = estimator.filter_logs_by_human_count(logs[:index+1],window_size)
        text = '\n'.join(f"[{item['speaker']}] {item['utterance']}" for item in window)
        prompt = instructions.strip()+f'\n\n【参照条件・出力指定】\n累積{count}人間発話時点の直近{window_size}人間発話だけを提示しています。これ以外の会話や未来の発言は参照できません。今回の評価1件をround=1で返してください。値は−1〜＋1、判断不能はnullです。JSONのみを出力してください。\n形式：{example}\n評価対象ペア：'+', '.join(pairs)+'\n会話区間：\n'+text
        requests.append((count//step,prompt))
    return requests


def parse_response(text, rounds, pairs):
    text = text.strip()
    if text.startswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    items = json.loads(text)['ratings']
    if len(items) != rounds:
        raise ValueError('返却された評価区間数が一致しません。')
    found, rows = set(), []
    for item in items:
        r = item['round']
        if type(r) is not int or not 1 <= r <= rounds or r in found:
            raise ValueError('評価区間番号が不正または重複しています。')
        found.add(r)
        if set(item['scores']) != set(pairs):
            raise ValueError('評価対象ペアが一致しません。')
        for pair in pairs:
            value = item['scores'][pair]
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not -1 <= value <= 1):
                raise ValueError('評価値が−1〜＋1の数値またはnullではありません。')
            rows.append(dict(round=r, trial=1, pair=pair.replace('-', '–'), value=value))
    return sorted(rows, key=lambda row: row['round'])


def compute_maverd(rows, logs, participants, gamma=None, max_history_sessions=None, step=3):
    """Apply the existing scorer chronologically, with three utterances per round."""
    scorer = estimator.EMAScorer(True, estimator.GAMMA if gamma is None else gamma, estimator.MAX_HISTORY_SESSIONS if max_history_sessions is None else max_history_sessions, debug=False)
    humans = [log for log in logs if log['speaker'] in participants]
    pair_lookup = {'–'.join(pair): pair for pair in combinations(participants, 2)}
    result = []
    for round_number in sorted({row['round'] for row in rows}):
        counts = Counter(log['speaker'] for log in humans[:round_number * step])
        for row in rows:
            if row['round'] != round_number:
                continue
            pair = pair_lookup[row['pair']]
            if row['value'] is None:
                # Advance the time/utterance history without inventing a score.
                session_count = min(counts[p] - scorer.prev_utterance_counts.get(p, 0) for p in pair)
                scorer.history[pair].append(session_count)
                value = None
            else:
                value = scorer.update(pair, row['value'], counts)
            result.append(dict(row, value=value))
        scorer.finalize_round(counts)
    return result


def compute_simple_smoothing(rows, method, window=3, alpha=.3):
    """Smooth chronologically per pair; never invent a missing prediction."""
    from collections import defaultdict, deque
    history = defaultdict(lambda: deque(maxlen=window))
    previous, result = {}, []
    for row in sorted(rows, key=lambda r: r['round']):
        pair, value = row['pair'], row['value']
        if method == 'SMA':
            history[pair].append(value)
            valid = [v for v in history[pair] if v is not None]
            value = mean(valid) if value is not None else None
        elif method == 'EMA':
            if value is not None:
                value = alpha*value+(1-alpha)*previous[pair] if pair in previous else value
                previous[pair] = value
        else:
            raise ValueError('Unknown smoothing method')
        result.append(dict(row, value=value))
    return result


def average_trials(trials):
    """Average matching points; a missing trial leaves the aggregate missing."""
    grouped = {}
    for trial in trials:
        for row in trial:
            key = (row['round'], row['pair'])
            grouped.setdefault(key, []).append(row['value'])
    return [dict(round=r, trial=1, pair=pair,
                 value=mean(values) if len(values)==len(trials) and all(v is not None for v in values) else None)
            for (r,pair),values in sorted(grouped.items())]


def saved_prompt_options(roots):
    """List recent distinct evaluation instructions from saved inference runs."""
    directories = sorted(
        {path for root in roots if root.is_dir() for path in root.iterdir()
         if path.is_dir() and not path.is_symlink()},
        key=lambda path: (path.name, str(path)),
        reverse=True,
    )
    items, seen = [], set()
    for directory in directories:
        try:
            settings = json.loads((directory / 'full_context_settings.json').read_text(encoding='utf-8'))
            path = directory / 'full_context_instructions.txt'
            if path.is_file():
                instructions = path.read_text(encoding='utf-8').strip()
            else:
                prompt = (directory / 'full_context_prompt.txt').read_text(encoding='utf-8')
                parts = re.split(r'\n\n【(?:出力・評価区間の指定|参照条件・出力指定)】\n', prompt, maxsplit=1)
                if len(parts) != 2:
                    continue
                instructions = parts[0].strip()
        except (OSError, ValueError):
            continue
        if not isinstance(settings, dict):
            continue
        mode = settings.get('reference_mode', 'full')
        normalized = re.sub(r'\d+(?=人間発話ごと)', '', instructions)
        key = (mode, normalized)
        if not instructions or mode not in ('full', 'window') or key in seen:
            continue
        seen.add(key)
        items.append(dict(run=directory.name, mode=mode, instructions=instructions))
    return items


def register_full_context(app, logs, participants, cfg, model, output, input_file, step=3, num_trials=1, window_size=6):
    if num_trials < 1:
        raise ValueError("num_trials must be positive")
    input_file = Path(input_file).resolve()
    sources = {}
    base = Path(__file__).parent / 'estimation_accuracy' / 'conversation_pre_experiment'
    for key, label, source in [('muzintou_ari','無人島',base/'conversation_muzintou_ari.txt'),('ai_nashi','AI',base/'conversation_ai_nashi.txt')]:
        if source.is_file():
            sources[key] = dict(label=label, path=source.resolve())
    main_conversations = base.parent / 'conversation'
    main_labels = {
        '1122_mujinto_ari': '11/22 無人島・縛りあり',
        '1125_ai_ari': '11/25 AI・縛りあり',
        '1128_mujinto_nashi': '11/28 無人島・縛りなし',
        '1129_ai_nashi': '11/29 AI・縛りなし',
        '1201_ai_ari': '12/01 AI・縛りあり',
        '1202_gaikoku_ari': '12/02 外国人受け入れ・縛りあり',
    }
    for key, label in main_labels.items():
        source = main_conversations / f'{key}.txt'
        if source.is_file():
            sources[key] = dict(label=label, path=source.resolve())
    batches = {
        'both': ('無人島＋AI（予備実験の2会話）', ('muzintou_ari', 'ai_nashi')),
        'all_main': ('本実験の6会話を一括推定', tuple(main_labels)),
    }
    selected_source = next((key for key,value in sources.items() if value['path']==input_file), 'input')
    if selected_source == 'input':
        sources['input'] = dict(label='指定ファイル：'+input_file.name, path=input_file)
    prompt, rounds, pairs = build_prompt(logs, participants, step=step)
    smoothing = dict(methods=['MAVeRD'], gamma=estimator.GAMMA, history=estimator.MAX_HISTORY_SESSIONS, sma_window=3, ema_alpha=.3)
    reference_mode = 'full'
    (output / 'full_context_settings.json').write_text(json.dumps(dict(step=step, num_trials=num_trials, reference_mode=reference_mode, window_size=window_size, smoothing=dict(smoothing), reference='full conversation' if reference_mode=='full' else 'recent window', aggregation='mean after per-trial MAVeRD; any missing trial leaves aggregate missing'), indent=2), encoding='utf-8')
    state = dict(smoothing=dict(smoothing), smoothing_rows={}, reference_mode=reference_mode, window_size=window_size, source=selected_source, input=str(input_file), participants=participants, step=step, num_trials=num_trials, instructions=default_instructions(step), status='開始待ち', running=False, done=False, rows=[], maverd_rows=[], prompt=prompt, error=None)
    lock = threading.Lock()
    path = output / 'full_context_predictions.csv'

    def run(finalize=True):
        try:
            client, deployment = get_azure_chat_completion_client(cfg.llm, model_type='relation')
            if not client or not deployment:
                raise RuntimeError('Azure OpenAIクライアントを取得できません。')
            raw_trials, derived_trials = [], {name: [] for name in smoothing['methods']}
            prefix = 'Full-context' if reference_mode=='full' else 'Window'
            methods = [prefix+'-relative']+[prefix+'-'+name for name in smoothing['methods']]
            requests = [(None,prompt)] if reference_mode=='full' else window_requests(logs,participants,step,window_size,state['instructions'])
            trial_path = output / 'full_context_trial_predictions.csv'
            with trial_path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['Method','Episode','Round','Trial','Human_Turn','Pair','Prediction'])
                stream.flush()
                for trial in range(1, num_trials+1):
                    raw = []
                    for round_number, current_prompt in requests:
                        with lock:
                            state['status'] = f'APIの応答待ち…（試行{trial}/{num_trials}）'+(f' 区間{round_number}/{rounds}' if round_number else '')
                            state['prompt'] = current_prompt
                        params = build_chat_completion_params(model or deployment, [{'role':'user','content':current_prompt}], cfg.llm, temperature=cfg.llm.relation_temperature)
                        if round_number:
                            (output / f'window_prompt_round_{round_number}.txt').write_text(current_prompt,encoding='utf-8')
                        response = client.chat.completions.create(**params, timeout=120.0)
                        content = response.choices[0].message.content or ''
                        response_name = (f'window_response_trial_{trial}_round_{round_number}.txt' if round_number else ('full_context_response.txt' if num_trials==1 else f'full_context_response_trial_{trial}.txt'))
                        (output / response_name).write_text(content, encoding='utf-8')
                        if response.choices[0].finish_reason == 'length':
                            raise ValueError('応答が長さ上限で切れました。保存された応答を確認してください。')
                        values = parse_response(content, 1 if round_number else rounds, pairs)
                        if round_number:
                            values = [dict(row,round=round_number) for row in values]
                        raw.extend(values)
                    derived = {name: (compute_maverd(raw, logs, participants, step=step, gamma=smoothing['gamma'], max_history_sessions=smoothing['history']) if name=='MAVeRD' else compute_simple_smoothing(raw,name,window=smoothing['sma_window'],alpha=smoothing['ema_alpha'])) for name in smoothing['methods']}
                    raw_trials.append(raw)
                    for name, values in derived.items():
                        derived_trials[name].append(values)
                    for method, values in zip(methods,[raw]+list(derived.values())):
                        for row in values:
                            writer.writerow([method,input_file.stem,row['round'],trial,row['round']*step,row['pair'],row['value'] if row['value'] is not None else ''])
                    stream.flush()
            rows = average_trials(raw_trials)
            smoothing_rows = {name: average_trials(values) for name, values in derived_trials.items()}
            maverd_rows = smoothing_rows.get('MAVeRD', [])
            (output / 'full_context_maverd_metadata.json').write_text(json.dumps(dict(step=step, gamma=smoothing['gamma'], max_history_sessions=smoothing['history'], missing='leave score missing; advance utterance history without updating score'), ensure_ascii=False, indent=2), encoding='utf-8')
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['Method','Episode','Round','Human_Turn','Pair','Prediction','Num_Trials'])
                for method, values in zip(methods,[rows]+list(smoothing_rows.values())):
                    for row in values:
                        writer.writerow([method,input_file.stem,row['round'],row['round']*step,row['pair'],row['value'] if row['value'] is not None else '',num_trials])
            with lock:
                state['rows'] = rows
                state['maverd_rows'] = maverd_rows
                state['smoothing_rows'] = smoothing_rows
                state['status'] = f'完了：{rounds}区間・{num_trials}試行の平均（いずれかの試行が評価不能なら欠測）'
        except Exception as exc:
            with lock:
                state['error'] = format_azure_error(exc, cfg.llm)
                state['status'] = '推定失敗: ' + state['error']
        finally:
            if finalize:
                with lock:
                    state['running'], state['done'] = False, True

    def run_batch(jobs, batch_id):
        nonlocal logs, participants, pairs, input_file, prompt, rounds, output, path
        outcomes = []
        try:
            for index, job in enumerate(jobs):
                with lock:
                    if index:
                        previous = output
                        output = output.parent / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                        output.mkdir(parents=True, exist_ok=False)
                        if (previous/'metadata.json').exists():
                            shutil.copyfile(previous/'metadata.json',output/'metadata.json')
                    input_file, logs, participants, pairs = job['input'], job['logs'], job['participants'], job['pairs']
                    prompt, rounds = job['prompt'], job['rounds']
                    path = output/'full_context_predictions.csv'
                    metadata_path=output/'metadata.json'
                    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
                    metadata.update(input=str(input_file),input_sha256=job['sha256'])
                    metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
                    settings=dict(step=step,num_trials=num_trials,reference_mode=reference_mode,window_size=window_size,batch_id=batch_id,batch_sources=[item['source'] for item in jobs],smoothing=dict(smoothing))
                    (output/'full_context_settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
                    (output/'full_context_prompt.txt').write_text(prompt,encoding='utf-8')
                    (output/'full_context_instructions.txt').write_text(state['instructions'],encoding='utf-8')
                    state.update(input=str(input_file),participants=participants,prompt=prompt,rows=[],maverd_rows=[],smoothing_rows={},error=None,batch_current=job['source'],status=f"{index+1}/{len(jobs)} 会話目")
                run(finalize=False)
                outcomes.append(dict(source=job['source'],run_id=output.name,error=state['error']))
                with lock:
                    state['batch_results']=list(outcomes)
            with lock:
                failures=sum(bool(item['error']) for item in outcomes)
                state['error']='一部の会話で推定失敗。保存結果を確認してください。' if failures else None
                state['status']=f'一括推定完了（{len(jobs)-failures}/{len(jobs)}成功）。総合評価は「全試行と人評価の比較」で確認できます。'
        except Exception as exc:
            with lock:
                state['error']=format_azure_error(exc,cfg.llm)
                state['status']='一括推定失敗: '+state['error']
        finally:
            with lock:
                state['running'],state['done']=False,True

    @app.get('/full-context')
    def full_context_page():
        options = [dict(id=key, label=label) for key, (label, keys) in batches.items()
                   if all(source in sources for source in keys)]
        options.extend(dict(id=key, label=source['label']) for key, source in sources.items())
        return render_template('llm_only_viewer.html', input_file=str(input_file), step=step, window_size=0, num_trials=num_trials, participants=participants, full_context=True, gamma=estimator.GAMMA, max_history_sessions=estimator.MAX_HISTORY_SESSIONS, instructions=state['instructions'], sources=options, selected_source=state['source'], reference_mode=reference_mode, window_size_selected=window_size, window_instructions=default_window_instructions(), full_instructions=default_instructions(step))

    @app.get('/full-context/saved-prompts')
    def full_context_saved_prompts():
        from trial_comparison import build_comparisons, comparison_sources
        roots, ratings = comparison_sources(output.parent)
        catalog, runs = build_comparisons(roots, ratings, prompts_only=True)
        representatives = {}
        for run in reversed(runs):
            if run['prompt_id']:
                representatives[run['prompt_id']] = run
        numbered = []
        for entry in reversed(catalog):
            run = representatives[entry['id']]
            mode = 'full' if entry['family'] == '全文' else 'window'
            instructions = entry['instructions']
            if run['mode'].startswith(('全文・相対評価', '区間参照')):
                path = Path(run['path']) / 'full_context_instructions.txt'
                try:
                    instructions = path.read_text(encoding='utf-8').strip() or instructions
                except (OSError, ValueError):
                    instructions = re.split(r'\n\n【(?:出力・評価区間の指定|参照条件・出力指定)】', instructions, maxsplit=1)[0]
            numbered.append(dict(prompt_id=entry['id'], run=run['id'], mode=mode, instructions=instructions))
        def key(option):
            return option['mode'], re.sub(r'\d+(?=人間発話ごと)', '', option['instructions'])
        seen = {key(option) for option in numbered}
        extra = [option for option in saved_prompt_options(roots) if key(option) not in seen]
        return jsonify(prompts=numbered + extra)

    @app.get('/full-context/state')
    def full_context_state():
        with lock:
            return jsonify(state)

    @app.post('/full-context/start')
    def full_context_start():
        nonlocal prompt, output, path, step, num_trials, rounds, logs, participants, pairs, input_file, reference_mode, window_size
        body = request.get_json(silent=True)
        if body is not None and not isinstance(body, dict):
            return jsonify(error='入力形式が不正です。'), 400
        custom = (body or {}).get('instructions', state['instructions'])
        if not isinstance(custom, str) or not custom.strip():
            return jsonify(error='評価方針を入力してください。'), 400
        selected_step = (body or {}).get('step', step)
        selected_trials = (body or {}).get('num_trials', num_trials)
        if type(selected_step) is not int or selected_step < 1 or type(selected_trials) is not int or selected_trials < 1:
            return jsonify(error='評価間隔と試行回数は1以上の整数にしてください。'), 400
        selected_reference = (body or {}).get('reference_mode',reference_mode)
        selected_window = (body or {}).get('window_size',window_size)
        if selected_reference not in ('full','window') or type(selected_window) is not int or selected_window < 1:
            return jsonify(error='参照方式と参照発話数を確認してください。'), 400
        selected_smoothing = (body or {}).get('smoothing', smoothing)
        try:
            if not isinstance(selected_smoothing, dict):
                raise ValueError()
            names = selected_smoothing.get('methods', ['MAVeRD'])
            if not isinstance(names,list) or len(set(names))!=len(names) or any(n not in ('MAVeRD','SMA','EMA') for n in names):
                raise ValueError()
            selected_smoothing = dict(methods=names, gamma=float(selected_smoothing.get('gamma',.8)), history=selected_smoothing.get('history',3), sma_window=selected_smoothing.get('sma_window',3), ema_alpha=float(selected_smoothing.get('ema_alpha',.3)))
            if (not 0<=selected_smoothing['gamma']<=1 or not 0<selected_smoothing['ema_alpha']<=1 or any(type(selected_smoothing[k]) is not int or not 1<=selected_smoothing[k]<=100 for k in ('history','sma_window'))):
                raise ValueError()
        except (ValueError, TypeError):
            return jsonify(error='平滑化設定を確認してください。γは0〜1、EMAのαは0より大きく1以下、履歴数・SMA窓幅は1〜100の整数です。'),400
        source_id = (body or {}).get('source', state['source'])
        if not isinstance(source_id,str) or (source_id not in sources and source_id not in batches):
            return jsonify(error='選択された会話が見つかりません。'), 400
        with lock:
            if state['running']:
                return jsonify(error='実行中です。完了するまでお待ちください。'), 409
            if state['done'] and (body is None or 'instructions' not in body):
                return jsonify(error='新しい実行の評価方針を送信してください。'), 409
            if selected_step != step:
                custom = re.sub(r'\d+(?=人間発話ごと)', str(selected_step), custom)
            batch_jobs = []
            batch_sources = batches[source_id][1] if source_id in batches else ()
            if batch_sources:
                if any(key not in sources for key in batch_sources):
                    return jsonify(error='一括推定に必要な会話ファイルが見つかりません。'),400
                try:
                    for key in batch_sources:
                        source=sources[key]['path']
                        conversation=estimator.parse_conversation_file(source)
                        people=estimator.detect_participants(conversation)
                        if len(people)<2:
                            raise ValueError('2名以上の話者が必要です。')
                        assembled,n,pair_names=build_prompt(conversation,people,step=selected_step,instructions=custom)
                        if not n:
                            raise ValueError('評価区間に必要な発話数が足りません。')
                        if selected_reference=='window':
                            assembled=window_requests(conversation,people,selected_step,selected_window,custom)[0][1]
                        batch_jobs.append(dict(source=key,input=source,logs=conversation,participants=people,prompt=assembled,rounds=n,pairs=pair_names,sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
                except (OSError,ValueError) as exc:
                    return jsonify(error=str(exc)),400
            next_input = sources[batch_sources[0] if batch_sources else source_id]['path']
            try:
                next_logs = estimator.parse_conversation_file(next_input)
                next_participants = estimator.detect_participants(next_logs)
                if len(next_participants) < 2:
                    return jsonify(error='会話に2名以上の話者が必要です。'), 400
                next_prompt, next_rounds, next_pairs = build_prompt(next_logs, next_participants, step=selected_step, instructions=custom)
                if selected_reference=='window' and next_rounds:
                    next_prompt = window_requests(next_logs,next_participants,selected_step,selected_window,custom)[0][1]
                input_sha256 = hashlib.sha256(next_input.read_bytes()).hexdigest()
            except (OSError, ValueError) as exc:
                return jsonify(error=f'会話を読み込めません: {exc}'), 400
            if not next_rounds:
                return jsonify(error=f'{selected_step}人間発話以上の会話が必要です。'), 400
            if state['done'] or next_input != input_file:
                previous = output
                output = output.parent / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                output.mkdir(parents=True, exist_ok=False)
                for filename in ['metadata.json', 'window_prompt_template.txt', 'full_context_settings.json']:
                    if (previous / filename).exists():
                        shutil.copyfile(previous / filename, output / filename)
                path = output / 'full_context_predictions.csv'
            input_file, logs, participants, pairs = next_input, next_logs, next_participants, next_pairs
            metadata_path = output / 'metadata.json'
            metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
            metadata.update(input=str(input_file), input_sha256=input_sha256)
            metadata_path.write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
            reference_mode, window_size = selected_reference, selected_window
            smoothing.clear()
            smoothing.update(selected_smoothing)
            step, num_trials, rounds, prompt = selected_step, selected_trials, next_rounds, next_prompt
            (output / 'full_context_settings.json').write_text(json.dumps(dict(step=step, num_trials=num_trials, reference_mode=reference_mode, window_size=window_size, smoothing=dict(smoothing), reference='full conversation' if reference_mode=='full' else 'recent window', aggregation='mean after per-trial MAVeRD; any missing trial leaves aggregate missing'), indent=2), encoding='utf-8')
            (output / 'full_context_instructions.txt').write_text(custom.strip(), encoding='utf-8')
            (output / 'full_context_prompt.txt').write_text(prompt, encoding='utf-8')
            state.update(batch_id=None,batch_current=None,batch_results=[],reference_mode=reference_mode, window_size=window_size, source=source_id, input=str(input_file), participants=participants, step=step, num_trials=num_trials, instructions=custom.strip(), prompt=prompt, rows=[], maverd_rows=[], smoothing_rows={}, smoothing=dict(smoothing), error=None, done=False)
            state['running'], state['status'] = True, '全文を評価中…（全区間がそろうと表示します）'
            if batch_jobs:
                state['batch_id']='batch_'+output.name
                state['status']=f'{len(batch_jobs)}会話の推定を開始します…'
        if batch_jobs:
            threading.Thread(target=run_batch,args=(batch_jobs,state['batch_id']),daemon=True).start()
        else:
            threading.Thread(target=run, daemon=True).start()
        return jsonify(ok=True)

    @app.get('/full-context/download')
    def full_context_download():
        with lock:
            if not state['done'] or not path.exists():
                return jsonify(error='取得完了後にダウンロードできます。'), 409
        return send_file(path.resolve(), as_attachment=True, download_name=path.name)
