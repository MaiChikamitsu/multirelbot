"""Exploratory conversation-level paired MAE comparisons, not turn-level tests."""
import html
import math
import statistics as st
from collections import defaultdict

from comparison_methods import COMPARISON_METHODS

GROUP_NAMES = {'text':'文字版','video':'動画版','experiment':'実験参加者版'}
BASELINES = ('LLM-only','LLM + SMA')
TOLERANCE = 1e-12


def exact_sign_test(differences):
    positive = sum(value>TOLERANCE for value in differences)
    negative = sum(value < -TOLERANCE for value in differences)
    total = positive+negative
    if not total:
        return None,positive,negative
    tail = sum(math.comb(total,index) for index in range(min(positive,negative)+1))
    return min(1.0,2*tail/2**total),positive,negative


def holm_adjust(values):
    result = [None]*len(values)
    ordered = sorted((value,index) for index,value in enumerate(values) if value is not None)
    previous = 0
    for rank,(value,index) in enumerate(ordered):
        previous = max(previous,min(1.0,(len(ordered)-rank)*value))
        result[index] = previous
    return result


def compare_methods(points,config):
    selected = {}
    selection = []
    for setting in config['experiments']:
        if not setting.get('enabled',True):
            continue
        experiment = setting['id']
        available = {point['run'] for point in points if point['experiment']==experiment}
        chosen = setting.get('aggregate_run')
        if chosen is None and len(available)==1:
            chosen = next(iter(available))
        accepted = chosen in available
        selection.append(dict(experiment=experiment,run=chosen or '',
                              condition=setting.get('condition_id','unspecified'),
                              status='selected' if accepted else 'missing_or_ambiguous_run'))
        if accepted:
            selected[experiment] = (chosen,setting.get('condition_id','unspecified'))
    grouped = defaultdict(dict)
    for point in points:
        chosen = selected.get(point['experiment'])
        if not chosen or point['run']!=chosen[0] or point['method'] not in COMPARISON_METHODS:
            continue
        series = grouped[chosen[1],point['experiment'],point['group'],point['method']]
        key = (point['pair'],point['index'])
        if key in series:
            raise ValueError(f'Duplicate significance point: {point["experiment"]} {point["method"]} {key}')
        series[key] = point
    conversation_metrics = []
    for condition,experiment,group in sorted({key[:3] for key in grouped}):
        series = {method:grouped.get((condition,experiment,group,method),{}) for method in COMPARISON_METHODS}
        common = set.intersection(*(set(values) for values in series.values()))
        if not common:
            continue
        for key in common:
            humans = [series[method][key]['human'] for method in COMPARISON_METHODS]
            if max(humans)-min(humans)>TOLERANCE:
                raise ValueError('Methods must use identical human targets')
        for method in COMPARISON_METHODS:
            values = [series[method][key] for key in sorted(common)]
            conversation_metrics.append(dict(condition=condition,experiment=experiment,group=group,
                run=selected[experiment][0],method=method,n_points=len(common),
                mae=st.mean(abs(point['prediction']-point['human']) for point in values)))
    comparisons = []
    for condition,group in sorted({(row['condition'],row['group']) for row in conversation_metrics}):
        values = {(row['experiment'],row['method']):row for row in conversation_metrics
                  if (row['condition'],row['group'])==(condition,group)}
        experiments = sorted({key[0] for key in values})
        for baseline in BASELINES:
            left = [values[experiment,baseline]['mae'] for experiment in experiments]
            right = [values[experiment,'MAVeRD']['mae'] for experiment in experiments]
            differences = [old-new for old,new in zip(left,right)]
            pvalue,wins,losses = exact_sign_test(differences)
            comparisons.append(dict(condition=condition,group=group,baseline=baseline,method='MAVeRD',
                measure='level_mae',target='group_mean',unit='conversation',n_conversations=len(experiments),
                n_nonzero=wins+losses,n_ties=len(experiments)-wins-losses,wins=wins,losses=losses,
                baseline_mae=st.mean(left),method_mae=st.mean(right),mae_reduction=st.mean(differences),
                p_raw=pvalue,p_holm=None,test='two-sided exact paired sign test',
                status='exploratory_only',experiments=';'.join(experiments)))
    adjusted = holm_adjust([row['p_raw'] for row in comparisons])
    for row,value in zip(comparisons,adjusted):
        row['p_holm'] = value
    return comparisons,conversation_metrics,selection


def render_report(out, comparisons, conversation_metrics, selection):
    def value(number):
        return '—' if number is None else f'{number:.4f}'
    parts = ['<!doctype html><html lang="ja"><meta charset="utf-8"><title>3手法のMAE比較と参考検定</title>',
        '<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 18px;color:#182335}p{line-height:1.8}table{border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{border:1px solid #dce2ea;padding:10px;white-space:nowrap}th{background:#eef2f7}.scroll{overflow-x:auto}.notice{background:#fff7ed;border:1px solid #fdba74;padding:18px;border-radius:8px}h2{margin-top:32px}</style>',
        '<p><a href="correlation_report.html">散布図・相関・MAEの比較へ</a> ／ <a href="report.html">分析ファイル一覧へ</a></p>',
        '<h1>MAVeRDの推定精度は他の2手法より改善したか？</h1>',
        '<p>人の平均評価を基準に、同じ会話・ペア・評定番号で3手法の絶対誤差を計算します。そのうえで、MAVeRDとLLM-only、MAVeRDとLLM + SMAのMAEを比較します。人の評価値とシステム値の平均が等しいかを検定する分析ではありません。</p>',
        '<div class="notice"><b>現在のp値は参考値です。独立性を保証した有効性の検証ではありません。</b><p>AIと無人島の2会話しかなく、多数の発話を独立した標本として数えていません。同じ外部評価者が両会話を評価しているため、会話間の独立性も保証されません。下のp値は「会話間の改善方向を独立に扱える」という追加仮定の下での探索的な値です。</p><p>両側の正確符号検定では、有効な会話が2本なら、2本とも改善しても最小p値は0.5です。したがって、今のデータからp&lt;0.05で一般的な優位性を示すことはできません。pが大きいことは「効果がない」「同じ性能」の証明でもありません。</p></div>',
        '<h2>何を検定しているか</h2><p>会話ごとに3ペアを含む共通評価点のMAEを計算し、差＝比較手法のMAE−MAVeRDのMAEとします。正ならMAVeRDの改善、負なら悪化です。参考検定は、その差が正／負になる確率が同じという帰無仮説に対する両側の正確符号検定です。差の大きさや平均差そのものを検定する手法ではありません。</p>',
        '<p>MAEは会話を等重みで平均しています。先頭の合算散布図・MAEは全評価点を等重みとしているため、値が異なる場合があります。検定は評定値のMAEを主対象とし、変化量・相関係数の有意差・介入による対話改善効果はこの検定の対象ではありません。</p>',
        '<h2>改善量と参考p値</h2><p>全条件・3回答グループ×2比較の算出可能な検定を1つの検定群としてHolm法で補正します。評価点の重複を避け、設定済みの採用runのみ使用します。相関の対ゼロ検定のp値を手法間の性能差のp値として扱いません。</p>',
        '<div class="scroll"><table><tr><th>条件</th><th>人の評価</th><th>比較手法</th><th>会話数</th><th>比較手法MAE</th><th>MAVeRD MAE</th><th>改善量（＋で改善）</th><th>改善／悪化／同点の会話数</th><th>参考p値</th><th>Holm補正p値</th></tr>']
    for row in comparisons:
        cells = [row['condition'],GROUP_NAMES[row['group']],row['baseline'],str(row['n_conversations']),
                 value(row['baseline_mae']),value(row['method_mae']),value(row['mae_reduction']),
                 f'{row["wins"]}／{row["losses"]}／{row["n_ties"]}',value(row['p_raw']),value(row['p_holm'])]
        parts.append('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in cells)+'</tr>')
    parts.append('</table></div><h2>会話別の結果（同じ評価点で比較）</h2><div class="scroll"><table><tr><th>会話</th><th>回答グループ</th><th>手法</th><th>共通評価点数</th><th>MAE</th><th>採用run</th></tr>')
    for row in conversation_metrics:
        cells = [row['experiment'],GROUP_NAMES[row['group']],row['method'],str(row['n_points']),value(row['mae']),row['run']]
        parts.append('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in cells)+'</tr>')
    parts.extend(['</table></div><h2>次に必要なこと</h2><p>主に証明したい対象（新しい会話への一般化か、この2会話を評価する人への一般化か）を指導教員と確認してください。新しい会話への有効性には、独立した会話・グループを増やす設計が必要です。単なるLLMの再実行や発話数の追加を、独立した会話の追加とは数えません。評価者を単位にした分析を採用する場合は、同じ人の繰り返し評価と実験参加者3人の共有会話を考慮した別の解析設計が必要です。</p>',
        '<p>CSV：<a href="method_significance_reference.csv">改善量・参考検定</a> ／ <a href="method_mae_by_conversation.csv">会話別MAE</a> ／ <a href="method_test_selection.csv">採用runの確認</a></p>',
        '<p>方法の参照：<a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html">正確二項検定</a> ／ <a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.wilcoxon.html">対応差の独立性について</a> ／ <a href="https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html">多重比較補正</a></p></html>'])
    (out/'method_significance_reference.html').write_text(''.join(parts),encoding='utf-8')


def build_report(out, points, config, write_csv):
    comparisons,conversation_metrics,selection = compare_methods(points,config)
    write_csv(out/'method_significance_reference.csv',comparisons)
    write_csv(out/'method_mae_by_conversation.csv',conversation_metrics)
    write_csv(out/'method_test_selection.csv',selection)
    render_report(out,comparisons,conversation_metrics,selection)
    return comparisons
