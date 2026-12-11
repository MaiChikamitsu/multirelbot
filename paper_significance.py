"""Paired t tests following the thesis evaluation-point and Fisher-z procedure."""
import html
import math
import statistics as st
from collections import defaultdict

from analyze_relations import corr
from comparison_methods import COMPARISON_METHODS
from method_significance import BASELINES, GROUP_NAMES, TOLERANCE, holm_adjust


def beta_fraction(first, second, value):
    tiny = 1e-300
    combined = first+second
    forward = 1.0
    backward = 1-combined*value/(first+1)
    if abs(backward)<tiny:
        backward=tiny
    backward=1/backward
    result=backward
    for iteration in range(1,301):
        twice=2*iteration
        for coefficient in [iteration*(second-iteration)*value/((first-1+twice)*(first+twice)),
                            -(first+iteration)*(combined+iteration)*value/((first+twice)*(first+1+twice))]:
            backward=1+coefficient*backward
            forward=1+coefficient/forward
            if abs(backward)<tiny:
                backward=tiny
            if abs(forward)<tiny:
                forward=tiny
            backward=1/backward
            multiplier=backward*forward
            result*=multiplier
        if abs(multiplier-1)<3e-14:
            return result
    raise ArithmeticError('Incomplete beta fraction did not converge')


def t_probability(statistic, degrees):
    value=degrees/(degrees+statistic*statistic)
    if value>=1:
        return 1.0
    if value<=0:
        return 0.0
    first,second=degrees/2,.5
    factor=math.exp(math.lgamma(first+second)-math.lgamma(first)-math.lgamma(second)
                    +first*math.log(value)+second*math.log1p(-value))
    if value<(first+1)/(first+second+2):
        probability=factor*beta_fraction(first,second,value)/first
    else:
        probability=1-factor*beta_fraction(second,first,1-value)/second
    return max(0.0,min(1.0,probability))


def paired_test(differences):
    count=len(differences)
    average=st.mean(differences) if count else None
    deviation=st.stdev(differences) if count>1 else None
    result=dict(n=count,df=count-1 if count else None,difference=average,sd_difference=deviation,
                t=None,p_raw=None,dz=None,status='insufficient_pairs')
    if count<2:
        return result
    if deviation==0:
        result['status']='zero_variance_difference'
        return result
    statistic=average/(deviation/math.sqrt(count))
    result.update(t=statistic,p_raw=t_probability(statistic,count-1),dz=average/deviation,status='ok')
    return result


def compare_paper(points,config):
    selection=[]
    selected={}
    for setting in config['experiments']:
        if not setting.get('enabled',True):
            continue
        experiment=setting['id']
        available={row['run'] for row in points if row['experiment']==experiment}
        run=setting.get('aggregate_run')
        if run is None and len(available)==1:
            run=next(iter(available))
        accepted=run in available
        selection.append(dict(experiment=experiment,run=run or '',status='selected' if accepted else 'missing_or_ambiguous_run'))
        if accepted:
            selected[experiment]=(run,setting.get('condition_id','unspecified'))
    series=defaultdict(dict)
    for row in points:
        chosen=selected.get(row['experiment'])
        if chosen is None or chosen[0]!=row['run'] or row['method'] not in COMPARISON_METHODS:
            continue
        values=series[chosen[1],row['experiment'],row['group'],row['method']]
        key=(row['pair'],row['index'])
        if key in values:
            raise ValueError(f'Duplicate paper test point: {key}')
        values[key]=row
    errors=[]
    correlations=[]
    for condition,experiment,group in sorted({key[:3] for key in series}):
        methods={method:series.get((condition,experiment,group,method),{}) for method in COMPARISON_METHODS}
        common=sorted(set.intersection(*(set(values) for values in methods.values())))
        for key in common:
            targets=[methods[method][key]['human'] for method in COMPARISON_METHODS]
            if max(targets)-min(targets)>TOLERANCE:
                raise ValueError('Human targets differ between methods')
        for baseline in BASELINES:
            for pair,index in common:
                old=methods[baseline][pair,index]
                new=methods['MAVeRD'][pair,index]
                old_error=abs(old['prediction']-old['human'])
                new_error=abs(new['prediction']-new['human'])
                errors.append(dict(condition=condition,experiment=experiment,group=group,baseline=baseline,
                    pair=pair,index=index,baseline_error=old_error,method_error=new_error,difference=old_error-new_error))
            for pair in sorted({key[0] for key in common}):
                indices=[key for key in common if key[0]==pair]
                human=[methods[baseline][key]['human'] for key in indices]
                old_r=corr(human,[methods[baseline][key]['prediction'] for key in indices])
                new_r=corr(human,[methods['MAVeRD'][key]['prediction'] for key in indices])
                status='ok'
                if len(indices)<4:
                    status='fewer_than_four_timepoints'
                elif old_r is None or new_r is None:
                    status='undefined_correlation'
                elif abs(old_r)>=1 or abs(new_r)>=1:
                    status='infinite_fisher_z'
                old_z=math.atanh(old_r) if status=='ok' else None
                new_z=math.atanh(new_r) if status=='ok' else None
                correlations.append(dict(condition=condition,experiment=experiment,group=group,baseline=baseline,
                    pair=pair,n_points=len(indices),baseline_r=old_r,method_r=new_r,baseline_z=old_z,
                    method_z=new_z,difference=new_z-old_z if status=='ok' else None,status=status))
    results=[]
    keys=sorted({(row['condition'],row['group'],row['baseline']) for row in errors})
    for condition,group,baseline in keys:
        for metric,records,unit in [('mae',errors,'pair_by_timepoint'),('pearson_fisher_z',correlations,'conversation_by_pair')]:
            rows=[row for row in records if (row['condition'],row['group'],row['baseline'])==(condition,group,baseline)]
            valid=[row for row in rows if row['difference'] is not None]
            test=paired_test([row['difference'] for row in valid])
            left_key,right_key=('baseline_error','method_error') if metric=='mae' else ('baseline_r','method_r')
            results.append(dict(condition=condition,group=group,baseline=baseline,method='MAVeRD',metric=metric,
                unit=unit,baseline_mean=st.mean(row[left_key] for row in valid) if valid else None,
                method_mean=st.mean(row[right_key] for row in valid) if valid else None,
                n_excluded=len(rows)-len(valid),test='two-sided paired t-test',p_holm=None,**test))
    for row,adjusted in zip(results,holm_adjust([row['p_raw'] for row in results])):
        row['p_holm']=adjusted
    return results,errors,correlations,selection


def render_paper(out,results):
    def value(number):
        if number is None:
            return '—'
        return f'{number:.3g}' if abs(number)<.001 and number!=0 else f'{number:.4f}'
    parts=['<!doctype html><html lang="ja"><meta charset="utf-8"><title>論文と同じ方法での有意差検定</title>',
        '<style>body{font:16px system-ui;max-width:1150px;margin:30px auto;padding:0 18px;color:#182335}p{line-height:1.7}table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}th,td{border:1px solid #dce2ea;padding:12px;white-space:nowrap}th{background:#eef2f7}.scroll{overflow-x:auto}.notice{background:#fff7ed;padding:14px;border-radius:8px}h2{margin-top:32px}details{margin:24px 0}summary{cursor:pointer;font-weight:bold}.improved{background:#ecfdf5;color:#166534;font-weight:bold}.worse{background:#fff1f2;color:#9f1239;font-weight:bold}.neutral{color:#64748b}</style>',
        '<p><a href="correlation_report.html">散布図・相関・MAEへ</a> ／ <a href="report.html">分析一覧へ</a></p>',
        '<h1>MAVeRDは他の手法より良い？</h1>',
        '<p>論文と同じ方法で比較した結果です。<b>p&lt;0.05を「有意差あり」</b>と判定しています（補正前）。緑の行はMAVeRDの有意な改善です。</p>']
    conditions=sorted({row['condition'] for row in results})
    for metric,title in [('mae','① 点数のずれ：MAEは小さいほど良い'),('pearson_fisher_z','② 評価の動き：相関は高いほど同じ傾向')]:
        parts.append('<h2>'+title+'</h2>')
        for condition in conditions:
            if len(conditions)>1:
                parts.append('<h3>'+html.escape(condition)+'</h3>')
            mean_label='MAE' if metric=='mae' else '平均相関 r'
            parts.append('<div class="scroll"><table><tr><th>人の評価</th><th>比較相手</th><th>比較相手の'+mean_label+'</th><th>MAVeRDの'+mean_label+'</th><th>p値（補正前）</th><th>MAVeRDの結果</th></tr>')
            selected=[row for row in results if (row['metric'],row['condition'])==(metric,condition)]
            for row in sorted(selected,key=lambda row:(list(GROUP_NAMES).index(row['group']),BASELINES.index(row['baseline']))):
                decision='算出不可'
                style='neutral'
                if row['p_raw'] is not None:
                    if row['p_raw']<.05:
                        decision='有意に改善' if row['difference']>0 else '有意に悪化'
                        style='improved' if row['difference']>0 else 'worse'
                    else:
                        decision='有意差なし'
                probability='—' if row['p_raw'] is None else '<0.001' if row['p_raw']<.001 else value(row['p_raw'])
                if row['p_raw'] is not None and row['p_raw']<.05 and probability=='0.0500':
                    probability=f'{row["p_raw"]:.8g}'
                cells=[GROUP_NAMES[row['group']],row['baseline'],value(row['baseline_mean']),
                       value(row['method_mean']),probability,decision]
                parts.append('<tr class="'+style+'">'+''.join('<td>'+html.escape(cell)+'</td>' for cell in cells)+'</tr>')
            parts.append('</table></div>')
    parts.append('<p>「有意差なし」は同じ性能・効果なしの証明ではありません。同じ会話内の依存性などの制約があるため、未知の会話への有効性まで断定する結果ではありません。</p>')
    parts.append('<details><summary>補足：多重比較を補正した結果を見る</summary><p>下表はHolm法で複数の検定をまとめて補正した追加解析です。論文と同じ判定は上の補正前p値です。</p><div class="scroll"><table><tr><th>人の評価</th><th>比較相手</th><th>対象</th><th>補正後p値</th><th>補正後の結果</th></tr>')
    for row in results:
        probability=row['p_holm']
        decision='算出不可' if probability is None else ('有意に改善' if row['difference']>0 else '有意に悪化') if probability<.05 else '有意差なし'
        cells=[GROUP_NAMES[row['group']],row['baseline'],'MAE' if row['metric']=='mae' else '相関',value(probability),decision]
        parts.append('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in cells)+'</tr>')
    parts.append('</table></div></details><details><summary>補足：検定方法・t値・自由度・効果量などの詳細</summary><p>参照：小野寺氏の修士論文、本文25ページ・4.3.1節。3手法共通の評価点を使用します。MAEは「会話×ペア×時点」の絶対誤差に対する両側の対応のあるt検定。相関は会話×ペアごとのrをFisherのz変換して同じ検定を行います。Holm補正は算出可能な12検定全体を1つの検定群として行います。</p>')
    for metric,title in [('mae','絶対誤差の検定詳細'),('pearson_fisher_z','相関の検定詳細')]:
        parts.append('<h3>'+title+'</h3><div class="scroll"><table><tr><th>条件</th><th>人の評価</th><th>比較相手</th><th>改善差</th><th>N</th><th>除外数</th><th>t</th><th>自由度</th><th>p値</th><th>効果量 dz</th><th>算出状態</th></tr>')
        for row in results:
            if row['metric']!=metric:
                continue
            cells=[row['condition'],GROUP_NAMES[row['group']],row['baseline'],value(row['difference']),
                   str(row['n']),str(row['n_excluded']),value(row['t']),str(row['df']),value(row['p_raw']),value(row['dz']),row['status']]
            parts.append('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in cells)+'</tr>')
        parts.append('</table></div>')
    parts.extend(['<p>誤差の改善差＝比較手法の絶対誤差−MAVeRDの絶対誤差。相関の改善差＝MAVeRDのFisher z−比較手法のFisher zです。いずれも正が改善方向。相関表の平均は元のrの算術平均で、検定自体にはzを使います。dzは対応差の平均÷対応差の標準偏差です。差の分散が0の場合や対応数不足は検定を算出不可とします。</p>',
        '<p>CSV：<a href="method_significance.csv">論文方式の検定結果</a> ／ <a href="method_absolute_error_pairs.csv">評価点ごとの対応誤差</a> ／ <a href="method_fisher_z_pairs.csv">会話・ペア別の相関とz</a> ／ <a href="method_paper_selection.csv">採用run</a></p>',
        '<p>同じ会話内の時点・ペアの依存性、反復評価やEMAの系列依存、少数会話という制約が残ります。論文と同じ集計方法ですが、同じデータ・パラメータでの再現実験ではありません。</p>',
        '<p>計算法の参照：<a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html">対応のあるt検定</a> ／ <a href="https://stat.ethz.ch/R-manual/R-devel/RHOME/library/stats/html/TDist.html">t分布の累積確率</a></p></details>',
        '<details><summary>補足：以前の別方式（会話単位の符号検定）</summary><p>こちらは論文方式とは別の解析です。以前表示していたp＝0.5〜1.0はこの方式の値です。</p><a href="method_significance_reference.html">会話単位の参考解析を見る</a></details></html>'])
    (out/'method_significance.html').write_text(''.join(parts),encoding='utf-8')


def build_report(out,points,config,write_csv):
    results,errors,correlations,selection=compare_paper(points,config)
    write_csv(out/'method_significance.csv',results)
    write_csv(out/'method_absolute_error_pairs.csv',errors)
    write_csv(out/'method_fisher_z_pairs.csv',correlations)
    write_csv(out/'method_paper_selection.csv',selection)
    render_paper(out,results)
    return results
