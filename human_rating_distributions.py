"""Show original human ratings as dots and paired group means as scatter plots."""
import html
import statistics as st
from collections import Counter, defaultdict
from itertools import combinations

from human_group_analysis import GROUPS


def raw_ratings(humans, observers):
    result = [dict(experiment=row['experiment'],pair=row['pair'],index=int(row['index']),
                   group='experiment',respondent=row['respondent'],value=float(row['human'])) for row in humans]
    for row in observers:
        group = {'文字版':'text','動画版':'video'}.get(row['label'])
        if group:
            result.append(dict(experiment=row['experiment'],pair=row['pair'],index=int(row['index']),
                               group=group,respondent=row['respondent'],value=float(row['human'])))
    return result


def dot_distribution(records):
    y = lambda value: 60+(1-value)*210
    frequencies = Counter((row['group'],row['value']) for row in records)
    spacing = min(5,195/max(1,max(frequencies.values(),default=1)-1))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 580" role="img" aria-label="3グループの個々の回答値と分布"><rect width="1100" height="580" fill="white"/>']
    for value in [-1,-.5,0,.5,1]:
        parts.append(f'<path d="M90 {y(value):.2f} H1040" stroke="#e2e8f0"/><text x="75" y="{y(value)+5:.2f}" text-anchor="end" font-size="16">{value:g}</text>')
    parts.append('<text transform="translate(25 270) rotate(-90)" text-anchor="middle" font-size="18">実際の回答値</text>')
    for position,(group,(name,color)) in enumerate(GROUPS.items()):
        center = 250+position*300
        selected = [row for row in records if row['group']==group]
        ties = defaultdict(list)
        for row in selected:
            ties[row['value']].append(row)
        for value,rows in sorted(ties.items()):
            ordered = sorted(rows,key=lambda row:(row['experiment'],row['respondent'],row['pair'],row['index']))
            spread = (len(ordered)-1)*spacing
            for index,row in enumerate(ordered):
                horizontal = center+(index/max(1,len(ordered)-1)-.5)*spread
                title = f'{name}／{row["experiment"]}／回答者ID {row["respondent"]}／{row["pair"]}／評定番号 {row["index"]}：{value:g}'
                parts.append(f'<circle class="raw-answer" data-value="{value}" cx="{horizontal:.2f}" cy="{y(value):.2f}" r="2.8" fill="{color}" fill-opacity="0.5"><title>{html.escape(title)}</title></circle>')
        if selected:
            values = sorted(row['value'] for row in selected)
            if len(values)>1:
                first,_,third = st.quantiles(values,n=4,method='inclusive')
            else:
                first=third=values[0]
            median = st.median(values)
            side = center+116
            parts.append(f'<path d="M{side} {y(min(values)):.2f} V{y(max(values)):.2f}" stroke="#475569"/>')
            parts.append(f'<rect x="{side-12}" y="{y(third):.2f}" width="24" height="{y(first)-y(third):.2f}" fill="white" fill-opacity="0.65" stroke="#111827"/>')
            parts.append(f'<path d="M{side-16} {y(median):.2f} H{side+16}" stroke="#111827" stroke-width="3"/>')
        parts.append(f'<text x="{center}" y="520" text-anchor="middle" font-size="20" fill="{color}">{name}</text><text x="{center}" y="550" text-anchor="middle" font-size="16">回答 {len(selected)} 点</text>')
    parts.append('</svg>')
    return ''.join(parts)


def mean_scatter(points, first, second, correlation, ranks):
    lookup = defaultdict(dict)
    for point in points:
        lookup[point['group']][point['experiment'],point['pair'],point['index']] = point['mean']
    keys = sorted(lookup[first].keys() & lookup[second].keys())
    xs,ys = [lookup[first][key] for key in keys],[lookup[second][key] for key in keys]
    x = lambda value: 75+(value+1)*150
    y = lambda value: 45+(1-value)*150
    first_name,second_name = GROUPS[first][0],GROUPS[second][0]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 450 455" role="img" aria-label="'+first_name+'と'+second_name+'の平均評定の散布図"><rect width="450" height="455" fill="white"/>',
             '<text x="225" y="24" text-anchor="middle" font-size="17">'+first_name+' × '+second_name+'</text>']
    for value in [-1,-.5,0,.5,1]:
        parts.append(f'<path d="M{x(value):.2f} 45 V345 M75 {y(value):.2f} H375" stroke="#e2e8f0"/><text x="{x(value):.2f}" y="365" text-anchor="middle" font-size="13">{value:g}</text><text x="64" y="{y(value)+5:.2f}" text-anchor="end" font-size="13">{value:g}</text>')
    parts.append('<path d="M75 345 L375 45" stroke="#64748b" stroke-width="2"/>')
    for key,left,right in zip(keys,xs,ys):
        title=f'{key[0]}／{key[1]}／評定番号 {key[2]}：{first_name} {left:.3f}、{second_name} {right:.3f}'
        parts.append(f'<circle class="human-mean-point" data-first="{left}" data-second="{right}" cx="{x(left):.2f}" cy="{y(right):.2f}" r="3.5" fill="#7c3aed" fill-opacity="0.5"><title>{html.escape(title)}</title></circle>')
    pearson,spearman = correlation(xs,ys),correlation(ranks(xs),ranks(ys))
    r='—' if pearson is None else f'{pearson:+.3f}'
    rho='—' if spearman is None else f'{spearman:+.3f}'
    mae=st.mean(abs(left-right) for left,right in zip(xs,ys)) if keys else None
    error='—' if mae is None else f'{mae:.3f}'
    parts.append(f'<text x="225" y="389" text-anchor="middle" font-size="15">{first_name}の平均評定</text><text transform="translate(20 195) rotate(-90)" text-anchor="middle" font-size="15">{second_name}の平均評定</text><text x="225" y="417" text-anchor="middle" font-size="14">n={len(keys)}　ピアソン r={r}　スピアマン ρ={rho}</text><text x="225" y="443" text-anchor="middle" font-size="14">平均評定同士のMAE={error}</text></svg>')
    return ''.join(parts)


def render_distribution_page(out, humans, observers, points, correlation, ranks, write_csv):
    records=raw_ratings(humans,observers)
    write_csv(out/'human_rating_raw_points.csv',records)
    parts=['<!doctype html><html lang="ja"><meta charset="utf-8"><title>人の回答を一つずつ見る</title>',
        '<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:0 18px;color:#182335}p{line-height:1.7}svg{width:100%;height:auto}.means-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.means-card{border:1px solid #dce2ea;border-radius:10px;padding:8px}details{margin:25px 0}h2{margin-top:40px}@media(max-width:1000px){.means-grid{grid-template-columns:1fr}}</style>',
        '<p><a href="human_group_report.html">グループ比較の分析へ</a> ／ <a href="report.html">分析ファイル一覧へ</a> ／ <a href="human_rating_raw_points.csv">個々の回答CSV</a></p><h1>文字版・動画版・実験参加者版の回答を一つずつ見る</h1>',
        '<p><b>上の図は「回答1つ＝点1つ」です。</b>縦の位置が実際の回答値で、点が上に集まるほど高めの評価、上下に広がるほど分布が広いことを表します。同じ値の点は横にずらしています。横のずれに数値的な意味はありません。</p>',
        '<p>緑：文字版、赤：動画版、青：実験参加者版。右側の細い箱は中央50%の範囲、黒い横線は中央値、縦線は最小〜最大です。点にカーソルを合わせると会話・回答者ID・ペア・評定番号・元の値が出ます。点は重なる場合があります。</p>',
        '<p>回答者数や会話の長さが違うため、点の多さだけでばらつきの大きさを判断しないでください。全個人・全時点を含む分布なので、個人差と時間変化の両方が混ざります。</p>']
    datasets=[(None,'AI＋無人島まとめ')]+[(experiment,{'ai_nashi':'AI・縛りなし','muzintou_ari':'無人島・縛りあり'}.get(experiment,experiment)) for experiment in sorted({row['experiment'] for row in records})]
    for experiment,title in datasets:
        selected=[row for row in records if experiment is None or row['experiment']==experiment]
        means=[row for row in points if experiment is None or row['experiment']==experiment]
        if experiment is not None:
            parts.append('<details><summary>'+html.escape(title)+'だけを見る</summary>')
        parts.append('<h2>'+html.escape(title)+'</h2><h3>① 個々の回答値と分布</h3>'+dot_distribution(selected))
        parts.append('<h3>② 同じ場面の評価は、グループ間でどれくらい違う？</h3><p>こちらは1点が同じ会話・ペア・評定番号の<b>グループ平均</b>です。個人同士を無理に対応付けていません。斜線に近いほど点数が一致し、斜線から離れるほど差があります。上に外れると縦軸のグループの評価が高く、下に外れると横軸のグループの評価が高いことを表します。</p><div class="means-grid">')
        for first,second in combinations(GROUPS,2):
            parts.append('<article class="means-card">'+mean_scatter(means,first,second,correlation,ranks)+'</article>')
        parts.append('</div>')
        if experiment is not None:
            parts.append('</details>')
    parts.append('<p>合算図では会話・ペアを区別して対応点を結合しています。会話ごとの点数を等しく調整していないので、長い会話ほど影響が大きくなります。相関の有意差や提示形式の因果効果を判定する図ではありません。</p></html>')
    (out/'human_rating_distribution.html').write_text(''.join(parts),encoding='utf-8')
