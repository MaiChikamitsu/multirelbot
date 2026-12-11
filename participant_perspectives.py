"""Compare participant perspectives on the same pair and rating time."""
import argparse
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, quantiles, stdev

from flask import Flask, render_template

from analyze_relations import corr
from relation_dynamics_analysis import analyze_dynamics
from relation_alert_analysis import analyze_alerts
from sustained_relation_changes import analyze_sustained_changes
from trial_comparison import MAIN_EXPERIMENTS, PAIRS, canonical_pair, rating_interval

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'estimation_accuracy/questionnaire_analysis_november/human_ratings.csv'
REPORT = DATA.with_name('participant_perspectives.html')
P25_RUNS = (
    '20261205_223834_326809', '20261205_223926_001397',
    '20261205_224003_929176', '20261205_224103_699769',
    '20261205_224137_023702', '20261205_224226_128707',
)
BASELINE_METHODS = (
    ('human', '外した1人の評定'), ('zero', '固定値0'),
    ('Full-context-relative', 'LLM単体'), ('Full-context-SMA', 'LLM＋SMA'),
    ('Full-context-MAVeRD', 'LLM＋MAVeRD'),
)
ROLES = frozenset('ABC')
BINS = (0.25, 0.50, 0.75, 1.00)
EPSILON = 1e-10


def fleiss_kappa(ratings):
    """Return agreement and chance-corrected agreement for three raters per item."""
    categories = Counter(value for item in ratings for value in item)
    total = 3 * len(ratings)
    observed = sum(count * (count - 1) for item in ratings
                   for count in Counter(item).values()) / (2 * total)
    expected = sum((count / total) ** 2 for count in categories.values())
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return dict(kappa=kappa, observed=observed)


def cohen_kappa(ratings):
    """Return agreement and Cohen's kappa for the two members of each pair."""
    left, right = map(Counter, zip(*ratings))
    n = len(ratings)
    observed = sum(a == b for a, b in ratings) / n
    expected = sum(count * right[value] for value, count in left.items()) / n**2
    kappa = (observed - expected) / (1 - expected) if expected < 1 else None
    return dict(kappa=kappa, observed=observed)


def sign_categories(ratings):
    return [tuple((value > 0) - (value < 0) for value in item) for item in ratings]


def summarize(points):
    if not points:
        return None

    widths = [p['width'] for p in points]
    differences = [p['difference'] for p in points]
    q1, _, q3 = quantiles(widths, n=4, method='inclusive') if len(widths) > 1 else widths * 3
    direction = Counter((gap > EPSILON) - (gap < -EPSILON) for gap in differences)
    bins = [0] * (len(BINS) + 1)
    for width in widths:
        bins[sum(width >= edge - EPSILON for edge in BINS)] += 1
    scores = [p['values'] for p in points]
    members = [p['members'] for p in points]
    return dict(
        score_agreement=fleiss_kappa(scores), sign_agreement=fleiss_kappa(sign_categories(scores)),
        party_score_agreement=cohen_kappa(members), party_sign_agreement=cohen_kappa(sign_categories(members)),
        n=len(points), width=mean(widths), median=median(widths), q1=q1, q3=q3,
        maximum=max(widths), sd=mean(p['sd'] for p in points),
        mixed=sum(min(p['values']) < 0 < max(p['values']) for p in points),
        party=mean(p['party'] for p in points), third=mean(p['third'] for p in points),
        difference=mean(differences), absolute=mean(map(abs, differences)),
        member_absolute=[mean(abs(p['members'][i]-p['third']) for p in points) for i in range(2)],
        r=corr([p['party'] for p in points], [p['third'] for p in points]),
        higher=direction[1], lower=direction[-1], tied=direction[0], bins=bins,
    )


def build_report(rows):
    responses = defaultdict(dict)
    themes = {}
    for row in rows:
        experiment = row['experiment']
        if experiment not in MAIN_EXPERIMENTS:
            continue
        pair, role, index = canonical_pair(row['pair']), row['role'], int(row['index'])
        value = float(row['human'])
        if pair not in PAIRS or role not in ROLES or index < 1 or not math.isfinite(value) or not -1 <= value <= 1:
            raise ValueError(f'不正な参加者評定があります: {experiment} / {pair} / {index}')
        ratings = responses[experiment, pair, index]
        if role in ratings:
            raise ValueError(f'評定が重複しています: {experiment} / {pair} / {index} / {role}')
        ratings[role] = value
        themes[experiment] = row['theme']

    by_experiment = defaultdict(list)
    incomplete = Counter()
    for (experiment, pair, index), ratings in sorted(responses.items()):
        if ratings.keys() != ROLES:
            incomplete[experiment] += 1
            continue
        party_roles = pair.split('-')
        third_role, = ROLES.difference(party_roles)
        values = [ratings[role] for role in 'ABC']
        party, third = mean(ratings[role] for role in party_roles), ratings[third_role]
        by_experiment[experiment].append(dict(
            pair=pair, index=index, turn=index * rating_interval(experiment),
            values=values, width=max(values) - min(values), sd=stdev(values),
            members=[ratings[role] for role in party_roles],
            party=party, third=third, difference=party-third,
        ))

    def section(experiment, title, points, skipped):
        return dict(id=experiment, title=title, points=points, skipped=skipped,
                    summary=summarize(points),
                    pairs=[(pair, summarize([p for p in points if p['pair'] == pair]))
                           for pair in PAIRS])

    sections = [section(e, f'{e[:4]} {themes.get(e, "評定データなし")}',
                        by_experiment[e], incomplete[e]) for e in sorted(MAIN_EXPERIMENTS)]
    pooled = section('all', '6会話まとめ',
                     [p for e in sorted(MAIN_EXPERIMENTS) for p in by_experiment[e]],
                     sum(incomplete.values()))
    return dict(overall=pooled, experiments=sections)


def read_p25_predictions(root):
    predictions = defaultdict(dict)
    methods = {method for method, _ in BASELINE_METHODS[2:]}
    missing = []
    for run in P25_RUNS:
        csv_path = root / run / 'full_context_predictions.csv'
        if not csv_path.is_file():
            missing.append(run)
            continue
        with csv_path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                method = row['Method']
                if method not in methods or not row['Prediction'].strip():
                    continue
                key = row['Episode'], canonical_pair(row['Pair']), int(row['Human_Turn'])
                value = float(row['Prediction'])
                if method in predictions[key] or not math.isfinite(value) or not -1 <= value <= 1:
                    raise ValueError(f'不正なP25推定値があります: {key} / {method}')
                predictions[key][method] = value
    return predictions, missing


def participant_baseline(experiments, predictions):
    def aggregate(title, pairs, n, skipped):
        if not pairs:
            return dict(title=title, n=n, skipped=skipped, comparisons=0, metrics=[])
        averages = [row[0] for row in pairs]
        return dict(
            title=title, n=n, skipped=skipped, comparisons=len(pairs),
            metrics=[
                dict(id=method, name=name, mae=mean(abs(a-b) for a, b in zip(averages, scores)),
                     r=corr(averages, scores))
                for (method, name), scores in zip(BASELINE_METHODS, zip(*(row[1:] for row in pairs)))
            ],
        )

    summary, all_rows, example = [], [], None
    for experiment in experiments:
        comparisons = []
        skipped = 0
        for point in experiment['points']:
            key = experiment['id'], point['pair'], point['turn']
            available = predictions.get(key, {})
            if any(method not in available for method, _ in BASELINE_METHODS[2:]):
                skipped += 1
                continue
            scores = [available[method] for method, _ in BASELINE_METHODS[2:]]
            rotations = []
            for i, human in enumerate(point['values']):
                average = mean(v for j, v in enumerate(point['values']) if i != j)
                comparisons.append((average, human, 0, *scores))
                rotations.append(dict(role='ABC'[i], reference=average, human=human,
                                      model=scores[-1], human_error=abs(human-average),
                                      model_error=abs(scores[-1]-average)))
            if experiment['id'] == '1122_mujinto_ari' and point['pair'] == 'B-C' and point['index'] == 33:
                example = dict(values=point['values'], rotations=rotations)
        summary.append(aggregate(experiment['title'], comparisons, len(comparisons)//3, skipped))
        all_rows.extend(comparisons)
    total = aggregate('6会話まとめ', all_rows, len(all_rows)//3, sum(s['skipped'] for s in summary))
    return dict(overall=total, experiments=summary, example=example,
                scale=max((m['mae'] for s in summary for m in s['metrics']), default=1) or 1)


def read_report(source=DATA):
    with source.open(encoding='utf-8-sig', newline='') as stream:
        report = build_report(csv.DictReader(stream))
    predictions, missing = read_p25_predictions(ROOT / 'estimation_accuracy/viewer_runs')
    report['baseline'] = participant_baseline(report['experiments'], predictions)
    report['baseline']['missing_runs'] = len(missing)
    report['dynamics'] = analyze_dynamics(report['experiments'], predictions)
    report['sustained'] = analyze_sustained_changes(report['experiments'], predictions)
    report['alerts'] = analyze_alerts(report['experiments'], predictions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORT)
    args = parser.parse_args()
    with Flask(__name__).app_context():
        args.output.write_text(render_template('participant_perspectives.html', **read_report()),
                               encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    main()
