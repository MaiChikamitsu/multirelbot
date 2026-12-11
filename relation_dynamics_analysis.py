"""Compare P25 temporal changes and within-time pair ordering across six conversations."""
from itertools import combinations
from statistics import mean

from analyze_relations import corr

METHODS = (
    ('zero', '変化なし'),
    ('Full-context-relative', 'LLM単体'),
    ('Full-context-SMA', 'LLM＋SMA'),
    ('Full-context-MAVeRD', 'LLM＋MAVeRD'),
)
EPSILON = 1e-10


def direction(value, threshold=EPSILON):
    return (value > threshold) - (value < -threshold)


def temporal_summary(rows):
    if not rows:
        return None
    actual = [row['human'] for row in rows]
    scores = {}
    changed = [i for i, value in enumerate(actual) if abs(value) >= .1 - EPSILON]
    for key, _ in METHODS:
        estimate = [row[key] for row in rows]
        scores[key] = dict(
            mae=mean(abs(a-b) for a,b in zip(actual, estimate)),
            r=corr(actual, estimate),
            sign_match=mean(direction(a) == direction(b) for a,b in zip(actual, estimate)),
            three_way=mean(direction(a, .1-EPSILON) == direction(b, .1-EPSILON)
                           for a,b in zip(actual, estimate)),
            changed_match=mean(direction(actual[i]) == direction(estimate[i], .1-EPSILON)
                               for i in changed) if changed else None,
        )
    return dict(n=len(rows), changed=len(changed), metrics=scores,
                rises=sum(direction(y)==1 for y in actual),
                falls=sum(direction(y)==-1 for y in actual))


def calibration(by_experiment):
    """Tune one positive scale on the other conversations, then predict each holdout."""
    output = []
    method = 'Full-context-MAVeRD'
    for experiment, rows in by_experiment:
        if not rows:
            continue
        training = [row for train_id, points in by_experiment if train_id != experiment
                    for row in points]
        if not training:
            continue
        scale = min((i/20 for i in range(21)), key=lambda a:
                    mean(abs(row['human'] - a*row[method]) for row in training))
        output.append(dict(id=experiment, scale=scale, n=len(rows),
                           mae=mean(abs(row['human']-scale*row[method]) for row in rows),
                           zero=mean(abs(row['human']) for row in rows)))
    return output


def ranking_summary(rows):
    if not rows:
        return None
    return dict(n=len(rows), scores={
        key: mean(0.5 if direction(row[key]) == 0 else direction(row[key]) == direction(row['human'])
                  for row in rows)
        for key, _ in METHODS[1:]
    })


def analyze_dynamics(experiments, predictions):
    results = []
    pooled = {gap: [] for gap in (1, 2, 3)}
    rankings, unanimous, adjacent = [], [], []
    for e in experiments:
        values, ratings = {}, {}
        for point in e['points']:
            key = point['pair'], point['index']
            scores = predictions.get((e['id'], point['pair'], point['turn']), {})
            if any(method not in scores for method, _ in METHODS[1:]):
                continue
            values[key] = dict(zero=0.0, human=mean(point['values']), **scores)
            ratings[key] = point['values']
        changes = {gap: [] for gap in pooled}
        for (pair, index), current in values.items():
            for gap in changes:
                if not all((pair, index-i) in values for i in range(1, gap+1)):
                    continue
                prior = values[pair, index-gap]
                delta = {name: current[name]-prior[name] for name in current}
                votes = {direction(a-b) for a,b in zip(ratings[pair,index], ratings[pair,index-gap])}
                delta['unanimous'] = len(votes) == 1 and 0 not in votes
                changes[gap].append(delta)
                pooled[gap].append(delta)
        agreed = [row for row in changes[1] if row['unanimous']]
        unanimous.extend(agreed)
        adjacent.append((e['id'], changes[1]))
        by_time = {}
        for (pair, index), value in sorted(values.items()):
            by_time.setdefault(index, {})[pair] = value
        ordering = []
        for pairs in by_time.values():
            for a,b in combinations(pairs.values(), 2):
                if direction(a['human']-b['human']):
                    ordering.append({name:a[name]-b[name] for name in a})
        rankings.extend(ordering)
        results.append(dict(id=e['id'], title=e['title'], adjacent=temporal_summary(changes[1]),
                            unanimous=temporal_summary(agreed), ranking=ranking_summary(ordering)))
    calibrated = calibration(adjacent)
    n = sum(row['n'] for row in calibrated)
    return dict(
        methods=METHODS, experiments=results, ranking=ranking_summary(rankings),
        adjacent=temporal_summary(pooled[1]), unanimous=temporal_summary(unanimous),
        lags=[(gap, temporal_summary(rows)) for gap,rows in pooled.items()],
        calibration=calibrated,
        calibrated_mae=sum(r['n']*r['mae'] for r in calibrated)/n if n else None,
    )
