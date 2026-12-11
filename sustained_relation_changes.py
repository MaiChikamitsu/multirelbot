"""Detect and compare sustained changes within each conversation and target pair."""
from statistics import mean, median

from relation_dynamics_analysis import METHODS, direction

DEFAULT_THRESHOLD = 0.2
THRESHOLDS = (0.1, DEFAULT_THRESHOLD, 0.3)
MAX_DELAY = 2


def detect_events(values, threshold):
    """Require two consecutive scores to shift beyond the same preceding baseline."""
    events = []
    last_candidate = None
    for onset, current in sorted(values.items()):
        if not all(index in values for index in (onset - 2, onset - 1, onset + 1)):
            continue
        baseline = mean((values[onset - 2], values[onset - 1]))
        first, second = current - baseline, values[onset + 1] - baseline
        sign = direction(first, threshold - 1e-10)
        if sign and sign == direction(second, threshold - 1e-10):
            if last_candidate != (onset - 1, sign):
                events.append(dict(index=onset, sign=sign, baseline=baseline,
                                   first=current, second=values[onset + 1]))
            last_candidate = (onset, sign)
    return events


def match_events(actual, predictions):
    """Match each human onset to the earliest unused detection in its delay window."""
    unused = dict(enumerate(predictions))
    matches = {}
    for event in actual:
        hit = next((i for i, candidate in unused.items() if candidate['sign'] == event['sign']
                    and 0 <= candidate['index'] - event['index'] <= MAX_DELAY), None)
        if hit is not None:
            matches[event['index']] = unused.pop(hit)['index'] - event['index']
    return matches


def summarize(records, sign=None, methods=METHODS):
    actual = [event for series in records for event in series['actual']
              if sign is None or event['sign'] == sign]
    scores = []
    for method, label in methods:
        predicted = sum(sign is None or event['sign'] == sign
                        for series in records for event in series['predictions'][method])
        delays = [event['delays'][method] for event in actual if method in event['delays']]
        count = len(delays)
        scores.append(dict(label=label, predicted=predicted, hits=count,
                           precision=count/predicted if predicted else None,
                           recall=count/len(actual) if actual else None,
                           delays=[delays.count(i) for i in range(MAX_DELAY+1)],
                           median=median(delays) if delays else None))
    return dict(n=len(actual), scores=scores)


def score_event_series(human, threshold, predictions):
    actual = detect_events(human, threshold)
    onsets = [event for event in actual
              if all(event['index']+k in human for k in range(MAX_DELAY+2))]
    matches = {method:match_events(actual, series) for method, series in predictions.items()}
    late_actual = {e['index'] for e in actual} - {e['index'] for e in onsets}
    # A prediction that matched an unscored boundary event is outside the precision denominator.
    scored_predictions = {
        method: [event for event in series if event['index'] not in
                 {i+delay for i,delay in matches[method].items() if i in late_actual}]
        for method, series in predictions.items()
    }
    for event in onsets:
        index = event['index']
        event['delays'] = {method:found[index] for method, found in matches.items() if index in found}
    return dict(actual=onsets, predictions=scored_predictions)


def analyze_sustained_changes(experiments, predictions):
    tables, scene_details = [], []
    conditions = [(threshold, threshold) for threshold in THRESHOLDS]
    conditions += [(DEFAULT_THRESHOLD, threshold) for threshold in (0.05, 0.1)]
    for threshold, system_threshold in conditions:
        all_records, groups = [], []
        for experiment in experiments:
            per_pair = {}
            for point in experiment['points']:
                key = experiment['id'], point['pair'], point['turn']
                estimates = predictions.get(key, {})
                if any(method not in estimates for method, _ in METHODS[1:]):
                    continue
                per_pair.setdefault(point['pair'], {})[point['index']] = dict(
                    human=mean(point['values']), zero=0, **estimates)
            records = []
            for pair, points in sorted(per_pair.items()):
                estimates = {
                    method: detect_events({i:p[method] for i,p in points.items()}, system_threshold)
                    for method, _ in METHODS
                }
                record = score_event_series({i:p['human'] for i,p in points.items()}, threshold, estimates)
                if threshold == system_threshold == DEFAULT_THRESHOLD:
                    scene_details.extend(dict(event, pair=pair, title=experiment['title'])
                                         for event in record['actual'])
                records.append(record)
            all_records.extend(records)
            groups.append(dict(title=experiment['title'], **summarize(records)))
        tables.append(dict(threshold=threshold, system_threshold=system_threshold, overall=summarize(all_records), experiments=groups,
                           improvements=summarize(all_records, 1), declines=summarize(all_records, -1)))
    primary = next(table for table in tables if table['threshold'] == table['system_threshold'] == DEFAULT_THRESHOLD)
    return dict(primary=primary, sensitivities=tables, details=scene_details,
                max_delay=MAX_DELAY, threshold=DEFAULT_THRESHOLD)
