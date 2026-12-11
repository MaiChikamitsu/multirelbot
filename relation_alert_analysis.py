"""Compare change alerts while keeping MAVeRD scores for display."""
from statistics import mean

from sustained_relation_changes import DEFAULT_THRESHOLD, detect_events, score_event_series, summarize

RAW = 'Full-context-relative'
SMOOTH = 'Full-context-MAVeRD'
CONFIRM_THRESHOLD = .05
ALERT_METHODS = (
    ('smooth', 'MAVeRDから検出'),
    ('raw', '生出力から検出'),
    ('union', '両方の候補を統合'),
    ('confirmed', 'MAVeRD＋同方向の生出力候補'),
)


def combine_alerts(smooth, raw):
    """Collapse same-direction detections within one time step, taking the earliest."""
    combined = []
    last = {}
    for event in sorted(smooth+raw, key=lambda e: e['index']):
        index, sign = event['index'], event['sign']
        if index > last.get(sign, -2)+1:
            combined.append(event)
        last[sign] = index
    return combined


def analyze_alerts(experiments, predictions):
    records, summaries, examples = [], [], []
    for e in experiments:
        groups = {}
        for point in e['points']:
            values = predictions.get((e['id'], point['pair'], point['turn']), {})
            if RAW in values and SMOOTH in values:
                groups.setdefault(point['pair'], {})[point['index']] = (
                    mean(point['values']), values[RAW], values[SMOOTH])
        conversation = []
        for pair, rows in sorted(groups.items()):
            human, raw, smooth = ({index:values[i] for index, values in rows.items()}
                                  for i in range(3))
            raw_events = detect_events(raw, DEFAULT_THRESHOLD)
            smooth_events = detect_events(smooth, DEFAULT_THRESHOLD)
            supported = []
            for event in raw_events:
                t, sign = event['index'], event['sign']
                preceding = mean((smooth[t-2], smooth[t-1]))
                if all(sign*(smooth[i]-preceding) >= CONFIRM_THRESHOLD-1e-10 for i in (t,t+1)):
                    supported.append(event)
            result = score_event_series(human, DEFAULT_THRESHOLD, {
                'smooth': smooth_events, 'raw': raw_events,
                'union': combine_alerts(smooth_events, raw_events),
                'confirmed': combine_alerts(smooth_events, supported),
            })
            for event in result['actual']:
                if 'raw' in event['delays'] and 'smooth' not in event['delays']:
                    t = event['index']
                    examples.append(dict(title=e['title'], pair=pair, onset=t,
                                         sign=event['sign'], delay=event['delays']['raw'],
                                         rows=[dict(index=i, values=rows[i]) for i in range(t-2,t+2)]))
            conversation.append(result)
        records.extend(conversation)
        summaries.append(dict(title=e['title'], **summarize(conversation, methods=ALERT_METHODS)))
    return dict(overall=summarize(records, methods=ALERT_METHODS), experiments=summaries,
                decline=summarize(records, -1, ALERT_METHODS), examples=examples,
                confirm_threshold=CONFIRM_THRESHOLD)
