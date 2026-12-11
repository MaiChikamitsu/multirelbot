"""Start the live, inference, and report screens on one local port."""
import argparse
import re
from pathlib import Path
from secrets import compare_digest
from threading import Lock

from flask import abort, jsonify, render_template, request, send_from_directory
from flask_socketio import SocketIO

from graph_realtime_web import register_live_events
from serve_relation_reports import ReportManager
from text_relation_viewer import create_app

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / 'estimation_accuracy/conversation/1122_mujinto_ari.txt'
PAGES = (
    ('/', 'ホーム', '画面を選ぶ'),
    ('/live', 'リアルタイム', '録音・会話ログ・関係図'),
    ('/full-context', '推定', '会話を選んで関係性を推定'),
    ('/comparisons', '全試行一覧', '推定と人間評価の誤差・散布図'),
    ('/participant-perspectives', '参加者の評定差', '3人の回答幅と当事者・第三者の違い'),
    ('/reports/main/report.html', '本実験レポート', '11月の人間評価と集計'),
    ('/reports/pilot/report.html', '予備実験レポート', '総合評価・相関・有意差'),
    ('/results-summary', '予備実験の結果まとめ', 'No.1〜No.4と平滑化設定の比較'),
)


def create_workspace(input_file=DEFAULT_INPUT, step=6, num_trials=5):
    app = create_app(input_file, step=step, num_trials=num_trials,
                     output_dir=ROOT / 'estimation_accuracy/viewer_runs')
    socketio = SocketIO(app, async_mode='threading')
    register_live_events(socketio)
    reports = {
        'pilot': ReportManager(ROOT / 'analysis_config.example.json'),
        'main': ReportManager(ROOT / 'analysis_config.november.json'),
    }
    report_lock = Lock()

    def home_or_comparison():
        if request.path == '/comparison':
            return comparison_page()
        return render_template('experiment_workspace.html', pages=PAGES)

    comparison_page = app.view_functions['index']
    app.view_functions['index'] = home_or_comparison
    app.add_url_rule('/live', 'live', lambda: render_template('index.html'))

    def report_manager(study):
        if study not in reports:
            abort(404)
        if request.host.split(':', 1)[0] not in ('127.0.0.1', 'localhost'):
            abort(403)
        return reports[study]

    @app.get('/reports/<study>/<path:filename>')
    def report_file(study, filename):
        manager = report_manager(study)
        if manager.output not in (manager.output / filename).resolve().parents:
            abort(404)
        return send_from_directory(manager.output, filename, max_age=0)

    @app.get('/reports/<study>/api/status')
    def report_status(study):
        return jsonify(token=report_manager(study).token)

    @app.post('/reports/<study>/api/run-visibility')
    def report_visibility(study):
        manager = report_manager(study)
        if not compare_digest(request.headers.get('X-Report-Token', ''), manager.token):
            return jsonify(error='このレポート画面から操作してください'), 403
        if not request.is_json or not 0 < (request.content_length or 0) <= 4096:
            return jsonify(error='JSON request required'), 400
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error='Invalid request'), 400
        try:
            with report_lock:
                manager.update(body.get('experiment'), body.get('run'), body.get('action'))
        except (ValueError, KeyError, TypeError) as error:
            return jsonify(error=str(error)), 400
        except Exception:
            app.logger.exception('Report regeneration failed')
            return jsonify(error='再集計に失敗しました'), 500
        return jsonify(ok=True)

    @app.after_request
    def add_navigation(response):
        if response.status_code != 200 or response.mimetype != 'text/html':
            return response
        response.direct_passthrough = False
        content = response.get_data(as_text=True)
        if request.endpoint == 'report_file':
            prefix = '/reports/' + request.view_args['study']
            for endpoint in ('status', 'run-visibility'):
                content = content.replace(f"fetch('/api/{endpoint}'", f"fetch('{prefix}/api/{endpoint}'")
        body = re.search(r'<body\b[^>]*>', content, re.IGNORECASE)
        first_heading = re.search(r'<(?:main|h1)\b', content, re.IGNORECASE)
        if body or first_heading:
            start = body.end() if body else first_heading.start()
            nav = render_template('workspace_nav.html', pages=PAGES, current=request.path)
            content = content[:start] + nav + content[start:]
        response.set_data(content)
        response.headers.pop('ETag', None)
        response.headers['Cache-Control'] = 'no-store'
        return response

    return app, socketio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--step', type=int, default=6)
    parser.add_argument('--num-trials', type=int, default=5)
    args = parser.parse_args()
    if not args.input.is_file() or min(args.step, args.num_trials) < 1:
        parser.error('会話ファイルを指定し、発話間隔と試行回数を1以上にしてください。')
    app, socketio = create_workspace(args.input, args.step, args.num_trials)
    print(f'実験ワークスペース http://127.0.0.1:{args.port}/', flush=True)
    socketio.run(app, host='127.0.0.1', port=args.port, allow_unsafe_werkzeug=True)


if __name__ == '__main__':
    main()
