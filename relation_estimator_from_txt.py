"""
会話txtファイルから関係性推定を行い、CSV出力するスクリプト

使用方法:
    1. ファイル上部の設定セクションで入力ファイルやパラメータを設定
    2. python relation_estimator_from_txt.py を実行
    3. 出力CSVファイルが生成される
"""

import re
from collections import defaultdict, deque
from itertools import combinations
from typing import List, Dict, Tuple, Any
import csv
import config
from azure_clients import get_azure_chat_completion_client, build_chat_completion_params
from log_filtering import filter_logs_by_human_count

# ========== 設定 ==========
INPUT_FILE = "estimation_accuracy/conversation1.txt"
OUTPUT_FILE = "estimation_accuracy/relation_scores_es.csv"
# 変更前: LLM_MODEL = "gpt-4.1"
# 変更理由: 現在のAzureリソースに同名のdeploymentがなく404になるため、.envのAZURE_MODELを使用する。
LLM_MODEL = None
USE_EMA = True
GAMMA = 0.8  # 時間減衰率（過去の発話の重みを減衰）
MAX_HISTORY_SESSIONS = 3  # 過去何セッション分の発話数を参照するか
MAX_HISTORY_HUMAN = 9  # 人間発話数（その間のロボット発話も含む）をどれくらいLLMに入れるか
# 変更前: ソート後の最後の参加者（A/B/CならC）が発言するたびにセッションを区切っていた。
# 変更理由: 論文の定量評価では、話者順ではなく人間3発話ごとに推定すると定義しているため。
K_STEP = 3  # 関係推定を行う間隔。実会話の6発話条件を再現する場合は6にする。
DEBUG = True
# 変更前: NUM_TRIALS = 5
# 変更理由: 論文の定量評価では同一条件を10回繰り返して平均するため。
NUM_TRIALS = 10
# ==========================


def _pair_label(pair: Tuple[str, str]) -> str:
    return f"{pair[0]}-{pair[1]}"


class EMAScorer:
    """各試行ごとに独立したEMA状態を保持するクラス"""

    def __init__(self, use_ema: bool = True, gamma: float = 0.8, max_history_sessions: int = 3, debug=None):
        self.debug = DEBUG if debug is None else debug
        self.use_ema = use_ema
        self.gamma = gamma  # 時間減衰率
        self.max_history_sessions = max_history_sessions  # 過去何セッション分保持するか
        self.scores = defaultdict(float)  # ペアごとのEMAスコア
        self.history = defaultdict(lambda: deque(maxlen=max_history_sessions))  # ペアごとの過去発話数
        self.prev_utterance_counts = defaultdict(int)  # 前回推定時の各参加者の累積発話数

    def update(self, pair: Tuple[str, str], raw_score: float, utterance_counts: Dict[str, int]) -> float:
        """
        EMAスコアを更新して返す

        Args:
            pair: ペア（例: ('A', 'B')）
            raw_score: LLMの生スコア
            utterance_counts: 各参加者の累積発話数

        Returns:
            更新後のスコア（EMA適用済み）
        """
        a, b = pair
        # このセッション（前回推定から今回推定まで）の発話数を計算
        current_a = utterance_counts.get(a, 0)
        current_b = utterance_counts.get(b, 0)
        prev_a = self.prev_utterance_counts.get(a, 0)
        prev_b = self.prev_utterance_counts.get(b, 0)

        # セッション内の発話数 = 今回 - 前回（min を取る）
        session_utterance = min(current_a - prev_a, current_b - prev_b)

        if pair not in self.scores:
            # 初回はそのままセット
            self.scores[pair] = raw_score
            self.history[pair].append(session_utterance)
            if self.debug and self.use_ema:
                print(
                    f"    EMA {_pair_label(pair)}: raw={raw_score:+.1f}, "
                    f"alpha=1.00, ema={raw_score:+.1f} (初回)"
                )
            result = raw_score
        else:
            if self.use_ema:
                # 過去発話数に時間減衰を適用
                past_utterances = list(self.history[pair])
                weighted_past = 0
                for i, count in enumerate(past_utterances):
                    sessions_ago = len(past_utterances) - i
                    weight = self.gamma ** sessions_ago
                    weighted_past += count * weight

                # αの計算
                weighted_total = weighted_past + session_utterance
                alpha = min(1.0, session_utterance / weighted_total) if weighted_total > 0 else 1.0

                prev = self.scores[pair]
                updated = alpha * raw_score + (1 - alpha) * prev
                self.scores[pair] = updated

                if self.debug:
                    print(
                        f"    EMA {_pair_label(pair)}: raw={raw_score:+.1f}, "
                        f"prev={prev:+.1f}, alpha={alpha:.2f}, ema={updated:+.1f}"
                    )

                self.history[pair].append(session_utterance)
                result = updated
            else:
                # EMA無効時は生スコアをそのまま使用
                self.scores[pair] = raw_score
                self.history[pair].append(session_utterance)
                if self.debug:
                    print(f"    score {_pair_label(pair)}: {raw_score:+.1f} (EMA無効)")
                result = raw_score

        return result

    def finalize_round(self, utterance_counts: Dict[str, int]):
        """
        ラウンド終了時に呼び出し、次回の差分計算のために現在の発話数を記録する

        Args:
            utterance_counts: 各参加者の累積発話数
        """
        for participant, count in utterance_counts.items():
            self.prev_utterance_counts[participant] = count


def parse_conversation_file(file_path: str) -> List[Dict[str, str]]:
    """
    会話txtファイルを読み込み、ログリストに変換

    形式: [話者名] 発言内容

    Args:
        file_path: 入力txtファイルパス

    Returns:
        [{'speaker': 'A', 'utterance': '...'}, ...]
    """
    logs = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # [話者名] 発言内容 の形式をパース
            match = re.match(r'^\[(.+?)\]\s*(.+)$', line)
            if match:
                speaker = match.group(1).strip()
                utterance = match.group(2).strip()
                logs.append({
                    'speaker': speaker,
                    'utterance': utterance
                })

    return logs


def detect_participants(logs: List[Dict[str, str]]) -> List[str]:
    """
    ログから参加者を検出（ロボット除外）

    Args:
        logs: 会話ログリスト

    Returns:
        参加者リスト（ソート済み）
    """
    participants = set()
    for log in logs:
        speaker = log['speaker']
        if speaker != 'ロボット':
            participants.add(speaker)

    return sorted(list(participants))


def split_into_rounds(
    logs: List[Dict[str, str]],
    participants: List[str],
    k_step: int = 3,
) -> List[int]:
    """
    ラウンド終了位置（推定タイミング）のインデックスリストを返す

    ロボット発話を除く人間発話が k_step 件蓄積されるごとに推定する。
    論文の定量評価では k_step=3、実会話条件では k_step=6 を用いる。

    Args:
        logs: 会話ログリスト
        participants: 参加者リスト
        k_step: 関係推定を行う人間発話間隔

    Returns:
        推定を行うログインデックスのリスト
    """
    if k_step <= 0:
        raise ValueError("k_step must be a positive integer")

    round_end_indices = []
    participant_set = set(participants)
    human_utterance_count = 0
    for i, log in enumerate(logs):
        if log['speaker'] not in participant_set:
            continue
        human_utterance_count += 1
        if human_utterance_count % k_step == 0:
            round_end_indices.append(i)

    return round_end_indices


def build_relation_prompt(logs, participants, max_history):
    """Build the exact user prompt shared by inference and the viewer."""
    # 会話履歴をフィルタリング（ロボット発話も含む）
    filtered_logs = filter_logs_by_human_count(logs, max_history, exclude_robot=False)

    # プロンプト作成（community_analyzer.pyと同じ）
    conversation = "\n".join(
        [f"[{log['speaker']}] {log['utterance']}" for log in filtered_logs]
    )
    pair_lines = "\n".join(
        [f"- {a} × {b}" for a, b in combinations(participants, 2)]
    )
    output_format = "\n".join(
        [f"{a}-{b}: " for a, b in combinations(participants, 2)]
    )

    return f"""
提示された会話区間について、各ペア間の「受容・協調」と
「反対・競合」のバランスを−1.0から＋1.0で評価してください。

評価するのは、この区間でのやり取りです。
普段の仲の良さ、人格、友情の有無は推測しないでください。

正の根拠：
相手の意見への賛同、提案の採用、相手の懸念を踏まえた修正、
互いの案を組み合わせること、相手への支持。

負の根拠：
相手の意見や提案への反対、実現可能性への疑義、
相手の根拠を退けること、自分の案を優先するための反論、
折り合いのつかない主張の応酬。

建設的で丁寧な議論でも、反対・競合が優勢なら負の値にしてください。
負の値は、相手を嫌っていることや敵意があることを意味しません。
軽い反対・競合には弱い負の値を付けてください。

「なるほど」「確かに」などは、その後の発言も含めて判断してください。
発言を理解したことと、その意見に賛同したことを区別してください。
質問や会話への参加だけを正の根拠としないでください。

＋1.0：強い相互支持・協調
＋0.5：賛同・受容が優勢
0.0：受容と反対が釣り合う、または判断材料が乏しい
−0.5：反対・競合が優勢
−1.0：強い対立が継続し、相互に受け入れない

各ペアを独立に、小数第1位までで評価してください。
指定された区間外の会話や、最終的な合意を推測して補わないでください。
出力形式を厳守し、理由・補足説明は加えないでください。

評価対象は以下のペアです（ロボットは含みません）：
{pair_lines}

会話：
{conversation}

出力形式：
{output_format}
"""



def estimate_relation_once(
    logs: List[Dict[str, str]],
    participants: List[str],
    max_history: int,
    llm_model: str,
    _CFG: Any
) -> Dict[Tuple[str, str], float]:
    """
    1回の関係性推定を実行

    Args:
        logs: 会話ログリスト
        participants: 参加者リスト
        max_history: 使用する人間発話数
        llm_model: 使用するLLMモデル（deployment名）
        _CFG: 設定オブジェクト

    Returns:
        {('A', 'B'): 0.5, ...}
    """
    prompt = build_relation_prompt(logs, participants, max_history)

    # Azure OpenAI API呼び出し
    client, deployment = get_azure_chat_completion_client(_CFG.llm, model_type="relation")
    if not client or not deployment:
        raise RuntimeError("Failed to obtain Azure OpenAI client for relation scoring.")

    # LLM_MODELが指定されている場合はそちらを使用
    if llm_model:
        deployment = llm_model

    messages = [{"role": "user", "content": prompt}]
    relation_temperature = getattr(_CFG.llm, "relation_temperature", 0.3)
    params = build_chat_completion_params(
        deployment, messages, _CFG.llm, temperature=relation_temperature
    )

    res = client.chat.completions.create(**params)
    response_text = res.choices[0].message.content.strip()

    if DEBUG:
        print(f"\n{'=' * 18} RELATION ESTIMATION {'=' * 18}")
        print("  LLM raw:")
        for line in response_text.splitlines():
            print(f"    {line}")

    # レスポンスをパース
    scores = parse_scores_from_response(response_text, participants)

    if DEBUG:
        print("  parsed scores:")
        for pair, score in sorted(scores.items()):
            print(f"    {_pair_label(pair)}: {score:+.1f}")

    return scores


def parse_scores_from_response(response_text: str, participants: List[str]) -> Dict[Tuple[str, str], float]:
    """
    LLMレスポンスから関係性スコアをパース

    Args:
        response_text: LLMの応答テキスト
        participants: 参加者リスト

    Returns:
        {('A', 'B'): 0.5, ...}
    """
    scores = {}
    lines = response_text.strip().split("\n")

    i = 0
    while i < len(lines):
        line = lines[i]

        # 説明行をスキップ
        if re.match(r"^\s*(評価理由|理由)\W*", line):
            if DEBUG:
                print(f"    ⚠️ 説明行をスキップ: {line.strip()}")
            i += 1
            continue

        # ペア形式を検索: A-B 形式
        pair_match = re.search(r"([^\s:]+)\s*-\s*([^\s:]+)", line)
        if not pair_match:
            # 日本語形式: XとY 形式
            pair_match = re.search(
                r"([A-Za-z0-9_\u4E00-\u9FFF\u3040-\u30FF]+)と([A-Za-z0-9_\u4E00-\u9FFF\u3040-\u30FF]+)",
                line,
            )
            if not pair_match:
                if DEBUG and line.strip():
                    print(f"    ⚠️ ペア形式エラー: {line.strip()}")
                i += 1
                continue

        a, b = pair_match.group(1).strip(), pair_match.group(2).strip()

        # 数値を抽出
        match = re.search(r"[+-]?\d+(?:\.\d+)?", line)

        # 数値が見つからない場合、次の行を探す（最大2行先まで）
        lookahead = 0
        while match is None and lookahead < 2 and (i + 1 + lookahead) < len(lines):
            next_line = lines[i + 1 + lookahead]
            if re.match(r"^\s*(評価理由|理由)\W*", next_line):
                lookahead += 1
                continue
            match = re.search(r"[+-]?\d+(?:\.\d+)?", next_line)
            if match:
                i = i + 1 + lookahead
                break
            lookahead += 1

        if match:
            key = tuple(sorted([a, b]))
            try:
                scores[key] = float(match.group())
            except ValueError:
                if DEBUG:
                    print(f"    ⚠️ 数値変換失敗: {line.strip()}")
        else:
            if DEBUG:
                print(f"    ⚠️ 数値抽出失敗: {a}-{b}")

        i += 1

    return scores


def main():
    """メイン処理"""
    # 設定読み込み
    _CFG = config.get_config()
    configured_relation_model = (
        getattr(_CFG.llm, "relation_model", None)
        or getattr(_CFG.llm, "azure_model", None)
    )
    effective_llm_model = LLM_MODEL or configured_relation_model

    if DEBUG:
        print("=" * 80)
        print("🚀 関係性推定スクリプト開始")
        print("=" * 80)
        print(f"\n📋 設定:")
        print(f"  入力ファイル: {INPUT_FILE}")
        print(f"  出力ファイル: {OUTPUT_FILE}")
        print(f"  LLMモデル: {effective_llm_model}")
        print(f"  EMA使用: {USE_EMA}")
        print(f"  Gamma (時間減衰率): {GAMMA}")
        print(f"  履歴セッション数: {MAX_HISTORY_SESSIONS}")
        print(f"  会話履歴長: {MAX_HISTORY_HUMAN} 人間発話")
        print(f"  セッション間隔: {K_STEP} 人間発話")
        print(f"  試行回数: {NUM_TRIALS}")

    # txtファイルを読み込み
    logs = parse_conversation_file(INPUT_FILE)
    if DEBUG:
        print(f"\n📄 会話ログ読み込み完了: {len(logs)} 発話")

    # 参加者を検出
    participants = detect_participants(logs)
    if DEBUG:
        print(f"👥 参加者: {participants}")

    if len(participants) < 2:
        print("❌ エラー: 参加者が2人未満です")
        return

    # ペアリストを生成（ソート順）
    pairs = list(combinations(participants, 2))
    if DEBUG:
        print(f"🔗 ペア数: {len(pairs)}")
        for pair in pairs:
            print(f"  - {pair[0]}-{pair[1]}")

    # ラウンド分割
    round_end_indices = split_into_rounds(logs, participants, K_STEP)
    if DEBUG:
        print(f"\n🔄 ラウンド数: {len(round_end_indices)}")
        for idx, end_idx in enumerate(round_end_indices, 1):
            print(f"  ラウンド {idx}: ログインデックス {end_idx} まで")

    # 各試行用のEMAスコアラーを初期化
    ema_scorers = [EMAScorer(USE_EMA, GAMMA, MAX_HISTORY_SESSIONS) for _ in range(NUM_TRIALS)]

    # 結果を格納: {pair: [[trial1_round1, trial1_round2, ...], [trial2_round1, ...], ...]}
    results = defaultdict(lambda: [[] for _ in range(NUM_TRIALS)])

    # 各ラウンドで推定を実行
    for round_idx, end_idx in enumerate(round_end_indices, 1):
        if DEBUG:
            print(f"\n{'='*80}")
            print(f"🔍 ラウンド {round_idx} の推定開始（ログインデックス 0〜{end_idx}）")
            print(f"{'='*80}")

        # このラウンドまでのログ
        round_logs = logs[:end_idx + 1]

        # 各参加者の発話数をカウント
        utterance_counts = defaultdict(int)
        for log in round_logs:
            if log['speaker'] in participants:
                utterance_counts[log['speaker']] += 1

        if DEBUG:
            print(f"\n📊 発話数: {dict(utterance_counts)}")

        # NUM_TRIALS回推定を実行
        for trial_idx in range(NUM_TRIALS):
            if DEBUG:
                print(f"\n--- 試行 {trial_idx + 1}/{NUM_TRIALS} ---")

            # 関係性推定
            raw_scores = estimate_relation_once(
                round_logs, participants, MAX_HISTORY_HUMAN, LLM_MODEL, _CFG
            )

            # EMA適用
            ema_scorer = ema_scorers[trial_idx]
            for pair in pairs:
                if pair in raw_scores:
                    ema_score = ema_scorer.update(pair, raw_scores[pair], utterance_counts)
                    results[pair][trial_idx].append(ema_score)
                else:
                    # スコアが得られなかった場合は前回値を使用（初回なら0.0）
                    prev_score = ema_scorer.scores.get(pair, 0.0)
                    results[pair][trial_idx].append(prev_score)
                    if DEBUG:
                        print(f"    ⚠️ {pair} のスコアが得られませんでした（前回値 {prev_score:+.1f} を使用）")

            # ラウンド終了時に発話数を記録
            ema_scorer.finalize_round(utterance_counts)

        # このラウンドの結果サマリー
        if DEBUG:
            print(f"\n📈 ラウンド {round_idx} 結果サマリー:")
            for pair in pairs:
                trial_scores = [results[pair][t][-1] for t in range(NUM_TRIALS)]
                avg = sum(trial_scores) / len(trial_scores)
                print(f"  {pair[0]}-{pair[1]}: {trial_scores} → 平均 {avg:+.1f}")

    # CSV出力
    if DEBUG:
        print(f"\n{'='*80}")
        print(f"💾 CSV出力: {OUTPUT_FILE}")
        print(f"{'='*80}")

    with open(OUTPUT_FILE, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)

        # ヘッダー行
        trial_headers = [f'試行{i}' for i in range(1, NUM_TRIALS + 1)]
        writer.writerow(['ペア-ラウンド'] + trial_headers + ['平均'])

        # ペアごとにまとめて出力
        for pair in pairs:
            pair_name = f"{pair[0]}-{pair[1]}"

            # 各ラウンドの結果を出力
            for round_idx in range(len(round_end_indices)):
                row_label = f"{round_idx + 1}-{pair_name}"

                # NUM_TRIALS試行分のスコア
                trial_scores = [
                    round(results[pair][trial_idx][round_idx], 1)
                    for trial_idx in range(NUM_TRIALS)
                ]

                # 平均（小数第1位に四捨五入）
                avg = round(sum(trial_scores) / len(trial_scores), 1)

                writer.writerow([row_label] + trial_scores + [avg])

    if DEBUG:
        print(f"✅ 完了: {OUTPUT_FILE} を出力しました")
        print(f"\n📊 出力形式:")
        print(f"  - A列: ペア-ラウンド（例: 1-A-B, 2-A-B, ...）")
        print(f"  - 続く{NUM_TRIALS}列: 各試行結果（EMA適用済み）")
        print(f"  - 最終列: 平均値")


if __name__ == "__main__":
    main()
