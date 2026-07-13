"""評価関数。

トップジャーナル(Nature 系・IEEE トランザクション・NeurIPS 等)で高評価
を受けるイントロダクションの構成基準と、米国特許審査基準(35 U.S.C.
§101 有用性 / §102 新規性 / §103 非自明性 / §112 実施可能要件、および
KSR v. Teleflex の非自明性判断)に基づくルーブリックを定義し、
複合スコアを計算する。

重みは初期値として config.yaml に持ち、ML ランカー(ranker.py)が
評価履歴から再学習して更新できる。
"""
from __future__ import annotations

from .schema import RUBRIC_KEYS, Idea

# 批評エージェントのプロンプトに埋め込む採点基準の定義。
# 各項目 0.0-1.0。アンカー(具体例)を与えて採点を安定させる。
RUBRIC_DEFINITIONS = """
以下の7項目を 0.0〜1.0 で採点せよ。各項目の根拠を1文で述べること。

1. gap_clarity(研究ギャップの明確さ)— トップジャーナルのイントロ基準。
   1.0: 既存研究では原理的に解決できない具体的なギャップが特定され、なぜ
        今まで解かれなかったかの構造的理由が示されている。
   0.3: 「まだ誰もやっていない」だけで、ギャップの重要性の論証がない。

2. significance(重要性・波及)— 研究価値と製品価値の両方で評価する。
   1.0: 研究として分野の前提を変え(例: Transformer, CRISPR 級)、かつ
        製品・サービスとして多くの人々の生活や市場構造を良い方向に変え、
        ユーザが対価を払う理由が明確。
   0.5: 研究価値か製品価値のどちらか一方のみ高い(論文にはなるが使い手が
        見えない、または売れるが学術的貢献が乏しい)。
   0.3: 特定タスクの数%改善に留まる。

3. novelty(新規性, 35 U.S.C. §102)— 単一の先行技術に開示されていないか。
   1.0: 中核メカニズムが既知のどの単一手法・特許にも開示されていない。
   0.3: 既存手法の適用先を変えただけ。

4. non_obviousness(非自明性, §103, KSR 基準)— 当業者にとって自明な
   組合せでないか。「組み合わせる動機が自明で、結果が予測可能」なら低評価。
   1.0: 組合せに技術的偏見(teaching away)を覆す洞察があり、相乗効果が
        予測不能。
   0.3: A分野の定番手法をB分野へ、予想通りの効果を狙って移植しただけ。

5. utility_feasibility(有用性・実現可能性, §101)— 具体的・実質的な
   有用性があり、現在〜5年以内の技術で実装に着手できるか。
   1.0: 有用性が明確で、既存の実験設備・計算資源で最初の検証が可能。
   0.3: 物理法則や現行技術水準と矛盾する要素に依存。

6. enablement(実施可能要件, §112)— 当業者が過度の試行錯誤なく再現
   できる程度に、構成・手順が具体化されているか。
   1.0: 系の構成、入出力、評価指標、想定される失敗モードまで具体的。
   0.3: 抽象的なビジョンのみで実装の手掛かりがない。

7. verifiability(検証可能性)— 主張が実験・シミュレーションで反証可能な
   形で述べられているか。
   1.0: 定量的な予測があり、シミュレーションで直ちに検証可能。
   0.3: 検証手段が不明、または主張が反証不能。
""".strip()


# 物理オーダー検査の減点スケール。何桁足りなければ「致命的」とみなすか。
PHYSICS_FATAL_DECADES = 3.0
# 桁数が報告されない場合でも不成立判定なら課す最低の重み
PHYSICS_MIN_SEVERITY = 0.3


def composite_score(
    idea: Idea,
    weights: dict[str, float],
    embedding_novelty_weight: float,
    simulation_bonus: float,
    *,
    penalties: dict[str, float] | None = None,
) -> float:
    """複合スコア。

    構成:
      ルーブリック加重和(批評エージェント)
      + 埋め込み新規性(実在の先行技術からの距離)
      + シミュレーション成功ボーナス
      - 自己採点バイアス補正(rubric novelty と実測新規性の乖離)
      - バズワード合成ペナルティ(敵対的審査)
      - 物理オーダー不成立ペナルティ

    敵対的審査のスコアが存在する場合、ルーブリックは批評と敵対審査の
    「悲観側(最小値)」を採る。生成モデルによる自己過大評価を、独立審査の
    厳しい目で上書きするため。
    """
    penalties = penalties or {}
    total_w = sum(weights.get(k, 0.0) for k in RUBRIC_KEYS)
    if total_w <= 0:
        total_w = 1.0

    def _item(k: str) -> float:
        own = idea.rubric.get(k, 0.0)
        if idea.adversary_scores:
            return min(own, idea.adversary_scores.get(k, own))
        return own

    rubric_part = (
        sum(weights.get(k, 0.0) * _item(k) for k in RUBRIC_KEYS) / total_w
    )
    score = rubric_part + embedding_novelty_weight * idea.embedding_novelty

    if idea.sim_attempted and idea.sim_success:
        score += simulation_bonus
    elif idea.sim_attempted and not idea.sim_success:
        # 検証を試みて失敗した場合は半分だけ減点(挑戦自体は罰しない)
        score -= simulation_bonus * 0.5

    # 自己採点バイアス補正: 審査員が novelty を高く付けたのに、実在の
    # 先行技術からの埋め込み距離が小さい場合、その差分を減点する。
    # 「新規だと自称しているが実は既知に近い」案を機械的に暴く。
    claimed = _item("novelty")
    measured = idea.embedding_novelty
    gap = claimed - measured
    if gap > 0:
        score -= penalties.get("novelty_divergence", 0.0) * gap

    # バズワード合成(独立審査の判定)
    if idea.is_buzzword_assembly:
        score -= penalties.get("buzzword", 0.0)

    # 物理オーダー検査で不成立。不足の桁数に比例して減点する。
    # 一律減点にすると「0.3 桁足りない案」と「3 桁足りない案」が同じ扱いになり、
    # 全案が同じだけ沈んで選別できなくなる(実測でそうなった)。
    # 3 桁以上の不足を最大とし、そこまで線形に重くする。
    if idea.physics_checked and not idea.physics_plausible:
        shortfall = max(-idea.physics_margin_log10, 0.0)
        severity = min(shortfall / PHYSICS_FATAL_DECADES, 1.0)
        # 桁不足が報告されていなくても不成立判定なら最低限は減点する
        severity = max(severity, PHYSICS_MIN_SEVERITY)
        score -= penalties.get("physics_implausible", 0.0) * severity

    # 敵対的審査による棄却
    if idea.adversary_verdict == "reject":
        score -= penalties.get("adversary_reject", 0.0)

    # 未検証割引 — 外部検証層を機能させる要。
    # 独立審査(敵対的レビュー+物理検査)はコスト上、上位案にしか課せない。
    # ところが審査を受けた案だけが減点されるため、審査を免れた案が
    # 「未検証の楽観スコア」のままアーカイブ上位に居座る、という逆転が起きる
    # (実測: アーカイブの最良は常に未審査の案になり、外部検証が骨抜きになった)。
    # そこで未審査の案には、審査で平均的に生じる減点相当を前もって課す。
    # 「検証されていない主張は割り引く」という原則であり、これにより
    # 審査済みの案と未審査の案を同じ土俵で比較できる。
    if not idea.physics_checked:
        score -= penalties.get("unverified", 0.0)

    return round(float(max(score, 0.0)), 4)
