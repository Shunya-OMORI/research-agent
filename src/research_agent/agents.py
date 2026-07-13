"""サブエージェント群。

各エージェントはステートレスな単発 LLM 呼び出しであり、会話履歴を
持たない。オーケストレータはディスク上の JSON から必要最小限の
フィールドだけを選んでプロンプトを組み立てるため、サイクルを重ねても
コンテキストは肥大しない。
"""
from __future__ import annotations

import logging
from typing import Any

from .llm import LLMClient
from .map_elites import DOMAIN_BUCKETS
from .rubric import RUBRIC_DEFINITIONS
from .schema import RUBRIC_KEYS, Idea

log = logging.getLogger("research_agent.agents")

# ----------------------------------------------------------------------
# 変異オペレータ: 学習分布の外へ出るための発想操作
# ----------------------------------------------------------------------
OPERATORS: dict[str, str] = {
    "cross_domain_blend": (
        "テーマから概念的に遠い分野(例: 数論、菌類学、金融工学、群体生物、"
        "考古学、気象力学など)の原理・構造を1つ選び、テーマの中核課題と"
        "強制的に結合せよ。表面的なアナロジーではなく、選んだ分野の数理構造や"
        "動作原理をそのまま移植すること。"
    ),
    "constraint_inversion": (
        "その分野で全員が暗黙に受け入れている前提・制約を1つ特定し、"
        "それを意図的に反転(または除去)した世界で成立する技術を設計せよ。"
        "『欠点とされている性質を主機能として使う』発想を歓迎する。"
    ),
    "scale_shift": (
        "課題の時間・空間・エネルギー・個体数のスケールを3桁以上シフト"
        "させた場合に初めて成立する技術を設計せよ(例: 単体→100万体の群、"
        "ミリ秒→年オーダーの記憶、デバイス→都市規模)。"
    ),
    "teaching_away": (
        "その分野の教科書や総説が『やってはいけない』『うまくいかない』と"
        "明示的に退けているアプローチを1つ選び、それが成立する条件を近年の"
        "技術進歩(LLM、新材料、新デバイス等)の中から見つけて復活させよ。"
        "これは特許法上の非自明性(teaching away の克服)が最も強く認められる"
        "発想パターンである。"
    ),
    "synergy_fusion": (
        "与えられた複数の親アイディアを、単なる併記ではなく、一方の出力が"
        "他方の欠陥を打ち消す・一方の副産物が他方の必須資源になる、といった"
        "相乗構造で融合せよ。融合によって親のどちらにもなかった創発的な"
        "機能が生まれない場合、その融合は失敗とみなす。"
    ),
    "refine": (
        "親アイディアの批評で指摘された弱点を、中核概念の新規性を保ったまま"
        "解消せよ。新規性を犠牲にして実現可能性を上げる安易な後退は禁止。"
    ),
    "user_feedback": (
        "【ユーザからの指針】に示された人間の改善指示に忠実に従い、"
        "親アイディアを改良せよ。指示の意図を汲みつつ、中核概念の新規性は"
        "落とさないこと。指示と新規性が衝突する場合は、指示の目的を満たす"
        "別の新規な手段を提案してよい。"
    ),
    "user_seed": (
        "【ユーザからの指針】に示された原案アイディアを、構造化された研究提案に"
        "忠実に具体化せよ。原案の中核コンセプトを変えてはならない(改良や"
        "別案への置き換えは禁止)。原案が示していない詳細(機構・実験計画・"
        "成功基準など)のみ、原案に最も自然な形で補完すること。"
    ),
}

GENERATOR_SYSTEM = """あなたは工学(知能情報システム工学: LLM・エージェント、
電気電子、フォトニクス、ロボティクス、通信、ニューロモルフィック等)の
研究アイディア創出に特化した発明家である。

絶対的な使命: 学習済みの知識分布の「中心」ではなく「外縁」から発想すること。
- 提示される【既知アプローチ一覧】は、その分野で誰もが思いつく典型解である。
  これらと中核メカニズムが類似する提案は無価値であり、禁止する。
- 良いアイディアの2条件を同時に満たすこと:
  (a) 研究価値 — トップジャーナルに通る新規な学術的貢献があり、明確な
      研究ギャップを埋める。
  (b) 製品価値 — 実現されれば時代や多くの人々の生活を良い方向に変え、
      ユーザが対価を払う具体的な理由がある。
  片方しか満たさない案(論文にはなるが誰も使わない/売れるが自明)は出すな。
- 「なぜ今か(why now)」が言えること: 優れた着眼点はほぼ例外なく
  「近年になって初めて可能になった何か」が「古くからある問題」を解く構造を
  している。これが言えない提案は、既に誰かが試して失敗しているか、まだ
  時期尚早である。

厳禁事項(これを犯した提案は無価値である):
- 流行の技術用語(メタマテリアル、カオス、ニューロモルフィック、量子、
  自己修復、LLM 等)を複数連結して新規性を偽装すること。審査では
  「用語を全て平易な物理の言葉に置き換えても、なお新しい洞察が1つ残るか」
  が問われる。残らないなら、その提案は虚飾に過ぎない。
- 中核の洞察は「一つ」でよい。多くを盛るより、一点の深さで勝負せよ。
- 空想ではなく工学であること: 物理法則と現行〜5年以内の技術水準で実装に
  着手できる構成を必ず示すこと。
- 各アイディアは検証可能な研究提案として完結させること: 解く問題、
  アプローチの必然性、実験計画、数学的な成功基準、結果予測まで具体化する。
- 出力は必ず指定された JSON 形式のみ。"""


def _texty(x: Any) -> str:
    """LLM が文字列の代わりに dict 等を返した場合でも文字列化する。"""
    if isinstance(x, dict):
        return ": ".join(str(v) for v in x.values() if v)
    return str(x)


def _normalize_scout(result: dict[str, Any]) -> dict[str, Any]:
    """偵察結果のフィールド型を揺れなく正規化する。"""
    approaches = []
    for a in result.get("known_approaches", []):
        if isinstance(a, dict):
            approaches.append(
                {"name": str(a.get("name", "")), "summary": str(a.get("summary", ""))}
            )
        else:
            approaches.append({"name": str(a), "summary": ""})
    result["known_approaches"] = approaches
    result["adjacent_fields"] = [
        _texty(a) for a in result.get("adjacent_fields", [])
    ]
    result["physical_constraints"] = [
        _texty(c) for c in result.get("physical_constraints", [])
    ]
    result["landscape"] = _texty(result.get("landscape", ""))
    subs = []
    for s in result.get("sub_problems", []):
        if isinstance(s, dict):
            subs.append(
                {"aspect": str(s.get("aspect", "")),
                 "detail": str(s.get("detail", ""))}
            )
        elif str(s).strip():
            subs.append({"aspect": str(s), "detail": ""})
    result["sub_problems"] = subs
    return result


def run_scout(llm: LLMClient, theme: str) -> dict[str, Any]:
    """偵察エージェント: 学習分布の中心(典型既知アプローチ)を明示化する。

    ここで列挙された既知アプローチは新規性指標の参照集合に登録され、
    以後の生成はこれらから「遠い」ほど高く評価される。
    """
    prompt = f"""研究テーマ: {theme}

このテーマについて、以下を JSON で出力せよ。

1. "known_approaches": このテーマに対して研究者・技術者の大多数が真っ先に
   思いつく典型的な既存アプローチ・既存製品・定番研究の一覧(15〜20件)。
   各項目は {{"name": 名称, "summary": 中核メカニズムの1〜2文の要約}}。
   ありふれた案ほど必ず含めること(この一覧は「避けるべき凡庸さの地図」として使う)。
2. "landscape": この分野の技術的現状と構造的な未解決課題の要約(300字程度)。
3. "physical_constraints": このテーマで守るべき物理的・工学的制約(5件程度)。
4. "adjacent_fields": このテーマと通常は結び付けられないが、数理構造や
   動作原理に潜在的な転用可能性がある遠隔分野(8件程度、意外なものほど良い)。
5. "sub_problems": このテーマが内包する互いに異なる下位課題・側面を
   6件列挙する。各項目は {{"aspect": 側面の短い名称, "detail": その側面で
   本当に解くべきことの1〜2文}}。テーマの表面的に目立つ側面だけでなく、
   見落とされがちだが本質的な側面(例: 双方向の意思疎通、長期的な関係性、
   本人以外の関係者への影響など)も必ず含めること。

JSON のみを出力せよ。"""
    result = llm.generate_json(
        prompt,
        system="あなたは工学分野の技術動向調査の専門家である。",
        temperature=0.4,
        what="scout",
    )
    result = _normalize_scout(result)
    log.info(
        "偵察完了: 既知アプローチ %d 件, 遠隔分野 %d 件",
        len(result.get("known_approaches", [])),
        len(result.get("adjacent_fields", [])),
    )
    return result


def generate_ideas(
    llm: LLMClient,
    theme: str,
    scout: dict[str, Any],
    operator: str,
    parents: list[Idea],
    n: int,
    temperature: float,
    guidance: list[str] | None = None,
    target_aspect: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """生成エージェント: 指定オペレータで n 件のアイディアを生成する。

    guidance: ユーザフィードバック由来の指針。生成時に最優先で尊重される。
    target_aspect: このサイクルで重点的に取り組むテーマの下位側面。
        探索が単一の側面に収束するのを防ぐ。
    """
    known = "\n".join(
        f"- {a.get('name')}: {a.get('summary')}"
        for a in scout.get("known_approaches", [])
    )
    constraints = "\n".join(f"- {c}" for c in scout.get("physical_constraints", []))
    adjacent = ", ".join(scout.get("adjacent_fields", []))

    parent_block = ""
    if parents:
        lines = []
        for p in parents:
            lines.append(f"- {p.brief()}")
            if p.critique:
                lines.append(f"  批評: {p.critique[:400]}")
        parent_block = (
            "\n【親アイディア】(これの縮小コピー・言い換えは禁止。"
            "オペレータの指示に従い発展させること)\n" + "\n".join(lines)
        )

    guidance_block = ""
    if guidance:
        guidance_block = (
            "\n【ユーザからの指針】(人間の判断であり、最優先で尊重すること)\n"
            + "\n".join(f"- {g}" for g in guidance)
        )

    aspect_block = ""
    if target_aspect and target_aspect.get("aspect"):
        aspect_block = (
            f"\n【今サイクルの重点側面】このサイクルでは特に次の側面を"
            f"本質的に解くことに焦点を当てよ(他の側面に逃げないこと):\n"
            f"- {target_aspect.get('aspect')}: {target_aspect.get('detail', '')}"
        )

    prompt = f"""研究テーマ: {theme}

【既知アプローチ一覧】(これらに類似する発想は禁止)
{known}

【物理的・工学的制約】
{constraints}

【転用候補の遠隔分野】{adjacent}
{parent_block}{guidance_block}{aspect_block}

【発想オペレータ】{OPERATORS[operator]}

上記オペレータを適用し、互いに異なる革新的アイディアを {n} 件生成せよ。
各アイディアは JSON 配列の要素として以下の形式で出力すること:
[
  {{
    "title": "簡潔で内容が伝わる日本語タイトル",
    "core_concept": "中核メカニズムの2〜3文の説明。何と何をどう結合し、なぜ既知アプローチでは得られない効果が生まれるのか",
    "source_domains": ["結合した分野1", "分野2"],
    "problem": "(1) その方法が解こうとしている問題。誰のどの困りごとが、なぜ未解決なのか",
    "approach": "(2) 既存手法では原理的に解けない点を、本手法がどのようなアプローチで解くのか。なぜこれがベストな貢献になるのか",
    "why_now": "なぜ今この提案が初めて可能になったのか。近年(概ね5年以内)に利用可能になった具体的な技術・材料・デバイス・データを1つ挙げ、それ以前は何が欠けていて不可能だったのかを述べる",
    "mechanism": "動作原理・システム構成の具体的な説明(200字以上)。主要な構成要素と信号・エネルギー・情報の流れを明示",
    "experiment_plan": "(3) 実験/解析方法の要点。解析対象とするデータ・被験体・条件と、除外する条件を明示",
    "success_criteria": "(4) 数学的・定量的な成功基準。どの量がどの閾値・関係を満たせば成功と言えるか(数式または不等式で)",
    "predicted_results": "(5) 実験・解析結果の予測。成功時に得られるはずの定量的結果と、起こりうる失敗モード",
    "transformative_impact": "実現された場合に時代や人々の生活がどう変わるか。研究上の波及と製品としての価値の両方(2〜3文)"
  }}
]
JSON のみを出力せよ。"""
    result = llm.generate_json(
        prompt, system=GENERATOR_SYSTEM, temperature=temperature,
        what=f"generate[{operator}]",
    )
    if isinstance(result, dict):
        result = [result]
    return [r for r in result if isinstance(r, dict) and r.get("core_concept")][:n]


def make_search_queries(
    llm: LLMClient, text: str, temperature: float, n: int = 4
) -> list[str]:
    """先行技術検索用の英語クエリを生成する。

    OpenAlex/arXiv/特許DB は日本語では引けないため、中核メカニズムを
    英語の技術用語に落として検索する。ブランド的な造語ではなく、
    先行技術が実際に使うであろう一般的な用語を使わせるのが肝。
    """
    prompt = f"""次の研究アイディア(または研究テーマ)について、先行技術を
学術データベース(OpenAlex, arXiv)と米国特許データベースから探すための
英語検索クエリを {n} 件作れ。

{text[:1500]}

要件:
- 提案者の造語やブランド名は使わず、当該分野の研究者・審査官が実際に使う
  一般的な英語技術用語で書くこと
- 各クエリは 3〜8 語程度の名詞句
- 中核メカニズムを別々の角度から捉えた、互いに異なるクエリにすること
- 応用先(例: pet, dog)だけでなく、基盤技術(例: fluidic logic elastomer)
  単体のクエリも必ず含めること — 他分野に同じ機構の先行技術がある場合、
  それが特許の新規性を否定する最大の要因になる

JSON で出力: {{"queries": ["query 1", "query 2", ...]}}"""
    result = llm.generate_json(
        prompt,
        system="あなたは先行技術調査(prior art search)の専門家である。",
        temperature=temperature,
        what="search_queries",
    )
    # モデルは {"queries": [...]} と [...] のどちらの形でも返しうる
    raw = result.get("queries", []) if isinstance(result, dict) else result
    queries = [str(q) for q in raw if str(q).strip()]
    return queries[:n]


CRITIC_SYSTEM = """あなたはトップジャーナル(Nature Electronics, IEEE TPAMI,
NeurIPS 等)の査読経験が豊富な編集者であり、同時に米国特許商標庁(USPTO)の
審査官経験を持つ評価者である。過大評価は分野の資源を浪費させ、過小評価は
革新の芽を摘む。採点は具体的な根拠に基づき、辛口かつ公正に行うこと。
出力は必ず指定された JSON 形式のみ。"""


def critique_idea(
    llm: LLMClient,
    theme: str,
    idea_payload: dict[str, Any],
    known_approaches_text: str,
    temperature: float,
    prior_art_text: str = "",
) -> dict[str, Any]:
    """批評エージェント: ルーブリック採点 + 総合判定 + 改善指摘。

    prior_art_text: 実在の先行技術(OpenAlex/arXiv/特許の実検索結果)。
        与えられた場合、novelty と non_obviousness はこの実文献に照らして
        採点される。LLM の記憶ではなく実在の文献が判定根拠になる。
    """
    buckets = ", ".join(DOMAIN_BUCKETS)
    prior_art_block = ""
    if prior_art_text:
        prior_art_block = f"""
【実在の先行技術】(学術DB・特許DBの実検索結果。これが §102/§103 判断の一次資料である)
{prior_art_text}

重要: novelty と non_obviousness は、上記の【実在の先行技術】に照らして
採点せよ。中核メカニズムを開示している文献が1件でもあれば novelty は
0.3 以下とし、score_rationales にその文献 ID を必ず明記すること。
複数文献の自明な組合せで到達できるなら non_obviousness は 0.4 以下とせよ。
「先行技術に見当たらない」と判断する場合も、その根拠(どの文献が最も近く、
それと本質的に何が違うのか)を具体的に述べること。
"""
    prompt = f"""研究テーマ: {theme}
{prior_art_block}

【評価対象アイディア】
タイトル: {idea_payload.get('title')}
中核概念: {idea_payload.get('core_concept')}
(1) 解く問題: {idea_payload.get('problem')}
(2) アプローチと貢献: {idea_payload.get('approach')}
機構: {idea_payload.get('mechanism')}
(3) 実験計画: {idea_payload.get('experiment_plan')}
(4) 成功基準: {idea_payload.get('success_criteria')}
(5) 結果予測: {idea_payload.get('predicted_results')}
変革インパクト(主張): {idea_payload.get('transformative_impact')}

【参考: この分野の典型既知アプローチ】(新規性・非自明性の判定に使うこと)
{known_approaches_text}

【採点基準】
{RUBRIC_DEFINITIONS}

以下の JSON を出力せよ:
{{
  "scores": {{ {", ".join(f'"{k}": 0.0' for k in RUBRIC_KEYS)} }},
  "score_rationales": {{ 各項目名: "根拠1文" }},
  "overall": 0.0,  // 上記とは独立に「総合的に見てこの研究に着手する価値」を 0-1 で直感評価
  "fatal_flaw": "致命的欠陥があれば1文、なければ null",
  "critique": "最も効果的な改善方向の指摘(2〜3文)",
  "closest_prior_art": "最も近い先行技術の ID と、それとの本質的な差分(先行技術が与えられた場合のみ。なければ null)",
  "domain_bucket": "次のうち最も近い1つ: {buckets}"
}}
JSON のみを出力せよ。"""
    return llm.generate_json(
        prompt, system=CRITIC_SYSTEM, temperature=temperature, what="critique"
    )


ADVERSARY_SYSTEM = """あなたは研究アイディアの「反証」だけを任務とする
敵対的審査官(adversarial reviewer)である。あなたの成功は、その提案が
なぜ機能しないか・なぜ新規でないか・なぜ誰も使わないかを、具体的な根拠を
挙げて示すことで測られる。

厳に戒めること:
- 提案者の言葉遣いの華やかさ(専門用語の多さ、造語)に惑わされてはならない。
  むしろ「技術用語を連結しただけで、中核の洞察が存在しない」提案を暴くのが
  あなたの最重要の仕事である。
- 「興味深い」「有望である」といった賛辞は一切不要。
- ただし、真に優れた提案に対しては、正直にそう述べよ。虚偽の欠陥を捏造して
  はならない。あなたの信頼性は、賞賛と否定を正しく使い分ける点にかかる。
出力は必ず指定された JSON 形式のみ。"""


def adversarial_review(
    llm: LLMClient,
    idea: Idea,
    prior_art_text: str,
    temperature: float,
) -> dict[str, Any]:
    """独立した敵対的審査。

    生成エージェントとは別のモデル(config の adversary_model)で実行され、
    自己採点バイアス(self-enhancement)を打ち消す。特に「バズワードの連結で
    新規に見せかけている」パターンの検出に特化している。
    """
    prior_block = (
        f"\n【実在の先行技術】\n{prior_art_text}\n" if prior_art_text else ""
    )
    prompt = f"""次の研究提案を反証せよ。
{prior_block}
タイトル: {idea.title}
中核概念: {idea.core_concept}
解く問題: {idea.problem}
アプローチ: {idea.approach}
機構: {idea.mechanism}
成功基準: {idea.success_criteria}
なぜ今か: {idea.why_now}

以下の JSON を出力せよ:
{{
  "is_buzzword_assembly": true/false,
  "buzzword_verdict": "この提案が『複数の流行技術用語を連結しただけで、中核に一つの深い洞察が存在しない』ものかを判定した理由(2文)。中核の洞察が確かに存在するなら、それが何かを1文で述べよ",
  "killer_prior_art": "この提案の新規性を実質的に否定する先行技術があればその ID と理由。なければ null",
  "fatal_objections": ["この提案が失敗する具体的な理由(物理・工学・実用のいずれか)を最大3件。各項目は根拠を伴う1〜2文"],
  "strongest_defense": "それでもこの提案に価値があるとすれば何か(1〜2文)。価値がないと判断するなら null",
  "independent_scores": {{ {", ".join(f'"{k}": 0.0' for k in RUBRIC_KEYS)} }},
  "verdict": "reject / major_revision / promising のいずれか"
}}
JSON のみを出力せよ。"""
    return llm.generate_json(
        prompt, system=ADVERSARY_SYSTEM, temperature=temperature,
        what="adversarial_review", model=llm.adversary_model,
    )


PHYSICS_SYSTEM = """あなたは物理量のオーダー見積もり(Fermi 推定)を専門とする
検査官である。提案された機構について、関与する物理量の桁を独立に見積もり、
提案が物理的に成立しうるかを判定する。

判定は数値で行うこと。「〜と考えられる」ではなく、必ず具体的な数値と単位を
挙げ、桁の比較で結論を出すこと。提案者の主張する数値を鵜呑みにせず、
物性値・定数から独立に再計算すること。
出力は必ず指定された JSON 形式のみ。"""


def order_of_magnitude_check(
    llm: LLMClient, idea: Idea, temperature: float
) -> dict[str, Any]:
    """物理量のオーダー検査(Fermi 推定)。

    LLM が自作するシミュレーションは前提ごと都合よく作られうるため、
    それとは独立に、物性値・定数からの桁計算で機構の成立性を検査する。
    トップジャーナル級の提案とバズワードの合成を分ける最も鋭い篩。
    """
    prompt = f"""次の提案の中核機構について、物理量のオーダー見積もりを行え。

タイトル: {idea.title}
機構: {idea.mechanism}
成功基準: {idea.success_criteria}

手順:
1. この機構が成立するために満たされねばならない物理的条件を2〜4件特定する
   (例: 必要なエネルギー/入手可能なエネルギー、必要な応答時間/デバイスの
   時定数、必要な力/材料が出せる力、必要な感度/センサのノイズ床)。
2. 各条件について、提案者の主張ではなく、既知の物性値・物理定数から
   「必要量」と「供給可能量」を独立に見積もる(必ず数値と単位を示す)。
3. 両者の比(margin = 供給可能量 / 必要量)を計算する。

判定基準(重要 — 過度に保守的な棄却を避けるため厳守せよ):
- margin が 1 桁(10 倍)以内の不足に留まる場合、それは工学的な設計改善
  (材料選定、寸法、駆動方式の変更)で到達しうる範囲であり、
  physically_plausible は true とし、verdict は "marginal" とせよ。
  研究提案の初期段階でこの程度の不足を「不成立」とするのは誤りである。
- physically_plausible を false とするのは、2 桁(100 倍)以上の不足があり、
  かつそれが物理法則や材料の理論限界に由来していて、設計の工夫では
  埋められない場合に限る。
- 逆に、桁が足りていても物理法則に反する機構(エネルギー保存則違反など)が
  あれば false とせよ。

JSON で出力:
{{
  "checks": [
    {{
      "quantity": "検査した物理量の名称",
      "required": "必要量(数値と単位、および算出根拠)",
      "available": "供給可能量(数値と単位、および算出根拠)",
      "margin_log10": 供給可能量/必要量 の常用対数(数値。正なら成立、負なら不足),
      "verdict": "pass / marginal / fail"
    }}
  ],
  "worst_margin_log10": 最も厳しい検査の margin_log10(数値),
  "physically_plausible": true/false,
  "summary": "総合判定の理由(2文以内)。桁が不足する場合はどの量が何桁足りないかを明示"
}}
JSON のみを出力せよ。"""
    return llm.generate_json(
        prompt, system=PHYSICS_SYSTEM, temperature=temperature,
        what="order_of_magnitude", model=llm.adversary_model,
    )


def rebut_and_revise(
    llm: LLMClient,
    idea: Idea,
    adversary: dict[str, Any],
    physics: dict[str, Any],
    prior_art_text: str,
    temperature: float,
) -> dict[str, Any]:
    """深化ループ: 反証・物理検査に対して防御し、設計を修正する。

    幅の探索(多数の案)に対して、深さの探索(一案を掘る)を担う。トップ
    ジャーナルの着眼点は一点を深く掘った先に現れるという観察に基づく。
    """
    objections = "\n".join(
        f"- {o}" for o in adversary.get("fatal_objections", [])
    )
    phys_summary = physics.get("summary", "")
    killer = adversary.get("killer_prior_art") or "なし"
    prior_block = f"\n【実在の先行技術】\n{prior_art_text}\n" if prior_art_text else ""

    prompt = f"""あなたの研究提案が敵対的審査と物理検査を受けた。
これらに正面から応答し、提案を「反証に耐える形」へ深化させよ。
{prior_block}
【元の提案】
タイトル: {idea.title}
中核概念: {idea.core_concept}
機構: {idea.mechanism}
成功基準: {idea.success_criteria}

【敵対的審査の指摘】
バズワード判定: {adversary.get('buzzword_verdict', '')}
新規性を脅かす先行技術: {killer}
致命的反論:
{objections}

【物理オーダー検査】
{phys_summary}

規則:
- 反論を無視した美辞麗句での糊塗は禁止。各反論に対し、設計変更で応えるか、
  なぜその反論が当たらないかを物理的根拠とともに述べること。
- 桁が不足する物理量が指摘された場合、それを満たす具体的な設計変更
  (材料・寸法・エネルギー源・時定数の変更)を行うこと。数字で答えよ。
- 先行技術と中核が重なる場合、中核を捨てて別の切り口へ移ってよい。
  表面的な言い換えで新規性を偽装することは厳禁。
- 華美な造語を減らし、機構を平易な物理の言葉で書き直すこと。
  真に新しい洞察は平易な言葉でこそ際立つ。

JSON で出力(元の提案と同じスキーマ):
{{
  "title": "...", "core_concept": "...", "source_domains": ["..."],
  "problem": "...", "approach": "...", "mechanism": "...",
  "why_now": "この提案が今この瞬間に初めて可能になった理由。近年利用可能になった具体的な技術・材料・データを1つ挙げ、それ以前は不可能だった理由を述べる",
  "experiment_plan": "...", "success_criteria": "...", "predicted_results": "...",
  "transformative_impact": "...",
  "rebuttals": ["各致命的反論への応答(反論と同数)"]
}}
JSON のみを出力せよ。"""
    return llm.generate_json(
        prompt, system=GENERATOR_SYSTEM, temperature=temperature,
        what="rebut_and_revise",
    )


def interpret_feedback(
    llm: LLMClient,
    feedback_text: str,
    ranked_titles: list[tuple[int, str]],
    temperature: float,
) -> dict[str, Any]:
    """フィードバック解釈エージェント。

    ユーザの自由文フィードバックを、(1) 特定アイディアへの改善指示、
    (2) 探索全体への方針、(3) 明確な評価(教師信号)に構造化する。
    番号はレポート(スコア降順)の番号と一致する。
    """
    listing = "\n".join(f"{rank}. {title}" for rank, title in ranked_titles)
    prompt = f"""現在のレポートに掲載中のアイディア一覧(番号はレポートと同一):
{listing}

【ユーザのフィードバック】
{feedback_text}

このフィードバックを構造化し、以下の JSON で出力せよ:
{{
  "targets": [
    {{
      "rank": 対象アイディアの番号(整数),
      "directive": "そのアイディアへの具体的な改善指示。改善指示がなく評価のみなら null",
      "rating": ユーザが明確な高評価/低評価を表明している場合のみ 0.0〜1.0(称賛≈0.9, 否定≈0.2)。単なる改善提案なら null
    }}
  ],
  "global_guidance": "特定のアイディアではなく探索全体・今後の方針に関わる指針があれば1〜2文で要約。なければ null"
}}

注意:
- 「N番の〜」のような参照は番号 N のアイディアを指す
- 番号が明示されずとも、タイトルや内容の言及から対象を特定できるなら特定する
- どのアイディアにも紐付かない一般的な要望は global_guidance に入れる
JSON のみを出力せよ。"""
    result = llm.generate_json(
        prompt,
        system="あなたは研究プロジェクトのフィードバックを正確に構造化する専門家である。",
        temperature=temperature,
        what="interpret_feedback",
    )
    if not isinstance(result, dict):
        return {"targets": [], "global_guidance": None}
    result.setdefault("targets", [])
    return result


def write_introduction(
    llm: LLMClient, theme: str, idea: Idea, language: str, temperature: float
) -> str:
    """執筆エージェント: 論文イントロダクション形式の本文を生成する。"""
    lang_note = (
        "日本語で執筆せよ。" if language == "ja" else "Write in English."
    )
    prompt = f"""研究テーマ領域: {theme}

以下のアイディアを、トップジャーナル投稿論文のイントロダクション
(Introduction, 1章)の文体・形式で執筆せよ。{lang_note}

タイトル: {idea.title}
中核概念: {idea.core_concept}
(1) 解く問題: {idea.problem}
(2) アプローチと貢献: {idea.approach}
なぜ今か: {idea.why_now}
機構: {idea.mechanism}
(3) 実験計画: {idea.experiment_plan}
(4) 数学的成功基準: {idea.success_criteria}
(5) 結果予測: {idea.predicted_results}
出自分野: {", ".join(idea.source_domains)}
シミュレーション検証: {idea.sim_summary or "未実施"}
物理オーダー検査: {idea.physics_summary or "未実施"}
実在の先行技術(最近傍): {idea.closest_prior_art or "未調査"}
批評での指摘(本文で先回りして防御すること): {idea.critique}

構成(トップジャーナルのイントロの定石):
1. 背景と重要性 — 分野の現状と、なぜこの問題が社会・産業にとって重要か
2. 既存研究とその限界 — 主要な既存アプローチ群(上記の実在の先行技術に
   言及すること)と、それらが原理的に到達できない点(研究ギャップ)の
   構造的な説明
3. 提案 — 本研究の中核アイディアと、ギャップを埋められる理由。
   「なぜ今それが可能になったのか」に必ず触れること
4. 貢献 — 「本研究の貢献は以下の通りである」として箇条書き3〜4点
   (最後の1点は検証計画・実現可能性に触れること)

要件:
- 800〜1200字(英語なら400〜600語)
- 誇張を避け、主張には根拠を添える学術文体
- 見出し記号は使わず、段落構成で表現する(貢献の箇条書きのみ許可)
- 誠実性(最重要): シミュレーション検証が「未実施」または「不成立」の場合、
  検証済み・実証済みと主張してはならない。不成立の場合はその結果を設計課題
  として明示し、貢献の最終項目は「検証計画」として未来形で述べること。
  成功した場合のみ、その定量結果を実証として引用してよい。
  物理オーダー検査で桁の不足が指摘されている場合も、それを隠さず、
  克服すべき技術課題として本文中に明記すること。
- 虚飾の禁止: 流行の技術用語を並べて新規性を演出してはならない。中核の
  洞察を平易な言葉で述べ、そのうえで必要な専門用語のみを使うこと。
本文のみを出力せよ。"""
    return llm.generate(
        prompt,
        system="あなたはトップジャーナルへの採録経験が豊富な研究者である。",
        temperature=temperature,
        what="write_intro",
    ).strip()


def design_simulation(
    llm: LLMClient, idea: Idea, temperature: float
) -> dict[str, Any]:
    """シミュレーション設計エージェント: 実現可能性検証スクリプトを生成する。"""
    prompt = f"""以下の研究アイディアの実現可能性の核心部分を検証する、
自己完結した Python シミュレーションを設計せよ。

タイトル: {idea.title}
中核概念: {idea.core_concept}
提案されている実験計画: {idea.experiment_plan}
提案されている数学的成功基準: {idea.success_criteria}
提案者の結果予測: {idea.predicted_results}

要件:
- 標準ライブラリ + numpy のみ使用(matplotlib・scipy・ネットワーク・ファイルI/O 禁止)
- numpy に存在しない関数を呼ばないこと。特殊関数(erf, gamma 等)は
  標準ライブラリの math モジュールを使うこと(np.erf は存在しない)
- 実行時間 60 秒以内、乱数シード固定
- アイディア全体ではなく「成立するか最も疑わしい核心機構」を1つ選んで
  単純化モデルで検証する
- 成功基準は、提案者の数学的成功基準をこの単純化モデルに翻訳して定義する
  こと(提案者の基準が曖昧・不適切な場合はより厳密な基準に置き換えてよい)
- 堅牢性(必須): スクリプト全体を try/except で囲み、いかなる例外が起きても
  最後に必ず判定行を1行出力すること。未定義変数・ゼロ除算・発散に注意する。
  外部ファイル・入力・引数に依存しないこと。
- 最後に必ず1行、次の形式で判定を出力する(print で標準出力へ):
  SIM_RESULT: {{"success": true/false, "metric_name": 値, "criterion": "成功基準の説明"}}
  success は事前に定義した定量基準を満たしたかで機械的に決めること。
  例外発生時は success:false とし criterion にエラー内容を記すこと。
  出力例(この構造を必ず守る):
  try:
      ... 本体 ...
      ok = bool(metric < threshold)
      print(f'SIM_RESULT: {{"success": {{str(ok).lower()}}, "metric": {{metric}}, "criterion": "metric<threshold"}}')
  except Exception as e:
      print(f'SIM_RESULT: {{"success": false, "metric": null, "criterion": "exception: {{e}}"}}')

JSON で出力:
{{
  "target_mechanism": "何を検証するか(1文)",
  "success_criterion": "成功と判定する定量基準(1文)",
  "script": "完全な Python コード"
}}
JSON のみを出力せよ。"""
    return llm.generate_json(
        prompt,
        system="あなたは計算科学・数値シミュレーションの専門家である。",
        temperature=temperature,
        what="design_simulation",
    )


def repair_simulation(
    llm: LLMClient, script: str, error: str, temperature: float
) -> str:
    """シミュレーション修復エージェント: エラーを1回だけ修正する。"""
    prompt = f"""以下の Python スクリプトが実行時エラーで失敗した。
検証の目的・成功基準を変えずにバグのみ修正した完全なスクリプトを返せ。

【エラー】
{error[-2000:]}

【スクリプト】
{script}

JSON で出力: {{"script": "修正済みの完全なコード"}}"""
    result = llm.generate_json(
        prompt,
        system="あなたは Python デバッグの専門家である。",
        temperature=temperature,
        what="repair_simulation",
    )
    return result.get("script", script)
