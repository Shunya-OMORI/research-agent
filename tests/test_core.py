"""API を呼ばないユニットテスト。"""
import time
from pathlib import Path

import numpy as np
import pytest

from research_agent.llm import RateLimiter, _extract_json
from research_agent.map_elites import MapElitesArchive
from research_agent.ranker import Ranker
from research_agent.rubric import composite_score
from research_agent.schema import RUBRIC_KEYS, Idea
from research_agent.vectorstore import VectorStore


# ----------------------------------------------------------------------
def test_rate_limiter_enforces_interval():
    limiter = RateLimiter(requests_per_minute=600)  # 0.1s 間隔
    limiter.wait()
    t0 = time.monotonic()
    limiter.wait()
    elapsed = time.monotonic() - t0
    assert elapsed >= 0.09


def test_rate_limiter_rejects_nonpositive():
    with pytest.raises(ValueError):
        RateLimiter(0)


# ----------------------------------------------------------------------
def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    text = 'まえがき\n```json\n[{"a": 1}]\n```\nあとがき'
    assert _extract_json(text) == [{"a": 1}]


def test_extract_json_embedded():
    text = '説明文 {"a": {"b": 2}} 後置文'
    assert _extract_json(text) == {"a": {"b": 2}}


def test_extract_json_failure():
    with pytest.raises(ValueError):
        _extract_json("JSON なし")


def test_truncated_output_is_not_retried_with_backoff():
    """出力打ち切りを一時エラー扱いで再試行すると10分ハングする(実測した回帰)。

    同じプロンプトを投げ直しても同じ結果なので、待たずに即中止すること。
    """
    import time as _time

    from research_agent.llm import LLMClient, OutputTruncatedError

    client = LLMClient.__new__(LLMClient)  # API キー不要で内部だけ検証
    client.limiter = RateLimiter(requests_per_minute=6000)
    client.max_retries = 5
    client.retry_base_wait = 20  # 再試行すれば最低20秒は待つはず
    client.call_count = 0

    calls = []

    def _always_truncated():
        calls.append(1)
        raise OutputTruncatedError("truncated")

    t0 = _time.monotonic()
    with pytest.raises(OutputTruncatedError):
        client._with_retry(_always_truncated, "deepen")
    elapsed = _time.monotonic() - t0

    assert len(calls) == 1      # 再試行しない
    assert elapsed < 1.0        # バックオフで待たない


# ----------------------------------------------------------------------
def _make_idea(score: float, novelty: float = 0.5) -> Idea:
    return Idea(
        title=f"idea-{score}",
        core_concept="test concept",
        rubric={k: score for k in RUBRIC_KEYS},
        embedding_novelty=novelty,
    )


def test_composite_score_range():
    weights = {k: 1.0 / len(RUBRIC_KEYS) for k in RUBRIC_KEYS}
    idea = _make_idea(0.8, novelty=0.6)
    s = composite_score(idea, weights, 0.15, 0.05)
    assert s == pytest.approx(0.8 + 0.15 * 0.6, abs=1e-3)


def test_composite_score_sim_bonus_and_penalty():
    weights = {k: 1.0 / len(RUBRIC_KEYS) for k in RUBRIC_KEYS}
    idea = _make_idea(0.5, novelty=0.0)
    base = composite_score(idea, weights, 0.0, 0.1)
    idea.sim_attempted = True
    idea.sim_success = True
    assert composite_score(idea, weights, 0.0, 0.1) == pytest.approx(base + 0.1)
    idea.sim_success = False
    assert composite_score(idea, weights, 0.0, 0.1) == pytest.approx(base - 0.05)


# --- 報酬ハッキング対策(外部検証) ------------------------------------
WEIGHTS = {k: 1.0 / len(RUBRIC_KEYS) for k in RUBRIC_KEYS}
PENALTIES = {
    "novelty_divergence": 0.3,
    "buzzword": 0.2,
    "physics_implausible": 0.25,
    "adversary_reject": 0.15,
    "unverified": 0.25,
}


def _verified(idea: Idea) -> Idea:
    """独立審査を受けた状態にする(未検証割引を外す)。"""
    idea.physics_checked = True
    idea.physics_plausible = True
    idea.adversary_scores = dict(idea.rubric)
    return idea


def test_unverified_ideas_are_discounted():
    """審査を免れた案が楽観スコアのまま上位に居座る逆転を防ぐ(実測した回帰)。

    独立審査は上位案にしか掛けられないため、審査を受けた案だけが減点される。
    そのままでは「審査されない方が得」になり、外部検証層が骨抜きになる。
    """
    # 未審査だが素点は高い案
    unverified = _make_idea(0.65, novelty=0.15)
    # 審査を通り、やや素点は低いが物理的に成立する案
    verified = _verified(_make_idea(0.60, novelty=0.15))

    s_unverified = composite_score(
        unverified, WEIGHTS, 0.15, 0.0, penalties=PENALTIES
    )
    s_verified = composite_score(
        verified, WEIGHTS, 0.15, 0.0, penalties=PENALTIES
    )
    # 検証を通った案のほうが上に来る(これが担保したい性質)
    assert s_verified > s_unverified

    # 内訳: 素点 + 埋め込み新規性 − 新規性乖離 − 未検証割引
    expected = (
        0.65 + 0.15 * 0.15 - 0.3 * (0.65 - 0.15) - 0.25
    )
    assert s_unverified == pytest.approx(expected, abs=1e-3)

    # 未検証割引を外せば、素点の高い未審査案のほうが上に来てしまう
    # (= この割引だけが逆転を防いでいる)
    no_discount = {**PENALTIES, "unverified": 0.0}
    assert composite_score(
        unverified, WEIGHTS, 0.15, 0.0, penalties=no_discount
    ) > composite_score(
        verified, WEIGHTS, 0.15, 0.0, penalties=no_discount
    )


def test_novelty_divergence_penalty():
    """『新規と自称するが実測距離が小さい』案は減点される。"""
    honest = _make_idea(0.5, novelty=0.9)
    honest.rubric["novelty"] = 0.9  # 主張 0.9、実測 0.9 → 乖離なし
    inflated = _make_idea(0.5, novelty=0.1)
    inflated.rubric["novelty"] = 0.9  # 主張 0.9、実測 0.1 → 乖離 0.8

    s_honest = composite_score(honest, WEIGHTS, 0.0, 0.0, penalties=PENALTIES)
    s_inflated = composite_score(
        inflated, WEIGHTS, 0.0, 0.0, penalties=PENALTIES
    )
    # ルーブリック加重和は同一なので、差は乖離ペナルティのみ
    assert s_honest - s_inflated == pytest.approx(0.3 * 0.8, abs=1e-3)


def test_buzzword_and_physics_penalties():
    # 基準は「審査を通り、物理的にも成立した案」
    base = composite_score(
        _verified(_make_idea(0.8, novelty=0.8)), WEIGHTS, 0.0, 0.0,
        penalties=PENALTIES,
    )
    idea = _verified(_make_idea(0.8, novelty=0.8))
    idea.is_buzzword_assembly = True
    idea.physics_plausible = False
    idea.physics_margin_log10 = -3.0  # 3桁不足 = 致命的 → 満額の減点
    idea.adversary_verdict = "reject"
    penalized = composite_score(idea, WEIGHTS, 0.0, 0.0, penalties=PENALTIES)
    assert base - penalized == pytest.approx(0.2 + 0.25 + 0.15, abs=1e-3)


def test_physics_penalty_scales_with_shortfall():
    """一律減点だと全案が同じだけ沈み、選別できなくなる(実測した回帰)。"""
    base = composite_score(
        _verified(_make_idea(0.8, novelty=0.8)), WEIGHTS, 0.0, 0.0,
        penalties=PENALTIES,
    )

    def _penalty_for(margin: float) -> float:
        idea = _verified(_make_idea(0.8, novelty=0.8))
        idea.physics_plausible = False
        idea.physics_margin_log10 = margin
        return base - composite_score(
            idea, WEIGHTS, 0.0, 0.0, penalties=PENALTIES
        )

    mild = _penalty_for(-0.3)     # わずかに足りない
    severe = _penalty_for(-2.5)   # 2.5桁足りない
    fatal = _penalty_for(-6.0)    # 桁違いに足りない
    assert mild < severe < fatal   # 不足が重いほど重く減点される
    assert fatal == pytest.approx(0.25, abs=1e-3)       # 上限は満額
    assert mild == pytest.approx(0.25 * 0.3, abs=1e-3)  # 最低 severity

    # 物理的に成立する案は減点されない
    ok = _verified(_make_idea(0.8, novelty=0.8))
    ok.physics_margin_log10 = -0.1
    assert composite_score(
        ok, WEIGHTS, 0.0, 0.0, penalties=PENALTIES
    ) == pytest.approx(base)


def test_adversary_scores_take_pessimistic_side():
    """独立審査が厳しければ、そちらが採用される(自己過大評価の打消し)。"""
    idea = _make_idea(0.9, novelty=0.9)
    idea.rubric["novelty"] = 0.9
    generous = composite_score(idea, WEIGHTS, 0.0, 0.0, penalties=PENALTIES)
    # 敵対審査は novelty を 0.2 と判定
    idea.adversary_scores = {k: 0.9 for k in RUBRIC_KEYS}
    idea.adversary_scores["novelty"] = 0.2
    strict = composite_score(idea, WEIGHTS, 0.0, 0.0, penalties=PENALTIES)
    assert strict < generous
    # 悲観側 novelty=0.2 は実測 0.9 を下回るので乖離ペナルティは掛からない
    assert strict == pytest.approx(
        generous - (0.9 - 0.2) / len(RUBRIC_KEYS), abs=1e-3
    )


def test_composite_score_never_negative():
    idea = _make_idea(0.0, novelty=0.0)
    idea.is_buzzword_assembly = True
    idea.physics_checked = True
    idea.physics_plausible = False
    idea.adversary_verdict = "reject"
    assert composite_score(
        idea, WEIGHTS, 0.0, 0.0, penalties=PENALTIES
    ) == 0.0


# ----------------------------------------------------------------------
def test_archive_insert_and_replace():
    archive = MapElitesArchive(novelty_bins=5)
    weak = _make_idea(0.3, novelty=0.5)
    weak.composite = 0.3
    strong = _make_idea(0.9, novelty=0.5)
    strong.composite = 0.9
    assert archive.try_insert(weak, "llm_agents")
    assert archive.try_insert(strong, "llm_agents")  # 同セルで置換
    assert not archive.try_insert(weak, "llm_agents")
    assert len(archive.cells) == 1
    assert archive.best_score == 0.9


def test_archive_diversity_cells():
    archive = MapElitesArchive(novelty_bins=5)
    low = _make_idea(0.5, novelty=0.1)
    low.composite = 0.5
    high = _make_idea(0.5, novelty=0.9)
    high.composite = 0.5
    archive.try_insert(low, "robotics_control")
    archive.try_insert(high, "robotics_control")
    assert len(archive.cells) == 2  # 新規性ビンが異なる


def test_archive_roundtrip(tmp_path: Path):
    archive = MapElitesArchive(novelty_bins=5)
    idea = _make_idea(0.7)
    idea.composite = 0.7
    archive.try_insert(idea, "circuits_devices")
    path = tmp_path / "archive.json"
    archive.save(path)
    loaded = MapElitesArchive.load(path, novelty_bins=5)
    assert len(loaded.cells) == 1
    restored = next(iter(loaded.cells.values()))
    assert restored.title == idea.title
    assert restored.composite == idea.composite


def test_archive_unknown_bucket_fallback():
    archive = MapElitesArchive(novelty_bins=5)
    idea = _make_idea(0.5)
    idea.composite = 0.5
    assert archive.try_insert(idea, "unknown_domain")
    assert next(iter(archive.cells))[0] == "llm_agents"


# ----------------------------------------------------------------------
def test_idea_roundtrip(tmp_path: Path):
    idea = _make_idea(0.6)
    idea.source_domains = ["mycology", "photonics"]
    path = idea.save(tmp_path)
    loaded = Idea.load(path)
    assert loaded.to_dict() == idea.to_dict()


def test_idea_from_dict_ignores_unknown_fields():
    idea = Idea.from_dict({"title": "t", "unknown_field": 1})
    assert idea.title == "t"


def test_idea_from_payload_carries_structured_fields():
    payload = {
        "title": "T", "core_concept": "C",
        "problem": "P", "approach": "A", "experiment_plan": "E",
        "success_criteria": "S", "predicted_results": "R",
        "mechanism": "M", "transformative_impact": "I",
        "source_domains": ["d1", "d2"],
        "extra_ignored": "x",
    }
    idea = Idea.from_payload(payload, cycle=3, operator="teaching_away",
                             parent_id="p1")
    assert idea.problem == "P"
    assert idea.success_criteria == "S"
    assert idea.predicted_results == "R"
    assert idea.source_domains == ["d1", "d2"]
    assert idea.cycle == 3
    assert idea.parent_id == "p1"
    # 構造化フィールドは永続化往復でも保持される
    assert Idea.from_dict(idea.to_dict()).approach == "A"


class _FakeLLM:
    """generate_json の戻り値だけを差し替えるスタブ。"""

    def __init__(self, payload):
        self.payload = payload
        self.adversary_model = "fake-adversary"

    def generate_json(self, prompt, **kwargs):
        return self.payload


def test_make_search_queries_accepts_dict_or_bare_list():
    """LLM は {"queries": [...]} と [...] のどちらでも返しうる(実ランで発生)。"""
    from research_agent.agents import make_search_queries

    wrapped = _FakeLLM({"queries": ["soft actuator", "dog anxiety", ""]})
    assert make_search_queries(wrapped, "text", 0.2) == [
        "soft actuator", "dog anxiety"
    ]

    bare = _FakeLLM(["fluidic logic elastomer", "pet monitoring"])
    assert make_search_queries(bare, "text", 0.2) == [
        "fluidic logic elastomer", "pet monitoring"
    ]

    assert make_search_queries(_FakeLLM({"queries": []}), "text", 0.2) == []


def test_build_epo_cql_uses_outer_terms_when_narrowing():
    """語数を削るとき先頭2語を採ると意味がずれる(実 API で確認した回帰)。

    "pet separation anxiety monitoring" の先頭2語 "pet and separation" は
    PET 樹脂の分離膜特許を引いてしまった。両端 "pet and monitoring" なら
    動物の見守り特許(JP2022151455A 等)に当たる。
    """
    from research_agent.literature import _build_epo_cql

    q = "pet separation anxiety monitoring device"
    # device はストップワード。内容語は pet/separation/anxiety/monitoring
    assert _build_epo_cql(q, 3) == 'ta="pet" and ta="separation" and ta="anxiety"'
    assert _build_epo_cql(q, 2) == 'ta="pet" and ta="monitoring"'  # 両端
    # 語数が足りなければそのまま
    assert _build_epo_cql("soft actuator", 3) == 'ta="soft" and ta="actuator"'
    # フレーズ完全一致にしない(実 API で 404 になる)
    assert '"soft actuator"' not in _build_epo_cql("soft actuator", 3)
    assert _build_epo_cql("a of the", 3) == ""


def test_parse_epo_response_handles_jp_patents_and_folded_lists():
    """EPO OPS のレスポンス。要素が1件だと配列が dict に畳まれる点に注意。"""
    from research_agent.literature import _parse_epo_response

    data = {
        "ops:world-patent-data": {
            "ops:biblio-search": {
                "ops:search-result": {
                    "exchange-documents": [
                        {
                            "exchange-document": {  # 1件なので dict に畳まれる
                                "@country": "JP",
                                "@doc-number": "2019123456",
                                "@kind": "A",
                                "bibliographic-data": {
                                    "invention-title": [
                                        {"@lang": "ja", "$": "ペット監視装置"},
                                        {"@lang": "en", "$": "Pet monitoring device"},
                                    ],
                                    "publication-reference": {
                                        "document-id": {
                                            "date": {"$": "20190725"}
                                        }
                                    },
                                },
                                "abstract": {"p": {"$": "A device for pets."}},
                            }
                        },
                        {
                            "exchange-document": {
                                "@country": "US",
                                "@doc-number": "10123456",
                                "@kind": "B2",
                                "bibliographic-data": {
                                    "invention-title": {"$": "Soft actuator"}
                                },
                            }
                        },
                        # 名称なしは捨てる
                        {"exchange-document": {"bibliographic-data": {}}},
                    ]
                }
            }
        }
    }
    arts = _parse_epo_response(data)
    assert len(arts) == 2

    jp = arts[0]
    assert jp.source == "epo"
    assert jp.ident == "JP2019123456A"     # 日本特許が引けている
    assert jp.title == "Pet monitoring device"  # 英語名称を優先
    assert jp.abstract == "A device for pets."
    assert jp.year == 2019

    assert arts[1].ident == "US10123456B2"
    assert arts[1].title == "Soft actuator"

    # 想定外の構造でも落ちない
    assert _parse_epo_response({}) == []
    assert _parse_epo_response({"ops:world-patent-data": {}}) == []


def test_parse_odp_response():
    """USPTO ODP のレスポンス(旧 PatentsView からの移行先)のパース。"""
    from research_agent.literature import _parse_odp_response

    data = {
        "patentFileWrapperDataBag": [
            {
                "applicationNumberText": "16123456",
                "applicationMetaData": {
                    "inventionTitle": "Pet monitoring device",
                    "abstractText": "A device for monitoring pets.",
                    "filingDate": "2019-05-01",
                },
            },
            # 要約が親側にあり、リストで返るケース(格納位置の揺れ)
            {
                "applicationNumberText": "17999999",
                "applicationMetaData": {"inventionTitle": "Soft actuator"},
                "abstractText": ["A soft", "actuator."],
            },
            # タイトルなしは捨てる
            {"applicationMetaData": {}},
        ]
    }
    arts = _parse_odp_response(data)
    assert len(arts) == 2
    assert arts[0].source == "uspto"
    assert arts[0].ident == "16123456"
    assert arts[0].year == 2019
    assert "monitoring pets" in arts[0].abstract
    assert arts[1].abstract == "A soft actuator."
    # 想定外の構造でも落ちない
    assert _parse_odp_response({}) == []


def test_literature_invert_abstract():
    from research_agent.literature import PriorArt, _invert_abstract

    inverted = {"Soft": [0], "robotic": [1], "gripper": [2]}
    assert _invert_abstract(inverted) == "Soft robotic gripper"
    assert _invert_abstract(None) == ""

    art = PriorArt(
        source="openalex", ident="W123", title="A soft gripper",
        abstract="We  present\na  gripper.", year=2021,
    )
    assert art.as_text() == "A soft gripper: We present a gripper."
    assert "W123" in art.citation() and "2021" in art.citation()


def test_simulator_runs_with_relative_workdir(tmp_path, monkeypatch):
    # sim全滅の原因だった相対 workdir + cwd 二重結合の回帰テスト
    import os
    from research_agent.simulator import run_script

    monkeypatch.chdir(tmp_path)
    rel = Path("runs") / "x" / "sims"
    script = 'print(\'SIM_RESULT: {"success": true, "metric": 1}\')'
    outcome = run_script(script, rel, "abc", timeout_sec=30)
    assert outcome.ran and outcome.success


# ----------------------------------------------------------------------
def test_ranker_fallback_weights(tmp_path: Path):
    base = {k: 1.0 / len(RUBRIC_KEYS) for k in RUBRIC_KEYS}
    ranker = Ranker(base, tmp_path / "hist.json")
    assert ranker.weights == base  # 学習前は固定重み
    assert not ranker.retrain()  # サンプル不足では学習しない


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_vectorstore_add_and_dedupe(tmp_path: Path):
    store = VectorStore(tmp_path / "kb.db")
    texts = ["アイディアA", "アイディアB"]
    vecs = np.vstack([_unit([1, 0, 0]), _unit([0, 1, 0])])
    assert store.add(texts, vecs, kind="idea", source="test") == 2
    # 同一テキストは重複排除される
    assert store.add(texts, vecs, kind="idea", source="test") == 0
    assert store.count == 2
    assert store.missing(["アイディアA", "アイディアC"]) == ["アイディアC"]


def test_vectorstore_max_similarity(tmp_path: Path):
    store = VectorStore(tmp_path / "kb.db")
    store.add(
        ["x軸", "y軸"],
        np.vstack([_unit([1, 0, 0]), _unit([0, 1, 0])]),
        kind="corpus", source="test",
    )
    q = np.vstack([_unit([1, 0.1, 0]), _unit([0, 0, 1])])
    sims = store.max_similarity(q)
    assert sims[0] > 0.9   # x軸 とほぼ同方向 → 高類似
    assert sims[1] < 0.01  # 直交 → 低類似(=高新規性)


def test_vectorstore_persistence(tmp_path: Path):
    path = tmp_path / "kb.db"
    store = VectorStore(path)
    store.add(["永続化テスト"], _unit([1, 1, 0])[None, :], "idea", "test")
    store.close()
    reopened = VectorStore(path)
    assert reopened.count == 1
    assert reopened.missing(["永続化テスト"]) == []


def test_vectorstore_exclude_source_removes_self_search_bias(tmp_path: Path):
    """自分のために引いた文献を含めたまま測ると新規性が常に 0 になる回帰。

    検索クエリはアイディア本文から作るので、得られた文献は必ずそのアイディアと
    意味的に近い。除外しないと「検索が上手いほど新規性が消える」。
    """
    store = VectorStore(tmp_path / "kb.db")
    # そのアイディアのために引いた、ほぼ同一方向の文献
    store.add(["自己検索で引いた文献"], _unit([1, 0, 0])[None, :],
              kind="prior_art", source="idea:abc")
    # テーマ全体の参照集合(遠い)
    store.add(["テーマの既知アプローチ"], _unit([0, 1, 0])[None, :],
              kind="known_approach", source="theme")

    query = _unit([1, 0.02, 0])[None, :]  # アイディア自身に相当

    # 除外しないと最近傍が自分の検索結果になり、類似度≈1(=新規性0)
    assert store.max_similarity(query)[0] > 0.99
    # 自分の検索由来を外すと、テーマ参照集合との距離が正しく測れる
    assert store.max_similarity(query, exclude_source="idea:abc")[0] < 0.1
    # 除外しても DB からは消えない(他のアイディアの判定には使われる)
    assert store.count == 2


def test_vectorstore_empty_returns_neutral(tmp_path: Path):
    store = VectorStore(tmp_path / "kb.db")
    sims = store.max_similarity(np.vstack([_unit([1, 0, 0])]))
    assert sims[0] == pytest.approx(0.5)


def test_ranked_elites_order_matches_report_numbering():
    archive = MapElitesArchive(novelty_bins=5)
    for score, bucket in [(0.5, "llm_agents"), (0.9, "bio_neuro"),
                          (0.7, "comms_networks")]:
        idea = _make_idea(score)
        idea.composite = score
        archive.try_insert(idea, bucket)
    ranked = sorted(
        archive.cells.values(), key=lambda i: i.composite, reverse=True
    )
    assert [i.composite for i in ranked] == [0.9, 0.7, 0.5]


def test_ranker_learns_with_enough_samples(tmp_path: Path):
    pytest.importorskip("sklearn")
    base = {k: 1.0 / len(RUBRIC_KEYS) for k in RUBRIC_KEYS}
    ranker = Ranker(base, tmp_path / "hist.json")
    # novelty が overall を強く説明するデータを合成
    for i in range(20):
        idea = _make_idea(0.5)
        idea.rubric["novelty"] = i / 20.0
        ranker.record(idea, overall=i / 20.0)
    assert ranker.retrain()
    assert ranker.weights["novelty"] > base["novelty"]
    total = sum(ranker.weights.values())
    assert total == pytest.approx(1.0, abs=0.05)
