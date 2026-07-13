"""オーケストレータ。

進化ループ全体を統括する。設計原則:
- 状態は全てディスク(run ディレクトリ)に置き、サブエージェント呼び出しは
  ステートレス。よって実行時間が24時間を超えてもコンテキストは肥大しない。
- サイクル毎にアーカイブ・状態を保存し、中断後は --resume で再開できる。
- 収束条件: ベストスコアの改善も新セルの開拓も patience サイクル連続で
  起きなければ「改善の余地なし」とみなして終了する。
"""
from __future__ import annotations

import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from . import agents
from .config import PROJECT_ROOT, Config
from .literature import LiteratureSearch, PriorArt
from .llm import LLMClient
from .map_elites import MapElitesArchive
from .novelty import NoveltyIndex
from .ranker import Ranker
from .vectorstore import VectorStore
from .rubric import composite_score
from .schema import RUBRIC_KEYS, Idea
from .simulator import run_script

log = logging.getLogger("research_agent.orchestrator")

# synergy_fusion と refine は親が必要なため通常ローテーションから分離
EXPLORE_OPERATORS = [
    "cross_domain_blend",
    "constraint_inversion",
    "scale_shift",
    "teaching_away",
]


class Orchestrator:
    def __init__(self, config: Config, run_dir: Path):
        self.cfg = config
        self.run_dir = run_dir
        self.ideas_dir = run_dir / "ideas"
        self.sims_dir = run_dir / "sims"
        self.state_path = run_dir / "state.json"
        self.archive_path = run_dir / "archive.json"
        self.scout_path = run_dir / "scout.json"

        self.llm = LLMClient(config)
        db_path = PROJECT_ROOT / config.get(
            "knowledge", "vectordb_path", default="data/vectordb/knowledge.db"
        )
        self.store = VectorStore(db_path)
        self.novelty = NoveltyIndex(self.llm, self.store)
        self.lit_enabled = config.get("literature", "enabled", default=True)
        self.lit = LiteratureSearch(
            email=config.get(
                "literature", "email", default="research-agent@example.com"
            ),
            max_results=config.get("literature", "max_results", default=8),
            enable_patents=config.get(
                "literature", "enable_patents", default=True
            ),
            priority_countries=config.get(
                "literature", "epo_priority_countries", default=["JP", "US"]
            ),
        )
        self.archive = MapElitesArchive(
            novelty_bins=config.get("search", "novelty_bins", default=5)
        )
        self.ranker = Ranker(
            base_weights=config.get("evaluation", "weights", default={}),
            history_path=run_dir / "ranker_history.json",
        )
        self.rng = random.Random(0)
        self.scout: dict[str, Any] = {}
        self.state: dict[str, Any] = {
            "theme": "",
            "cycle": 0,
            "best_history": [],
            "stall_count": 0,
            "user_guidance": [],  # ユーザフィードバック由来のグローバル指針
        }

        self.t_gen = config.get("llm", "temperature_generate", default=1.0)
        self.t_eval = config.get("llm", "temperature_evaluate", default=0.2)

    # ------------------------------------------------------------------
    # 状態の保存・復元
    # ------------------------------------------------------------------
    def save_state(self) -> None:
        self.archive.save(self.archive_path)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)

    def resume(self) -> None:
        with open(self.state_path, encoding="utf-8") as f:
            self.state = json.load(f)
        with open(self.scout_path, encoding="utf-8") as f:
            self.scout = agents._normalize_scout(json.load(f))
        self.archive = MapElitesArchive.load(
            self.archive_path,
            novelty_bins=self.cfg.get("search", "novelty_bins", default=5),
        )
        self.state.setdefault("user_guidance", [])
        # ベクトル DB は永続なので再埋め込みは不要。コーパス・偵察結果は
        # 重複排除付きで ensure するだけ(既存分の API コストはゼロ)。
        self.novelty.load_corpus(
            PROJECT_ROOT / "data" / "corpus" / "seed_corpus.jsonl"
        )
        known_texts = [
            f"{a.get('name', '')}: {a.get('summary', '')}"
            for a in self.scout.get("known_approaches", [])
        ]
        self.novelty.ensure_texts(
            known_texts, kind="known_approach", source=self.run_dir.name
        )
        self.ranker.retrain()
        log.info(
            "レジューム: cycle=%d, アーカイブ %d セル, ベクトルDB %d 件",
            self.state["cycle"], len(self.archive.cells), self.novelty.size,
        )

    # ------------------------------------------------------------------
    # セットアップ
    # ------------------------------------------------------------------
    def _ground_prior_art(
        self, text: str, n_queries: int, tag: str
    ) -> list[PriorArt]:
        """実在の論文・特許を検索し、新規性の参照集合(ベクトルDB)へ登録する。

        これがシステムの外部接地点である。これがない限り新規性は
        「LLM の記憶内での自己申告」に留まり、特許性の判断は原理的に不可能。
        """
        if not self.lit_enabled:
            return []
        try:
            queries = agents.make_search_queries(
                self.llm, text, self.t_eval, n=n_queries
            )
            arts = self.lit.search_all(queries)
        except Exception:
            log.exception("先行技術検索に失敗 — 文献なしで続行")
            return []
        if not arts:
            return []

        # 特許検索は再現率優先で広く引くため無関係な文献が混入する
        # (例: "pet" が PET 樹脂の特許を拾う)。埋め込みで関連度を測り、
        # 本当に近いものだけを参照集合と批評へ渡す。
        keep = self.cfg.get("literature", "keep_relevant", default=15)
        try:
            idxs = self.novelty.filter_relevant(
                text, [a.as_text() for a in arts], top_k=keep
            )
            dropped = len(arts) - len(idxs)
            arts = [arts[i] for i in idxs]
            if dropped:
                log.info("先行技術: 無関係な %d 件を除外(残 %d 件)",
                         dropped, len(arts))
        except Exception:
            log.exception("関連度フィルタに失敗 — 全件を採用して続行")

        if arts:
            self.novelty.ensure_texts(
                [a.as_text() for a in arts], kind="prior_art", source=tag
            )
        return arts

    def setup(self, theme: str) -> None:
        self.state["theme"] = theme
        self.ideas_dir.mkdir(parents=True, exist_ok=True)
        self.sims_dir.mkdir(parents=True, exist_ok=True)

        corpus = PROJECT_ROOT / "data" / "corpus" / "seed_corpus.jsonl"
        self.novelty.load_corpus(corpus)

        # テーマ全体の先行技術を実検索し、新規性の基準線を実文献に据える
        log.info("テーマの先行技術を外部DB(OpenAlex/arXiv/特許)から検索…")
        arts = self._ground_prior_art(
            theme,
            self.cfg.get("literature", "theme_queries", default=5),
            tag="theme",
        )
        with open(self.run_dir / "prior_art.json", "w", encoding="utf-8") as f:
            json.dump(
                [a.__dict__ for a in arts], f, ensure_ascii=False, indent=2
            )

        log.info("偵察エージェントを起動(学習分布の中心を明示化)…")
        self.scout = agents.run_scout(self.llm, theme)
        with open(self.scout_path, "w", encoding="utf-8") as f:
            json.dump(self.scout, f, ensure_ascii=False, indent=2)

        known_texts = [
            f"{a.get('name', '')}: {a.get('summary', '')}"
            for a in self.scout.get("known_approaches", [])
        ]
        self.novelty.ensure_texts(
            known_texts, kind="known_approach", source=self.run_dir.name
        )
        self.save_state()

    # ------------------------------------------------------------------
    # 1サイクル
    # ------------------------------------------------------------------
    def _known_text(self) -> str:
        return "\n".join(
            f"- {a.get('name')}: {a.get('summary')}"
            for a in self.scout.get("known_approaches", [])
        )

    def _choose_operator(self, cycle: int) -> tuple[str, list[Idea]]:
        synergy_interval = self.cfg.get("search", "synergy_interval", default=4)
        elites = list(self.archive.cells.values())

        # 定期的に synergy(相性の良いエリートの融合)を試みる
        if synergy_interval and cycle % synergy_interval == 0 and len(elites) >= 2:
            parents = self.archive.sample_parents(2, self.rng)
            return "synergy_fusion", parents

        # 批評で改善余地が指摘されているエリートがいれば時々 refine
        refinable = [e for e in elites if e.critique and e.composite > 0]
        if refinable and self.rng.random() < 0.25:
            return "refine", [self.rng.choice(refinable)]

        op = EXPLORE_OPERATORS[cycle % len(EXPLORE_OPERATORS)]
        parents = self.archive.sample_parents(1, self.rng)
        return op, parents

    def _rescore(self, idea: Idea) -> None:
        """複合スコアを現在の重み・ペナルティで再計算する。"""
        idea.composite = composite_score(
            idea,
            self.ranker.weights,
            self.cfg.get("evaluation", "embedding_novelty_weight", default=0.15),
            self.cfg.get("evaluation", "simulation_bonus", default=0.05),
            penalties=self.cfg.get("evaluation", "penalties", default={}),
        )

    def _evaluate(
        self,
        idea: Idea,
        payload: dict[str, Any],
        embedding_novelty: float,
        prior_art_text: str = "",
    ) -> str:
        """批評 → 複合スコア。idea を更新し、領域バケットを返す。

        prior_art_text が与えられた場合、novelty/non_obviousness は実在の
        先行技術に照らして採点される(§102/§103 の実質的判断)。
        """
        review = agents.critique_idea(
            self.llm, self.state["theme"], payload, self._known_text(),
            self.t_eval, prior_art_text=prior_art_text,
        )
        scores = review.get("scores", {})
        idea.rubric = {k: float(scores.get(k, 0.0)) for k in RUBRIC_KEYS}
        idea.critique = str(review.get("critique", ""))
        fatal = review.get("fatal_flaw")
        if fatal and str(fatal).lower() != "null":
            idea.critique = f"[致命的欠陥] {fatal} / {idea.critique}"
        closest = review.get("closest_prior_art")
        if closest and str(closest).lower() != "null":
            idea.closest_prior_art = str(closest)
        idea.embedding_novelty = embedding_novelty
        self._rescore(idea)
        self.ranker.record(idea, float(review.get("overall", 0.0)))
        idea.save(self.ideas_dir)
        return review.get("domain_bucket", "llm_agents")

    # ------------------------------------------------------------------
    def _scrutinize(self, idea: Idea, prior_art_text: str) -> dict[str, Any]:
        """独立審査: 敵対的レビュー(別モデル)+ 物理オーダー検査。

        生成モデルの自己採点バイアスと、バズワード合成による新規性の偽装、
        物理的に成立しない機構を、ここで機械的に落とす。
        """
        adversary = agents.adversarial_review(
            self.llm, idea, prior_art_text, self.t_eval
        )
        idea.adversary_verdict = str(adversary.get("verdict", ""))
        idea.is_buzzword_assembly = bool(
            adversary.get("is_buzzword_assembly", False)
        )
        adv_scores = adversary.get("independent_scores", {}) or {}
        idea.adversary_scores = {
            k: float(adv_scores.get(k, idea.rubric.get(k, 0.0)))
            for k in RUBRIC_KEYS
        }
        killer = adversary.get("killer_prior_art")
        if killer and str(killer).lower() != "null":
            idea.closest_prior_art = str(killer)

        physics = agents.order_of_magnitude_check(self.llm, idea, self.t_eval)
        idea.physics_checked = True
        idea.physics_plausible = bool(physics.get("physically_plausible", True))
        try:
            margin = float(physics.get("worst_margin_log10", 0.0))
        except (TypeError, ValueError):
            margin = 0.0
        # LLM は稀に -999 のような外れ値を返す(実測)。物理量の桁として
        # 意味のある範囲に丸め、スコアが壊れないようにする。
        idea.physics_margin_log10 = float(min(max(margin, -12.0), 12.0))
        idea.physics_summary = str(physics.get("summary", ""))

        self._rescore(idea)
        idea.save(self.ideas_dir)
        log.info(
            "  独立審査「%s」 verdict=%s buzzword=%s physics=%s(%.1f桁) "
            "→ composite=%.3f",
            idea.title, idea.adversary_verdict, idea.is_buzzword_assembly,
            "OK" if idea.physics_plausible else "NG",
            idea.physics_margin_log10, idea.composite,
        )
        return {"adversary": adversary, "physics": physics}

    def _deepen(
        self,
        idea: Idea,
        prior_art_text: str,
        rounds: int,
        prior_art_tag: str | None = None,
    ) -> Idea:
        """深化ループ: 反証 → 物理検査 → 反論・修正を rounds 回繰り返す。

        幅の探索(多数の案)と対をなす深さの探索。修正版が元より高スコアなら
        それを採用する(悪化した場合は元を保持し、無駄な劣化を防ぐ)。
        """
        current = idea
        # 審査結果はラウンドをまたいで持ち回す。各ラウンドの末尾で改良版を
        # 審査するので、次ラウンドの冒頭で同じ案を審査し直してはならない。
        # (二重審査は API を浪費するうえ、判定が揺れてスコアが乱高下する。
        #  実測で同一案が 0.539 → 0.069 と振れた)
        try:
            scrutiny = self._scrutinize(current, prior_art_text)
        except Exception:
            log.exception("独立審査に失敗 — 深化を行わず元の案を保持")
            return current

        for r in range(rounds):
            # 深化は「あれば良い」工程。ここで落としてサイクル全体を失うより、
            # 打ち切って元の案を残すほうがよい(実測で JSON 切れが起きた)。
            try:
                payload = agents.rebut_and_revise(
                    self.llm, current, scrutiny["adversary"],
                    scrutiny["physics"], prior_art_text, self.t_gen,
                )
            except Exception:
                log.exception("深化 R%d に失敗 — 元の案を保持して打ち切り", r + 1)
                break
            if not payload.get("core_concept"):
                break
            revised = Idea.from_payload(
                payload, cycle=current.cycle, operator="deepen",
                parent_id=current.id,
            )
            revised.depth = current.depth + 1
            revised.prior_art = current.prior_art
            # 改良版も、親のために引いた文献は新規性計算から外す(同じ自己
            # 検索バイアスがかかるため)
            try:
                nov = self.novelty.score(
                    [revised.core_concept], exclude_source=prior_art_tag
                )[0]
                bucket = self._evaluate(revised, payload, nov, prior_art_text)
                scrutiny = self._scrutinize(revised, prior_art_text)
            except Exception:
                log.exception("深化 R%d の評価に失敗 — 打ち切り", r + 1)
                break
            log.info(
                "  深化 R%d: %.3f → %.3f 「%s」",
                r + 1, current.composite, revised.composite, revised.title,
            )
            if revised.composite <= current.composite:
                log.info("  深化で改善せず — 元の案を保持して打ち切り")
                break
            self.archive.try_insert(revised, bucket)
            self.novelty.ensure_texts(
                [revised.core_concept], kind="idea", source=f"idea:{revised.id}"
            )
            current = revised
        return current

    def _simulate(self, idea: Idea) -> None:
        """実現可能性シミュレーション(1回の修復リトライ付き)。"""
        log.info("シミュレーション設計: 「%s」", idea.title)
        design = agents.design_simulation(self.llm, idea, self.t_eval)
        script = design.get("script", "")
        if not script:
            return
        timeout = self.cfg.get("simulation", "timeout_sec", default=180)
        py = self.cfg.get("simulation", "python_executable", default="python")

        outcome = run_script(script, self.sims_dir, idea.id, timeout, py)
        if not outcome.ran and outcome.stdout_tail:
            script = agents.repair_simulation(
                self.llm, script, outcome.stdout_tail, self.t_eval
            )
            outcome = run_script(
                script, self.sims_dir, idea.id + "_fix", timeout, py
            )

        idea.sim_attempted = True
        idea.sim_success = outcome.success
        target = design.get("target_mechanism", "")
        idea.sim_summary = f"検証対象: {target} — 結果: {outcome.summary}"
        self._rescore(idea)
        idea.save(self.ideas_dir)

    def run_cycle(self, cycle: int) -> None:
        theme = self.state["theme"]
        n = self.cfg.get("search", "ideas_per_cycle", default=3)
        operator, parents = self._choose_operator(cycle)
        log.info(
            "===== サイクル %d: operator=%s, parents=%d =====",
            cycle, operator, len(parents),
        )

        # 課題側面をサイクルごとにローテーションし、探索が単一側面へ
        # 収束するのを防ぐ(コミュニケーション等の見落とされがちな側面も巡回)
        sub_problems = self.scout.get("sub_problems", [])
        target_aspect = (
            sub_problems[cycle % len(sub_problems)] if sub_problems else None
        )
        payloads = agents.generate_ideas(
            self.llm, theme, self.scout, operator, parents, n, self.t_gen,
            guidance=self.state.get("user_guidance", []),
            target_aspect=target_aspect,
        )
        if not payloads:
            log.warning("アイディアが生成されませんでした")
            return

        # 新規性はバッチで1回の埋め込み呼び出しにまとめる
        concepts = [str(p.get("core_concept", "")) for p in payloads]
        novelties = self.novelty.score(concepts)

        cycle_ideas: list[Idea] = []
        accepted_ideas: list[Idea] = []
        for p, nov in zip(payloads, novelties):
            idea = Idea.from_payload(
                p, cycle=cycle, operator=operator,
                parent_id=parents[0].id if parents else None,
            )
            bucket = self._evaluate(idea, p, nov)
            inserted = self.archive.try_insert(idea, bucket)
            if inserted:
                accepted_ideas.append(idea)
            cycle_ideas.append(idea)
            log.info(
                "  「%s」 composite=%.3f novelty=%.2f %s",
                idea.title, idea.composite, idea.embedding_novelty,
                "→ アーカイブ採択" if inserted else "",
            )
        # 採択アイディアを DB へ — 同型の再生成を実行横断で抑止する。
        # source は「そのアイディアのために引いた先行技術」と同じ idea:{id} に
        # 揃える。こうすると後段の再評価で exclude_source=idea:{id} を渡すだけで
        # 「自分自身」と「自分のために引いた文献」の両方が比較対象から外れる。
        # (これを揃えないと自分自身が最近傍になり novelty が常に 0 になる)
        for accepted in accepted_ideas:
            self.novelty.ensure_texts(
                [accepted.core_concept], kind="idea",
                source=f"idea:{accepted.id}",
            )

        ranked = sorted(cycle_ideas, key=lambda i: i.composite, reverse=True)

        # 上位アイディアの実現可能性をシミュレーションで接地
        top_k = self.cfg.get("search", "simulate_top_k", default=1)
        for idea in ranked[:top_k]:
            if idea.composite > 0:
                self._simulate(idea)

        # 上位案を深く掘る: 実文献による先行技術調査 → 独立審査(敵対的
        # レビュー+物理オーダー検査) → 反論・修正。API コストを抑えるため
        # 上位少数に限定する。
        deepen_k = self.cfg.get("search", "deepen_top_k", default=1)
        rounds = self.cfg.get("search", "deepen_rounds", default=2)
        per_idea_k = self.cfg.get("literature", "per_idea_top_k", default=1)
        for i, idea in enumerate(ranked[:deepen_k]):
            if idea.composite <= 0:
                continue
            prior_art_text = ""
            tag: str | None = None
            if i < per_idea_k:
                tag = f"idea:{idea.id}"
                arts = self._ground_prior_art(
                    f"{idea.title}\n{idea.core_concept}\n{idea.mechanism}",
                    self.cfg.get("literature", "idea_queries", default=3),
                    tag=tag,
                )
                idea.prior_art = [a.citation() for a in arts]
                prior_art_text = "\n".join(
                    f"- {a.citation()}: {a.abstract[:300]}" for a in arts[:12]
                )
                if arts:
                    # 実文献が参照集合に入ったので新規性を測り直す。
                    # ただし「このアイディアのために引いた文献」は除外する。
                    # 検索クエリはアイディア本文から作るため、それらは必ず
                    # 意味的に近く、含めると新規性が常に 0 になってしまう
                    # (検索が上手いほど新規性が消える自己破壊的な構造)。
                    # なお除外した文献も DB には残り、後続の別アイディアの
                    # 新規性判定には正しく効く。
                    idea.embedding_novelty = self.novelty.score(
                        [idea.core_concept], exclude_source=tag
                    )[0]
                    self._rescore(idea)
                    log.info(
                        "  先行技術 %d 件で再評価「%s」 novelty=%.2f → composite=%.3f",
                        len(arts), idea.title, idea.embedding_novelty,
                        idea.composite,
                    )
            if rounds > 0:
                self._deepen(idea, prior_art_text, rounds, prior_art_tag=tag)

        # ML ランカーの定期再学習
        interval = self.cfg.get(
            "evaluation", "ranker_retrain_interval", default=3
        )
        if self.cfg.get("evaluation", "use_ml_ranker", default=True):
            if cycle % max(interval, 1) == 0:
                self.ranker.retrain()

    # ------------------------------------------------------------------
    # メインループ
    # ------------------------------------------------------------------
    def run(self, max_cycles_override: int | None = None) -> None:
        eps = self.cfg.get("search", "convergence_eps", default=0.01)
        patience = self.cfg.get("search", "patience", default=4)
        max_cycles = max_cycles_override or self.cfg.get(
            "search", "max_cycles", default=200
        )

        start_cycle = self.state["cycle"] + 1 if self.state["cycle"] else 1
        for cycle in range(start_cycle, max_cycles + 1):
            t0 = time.time()
            prev_best = self.archive.best_score
            prev_cells = len(self.archive.cells)

            try:
                self.run_cycle(cycle)
            except Exception:
                log.exception(
                    "サイクル %d でエラー — 状態を保存して次サイクルへ", cycle
                )

            improved = (
                self.archive.best_score - prev_best > eps
                or len(self.archive.cells) > prev_cells
            )
            self.state["cycle"] = cycle
            self.state["stall_count"] = (
                0 if improved else self.state["stall_count"] + 1
            )
            self.state["best_history"].append(
                {
                    "cycle": cycle,
                    "best": self.archive.best_score,
                    "cells": len(self.archive.cells),
                    "coverage": round(self.archive.coverage, 3),
                }
            )
            self.save_state()
            log.info(
                "サイクル %d 完了 (%.0f秒): best=%.3f cells=%d coverage=%.0f%% "
                "stall=%d/%d API呼出計=%d",
                cycle, time.time() - t0, self.archive.best_score,
                len(self.archive.cells), self.archive.coverage * 100,
                self.state["stall_count"], patience, self.llm.call_count,
            )

            if self.state["stall_count"] >= patience:
                log.info(
                    "改善が %d サイクル停滞 — 改善の余地なしと判断し収束", patience
                )
                break

        self.finalize()

    # ------------------------------------------------------------------
    # ユーザフィードバック
    # ------------------------------------------------------------------
    def ranked_elites(self) -> list[Idea]:
        """report.md の番号と同一の順序(複合スコア降順)。"""
        return sorted(
            self.archive.cells.values(), key=lambda i: i.composite, reverse=True
        )

    def apply_feedback(self, feedback_text: str) -> None:
        """自由文のフィードバックを解釈し、探索状態へ反映する。

        - 特定アイディアへの改善指示 → user_feedback オペレータで改良版を
          生成・評価し、アーカイブに挿入(親は当該アイディア)
        - 全体への方針 → user_guidance に追加され、以後の全生成に注入
        - 明確な高評価/低評価 → ML ランカーの教師信号(人間の overall)
        """
        elites = self.ranked_elites()
        if not elites:
            log.warning("アーカイブが空のためフィードバックを適用できません")
            return

        # フィードバックの監査ログ
        with open(self.run_dir / "feedback.log", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\t"
                    f"{feedback_text}\n")

        interp = agents.interpret_feedback(
            self.llm, feedback_text,
            [(rank, i.title) for rank, i in enumerate(elites, 1)],
            self.t_eval,
        )

        guidance = interp.get("global_guidance")
        if guidance:
            self.state["user_guidance"].append(str(guidance))
            log.info("グローバル指針を追加: %s", guidance)

        for target in interp.get("targets", []):
            rank = int(target.get("rank", 0))
            if not (1 <= rank <= len(elites)):
                log.warning("不正な番号 %s — スキップ", target.get("rank"))
                continue
            parent = elites[rank - 1]

            rating = target.get("rating")
            if rating is not None:
                # 人間の総合判定は LLM 審査より強い信号として複数回記録
                for _ in range(3):
                    self.ranker.record(parent, float(rating))
                log.info("人間評価を記録: %d位 rating=%.2f", rank, float(rating))

            directive = target.get("directive")
            if not directive:
                continue
            log.info("フィードバック改良: %d位 「%s」 ← %s",
                     rank, parent.title, directive)
            payloads = agents.generate_ideas(
                self.llm, self.state["theme"], self.scout,
                "user_feedback", [parent], n=2, temperature=self.t_gen,
                guidance=[str(directive)],
            )
            concepts = [str(p.get("core_concept", "")) for p in payloads]
            novelties = self.novelty.score(concepts)
            for p, nov in zip(payloads, novelties):
                idea = Idea.from_payload(
                    p, cycle=self.state["cycle"], operator="user_feedback",
                    parent_id=parent.id,
                )
                bucket = self._evaluate(idea, p, nov)
                inserted = self.archive.try_insert(idea, bucket)
                if inserted:
                    self.novelty.ensure_texts(
                        [idea.core_concept], kind="idea",
                        source=f"idea:{idea.id}",
                    )
                log.info(
                    "  改良版「%s」 composite=%.3f %s",
                    idea.title, idea.composite,
                    "→ アーカイブ採択" if inserted else "",
                )

        # フィードバックはユーザが示した新しい改善余地なので停滞カウントを解除
        self.state["stall_count"] = 0
        if self.cfg.get("evaluation", "use_ml_ranker", default=True):
            self.ranker.retrain()
        self.save_state()

    # ------------------------------------------------------------------
    # ユーザ提示アイディアの投入(ベースライン)
    # ------------------------------------------------------------------
    def seed_ideas(self, seed_texts: list[str]) -> None:
        """ユーザの原案を同一の評価パイプラインで採点し、アーカイブに参加させる。

        原案は user_seed オペレータで(中核を変えずに)構造化研究提案へ
        具体化されたうえで、批評・新規性・複合スコアの採点を受ける。
        結果は state["baselines"] に記録され、レポートで比較対象になる。
        """
        self.state.setdefault("baselines", [])
        for text in seed_texts:
            log.info("ユーザ原案を投入: %s", text[:80])
            payloads = agents.generate_ideas(
                self.llm, self.state["theme"], self.scout,
                "user_seed", [], n=1, temperature=self.t_eval,
                guidance=[f"原案: {text}"],
            )
            if not payloads:
                log.warning("原案の具体化に失敗: %s", text[:80])
                continue
            p = payloads[0]
            nov = self.novelty.score([str(p.get("core_concept", ""))])[0]
            idea = Idea.from_payload(
                p, cycle=self.state["cycle"], operator="user_seed"
            )
            bucket = self._evaluate(idea, p, nov)
            inserted = self.archive.try_insert(idea, bucket)
            if inserted:
                self.novelty.ensure_texts(
                    [idea.core_concept], kind="idea", source=f"idea:{idea.id}"
                )
            self.state["baselines"].append(
                {
                    "text": text,
                    "idea_id": idea.id,
                    "title": idea.title,
                    "composite": idea.composite,
                    "rubric": idea.rubric,
                    "embedding_novelty": idea.embedding_novelty,
                }
            )
            log.info(
                "  ベースライン「%s」 composite=%.3f novelty=%.2f %s",
                idea.title, idea.composite, idea.embedding_novelty,
                "→ アーカイブ採択" if inserted else "(非採択)",
            )
        self.save_state()

    # ------------------------------------------------------------------
    # 最終レポート
    # ------------------------------------------------------------------
    def finalize(self) -> None:
        language = self.cfg.get("output", "language", default="ja")
        elites = self.ranked_elites()
        log.info("最終化: エリート %d 件のイントロダクションを執筆", len(elites))

        for idea in elites:
            if not idea.introduction:
                try:
                    idea.introduction = agents.write_introduction(
                        self.llm, self.state["theme"], idea, language, 0.7
                    )
                    idea.save(self.ideas_dir)
                except Exception:
                    log.exception("イントロ執筆失敗: %s", idea.title)

        # 執筆済みイントロを含めてアーカイブを永続化(レジューム時の再執筆防止)
        self.archive.save(self.archive_path)

        report = self._build_report(elites)
        report_path = self.run_dir / "report.md"
        report_path.write_text(report, encoding="utf-8")
        log.info("レポート出力: %s", report_path)

    def _feedback_children(self, elites: list[Idea]) -> list[Idea]:
        """ユーザ指示で生成されたがアーカイブ非採択の改良版(最新6件)。

        指示した改良の行方がレポートから追えるようにするため、採択されなくても
        必ず報告する。
        """
        elite_ids = {i.id for i in elites}
        children = []
        for path in self.ideas_dir.glob("*.json"):
            try:
                idea = Idea.load(path)
            except Exception:
                continue
            if idea.operator == "user_feedback" and idea.id not in elite_ids:
                children.append(idea)
        children.sort(key=lambda i: (i.cycle, i.composite), reverse=True)
        return children[:6]

    def _build_report(self, elites: list[Idea]) -> str:
        theme = self.state["theme"]
        w = self.ranker.weights
        lines = [
            f"# 研究アイディア創出レポート",
            "",
            f"- **テーマ**: {theme}",
            f"- **生成日時**: {datetime.now().isoformat(timespec='seconds')}",
            f"- **実行サイクル数**: {self.state['cycle']}",
            f"- **アーカイブ**: {len(self.archive.cells)} セル占有 "
            f"(カバレッジ {self.archive.coverage:.0%})",
            f"- **API 呼び出し総数**: {self.llm.call_count}",
            f"- **評価重み(最終)**: "
            + ", ".join(f"{k}={v:.2f}" for k, v in w.items()),
            "",
            "スコアは、トップジャーナルのイントロダクション基準(ギャップ明確性・"
            "重要性)と米国特許審査基準(§102 新規性・§103 非自明性・§101 有用性・"
            "§112 実施可能要件)に基づくルーブリック評価、既知アプローチ群からの"
            "埋め込み距離(分布外新規性)、および実現可能性シミュレーションの"
            "結果を統合した複合評価値である。",
            "",
            "---",
            "",
        ]
        baselines = self.state.get("baselines", [])
        if baselines:
            lines += ["## ベースライン比較(ユーザ原案)", ""]
            best = elites[0].composite if elites else 0.0
            for b in baselines:
                verdict = "上回った" if best > b["composite"] else "上回れていない"
                lines.append(
                    f"- 「{b['title']}」 composite={b['composite']:.3f} "
                    f"novelty={b['embedding_novelty']:.2f} — "
                    f"探索ベスト ({best:.3f}) はこれを{verdict}"
                )
            lines += ["", "---", ""]

        for rank, idea in enumerate(elites, 1):
            sim_line = idea.sim_summary if idea.sim_attempted else "未実施"
            lines += [
                f"## {rank}. {idea.title}",
                "",
                f"**複合スコア**: {idea.composite:.3f} | "
                f"**分布外新規性**: {idea.embedding_novelty:.2f} | "
                f"**オペレータ**: {idea.operator} | "
                f"**出自分野**: {', '.join(idea.source_domains) or '-'}",
                "",
                f"**ルーブリック**: "
                + ", ".join(
                    f"{k}={idea.rubric.get(k, 0):.2f}" for k in idea.rubric
                ),
                "",
                f"**シミュレーション**: {sim_line}",
                "",
                "#### 外部検証",
                "",
                f"- **独立審査(別モデル)**: 判定={idea.adversary_verdict or '未実施'}"
                f" / バズワード合成={'はい' if idea.is_buzzword_assembly else 'いいえ'}"
                f" / 深化ラウンド={idea.depth}",
                f"- **物理オーダー検査**: "
                + (
                    f"{'成立' if idea.physics_plausible else '不成立'} "
                    f"(最小マージン {idea.physics_margin_log10:+.1f} 桁) — "
                    f"{idea.physics_summary}"
                    if idea.physics_checked else "未実施"
                ),
                f"- **最も近い実在の先行技術**: {idea.closest_prior_art or '未調査'}",
                (
                    "- **実検索した先行技術**: "
                    + "; ".join(idea.prior_art[:5])
                    if idea.prior_art else "- **実検索した先行技術**: 未調査"
                ),
                "",
                "### 研究提案の骨格",
                "",
                f"1. **解く問題**: {idea.problem}",
                f"2. **アプローチと貢献**: {idea.approach}",
                f"3. **なぜ今か**: {idea.why_now}",
                f"4. **実験・解析方法**: {idea.experiment_plan}",
                f"5. **数学的成功基準**: {idea.success_criteria}",
                f"6. **結果予測**: {idea.predicted_results}",
                "",
                "### Introduction",
                "",
                idea.introduction or "(執筆失敗)",
                "",
                "---",
                "",
            ]

        children = self._feedback_children(elites)
        if children:
            id_to_title = {
                i.id: i.title
                for p in self.ideas_dir.glob("*.json")
                for i in [Idea.load(p)]
            }
            lines += [
                "## 付録: ユーザフィードバックによる改良版(アーカイブ非採択分)",
                "",
                "以下はユーザの改善指示に基づき生成されたが、複合スコアが同セルの"
                "既存エリートに及ばず本編に掲載されなかった改良版である。"
                "指示の反映結果の確認用に記録する。",
                "",
            ]
            for idea in children:
                parent_title = id_to_title.get(idea.parent_id, "-")
                lines += [
                    f"### {idea.title}",
                    "",
                    f"**複合スコア**: {idea.composite:.3f} | "
                    f"**改良元**: {parent_title}",
                    "",
                    f"{idea.core_concept}",
                    "",
                    f"**批評**: {idea.critique}",
                    "",
                ]
        return "\n".join(lines)
