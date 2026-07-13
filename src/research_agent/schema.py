"""アイディアのデータモデルと永続化。

オーケストレータのコンテキストを最小に保つため、アイディアは常に
ディスク上の JSON として保持し、サブエージェントには必要なフィールド
だけを渡す。
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RUBRIC_KEYS = [
    "gap_clarity",
    "significance",
    "novelty",
    "non_obviousness",
    "utility_feasibility",
    "enablement",
    "verifiability",
]


@dataclass
class Idea:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    cycle: int = 0
    title: str = ""
    # 発想の核(1〜2文)。埋め込み・新規性計算の対象。
    core_concept: str = ""
    # --- 構造化5項目(研究提案の骨格) ---
    # (1) その方法が解こうとしている問題
    problem: str = ""
    # (2) 既存手法では解けない点への本アプローチと、なぜベストな貢献か
    approach: str = ""
    # なぜ今それが初めて可能になったのか(優れた着眼点の必要条件)
    why_now: str = ""
    # (3) 実験/解析方法の要点(対象データ・除外条件など)
    experiment_plan: str = ""
    # (4) 数学的・定量的な成功基準(何がどうなれば成功か)
    success_criteria: str = ""
    # (5) 実験・解析結果の予測
    predicted_results: str = ""
    # システム構成・動作原理
    mechanism: str = ""
    # 社会・生活への変革インパクト(主張)
    transformative_impact: str = ""
    # ブレンド元となった分野・概念(分布外探索の系譜)
    source_domains: list[str] = field(default_factory=list)
    # 適用した変異オペレータ名
    operator: str = ""
    parent_id: str | None = None
    # 論文イントロ形式の本文(執筆エージェントが生成)
    introduction: str = ""
    # ルーブリック各項目のスコア (0-1)
    rubric: dict[str, float] = field(default_factory=dict)
    # 批評エージェントの指摘(改善ループで利用)
    critique: str = ""
    # 埋め込み新規性 (0-1): 実在の先行技術群(分布中心)からの距離
    embedding_novelty: float = 0.0
    # シミュレーション結果
    sim_attempted: bool = False
    sim_success: bool = False
    sim_summary: str = ""
    # --- 外部グラウンディングと独立審査 ---
    # 実検索で得た最も近い先行技術(citation 形式)
    prior_art: list[str] = field(default_factory=list)
    closest_prior_art: str = ""
    # 敵対的審査(独立モデル)の判定
    adversary_verdict: str = ""          # reject / major_revision / promising
    is_buzzword_assembly: bool = False
    adversary_scores: dict[str, float] = field(default_factory=dict)
    # 物理オーダー検査(Fermi 推定)
    physics_checked: bool = False
    physics_plausible: bool = True
    physics_margin_log10: float = 0.0
    physics_summary: str = ""
    # 深化ループ(反証→反論→修正)を経た回数
    depth: int = 0
    # 複合スコア(評価関数の出力)
    composite: float = 0.0

    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Idea":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, ideas_dir: Path) -> Path:
        ideas_dir.mkdir(parents=True, exist_ok=True)
        path = ideas_dir / f"{self.id}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path: Path) -> "Idea":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def brief(self) -> str:
        """サブエージェントに渡すコンパクトな要約(コンテキスト節約)。"""
        return f"[{self.title}] {self.core_concept}"

    PAYLOAD_FIELDS = (
        "problem",
        "approach",
        "why_now",
        "experiment_plan",
        "success_criteria",
        "predicted_results",
        "mechanism",
        "transformative_impact",
    )

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any],
        *,
        cycle: int,
        operator: str,
        parent_id: str | None = None,
    ) -> "Idea":
        """生成エージェントのペイロードから全フィールドを引き継いで生成。"""
        idea = cls(
            cycle=cycle,
            title=str(payload.get("title", ""))[:120],
            core_concept=str(payload.get("core_concept", "")),
            source_domains=[str(s) for s in payload.get("source_domains", [])],
            operator=operator,
            parent_id=parent_id,
        )
        for key in cls.PAYLOAD_FIELDS:
            setattr(idea, key, str(payload.get(key, "")))
        return idea
