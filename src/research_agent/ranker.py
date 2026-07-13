"""ML ランカー — ワークフローへの機械学習の導入点。

評価履歴(ルーブリック各項目・埋め込み新規性・シミュレーション結果)を
特徴量、批評エージェントが独立に与える総合判定 (overall) を教師信号として
Ridge 回帰を学習し、複合スコアの重みをデータ駆動で再校正する。

狙い: 固定重みの評価関数は設計者のバイアスを含む。LLM 審査員の
「総合的に見て有望か」という判定と各項目の関係を回帰することで、
そのテーマの探索において実際に総合評価を押し上げる項目へ重みが移る。
scikit-learn が無い環境では自動的に固定重みへフォールバックする。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from .schema import RUBRIC_KEYS, Idea

log = logging.getLogger("research_agent.ranker")

try:
    import numpy as np
    from sklearn.linear_model import Ridge

    HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    HAS_SKLEARN = False

FEATURE_KEYS = RUBRIC_KEYS + ["embedding_novelty", "sim_success"]
MIN_SAMPLES = 8  # これ未満では学習しない(過学習防止)


def _features(idea: Idea) -> list[float]:
    row = [idea.rubric.get(k, 0.0) for k in RUBRIC_KEYS]
    row.append(idea.embedding_novelty)
    row.append(1.0 if idea.sim_success else 0.0)
    return row


class Ranker:
    """評価履歴を蓄積し、重みを学習して評価関数へ返す。"""

    def __init__(self, base_weights: dict[str, float], history_path: Path):
        self.base_weights = dict(base_weights)
        self.history_path = history_path
        self.history: list[dict] = []
        self.learned_weights: dict[str, float] | None = None
        if history_path.exists():
            with open(history_path, encoding="utf-8") as f:
                self.history = json.load(f)

    # ------------------------------------------------------------------
    def record(self, idea: Idea, overall: float) -> None:
        """overall: 批評エージェントの独立した総合判定 (0-1)。"""
        self.history.append(
            {"features": _features(idea), "overall": float(overall)}
        )
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.history_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, ensure_ascii=False)

    # ------------------------------------------------------------------
    def retrain(self) -> bool:
        if not HAS_SKLEARN:
            log.info("scikit-learn 未導入のため固定重みを使用します")
            return False
        if len(self.history) < MIN_SAMPLES:
            return False
        X = np.array([h["features"] for h in self.history])
        y = np.array([h["overall"] for h in self.history])
        model = Ridge(alpha=1.0, positive=True)
        model.fit(X, y)
        coefs = model.coef_
        rubric_coefs = coefs[: len(RUBRIC_KEYS)]
        total = rubric_coefs.sum()
        if total <= 1e-9:
            return False
        # ルーブリック部分を正規化して重みに変換。学習が極端に振れないよう
        # 基本重みと 50:50 でブレンドする(逐次学習の安定化)。
        learned = {}
        for k, c in zip(RUBRIC_KEYS, rubric_coefs):
            data_w = float(c / total)
            learned[k] = 0.5 * self.base_weights.get(k, 0.0) + 0.5 * data_w
        self.learned_weights = learned
        log.info(
            "ランカー再学習完了 (n=%d): %s",
            len(self.history),
            {k: round(v, 3) for k, v in learned.items()},
        )
        return True

    @property
    def weights(self) -> dict[str, float]:
        return self.learned_weights or self.base_weights
